#!/usr/bin/env python3
"""Classify retained DeepPLV sequences using frozen embeddings and an RBF-SVM."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import logging
import math
import sys
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from typing import Iterator
import joblib
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import SVC
from torch import nn
from torch.nn import functional as F

LOG = logging.getLogger("DeepPLV_classify")
TOKEN_STEP = 128
FEATURE_NAME = "embedding_mean_max"
COLUMNS = ("plv_id", "length", "lineage", "confident", "margin", "others")

PLOT_FONT_FAMILY = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
LINEAGE_COLORS = {
    "GKS3-Chi": "#1f77b4",
    "Near-PGVV": "#ff7f0e",
    "PGVV": "#2ca02c",
    "SP": "#d62728",
    "Trimcaps": "#9467bd",
    "Ambiguous": "#d49132",
    "Unclassified": "#777777",
    "Out-of-reference": "#b64a4a",
}
PLOT_WIDTH_MM = 180.0
PLOT_FONT_SIZE_PT = 6.3
BASES = np.full(256, 4, dtype=np.uint8)
for _base, _idx in (("A", 0), ("C", 1), ("G", 2), ("T", 3)):
    BASES[ord(_base)] = _idx

HELP_TEXT = """\
DeepPLV_classify.py - Classify retained PLVs by based on it lineage.

Usage: DeepPLV_classify.py <DeepPLV_results> -db <directory> [OPTIONS]

Mandatory:
  directory           DeepPLV output directory
  -db, --db           Database directory containing deepplv.pt and the mean+max SVM bundle

Optionals:
  -p, --prefix        Prefix used by DeepPLV                   [default: detect automatically]
  -o, --outdir        Classification output directory          [default: <results>/classification]
  -t, --threads       CPU threads for inference                [default: 4]
  --batch-size        Embedding inference batch size           [default: 8]
  --min-confidence    Minimum top-class probability (%)        [default: 60]
  --ambiguous-margin  Minimum top-two probability gap (percentage points) [default: 30]
  -h, --help          Show this help message and exit
"""


class PositionLayerNorm(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class ResidualConv(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, dropout: float):
        super().__init__()
        self.conv1 = nn.Conv1d(cin, cout, kernel_size=7, stride=stride, padding=3, bias=False)
        self.norm1 = PositionLayerNorm(cout)
        self.conv2 = nn.Conv1d(cout, cout, kernel_size=5, padding=2, bias=False)
        self.norm2 = PositionLayerNorm(cout)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Identity() if cin == cout and stride == 1 else nn.Conv1d(cin, cout, 1, stride=stride, bias=False)

    def forward(self, x, mask):
        z = self.dropout(F.gelu(self.norm1(self.conv1(x))))
        z = z.masked_fill(mask[:, None, :], 0)
        z = self.norm2(self.conv2(z))
        return F.gelu(z + self.skip(x)).masked_fill(mask[:, None, :], 0)


def position_mask(lengths, width, stride):
    valid_lengths = torch.div(lengths + stride - 1, stride, rounding_mode="floor")
    return torch.arange(width, device=lengths.device)[None, :] >= valid_lengths[:, None]


class CNNStem(nn.Module):
    def __init__(self, channels: list[int], dropout: float):
        super().__init__()
        if len(channels) != 4 or any(int(c) <= 0 for c in channels):
            raise ValueError("model.channels must contain four positive integers")
        a, b, c, d = [int(x) for x in channels]
        self.conv = nn.Conv1d(6, a, 15, stride=4, padding=7, bias=False)
        self.norm = PositionLayerNorm(a)
        self.same = ResidualConv(a, a, 1, dropout)
        self.down16 = ResidualConv(a, b, 4, dropout)
        self.down64 = ResidualConv(b, c, 4, dropout)
        self.down128 = ResidualConv(c, d, 2, dropout)

    def forward(self, ids, lengths):
        if ids.ndim != 2 or lengths.ndim != 1 or ids.shape[0] != lengths.shape[0]:
            raise ValueError("Expected ids [batch, bases] and lengths [batch]")
        if not torch.all((lengths > 0) & (lengths <= ids.shape[1])):
            raise ValueError("Sequence lengths must be positive and <= padded width")
        if ids.min() < 0 or ids.max() > 6:
            raise ValueError("DNA token IDs must be in 0..6")
        valid = ids.ne(6)
        x = F.one_hot(ids.clamp(max=5), 6).permute(0, 2, 1).to(torch.float32)
        x = x * valid.unsqueeze(1)
        x = F.gelu(self.norm(self.conv(x)))
        mask4 = position_mask(lengths, x.shape[-1], 4)
        x = self.same(x.masked_fill(mask4[:, None, :], 0), mask4)
        x = self.down16(x, position_mask(lengths, (x.shape[-1] + 3) // 4, 16))
        x = self.down64(x, position_mask(lengths, (x.shape[-1] + 3) // 4, 64))
        x = self.down128(x, position_mask(lengths, (x.shape[-1] + 1) // 2, 128))
        tokens = x.transpose(1, 2)
        mask = position_mask(lengths, tokens.shape[1], TOKEN_STEP)
        return tokens, mask


class SequenceHead(nn.Module):
    def __init__(self, hidden_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.classifier = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes))

    def forward(self, tokens, padding):
        valid = (~padding).unsqueeze(-1)
        mean = tokens.masked_fill(padding.unsqueeze(-1), 0).sum(1) / valid.sum(1).clamp(min=1)
        maximum = tokens.masked_fill(padding.unsqueeze(-1), torch.finfo(tokens.dtype).min).max(1).values
        return self.classifier(torch.cat((mean, maximum), dim=-1))


class BiLSTMContext(nn.Module):
    def __init__(self, dim: int, layers: int, dropout: float):
        super().__init__()
        if dim % 2:
            raise ValueError("BiLSTM hidden_dim must be even")
        self.rnn = nn.LSTM(dim, dim // 2, num_layers=layers, bidirectional=True,
                           batch_first=True, dropout=dropout if layers > 1 else 0)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, mask):
        lengths = (~mask).sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        result, _ = self.rnn(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(result, batch_first=True, total_length=x.shape[1])
        return self.norm(output + x).masked_fill(mask.unsqueeze(-1), 0)


class PLVModel(nn.Module):
    def __init__(self, cfg: dict, num_classes: int):
        super().__init__()
        dim = int(cfg["hidden_dim"])
        channels = [int(x) for x in cfg["channels"]]
        if channels[-1] != dim:
            raise ValueError("Last model.channels value must equal model.hidden_dim")
        self.stem = CNNStem(channels, float(cfg["dropout"]))
        self.context = BiLSTMContext(dim, int(cfg["layers"]), float(cfg["dropout"]))
        self.norm = nn.LayerNorm(dim)
        self.head = SequenceHead(dim, num_classes, float(cfg["dropout"]))

    def forward(self, ids, lengths):
        tokens, mask = self.stem(ids, lengths)
        tokens = self.norm(self.context(tokens, mask)).masked_fill(mask.unsqueeze(-1), 0)
        return self.head(tokens, mask)


class FeatureExtractor(nn.Module):
    def __init__(self, model: PLVModel):
        super().__init__()
        self.model = model

    @torch.no_grad()
    def forward(self, ids, lengths):
        tokens, mask = self.model.stem(ids, lengths)
        tokens = self.model.norm(self.model.context(tokens, mask)).masked_fill(mask.unsqueeze(-1), 0)
        valid = (~mask).unsqueeze(-1)
        mean = tokens.masked_fill(mask.unsqueeze(-1), 0).sum(1) / valid.sum(1).clamp(min=1)
        maximum = tokens.masked_fill(mask.unsqueeze(-1), torch.finfo(tokens.dtype).min).max(1).values
        return mean, maximum


def checksum(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_backbone(path: Path, device: torch.device):
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(f"Cannot safely load checkpoint {path}: {exc}") from exc
    if not isinstance(state, dict) or not isinstance(state.get("model"), dict):
        raise ValueError("Invalid checkpoint: missing model state dictionary")
    config = state.get("config")
    if not isinstance(config, dict):
        raise ValueError("Checkpoint must contain a training configuration")
    model_cfg, data_cfg = config.get("model"), config.get("data")
    if not isinstance(model_cfg, dict) or not isinstance(data_cfg, dict):
        raise ValueError("Checkpoint must contain config.model and config.data")
    if (model_cfg.get("architecture") != "cnn_bilstm"
            or data_cfg.get("strategy") != "multiclass"
            or data_cfg.get("positive_label") != "PLV"):
        raise ValueError("Use the original four-class DeepPLV checkpoint, not a lineage fine-tuned checkpoint")
    final_weight = state["model"].get("head.classifier.3.weight")
    if not torch.is_tensor(final_weight) or final_weight.ndim != 2 or final_weight.shape[0] != 4:
        raise ValueError("Original DeepPLV backbone must have four output classes")
    try:
        max_window = int(data_cfg.get("max_window", 0))
        hidden_dim = int(model_cfg["hidden_dim"])
        layers = int(model_cfg["layers"])
        dropout = float(model_cfg["dropout"])
        channels = [int(value) for value in model_cfg["channels"]]
    except (KeyError, TypeError, ValueError):
        raise ValueError("Checkpoint has invalid model dimensions or max_window") from None
    if max_window < TOKEN_STEP or max_window % TOKEN_STEP:
        raise ValueError(f"Invalid checkpoint max_window: {max_window}")
    if hidden_dim <= 0 or hidden_dim % 2 or layers < 1:
        raise ValueError("Checkpoint hidden_dim must be positive/even and layers must be positive")
    if len(channels) != 4 or any(value <= 0 for value in channels) or channels[-1] != hidden_dim:
        raise ValueError("Checkpoint model.channels must contain four positive values ending at hidden_dim")
    if not math.isfinite(dropout) or not 0 <= dropout < 1:
        raise ValueError("Checkpoint dropout must be in the range [0, 1)")
    model = PLVModel(model_cfg, 4)
    model.load_state_dict(state["model"], strict=True)
    model.requires_grad_(False)
    model.to(device).eval()
    return FeatureExtractor(model).eval(), max_window, hidden_dim


def load_classifier(path: Path):
    try:
        bundle = joblib.load(path)
    except Exception as exc:
        raise RuntimeError(f"Could not load trusted SVM bundle {path}: {exc}") from exc
    required = {"scaler", "model", "feature", "class_names"}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError("Classifier must be the original train_lineage_classifier.py model bundle")
    if bundle["feature"] != FEATURE_NAME:
        raise ValueError(f"Expected {FEATURE_NAME}, found {bundle['feature']!r}")

    scaler, svm = bundle["scaler"], bundle["model"]
    if not callable(getattr(scaler, "transform", None)):
        raise ValueError("Classifier bundle does not contain a fitted feature scaler")
    if (not isinstance(svm, SVC) or svm.kernel != "rbf" or not svm.probability
            or not hasattr(svm, "classes_")):
        raise ValueError("Classifier must be a fitted probability-enabled RBF SVC")

    raw_names = bundle["class_names"]
    if not isinstance(raw_names, (list, tuple, np.ndarray)):
        raise ValueError("SVM class_names must be a list of lineage names")
    names = [str(value).strip() for value in raw_names]
    if len(names) < 2 or len(names) != len(set(names)) or any(not name for name in names):
        raise ValueError("SVM class_names must be a unique nonempty list")
    if (int(getattr(scaler, "n_features_in_", -1)) != 768
            or int(getattr(svm, "n_features_in_", -1)) != 768):
        raise ValueError("Expected fitted 768-dimensional StandardScaler and SVM")

    mean = np.asarray(getattr(scaler, "mean_", []), dtype=np.float64)
    scale = np.asarray(getattr(scaler, "scale_", []), dtype=np.float64)
    if mean.shape != (768,) or scale.shape != (768,):
        raise ValueError("Scaler parameters must each contain 768 features")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Scaler contains invalid or non-finite parameters")

    raw_classes = np.asarray(svm.classes_)
    if raw_classes.ndim != 1 or raw_classes.shape != (len(names),):
        raise ValueError("Class count differs between model and bundle")
    if raw_classes.dtype.kind in "iu" and set(map(int, raw_classes)) == set(range(len(names))):
        name_order = [names[int(value)] for value in raw_classes]
    elif set(map(str, raw_classes)) == set(names):
        name_order = [str(value) for value in raw_classes]
    else:
        raise ValueError("SVM class IDs do not match class_names in the saved bundle")
    return scaler, svm, name_order


def validate_prefix(prefix: str) -> str:
    if not prefix or any(char in prefix for char in "/\\\t\n "):
        raise ValueError("Invalid prefix; use a single identifier without whitespace or slashes")
    return prefix


def locate_files(results: Path, prefix: str | None):
    if not results.is_dir():
        raise NotADirectoryError(f"DeepPLV result directory not found: {results}")
    if prefix is None:
        summaries = sorted(results.glob("*.summary.tsv"))
        if len(summaries) != 1:
            if (results / "No_PLV.log").is_file() and not summaries:
                raise ValueError("DeepPLV reported no retained PLVs (No_PLV.log); nothing to classify")
            raise ValueError("Cannot infer a unique prefix from *.summary.tsv; specify -p/--prefix")
        summary = summaries[0]
        prefix = summary.name[:-len(".summary.tsv")]
    else:
        prefix = validate_prefix(prefix)
        summary = results / f"{prefix}.summary.tsv"
    if not summary.is_file():
        if (results / "No_PLV.log").is_file():
            raise ValueError("DeepPLV reported no retained PLVs (No_PLV.log); nothing to classify")
        raise FileNotFoundError(f"Missing DeepPLV summary: {summary}")
    prefix = validate_prefix(prefix)
    return (prefix, summary, results / f"{prefix}.plv.fna",
            results / "candidate" / f"{prefix}.candPLV.fna")


def read_summary(path: Path) -> dict[str, int]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"Invalid or duplicate columns in DeepPLV summary: {path}")
        if not {"plv_name", "plv_length"}.issubset(reader.fieldnames):
            raise ValueError(f"DeepPLV summary requires plv_name and plv_length: {path}")
        result = {}
        for line_number, row in enumerate(reader, 2):
            name = (row.get("plv_name") or "").strip()
            if not name or name in result:
                raise ValueError(f"Blank or duplicate PLV ID in summary at row {line_number}: {name!r}")
            try:
                length = int(row["plv_length"])
            except (ValueError, TypeError):
                raise ValueError(f"Invalid length for {name} in summary") from None
            if length <= 0:
                raise ValueError(f"Invalid length for {name} in summary: {length}")
            result[name] = length
    if not result:
        raise ValueError(f"Summary has no retained PLV records: {path}")
    return result


def iter_fasta(path: Path) -> Iterator[tuple[str, str]]:
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="ascii") as handle:
        name = None
        parts = []
        for lineno, raw in enumerate(handle, 1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(parts).upper()
                name = line[1:].split()[0] if line[1:].split() else ""
                if not name:
                    raise ValueError(f"Empty FASTA header at {path}:{lineno}")
                parts = []
            elif name is None:
                raise ValueError(f"Sequence before first FASTA header at {path}:{lineno}")
            else:
                parts.append(line)
        if name is not None:
            yield name, "".join(parts).upper()


def is_candidate_id(name: str) -> bool:
    normalized = name.lower()
    return "plvcand_" in normalized or "candplv_" in normalized


def read_records(main_fna: Path, candidate_fna: Path, expected: dict[str, int]):
    candidate_ids = {name for name in expected if is_candidate_id(name)}
    main_ids = set(expected) - candidate_ids
    seen = set()
    sources = ((main_fna, main_ids, "main PLV"),
               (candidate_fna, candidate_ids, "candidate PLV"))

    for source, source_ids, label in sources:
        if not source_ids:
            if source.is_file():
                for name, _ in iter_fasta(source):
                    raise ValueError(f"Unexpected {label} FASTA record not present in summary: {name}")
            continue
        if not source.is_file():
            raise FileNotFoundError(f"Missing {label} FASTA: {source}")
        for name, sequence in iter_fasta(source):
            if name not in source_ids:
                if name in expected:
                    raise ValueError(f"{name} is stored in the wrong FASTA file: {source}")
                raise ValueError(f"FASTA ID not found in DeepPLV summary: {name}")
            if name in seen:
                raise ValueError(f"Duplicate FASTA ID: {name}")
            if not sequence or len(sequence) != expected[name]:
                raise ValueError(
                    f"Sequence length mismatch for {name}: FASTA={len(sequence)}, summary={expected[name]}"
                )
            invalid = set(sequence) - set("ACGTN")
            if invalid:
                LOG.warning("%s contains %d non-ACGTN character types; they will be encoded as N",
                            name, len(invalid))
            seen.add(name)
            yield {"id": name, "seq": sequence, "length": len(sequence)}

    if seen != set(expected):
        missing = sorted(set(expected) - seen)
        raise ValueError(
            f"DeepPLV summary has {len(missing)} records absent from FASTA; first={missing[:5]}"
        )


def window_starts(length: int, width: int, step: int):
    if length <= 0 or width <= 0 or step <= 0:
        raise ValueError("Sequence length, window size, and step must be positive")
    starts = [0]
    while starts[-1] + width < length:
        starts.append(starts[-1] + step)
    return starts


def encode_batch(sequences: list[str]):
    if not sequences or any(not sequence for sequence in sequences):
        raise ValueError("Cannot encode an empty sequence batch")
    max_len = max(map(len, sequences))
    width = int(math.ceil(max_len / TOKEN_STEP) * TOKEN_STEP)
    ids = np.full((len(sequences), width), 6, dtype=np.int64)
    lengths = np.empty(len(sequences), dtype=np.int64)
    for index, sequence in enumerate(sequences):
        values = BASES[np.frombuffer(sequence.encode("ascii", "replace"), dtype=np.uint8)]
        ids[index, :len(values)] = values
        lengths[index] = len(values)
    return torch.from_numpy(ids), torch.from_numpy(lengths)


def reverse_complement(sequence: str) -> str:
    return sequence.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def autocast_context(device):
    if (device.type == "cuda" and hasattr(torch.cuda, "is_bf16_supported")
            and torch.cuda.is_bf16_supported()):
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def embed_chunk(records: list[dict], extractor: FeatureExtractor, device: torch.device,
                window_size: int, batch_size: int):
    jobs = []
    accumulator = [{"mean": [], "max": [], "weights": []} for _ in records]
    for ri, item in enumerate(records):
        for start in window_starts(item["length"], window_size, window_size // 2):
            seq = item["seq"][start:min(start + window_size, item["length"])]
            if not seq:
                raise RuntimeError(f"Empty embedding window for {item['id']}")
            jobs.append((ri, seq))
    for offset in range(0, len(jobs), batch_size):
        batch = jobs[offset:offset + batch_size]
        seqs = [seq for _, seq in batch]
        ids, lengths = encode_batch(seqs)
        ids, lengths = ids.to(device), lengths.to(device)
        with torch.no_grad(), autocast_context(device):
            forward_mean, forward_max = extractor(ids, lengths)
            rc_ids, rc_lengths = encode_batch([reverse_complement(s) for s in seqs])
            reverse_mean, reverse_max = extractor(rc_ids.to(device), rc_lengths.to(device))
            means = ((forward_mean.float() + reverse_mean.float()) / 2).cpu().numpy()
            maxima = ((forward_max.float() + reverse_max.float()) / 2).cpu().numpy()
        for i, (ri, seq) in enumerate(batch):
            accumulator[ri]["mean"].append(means[i])
            accumulator[ri]["max"].append(maxima[i])
            accumulator[ri]["weights"].append(len(seq))
    outputs = []
    counts = []
    for record, acc in zip(records, accumulator):
        if not acc["weights"]:
            raise RuntimeError(f"No embedding windows for {record['id']}")
        weights = np.asarray(acc["weights"], dtype=np.float64)
        mean_vec = np.average(np.stack(acc["mean"]), axis=0, weights=weights).astype(np.float32)
        max_vec = np.max(np.stack(acc["max"]), axis=0).astype(np.float32)
        outputs.append(np.concatenate((mean_vec, max_vec)).astype(np.float32))
        counts.append(len(weights))
    return np.stack(outputs), counts


class NoveltyReference:
    """Optional calibrated nearest-reference rejection rule."""

    def __init__(self, db: Path, scaler, names: list[str], classifier_hash: str):
        ref_path = db / "lineage_reference.npz"
        calibration_path = db / "lineage_ood.json"
        self.enabled = False
        self.neighbors = {}
        self.thresholds = {}
        if not ref_path.exists() and not calibration_path.exists():
            return
        if not ref_path.is_file() or not calibration_path.is_file():
            raise ValueError("OOD detection requires both lineage_reference.npz and lineage_ood.json")

        try:
            config = json.loads(calibration_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read OOD calibration file: {exc}") from exc
        if not isinstance(config, dict) or config.get("method") != "scaled_nearest_same_class_l2":
            raise ValueError("Unsupported OOD calibration method")
        if config.get("classifier_sha256") != classifier_hash:
            raise ValueError("OOD calibration classifier_sha256 differs from loaded SVM")
        if config.get("reference_sha256") != checksum(ref_path):
            raise ValueError("OOD calibration reference_sha256 differs from reference NPZ")
        thresholds = config.get("threshold_by_class")
        if not isinstance(thresholds, dict) or set(thresholds) != set(names):
            raise ValueError("OOD calibration must contain one distance threshold per model class")

        try:
            with np.load(ref_path, allow_pickle=False) as stored:
                required = {"embedding_mean_max", "y", "lineage_names"}
                if not required.issubset(stored.files):
                    raise ValueError("OOD reference requires embedding_mean_max, y, and lineage_names arrays")
                raw_x = stored["embedding_mean_max"]
                y = stored["y"]
                raw_names = stored["lineage_names"]
                if raw_names.ndim != 1:
                    raise ValueError("OOD reference lineage_names must be a one-dimensional array")
                ref_names = list(raw_names.astype(str))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Could not read OOD reference file: {exc}") from exc

        if ref_names != names:
            raise ValueError("OOD reference lineage_names must match SVM class order")
        if (raw_x.ndim != 2 or raw_x.shape[1] != 768 or raw_x.dtype.kind not in "fiu"
                or not np.isfinite(raw_x).all()):
            raise ValueError("Invalid OOD reference embeddings")
        if (y.ndim != 1 or y.dtype.kind not in "iu" or len(raw_x) != len(y)
                or np.any(y < 0) or np.any(y >= len(names))):
            raise ValueError("Invalid OOD reference labels")

        scaled = scaler.transform(raw_x)
        if scaled.shape != raw_x.shape or not np.isfinite(scaled).all():
            raise ValueError("Scaled OOD reference embeddings are invalid")
        for index, name in enumerate(names):
            threshold = thresholds[name]
            if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                    or not math.isfinite(threshold) or threshold <= 0):
                raise ValueError(f"Invalid OOD threshold for {name}")
            member = scaled[y == index]
            if len(member) < 2:
                raise ValueError(f"OOD reference must contain at least two sequences for {name}")
            self.neighbors[name] = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(member)
            self.thresholds[name] = float(threshold)
        self.enabled = True

    def is_novel(self, x_scaled: np.ndarray, name: str) -> bool:
        if not self.enabled:
            return False
        if name not in self.neighbors:
            raise ValueError(f"No OOD reference is available for lineage {name}")
        distance = self.neighbors[name].kneighbors(x_scaled.reshape(1, -1), return_distance=True)[0][0, 0]
        return float(distance) > self.thresholds[name]


def assign(probabilities: np.ndarray, names: list[str], min_confidence: float,
           min_margin: float, novelty: NoveltyReference | None = None,
           x_scaled: np.ndarray | None = None):
    if probabilities.ndim != 1 or len(probabilities) != len(names) or len(names) < 2:
        raise ValueError("Probability vector does not match the classifier classes")
    if not np.isfinite(probabilities).all():
        raise ValueError("Classifier returned non-finite probabilities")
    indices = np.argsort(-probabilities, kind="stable")
    top, second = int(indices[0]), int(indices[1])
    best = float(probabilities[top]) * 100
    gap = float(probabilities[top] - probabilities[second]) * 100
    if best < min_confidence:
        assignment = "Unclassified"
    elif novelty is not None and novelty.enabled and novelty.is_novel(x_scaled, names[top]):
        assignment = "Out-of-reference"
    elif gap < min_margin:
        assignment = "Ambiguous"
    else:
        assignment = names[top]
    other_indices = indices if assignment in ("Unclassified", "Ambiguous", "Out-of-reference") else indices[1:]
    others = ", ".join(f"{names[index]} ({100 * float(probabilities[index]):.1f}%)"
                        for index in other_indices)
    return assignment, best, gap, others


def plot_summary(path: Path, items: list[dict], names: list[str], confidence_threshold: float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not items:
        raise ValueError("Cannot plot an empty classification result")
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": PLOT_FONT_FAMILY,
        "font.size": PLOT_FONT_SIZE_PT,
        "svg.fonttype": "none",
        "text.color": "#27343C",
        "axes.labelcolor": "#27343C",
        "axes.edgecolor": "#000000",
        "xtick.color": "#000000",
        "ytick.color": "#000000",
        "axes.linewidth": 0.6,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    counts = Counter(item["assignment"] for item in items)
    special = [name for name in ("Ambiguous", "Unclassified", "Out-of-reference") if counts[name]]
    labels = [name for name in names if counts[name]] + special
    if not labels:
        raise ValueError("No classification categories are available for plotting")
    cmap = plt.get_cmap("tab10")
    colors = {name: LINEAGE_COLORS.get(name, cmap(index % 10))
              for index, name in enumerate(names)}
    colors.update({name: LINEAGE_COLORS[name] for name in special})

    height_mm = max(51.0, 7.5 * len(labels) + 15.0)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(PLOT_WIDTH_MM / 25.4, height_mm / 25.4),
        gridspec_kw={"width_ratios": [1.0, 1.7]},
    )
    try:
        ys = np.arange(len(labels))
        values = [counts[label] for label in labels]
        ax1.barh(ys, values, color=[colors[label] for label in labels],
                 edgecolor="#000000", linewidth=0.35)
        ax1.set_yticks(ys, labels)
        ax1.invert_yaxis()
        ax1.set_xlabel("Number of PLVs")
        max_count = max(values)
        label_gap = max(0.12, 0.018 * max_count)
        right_space = max(0.18, 0.065 * max_count)
        ax1.set_xlim(0, max_count + label_gap + right_space)
        for index, count in enumerate(values):
            ax1.text(count + label_gap, index, str(count), va="center", ha="left",
                     fontsize=PLOT_FONT_SIZE_PT)

        for index, label in enumerate(labels):
            subset = [item for item in items if item["assignment"] == label]
            probabilities = [item["confidence"] for item in subset]
            jitters = [
                (int(hashlib.sha1(item["id"].encode()).hexdigest()[:8], 16) % 1000 / 999 - 0.5) * 0.36
                for item in subset
            ]
            ax2.scatter(probabilities, [index + jitter for jitter in jitters],
                        color=colors[label], alpha=0.7, s=19, edgecolors="none")
        ax2.axvline(confidence_threshold, color="#777777", linestyle="--", linewidth=0.65)
        ax2.set_yticks(ys, labels)
        ax2.invert_yaxis()
        ax2.set(xlim=(0, 100), xticks=(0, 25, 50, 75, 100),
                xlabel="Top-class SVM probability (%)")
        fig.tight_layout(pad=0.55, w_pad=1.3)
        fig.savefig(path, format="svg")
    finally:
        plt.close(fig)


def setup_log(path: Path | None = None):
    LOG.setLevel(logging.INFO)
    LOG.propagate = False
    for old_handler in list(LOG.handlers):
        LOG.removeHandler(old_handler)
        old_handler.close()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    handlers = [logging.StreamHandler(sys.stderr)]
    if path is not None:
        handlers.append(logging.FileHandler(path, mode="w", encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(formatter)
        LOG.addHandler(handler)


def cli(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "-h" in argv or "--help" in argv:
        print(HELP_TEXT, end="")
        raise SystemExit(0)
    parser = argparse.ArgumentParser(
        add_help=False,
        usage="DeepPLV_classify.py <DeepPLV_results> -db <directory> [OPTIONS]",
    )
    parser.add_argument("results", type=Path)
    parser.add_argument("-db", "--db", required=True, type=Path)
    parser.add_argument("-p", "--prefix")
    parser.add_argument("-o", "--outdir", type=Path)
    parser.add_argument("-t", "--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--min-confidence", type=float, default=60)
    parser.add_argument("--ambiguous-margin", type=float, default=30)
    return parser.parse_args(argv)


def select_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def find_svm(db: Path) -> Path:
    preferred = db / "svm_embedding_mean_max.joblib"
    if preferred.is_file():
        return preferred
    found = sorted(db.glob("*embedding_mean_max*.joblib"))
    if len(found) != 1:
        raise ValueError(
            f"Expected one mean+max SVM .joblib model in {db}; found {len(found)}"
        )
    return found[0]


def paths_overlap(first: Path, second: Path) -> bool:
    return first == second or first in second.parents or second in first.parents


def main(argv=None):
    started = time.monotonic()
    setup_log()
    args = cli(argv)
    if args.threads < 1 or args.batch_size < 1:
        raise ValueError("--threads and --batch-size must be positive")
    if not 0 <= args.min_confidence <= 100 or not 0 <= args.ambiguous_margin <= 100:
        raise ValueError("Confidence and margin thresholds must be between 0 and 100")

    results = args.results.expanduser().resolve()
    db = args.db.expanduser().resolve()
    if not db.is_dir():
        raise NotADirectoryError(f"Database not found: {db}")
    prefix, summary_path, main_fna, candidate_fna = locate_files(results, args.prefix)
    expected = read_summary(summary_path)
    main_ids = [name for name in expected if not is_candidate_id(name)]
    candidate_ids = [name for name in expected if is_candidate_id(name)]
    if main_ids and not main_fna.is_file():
        raise FileNotFoundError(f"Missing main PLV FASTA: {main_fna}")
    if candidate_ids and not candidate_fna.is_file():
        raise FileNotFoundError(f"Missing candidate PLV FASTA: {candidate_fna}")

    checkpoint = db / "deepplv.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing DeepPLV checkpoint: {checkpoint}")
    svm_path = find_svm(db)
    output = (args.outdir or results / "classification").expanduser().resolve()
    if output == results or output in results.parents:
        raise ValueError("Classification output must not replace or contain the DeepPLV input directory")
    if paths_overlap(output, db):
        raise ValueError("Classification output must be separate from the model database directory")
    if output.exists() and not output.is_dir():
        raise FileExistsError(f"Output path is not a directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    setup_log(output / "run.log")
    torch.set_num_threads(args.threads)

    LOG.info("DeepPLV classification started | input=%s | database=%s | output=%s",
             results, db, output)
    LOG.info("Results loaded | prefix=%s | main=%d | candidate=%d",
             prefix, len(main_ids), len(candidate_ids))
    LOG.info("Input files | summary=%s | main=%s | candidate=%s",
             summary_path.name, main_fna.name if main_fna.is_file() else "none",
             candidate_fna.name if candidate_fna.is_file() else "none")

    svm_hash = checksum(svm_path)
    scaler, svm, names = load_classifier(svm_path)
    novelty = NoveltyReference(db, scaler, names, svm_hash)
    if not novelty.enabled:
        LOG.info("Out-of-reference detection disabled | no calibrated reference data found")

    device = select_device()
    extractor, max_window, hidden_dim = load_backbone(checkpoint, device)
    if hidden_dim * 2 != 768:
        raise ValueError(f"Backbone feature dimension {hidden_dim * 2} does not match SVM input size 768")
    LOG.info("Models validated | checkpoint=%s | SVM=%s | classes=%s | device=%s",
             checkpoint.name, svm_path.name, ",".join(names), device)
    LOG.info("Feature extraction | window=%d bp | step=%d bp | RC=average | batch=%d",
             max_window, max_window // 2, args.batch_size)
    LOG.info("Assignment policy | Unclassified if top<%.1f%% | Ambiguous if margin<%.1f pp | OOD=%s",
             args.min_confidence, args.ambiguous_margin,
             "calibrated" if novelty.enabled else "disabled")

    output_rows = []
    plot_items = []
    counts = Counter()
    total_windows = 0
    chunk = []
    next_progress = 10
    record_chunk_size = 24

    def consume(entries: list[dict]):
        nonlocal total_windows
        raw_features, window_counts = embed_chunk(
            entries, extractor, device, max_window, args.batch_size
        )
        if raw_features.shape != (len(entries), 768) or not np.isfinite(raw_features).all():
            raise ValueError("Embedding extraction returned invalid mean+max features")
        scaled_features = scaler.transform(raw_features)
        if not np.isfinite(scaled_features).all():
            raise ValueError("Scaled embeddings contain non-finite values")
        probabilities = svm.predict_proba(scaled_features)
        if (probabilities.shape != (len(entries), len(names))
                or not np.isfinite(probabilities).all()):
            raise ValueError("Invalid SVM probability matrix")
        total_windows += sum(window_counts)

        for index, record in enumerate(entries):
            probability = probabilities[index]
            if np.any(probability < -1e-8) or abs(float(probability.sum()) - 1) > 1e-4:
                raise ValueError(f"Invalid SVM probability vector for {record['id']}")
            assignment, confidence, margin, others = assign(
                probability, names, args.min_confidence, args.ambiguous_margin,
                novelty, scaled_features[index],
            )
            counts[assignment] += 1
            output_rows.append({
                "plv_id": record["id"],
                "length": record["length"],
                "lineage": assignment,
                "confident": f"{confidence:.2f}%",
                "margin": f"{margin:.2f}",
                "others": others,
            })
            plot_items.append({
                "id": record["id"],
                "assignment": assignment,
                "confidence": confidence,
            })

    for record in read_records(main_fna, candidate_fna, expected):
        chunk.append(record)
        if len(chunk) >= record_chunk_size:
            consume(chunk)
            chunk = []
            percent = 100 * len(output_rows) / len(expected)
            if percent >= next_progress:
                LOG.info("Classification progress | sequences=%d/%d | windows=%d | %.1f%%",
                         len(output_rows), len(expected), total_windows, percent)
                next_progress = (int(percent // 10) + 1) * 10
    if chunk:
        consume(chunk)
    if len(output_rows) != len(expected):
        raise ValueError("Internal record count mismatch")

    output_tsv = output / f"{prefix}.classified.tsv"
    output_svg = output / f"{prefix}.plot.svg"
    temp_tsv = output_tsv.with_suffix(output_tsv.suffix + ".tmp")
    temp_svg = output_svg.with_suffix(output_svg.suffix + ".tmp")
    try:
        with temp_tsv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=COLUMNS, delimiter="\t", lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(output_rows)
        plot_summary(temp_svg, plot_items, names, args.min_confidence)
        temp_tsv.replace(output_tsv)
        temp_svg.replace(output_svg)
    finally:
        temp_tsv.unlink(missing_ok=True)
        temp_svg.unlink(missing_ok=True)

    LOG.info("Classification complete | PLVs=%d | main=%d | candidate=%d | windows=%d | elapsed=%.1f s",
             len(expected), len(main_ids), len(candidate_ids), total_windows,
             time.monotonic() - started)
    for name in (*names, "Ambiguous", "Unclassified", "Out-of-reference"):
        LOG.info("Assignments | lineage=%s | n=%d", name, counts[name])
    LOG.info("Outputs written | %s | %s | run.log", output_tsv.name, output_svg.name)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        LOG.exception("DeepPLV classification failed | %s: %s", type(exc).__name__, exc)
        raise SystemExit(2)
