#!/usr/bin/env python3
"""DeepPLV v1.0.0: PLV identification in eukaryotic genome assemblies."""
from __future__ import annotations
import argparse
import csv
import gzip
import logging
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import unquote
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

DEFAULTS = dict(
    gpu="auto", # "auto", "cpu", or CUDA device index
    window=8192, step=4096,
    refine_window=4096, refine_step=1024,
    refine_flank=12288, batch_size=16, rc_average=True,
    min_score=0.90,  
    extend_score=0.50,
    annotation=True, tir_tsd=True,
    max_n_fraction=0.05,
    min_plv_length=3000, max_plv_length=50000,
    coarse_merge_gap=0, refined_merge_gap=0,
    adaptive_step=128, adaptive_flank=2048, adaptive_edge=True,
    valley_score=0.30, valley_min_windows=3,
    max_tir_flank=25000, min_tir_coverage=0.60,
    tir_max_hallmark_extension=10000,
    tir_min_insert=6000, tir_max_insert=50000,
    tir_min_len=100, tir_max_len=2000, tir_min_id=65.0,
    tir_min_entropy=2.0, tir_max_kmer_frac=0.70,
    tir_max_tandem_frac=0.70, tir_max_tandem_period=12,
    tsd_min=4, tsd_max=20, tsd_max_slide=2,
    hmm_evalue=1e-5,
    pgap_enabled=True,
    pgap_unannotated_only=True,   
    host_gene_max_overlap_bp=0,
    max_coarse_island=100000,
    orf_flank=10000,
    orf_max_extension=10000,
    candidate_tir_only_min_id=85.0,
    candidate_tir_only_min_len=150,
    candidate_tir_only_min_geometry=0.30,
    candidate_tir_only_min_model=0.95,
    candidate_tir_only_min_distinct_windows=2,
)


STRIDE = 128
LOG = logging.getLogger("DeepPLV")
_LOG = LOG
MCP_LABEL = "MCP"
CORE_CAPSID = frozenset(("MCP", "mCP"))
PLV_HALLMARK_ORDER = ["MCP", "mCP", "ATPase", "endonuc", "MTase", "pPolB", "RVE", "Tet", "Tlr6FP", "YR", "Lipase", "Laminin_G_3", "Peptidase_S74", "SF3_Helicase", "VLTF3"]
VERSION = "1.0.0"


HELP_TEXT = """\
DeepPLV.py v1.0.0 - Identify PLV in eukaryotic genome assembly.

Usage: DeepPLV.py -db <database path> <genome.fa> [OPTIONS]

Mandatory:
  -db, --db           Database directory that contain HMM profile and DeepPLV weights
  genome              Specify eukaryotic genome in FASTA file (.gz is accepted)

Optionals:
  -p, --prefix        Prefix for output files and PLV identifiers        [default: DeepPLV]
  -o, --outdir        Specify output directory name                      [default: ./DeepPLV_<YYYYMMDD>]
  -t, --threads       Specify CPU threads for this task                  [default: 4]
  -g, --gff           Host eukaryotic GFF/GFF3/GTF gene annotation file  [default: none]
  --version           Show the DeepPLV version and exit
  -h, --help          Show this help message and exit
"""
USAGE_TEXT = "Usage: DeepPLV.py -db <database path> [-p <prefix>] <genome.fa> [OPTIONS]\n"


def format_plv_id(prefix: str, index: int, candidate: bool = False) -> str:
    base = prefix if prefix.lower().endswith("plv") else f"{prefix}PLV"
    return f"{base}cand_{index:03d}" if candidate else f"{base}_{index:03d}"

_BLASTN_OUTFMT = "6 qstart qend sstart send length nident pident gaps evalue bitscore"
_GFF_GENE_FEATURES = {"gene","pseudogene","protein_coding_gene","transposable_element_gene"}
_GFF_TRANSCRIPT_FEATURES = {"mrna","transcript","primary_transcript","pseudogenic_transcript",
    "lncrna","lnc_rna","ncrna","rrna","trna","snrna","snorna","mirna","pre_mirna","srna"}
_GFF_GENE_ID_KEYS = ("gene_id","geneid","locus_tag")
_GFF_TRANSCRIPT_ID_KEYS = ("transcript_id","transcriptid","transcript","mrna_id","rna_id")
_NATKEY_RE = re.compile(r"(\d+)")
BASES = np.full(256, 4, dtype=np.uint8)
for _b, _i in (("A",0),("C",1),("G",2),("T",3)):
    BASES[ord(_b)] = _i
RC_IDS = np.array([3,2,1,0,4,5,6], dtype=np.uint8)

class PositionLayerNorm(nn.Module):
    """Normalize channels separately per position; do not normalize across padding."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)

def position_mask(lengths: torch.Tensor, width: int, stride: int) -> torch.Tensor:
    """True for padded positions. Convolutions use ceil(length/stride)."""
    valid_lengths = torch.div(lengths + stride - 1, stride, rounding_mode="floor")
    return torch.arange(width, device=lengths.device)[None, :] >= valid_lengths[:, None]

class ResidualConv(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int, dropout: float):
        super().__init__()
        self.conv1 = nn.Conv1d(cin, cout, kernel_size=7, stride=stride, padding=3, bias=False)
        self.norm1 = PositionLayerNorm(cout)
        self.conv2 = nn.Conv1d(cout, cout, kernel_size=5, padding=2, bias=False)
        self.norm2 = PositionLayerNorm(cout)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Identity() if cin == cout and stride == 1 else nn.Conv1d(cin, cout, 1, stride=stride, bias=False)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        z = self.dropout(F.gelu(self.norm1(self.conv1(x))))
        z = z.masked_fill(mask[:, None, :], 0)
        z = self.norm2(self.conv2(z))
        result = F.gelu(z + self.skip(x))
        return result.masked_fill(mask[:, None, :], 0)

class CNNStem(nn.Module):
    """One-hot A,C,G,T,N,MASK/PAD input -> [B, T/128, hidden_dim]."""

    def __init__(self, channels: list[int], dropout: float):
        super().__init__()
        if len(channels) != 4 or any(c <= 0 for c in channels):
            raise ValueError("model.channels must contain four positive integers")
        a, b, c, d = channels
        self.conv = nn.Conv1d(6, a, 15, stride=4, padding=7, bias=False)
        self.norm = PositionLayerNorm(a)
        self.same = ResidualConv(a, a, 1, dropout)
        self.down16 = ResidualConv(a, b, 4, dropout)
        self.down64 = ResidualConv(b, c, 4, dropout)
        self.down128 = ResidualConv(c, d, 2, dropout)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor):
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
        mask = position_mask(lengths, tokens.shape[1], STRIDE)
        return tokens, mask

class SequenceHead(nn.Module):
    def __init__(self, hidden_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.classifier = nn.Sequential(nn.Linear(2 * hidden_dim, hidden_dim), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes))

    def forward(self, tokens: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        valid = (~padding).unsqueeze(-1)
        mean = tokens.masked_fill(padding.unsqueeze(-1), 0).sum(1) / valid.sum(1).clamp(min=1)
        maximum = tokens.masked_fill(padding.unsqueeze(-1), torch.finfo(tokens.dtype).min).max(1).values
        return self.classifier(torch.cat((mean, maximum), dim=-1))

class PLVModel(nn.Module):
    """Common model interface: forward(ids, lengths) -> logits."""

    def __init__(self, cfg: dict, context: nn.Module, num_classes: int, strategy: str):
        super().__init__()
        dim = int(cfg["hidden_dim"])
        if cfg["channels"][-1] != dim:
            raise ValueError("Last model.channels value must equal model.hidden_dim")
        self.stem = CNNStem(cfg["channels"], cfg["dropout"])
        self.context = context
        self.norm = nn.LayerNorm(dim)
        if strategy != "multiclass":
            raise ValueError("DeepPLV inference requires the trained multiclass CNN-BiLSTM model")
        self.head = SequenceHead(dim, num_classes, cfg["dropout"])
        self.strategy = strategy

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        tokens, mask = self.stem(ids, lengths)
        tokens = self.norm(self.context(tokens, mask))
        tokens = tokens.masked_fill(mask.unsqueeze(-1), 0)
        return self.head(tokens, mask)

class BiLSTMContext(nn.Module):
    def __init__(self, dim: int, layers: int, dropout: float):
        super().__init__()
        if dim % 2:
            raise ValueError("BiLSTM hidden_dim must be even")
        self.rnn = nn.LSTM(dim, dim // 2, num_layers=layers, bidirectional=True,
                           batch_first=True, dropout=dropout if layers > 1 else 0)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        lengths = (~mask).sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        result, _ = self.rnn(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(result, batch_first=True, total_length=x.shape[1])
        return self.norm(output + x).masked_fill(mask.unsqueeze(-1), 0)

def build(cfg: dict, num_classes: int, strategy: str):
    ctx = BiLSTMContext(cfg["hidden_dim"], cfg["layers"], cfg["dropout"])
    return PLVModel(cfg, ctx, num_classes, strategy)

def _natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in _NATKEY_RE.split(str(s))]

def _hallmark_sort_key(name: str):
    name = str(name)
    try:
        return (0, PLV_HALLMARK_ORDER.index(name))
    except ValueError:
        return (1, _natural_key(name))

def _fetch_seq(fa: pyfastx.Fasta, genome_path: str | Path, contig: str, start: int, end: int) -> str:
    start = max(1, int(start))
    end = max(start, int(end))
    try:
        return fa.fetch(contig, (start, end))
    except UnicodeDecodeError:
        opener = gzip.open if str(genome_path).endswith(".gz") else open
        target = contig.encode()
        seq = bytearray()
        in_target = False
        with opener(genome_path, "rb") as fh:
            for raw in fh:
                if raw.startswith(b">"):
                    name = raw[1:].strip().split(None, 1)[0]
                    if in_target:
                        break
                    in_target = name == target
                    continue
                if in_target:
                    seq.extend(raw.strip())
                    if len(seq) >= end:
                        break
        if not seq:
            raise
        return bytes(seq[start - 1:end]).decode("ascii", "replace").upper()

def gc_of_seq(seq: str) -> float:
    if not seq:
        return float("nan")
    seq = seq.upper()
    gc = seq.count("G") + seq.count("C")
    at = seq.count("A") + seq.count("T")
    return 100.0 * gc / (gc + at) if (gc + at) else float("nan")

def _revcomp(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTacgtNn", "TGCAtgcaNn"))[::-1]

@dataclass
class Orf:
    orf_id: str
    contig: str
    start: int
    end: int
    strand: int
    protein: str
    partial: bool
    hallmark_hits: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    family: Optional[str] = None
    family_bitscore: float = 0.0
    family_evalue: float = float("inf")
    family_source: Optional[str] = None
    plv_mcp_bitscore: float = 0.0
    plv_mcp_evalue: float = float("inf")
    nonplv_mcp_bitscore: float = 0.0
    nonplv_mcp_evalue: float = float("inf")
    nonplv_mcp_name: Optional[str] = None
    best_pfam_acc: Optional[str] = None
    best_pfam_name: Optional[str] = None
    best_pfam_bitscore: float = 0.0
    best_pfam_evalue: float = float("inf")
    best_pgap_acc: Optional[str] = None
    best_pgap_name: Optional[str] = None
    best_pgap_label: Optional[str] = None
    best_pgap_bitscore: float = 0.0
    best_pgap_evalue: float = float("inf")

@dataclass
class TirPair:
    left_start: int
    left_end: int
    right_start: int
    right_end: int
    tir_length: int
    insert_size: int
    tir_identity: float
    score: float
    matches: int
    total: int
    gaps: int
    tir_evalue: float = float("nan")

@dataclass
class Tsd:
    sequence_left: str
    sequence_right: str
    length: int
    mismatches: int
    identity: float
    left_shift: int
    right_shift: int

@dataclass
class Plv:
    plv_id: str
    contig: str
    contig_length: int
    start: int
    end: int
    length: int
    orfs: List[Orf]
    families_present: List[str]
    n_families: int
    mcp_best_bitscore: float
    gc_plv: float
    boundary_method: str
    boundary_status: str = "Window"
    tir: Optional[TirPair] = None
    tsd: Optional[Tsd] = None

    @property
    def has_tir(self) -> bool:
        return self.tir is not None

def _merge_intervals(intervals: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted((min(s, e), max(s, e)) for s, e in intervals)
    merged: List[Tuple[int, int]] = []
    for s, e in ordered:
        if merged and s <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged

def _parse_annotation_attributes(attr_text: str) -> Dict[str, str]:
    attrs: Dict[str, str] = {}
    attr_text = attr_text.strip()
    if not attr_text or attr_text == ".":
        return attrs
    for raw_part in attr_text.split(";"):
        part = raw_part.strip()
        if not part:
            continue
        if "=" in part:
            key, value = part.split("=", 1)
        else:
            fields = part.split(None, 1)
            if len(fields) != 2:
                continue
            key, value = fields
        key = key.strip().lower()
        value = unquote(value.strip().strip('"').strip("'"))
        if key and value:
            attrs[key] = value
    return attrs

def _first_attr(attrs: Dict[str, str], keys: Sequence[str]) -> Optional[str]:
    for key in keys:
        value = attrs.get(key)
        if value:
            return value
    return None

def _split_attr_ids(value: Optional[str]) -> List[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]

def _extend_span(spans: Dict[Tuple[str, str], List[int]], key: Tuple[str, str], start: int, end: int) -> None:
    span = spans.get(key)
    if span is None:
        spans[key] = [start, end]
    else:
        span[0] = min(span[0], start)
        span[1] = max(span[1], end)

def parse_host_gene_intervals(gff_path: Path) -> Dict[str, List[Tuple[int, int]]]:
    explicit_gene_intervals: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    explicit_transcript_intervals: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    gene_spans: Dict[Tuple[str, str], List[int]] = {}
    transcript_spans: Dict[Tuple[str, str], List[int]] = {}
    transcript_to_genes: Dict[Tuple[str, str], set[str]] = defaultdict(set)
    explicit_gene_ids: set[Tuple[str, str]] = set()

    n_rows = 0
    n_gene_rows = 0
    n_transcript_rows = 0
    n_gene_id_rows = 0
    n_parent_rows = 0

    opener = gzip.open if str(gff_path).endswith(".gz") else open
    with opener(gff_path, "rt", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 5:
                continue
            try:
                start, end = int(cols[3]), int(cols[4])
            except (TypeError, ValueError):
                continue
            if start <= 0 or end <= 0:
                continue

            n_rows += 1
            start, end = min(start, end), max(start, end)
            contig = cols[0]
            feature = cols[2].strip().lower() if len(cols) > 2 else ""
            attrs = _parse_annotation_attributes(cols[8] if len(cols) >= 9 else "")

            row_id = attrs.get("id")
            parents = _split_attr_ids(attrs.get("parent"))
            gene_id = _first_attr(attrs, _GFF_GENE_ID_KEYS)
            transcript_id = _first_attr(attrs, _GFF_TRANSCRIPT_ID_KEYS)

            if gene_id:
                n_gene_id_rows += 1
                _extend_span(gene_spans, (contig, gene_id), start, end)

            if feature in _GFF_GENE_FEATURES or feature.endswith("_gene"):
                explicit_gene_intervals[contig].append((start, end))
                n_gene_rows += 1
                gid = row_id or gene_id
                if gid:
                    explicit_gene_ids.add((contig, gid))
                    _extend_span(gene_spans, (contig, gid), start, end)
                continue

            is_transcript = (
                feature in _GFF_TRANSCRIPT_FEATURES
                or "transcript" in feature
                or feature.endswith("mrna")
            )
            if is_transcript:
                n_transcript_rows += 1
                explicit_transcript_intervals[contig].append((start, end))
                tid = row_id or transcript_id
                if tid:
                    _extend_span(transcript_spans, (contig, tid), start, end)
                    if gene_id:
                        transcript_to_genes[(contig, tid)].add(gene_id)
                    for parent in parents:
                        transcript_to_genes[(contig, tid)].add(parent)
                elif gene_id:
                    _extend_span(gene_spans, (contig, gene_id), start, end)
                continue

            if transcript_id:
                _extend_span(transcript_spans, (contig, transcript_id), start, end)
                if gene_id:
                    transcript_to_genes[(contig, transcript_id)].add(gene_id)

            if parents:
                n_parent_rows += 1
                for parent in parents:
                    if (contig, parent) in explicit_gene_ids:
                        _extend_span(gene_spans, (contig, parent), start, end)
                    else:
                        _extend_span(transcript_spans, (contig, parent), start, end)

    for transcript_key, span in transcript_spans.items():
        contig, transcript_id = transcript_key
        parent_genes = transcript_to_genes.get(transcript_key, set())
        if parent_genes:
            for gene_id in parent_genes:
                _extend_span(gene_spans, (contig, gene_id), span[0], span[1])

    intervals_by_contig: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for contig, intervals in explicit_gene_intervals.items():
        intervals_by_contig[contig].extend(intervals)
    for contig, intervals in explicit_transcript_intervals.items():
        intervals_by_contig[contig].extend(intervals)
    for (contig, _gene_id), span in gene_spans.items():
        intervals_by_contig[contig].append((span[0], span[1]))
    for transcript_key, span in transcript_spans.items():
        if not transcript_to_genes.get(transcript_key):
            intervals_by_contig[transcript_key[0]].append((span[0], span[1]))

    merged = {contig: _merge_intervals(iv) for contig, iv in intervals_by_contig.items() if iv}
    n_gene_spans = len(gene_spans)
    n_orphan_transcript_spans = sum(1 for key in transcript_spans if not transcript_to_genes.get(key))
    _LOG.info(
        f"Host gene mask: parsed {n_rows:,} feature row(s); gene rows={n_gene_rows:,}; "
        f"transcript-like rows={n_transcript_rows:,}; rows with gene_id={n_gene_id_rows:,}; "
        f"rows with Parent={n_parent_rows:,}; reconstructed gene spans={n_gene_spans:,}; "
        f"fallback transcript spans={n_orphan_transcript_spans:,}; collapsed to "
        f"{sum(len(v) for v in merged.values()):,} interval(s) on {len(merged):,} contig(s)"
    )
    if not merged:
        _LOG.info('Host annotation contains no usable gene or transcript intervals')
    return merged

def _host_overlap_bp(
    contig_intervals: Sequence[Tuple[int, int]],
    start: int,
    end: int,
) -> int:
    if not contig_intervals or end < start:
        return 0

    lo, hi = 0, len(contig_intervals)
    while lo < hi:
        mid = (lo + hi) // 2
        if contig_intervals[mid][1] < start:
            lo = mid + 1
        else:
            hi = mid

    overlap = 0
    i = lo
    while i < len(contig_intervals):
        iv_start, iv_end = contig_intervals[i]
        if iv_start > end:
            break
        overlap += max(0, min(end, iv_end) - max(start, iv_start) + 1)
        i += 1
    return overlap

def _digital_sequences(orfs: Iterable[Orf], alphabet: pyhmmer.easel.Alphabet) -> List[pyhmmer.easel.DigitalSequence]:
    seqs = []
    skipped = 0
    for o in orfs:
        try:
            t = pyhmmer.easel.TextSequence(name=o.orf_id.encode(), sequence=o.protein)
            seqs.append(t.digitize(alphabet))
        except (ValueError, UnicodeError) as exc:
            skipped += 1
            _LOG.debug('HMM digitization skipped | orf=%s | detail=%s', o.orf_id, exc)
    if skipped:
        _LOG.info('HMM input preparation | skipped_orfs=%d', skipped)
    return seqs

def _query_meta(top_hits) -> Tuple[str, Optional[str]]:
    try:
        name_attr = top_hits.query.name
        acc_attr = top_hits.query.accession
    except AttributeError:
        name_attr = top_hits.query_name
        acc_attr = top_hits.query_accession
    name = name_attr.decode() if isinstance(name_attr, bytes) else str(name_attr)
    if acc_attr:
        acc = acc_attr.decode() if isinstance(acc_attr, bytes) else str(acc_attr)
        acc = acc.split(".")[0]
    else:
        acc = None
    return name, acc

def _hmm_profile_names(hmm_path: Path) -> List[str]:
    with pyhmmer.plan7.HMMFile(str(hmm_path)) as hf:
        hmms = list(hf)
    if not hmms:
        raise RuntimeError(f"No HMM profiles found in {hmm_path}")
    names = []
    for hmm in hmms:
        name = hmm.name
        names.append(name.decode() if isinstance(name, bytes) else str(name))
    return names

def scan_hallmarks(
    orfs_by_id: Dict[str, Orf],
    hmm_path: Path,
    evalue: float,
    threads: int,
) -> Tuple[int, int]:
    """Scan predicted ORFs against PLV hallmark profiles."""
    profile_names = _hmm_profile_names(hmm_path)
    if MCP_LABEL not in profile_names:
        raise RuntimeError(
            f"{hmm_path} does not contain an exact 'MCP' profile; "
            "MCP is required in the reference HMM collection for competing-MCP annotation"
        )

    alphabet = pyhmmer.easel.Alphabet.amino()
    seqs = _digital_sequences(orfs_by_id.values(), alphabet)
    with pyhmmer.plan7.HMMFile(str(hmm_path)) as hf:
        hmms = list(hf)

    n_hits = 0
    n_orfs_with_hits = set()
    for top_hits in pyhmmer.hmmsearch(hmms, seqs, cpus=threads, E=evalue, incE=evalue):
        hmm_name, _ = _query_meta(top_hits)
        for hit in top_hits:
            if not hit.included:
                continue
            target = hit.name.decode() if isinstance(hit.name, bytes) else hit.name
            o = orfs_by_id.get(target)
            if o is None:
                continue
            score, ev = float(hit.score), float(hit.evalue)
            previous = o.hallmark_hits.get(hmm_name)
            if previous is None or score > previous[0]:
                o.hallmark_hits[hmm_name] = (score, ev)
            n_hits += 1
            n_orfs_with_hits.add(target)

    missing_expected = [name for name in PLV_HALLMARK_ORDER[:10] if name not in profile_names]
    if missing_expected:
        _LOG.info('Hallmark database | missing_expected_profiles=%s', ', '.join(missing_expected))
    _LOG.debug(
        f"PLV hallmark scan: {n_hits:,} included hit(s) across "
        f"{len(n_orfs_with_hits):,} ORF(s); profiles={len(profile_names):,}"
    )
    return n_hits, len(n_orfs_with_hits)


def scan_nonplv_mcp(
    orfs_by_id: Dict[str, Orf],
    hmm_path: Path,
    evalue: float,
    threads: int,
) -> int:
    """Scan ORFs against the non-PLV MCP collection."""
    alphabet = pyhmmer.easel.Alphabet.amino()
    seqs = _digital_sequences(orfs_by_id.values(), alphabet)
    with pyhmmer.plan7.HMMFile(str(hmm_path)) as hf:
        hmms = list(hf)
    if not hmms:
        raise RuntimeError(f"No HMM profiles found in {hmm_path}")

    n_hits = 0
    for top_hits in pyhmmer.hmmsearch(hmms, seqs, cpus=threads, E=evalue, incE=evalue):
        hmm_name, _ = _query_meta(top_hits)
        for hit in top_hits:
            if not hit.included:
                continue
            target = hit.name.decode() if isinstance(hit.name, bytes) else hit.name
            o = orfs_by_id.get(target)
            if o is None:
                continue
            score, ev = float(hit.score), float(hit.evalue)
            if score > o.nonplv_mcp_bitscore:
                o.nonplv_mcp_bitscore = score
                o.nonplv_mcp_evalue = ev
                o.nonplv_mcp_name = hmm_name
            n_hits += 1

    _LOG.debug(
        f"{hmm_path.name}: {n_hits:,} included non-PLV MCP hit(s) "
        f"at E-value <= {evalue:g}"
    )
    return n_hits

def _best_hallmark_except(o: Orf, excluded: Sequence[str]) -> Tuple[Optional[str], float, float]:
    excluded_set = set(excluded)
    candidates = [
        (name, score, ev)
        for name, (score, ev) in o.hallmark_hits.items()
        if name not in excluded_set
    ]
    if not candidates:
        return None, 0.0, float("inf")
    candidates.sort(key=lambda x: (x[1], -x[2]), reverse=True)
    return candidates[0]

def classify_hallmarks(
    orfs_by_id: Dict[str, Orf],
    mcp_score_margin: float,
) -> Tuple[int, int, int]:
    """Assign each ORF its strongest supported PLV hallmark."""
    n_mcp = n_ambiguous = n_marked = 0
    for o in orfs_by_id.values():
        o.family = None
        o.family_bitscore = 0.0
        o.family_evalue = float("inf")
        o.family_source = None
        o.plv_mcp_bitscore = 0.0
        o.plv_mcp_evalue = float("inf")
        mcp = o.hallmark_hits.get(MCP_LABEL)
        if mcp is not None:
            o.plv_mcp_bitscore, o.plv_mcp_evalue = mcp
            if o.nonplv_mcp_bitscore <= 0.0 or mcp[0] > o.nonplv_mcp_bitscore + mcp_score_margin:
                o.family = MCP_LABEL
                o.family_bitscore = mcp[0]
                o.family_evalue = mcp[1]
                o.family_source = "PLV_hallmark"
                n_mcp += 1
            else:
                n_ambiguous += 1

        if o.family is None:
            name, score, ev = _best_hallmark_except(o, (MCP_LABEL,))
            if name is not None:
                o.family = name
                o.family_bitscore = score
                o.family_evalue = ev
                o.family_source = "PLV_hallmark"
                n_marked += 1
        elif o.family == MCP_LABEL:
            n_marked += 1

    _LOG.debug(
        f"PLV/non-PLV MCP classification: MCP={n_mcp:,}; "
        f"non-PLV-dominated MCP={n_ambiguous:,}; PLV hallmark-classified ORFs={n_marked:,}"
    )
    return n_mcp, n_ambiguous, n_marked

def scan_pfam(
    orfs_to_scan: List[Orf],
    pfam_hmm_path: Path,
    evalue: float,
    threads: int,
) -> None:
    """Assign the best Pfam hit to each ORF."""
    if not orfs_to_scan:
        return
    alphabet = pyhmmer.easel.Alphabet.amino()
    seqs = _digital_sequences(orfs_to_scan, alphabet)
    by_id = {o.orf_id: o for o in orfs_to_scan}
    n_hits = 0

    with pyhmmer.plan7.HMMFile(str(pfam_hmm_path)) as hf:
        for top_hits in pyhmmer.hmmsearch(hf, seqs, cpus=threads, E=evalue, incE=evalue):
            hmm_name, hmm_acc = _query_meta(top_hits)
            acc_rec = hmm_acc or hmm_name
            for hit in top_hits:
                if not hit.included:
                    continue
                target = hit.name.decode() if isinstance(hit.name, bytes) else hit.name
                o = by_id.get(target)
                if o is None:
                    continue
                score, ev = float(hit.score), float(hit.evalue)
                if score > o.best_pfam_bitscore:
                    o.best_pfam_acc = acc_rec
                    o.best_pfam_name = hmm_name
                    o.best_pfam_bitscore = score
                    o.best_pfam_evalue = ev
                n_hits += 1

    _LOG.debug(f"Pfam-A scan: {n_hits:,} included hit(s) for candidate-region proteins")

def _use_pgap_fallback(o: Orf) -> bool:
    """Use PGAP when Pfam did not provide an informative functional assignment."""
    if not o.best_pgap_acc:
        return False
    if not o.best_pfam_name:
        return True
    name = o.best_pfam_name.strip().lower()
    return name.startswith(("duf", "uncharacterized", "unknown", "hypothetical"))

def _load_pgap_labels(database: Path) -> dict[str, str]:
    path = database / 'hmm_PGAP.tsv'
    if not path.is_file():
        raise FileNotFoundError(f'PGAP profiles require their metadata table: {path}')
    labels = {}
    with path.open('r', encoding='utf-8-sig', errors='replace', newline='') as fh:
        header = fh.readline().lstrip('#').rstrip('\r\n').split('\t')
        header = [h.strip().lower() for h in header]
        if 'ncbi_accession' not in header or 'label' not in header:
            raise ValueError(f'Invalid hmm_PGAP.tsv header (need ncbi_accession and label): {path}')
        reader = csv.DictReader(fh, fieldnames=header, delimiter='\t')
        for row in reader:
            label = (row.get('label') or row.get('product_name') or '').strip()
            if not label or label in ('.', '-', 'NA'):
                continue
            for key in ('ncbi_accession', 'source_identifier', 'hmm_name', 'name_orig'):
                value = (row.get(key) or '').strip()
                if value and value not in ('.', '-', 'NA'):
                    labels[value] = label
                    labels[value.split('.')[0]] = label
    LOG.info('PGAP annotation labels loaded | entries=%d', len(labels))
    return labels

def _pgap_profile_paths(database: Path) -> list[Path]:
    if not database.is_dir():
        raise NotADirectoryError(f'PGAP HMM profile directory not found: {database}')
    return sorted(p for p in database.rglob('*') if p.is_file()
                  and p.name.lower().endswith(('.hmm', '.hmm.gz')))

def _iter_pgap_hmms(paths: Sequence[Path]):
    for path in paths:
        with pyhmmer.plan7.HMMFile(str(path)) as hmm_file:
            yield from hmm_file

def scan_pgap(orfs_to_scan: list[Orf], database: Path, evalue: float,
              threads: int, labels: dict[str, str]) -> None:
    if not orfs_to_scan:
        return
    seqs = _digital_sequences(orfs_to_scan, pyhmmer.easel.Alphabet.amino())
    if not seqs:
        return
    by_id = {o.orf_id: o for o in orfs_to_scan}
    profiles = _pgap_profile_paths(database)
    count = 0
    for top_hits in pyhmmer.hmmsearch(_iter_pgap_hmms(profiles), seqs,
                                     cpus=threads, E=evalue, incE=evalue):
        name, acc = _query_meta(top_hits)
        accession = acc or name
        label = (labels.get(name) or labels.get(accession) or
                 labels.get(name.split('.')[0]) or labels.get(accession.split('.')[0]))
        for hit in top_hits:
            if not hit.included:
                continue
            target = hit.name.decode() if isinstance(hit.name, bytes) else str(hit.name)
            o = by_id.get(target)
            if o is None:
                continue
            bits, ev = float(hit.score), float(hit.evalue)
            if bits > o.best_pgap_bitscore:
                o.best_pgap_acc = accession
                o.best_pgap_name = name
                o.best_pgap_label = label or name
                o.best_pgap_bitscore = bits
                o.best_pgap_evalue = ev
            count += 1
    LOG.info('PGAP annotation scan complete | proteins=%d | included_hits=%d | profiles=%d',
             len(seqs), count, len(profiles))

def _is_plv_hallmark(o: Orf) -> bool:
    return o.family_source == "PLV_hallmark" and o.family is not None

def parse_blastn_tabular(tab_path: Path) -> List[TirPair]:
    if not tab_path.exists() or not tab_path.read_text().strip():
        return []
    pairs: List[TirPair] = []
    for line in tab_path.read_text().splitlines():
        fields = line.strip().split("\t")
        if len(fields) < 10:
            continue
        try:
            qstart, qend, sstart, send = map(int, fields[:4])
            aln_len = int(fields[4])
            nident = int(fields[5])
            pident = float(fields[6])
            gaps = int(fields[7])
            evalue = float(fields[8])
            bitscore = float(fields[9])
        except ValueError:
            continue
        ls, le = min(qstart, qend), max(qstart, qend)
        rs, re = min(sstart, send), max(sstart, send)
        if le >= rs:
            continue
        tir_len = le - ls + 1
        insert = rs - le - 1
        pairs.append(TirPair(
            left_start=ls, left_end=le, right_start=rs, right_end=re,
            tir_length=tir_len, insert_size=insert, tir_identity=pident,
            score=bitscore, matches=nident, total=aln_len, gaps=gaps,
            tir_evalue=evalue,
        ))
    return pairs


def run_blastn_self(region_fa: Path, tab_out: Path) -> None:
    cmd = [
        "blastn", "-query", str(region_fa), "-subject", str(region_fa),
        "-strand", "minus", "-task", "blastn", "-word_size", "7",
        "-reward", "1", "-penalty", "-1", "-gapopen", "2", "-gapextend", "1",
        "-evalue", "10.0", "-dust", "no", "-soft_masking", "false",
        "-max_target_seqs", "10000", "-num_threads", "1",
        "-outfmt", _BLASTN_OUTFMT, "-out", str(tab_out),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "unknown BLASTN error").strip()
        raise RuntimeError(f"TIR self-alignment failed (blastn exit {proc.returncode}): {detail}")

def _dinucleotide_entropy(seq: str) -> float:
    seq = seq.upper()
    counts = Counter(seq[i:i + 2] for i in range(len(seq) - 1) if "N" not in seq[i:i + 2])
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in counts.values())

def _max_kmer_frac(seq: str, k: int) -> float:
    seq = seq.upper()
    if len(seq) < k:
        return 0.0
    best = 0.0
    for phase in range(k):
        kmers = [
            seq[i:i + k] for i in range(phase, len(seq) - k + 1, k)
            if "N" not in seq[i:i + k]
        ]
        if not kmers:
            continue
        counts = Counter(kmers)
        best = max(best, max(counts.values()) / len(kmers))
    return best

def _max_tandem_period_fraction(seq: str, max_period: int) -> float:
    seq = seq.upper()
    best = 0.0
    for p in range(1, min(max_period, len(seq) - 1) + 1):
        valid = [(a, b) for a, b in zip(seq[:-p], seq[p:]) if a != "N" and b != "N"]
        if not valid:
            continue
        frac = sum(a == b for a, b in valid) / len(valid)
        best = max(best, frac)
    return best

def _tir_is_low_complexity(seq: str, cfg: dict) -> bool:
    if not seq or _dinucleotide_entropy(seq) < cfg["tir_min_entropy"]:
        return True
    if any(_max_kmer_frac(seq, k) > cfg["tir_max_kmer_frac"] for k in (1, 2, 3, 4)):
        return True
    return _max_tandem_period_fraction(seq, cfg["tir_max_tandem_period"]) > cfg["tir_max_tandem_frac"]

def find_tsd(left_flank: str, right_flank: str, k_min: int, k_max: int, max_slide: int) -> Optional[Tsd]:
    left, right = left_flank.upper(), right_flank.upper()
    best: Optional[Tsd] = None
    for k in range(k_max, k_min - 1, -1):
        if k > len(left) or k > len(right):
            continue
        max_mm = 0 if k <= 5 else (1 if k <= 8 else 2)
        for sl in range(max_slide + 1):
            if k + sl > len(left):
                break
            for sr in range(max_slide + 1):
                if k + sr > len(right):
                    break
                lk = left[len(left) - k - sl:len(left) - sl] if sl else left[-k:]
                rk = right[sr:sr + k]
                if "N" in lk or "N" in rk:
                    continue
                mm = sum(a != b for a, b in zip(lk, rk))
                if mm <= max_mm:
                    cand = Tsd(lk, rk, k, mm, 100.0 * (k - mm) / k, sl, sr)
                    if best is None or (cand.length, cand.identity) > (best.length, best.identity):
                        best = cand
        if best is not None and best.length == k:
            return best
    return best

def _tsd_status(tsd: Optional[Tsd]) -> str:
    if tsd is None:
        return "NODETECT"
    return "PERFECT" if tsd.mismatches == 0 else "IMPERFECT"

def _tir_fields(tir: Optional[TirPair]) -> dict:
    if tir is None:
        return dict(tir_length="NA", tir_identity_pct="NA")
    return dict(
        tir_length=tir.tir_length,
        tir_identity_pct=f"{tir.tir_identity:.2f}",
    )

def _tsd_fields(tsd: Optional[Tsd]) -> dict:
    if tsd is None:
        return dict(
            tsd_len="NA", tsd_left="NA", tsd_right="NA",
            tsd_conservation="NODETECT",
        )
    return dict(
        tsd_len=tsd.length,
        tsd_left=tsd.sequence_left,
        tsd_right=tsd.sequence_right,
        tsd_conservation=_tsd_status(tsd),
    )

def _annotation_name(o: Orf) -> str:
    """Return the GFF/inspection name: hallmark first, then Pfam, then hypothetical."""
    if _is_plv_hallmark(o):
        return o.family or "hypothetical"
    if _use_pgap_fallback(o):
        return o.best_pgap_label or o.best_pgap_name or o.best_pgap_acc
    if o.best_pfam_name:
        return o.best_pfam_name
    return "hypothetical"

def write_func_tsv(plvs: List[Plv], path: Path) -> None:
    columns = [
        "plv_name", "orf", "start", "end", "strand", "name", "hallmark",
        "hallmark_bitscore", "hallmark_evalue", "plv_mcp_bitscore",
        "nonplv_mcp_bitscore", "pfam_id", "pfam_name", "pfam_bitscore", "pfam_evalue",
        "pgap_id", "pgap_name", "pgap_label", "pgap_bitscore", "pgap_evalue",
    ]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for p in sorted(plvs, key=lambda x: _natural_key(x.plv_id)):
            for i, o in enumerate(p.orfs, start=1):
                writer.writerow(dict(
                    plv_name=p.plv_id,
                    orf=f"orf{i:05d}",
                    start=o.start,
                    end=o.end,
                    strand="+" if o.strand >= 0 else "-",
                    name=_annotation_name(o),
                    hallmark=o.family if _is_plv_hallmark(o) else "NA",
                    hallmark_bitscore=f"{o.family_bitscore:.1f}" if _is_plv_hallmark(o) and o.family_bitscore else "NA",
                    hallmark_evalue=f"{o.family_evalue:.2e}" if _is_plv_hallmark(o) and math.isfinite(o.family_evalue) else "NA",
                    plv_mcp_bitscore=f"{o.plv_mcp_bitscore:.1f}" if o.plv_mcp_bitscore else "NA",
                    nonplv_mcp_bitscore=f"{o.nonplv_mcp_bitscore:.1f}" if o.nonplv_mcp_bitscore else "NA",
                    pfam_id=o.best_pfam_acc or "NA",
                    pfam_name=o.best_pfam_name or "NA",
                    pfam_bitscore=f"{o.best_pfam_bitscore:.1f}" if o.best_pfam_bitscore else "NA",
                    pfam_evalue=f"{o.best_pfam_evalue:.2e}" if math.isfinite(o.best_pfam_evalue) else "NA",
                    pgap_id=o.best_pgap_acc or "NA",
                    pgap_name=o.best_pgap_name or "NA",
                    pgap_label=o.best_pgap_label or "NA",
                    pgap_bitscore=f"{o.best_pgap_bitscore:.1f}" if o.best_pgap_acc else "NA",
                    pgap_evalue=f"{o.best_pgap_evalue:.2e}" if o.best_pgap_acc else "NA",
                ))

def write_nucleotide_fasta(plvs: List[Plv], fa: pyfastx.Fasta, genome_path: Path, path: Path) -> None:
    with open(path, "w") as fh:
        for p in plvs:
            seq = _fetch_seq(fa, genome_path, p.contig, p.start, p.end)
            fh.write(
                f">{p.plv_id} contig={p.contig} start={p.start} end={p.end} "
                f"length={p.length} boundary={p.boundary_method}\n"
            )
            for i in range(0, len(seq), 80):
                fh.write(seq[i:i + 80] + "\n")

def write_protein_fasta(plvs: List[Plv], path: Path) -> None:
    with open(path, "w") as fh:
        for p in plvs:
            for i, o in enumerate(p.orfs, start=1):
                label = f"orf{i:05d}"
                annotation = _annotation_name(o)
                marker = f" marker={annotation}" if annotation else ""
                fh.write(f">{p.plv_id}_{label}{marker} length={len(o.protein)}\n")
                for j in range(0, len(o.protein), 80):
                    fh.write(o.protein[j:j + 80] + "\n")

def write_cds_fasta(plvs: List[Plv], fa: pyfastx.Fasta, genome_path: Path, path: Path) -> None:
    with open(path, "w") as fh:
        for p in plvs:
            for i, o in enumerate(p.orfs, start=1):
                label = f"orf{i:05d}"
                seq = _fetch_seq(fa, genome_path, o.contig, o.start, o.end)
                if o.strand < 0:
                    seq = _revcomp(seq)
                annotation = _annotation_name(o)
                marker = f" marker={annotation}" if annotation else ""
                fh.write(f">{p.plv_id}_{label}{marker} length={len(seq)}\n")
                for j in range(0, len(seq), 80):
                    fh.write(seq[j:j + 80] + "\n")

def write_marker_peps(plvs: List[Plv], outdir: Path, prefix: str) -> List[Path]:
    marker_dir = outdir / "marker"
    marker_dir.mkdir(parents=True, exist_ok=True)
    by_marker: Dict[str, Dict[str, Orf]] = defaultdict(dict)
    for p in plvs:
        for o in p.orfs:
            if not _is_plv_hallmark(o):
                continue
            current = by_marker[o.family].get(p.plv_id)
            if current is None or o.family_bitscore > current.family_bitscore:
                by_marker[o.family][p.plv_id] = o
    written = []
    for marker in sorted(by_marker, key=_hallmark_sort_key):
        path = marker_dir / f"{prefix}.{marker}.pep"
        with open(path, "w") as fh:
            for plv_id, o in sorted(by_marker[marker].items(), key=lambda kv: _natural_key(kv[0])):
                fh.write(f">{plv_id}_{marker}\n")
                for i in range(0, len(o.protein), 80):
                    fh.write(o.protein[i:i + 80] + "\n")
        written.append(path)
    return written

def _gff_escape(value: str) -> str:
    """Escape a GFF3 attribute value without introducing separators."""
    from urllib.parse import quote
    return quote(str(value), safe="._:-|+*")

def write_gff3(plvs: List[Plv], path: Path) -> None:
    with open(path, "w") as fh:
        fh.write("##gff-version 3\n")
        for p in plvs:
            pid = _gff_escape(p.plv_id)
            fh.write(
                f"{p.contig}\tDeepPLV\tPLV\t{p.start}\t{p.end}\t.\t+\t.\t"
                f"ID={pid};Name=PLV;boundary={_gff_escape(p.boundary_method)}\n"
            )

            if p.tir:
                fh.write(
                    f"{p.contig}\tDeepPLV\tTIR\t{p.tir.left_start}\t{p.tir.left_end}\t"
                    f"{p.tir.score:.1f}\t+\t.\tID={pid}.TIR_left;Parent={pid};Name=TIR\n"
                )
                fh.write(
                    f"{p.contig}\tDeepPLV\tTIR\t{p.tir.right_start}\t{p.tir.right_end}\t"
                    f"{p.tir.score:.1f}\t-\t.\tID={pid}.TIR_right;Parent={pid};Name=TIR\n"
                )

            if p.tsd and p.tir:
                l_end = p.tir.left_start - 1 - p.tsd.left_shift
                l_start = l_end - p.tsd.length + 1
                r_start = p.tir.right_end + 1 + p.tsd.right_shift
                r_end = r_start + p.tsd.length - 1
                fh.write(
                    f"{p.contig}\tDeepPLV\tTSD\t{l_start}\t{l_end}\t.\t+\t.\t"
                    f"ID={pid}.TSD_5p;Parent={pid};Name=TSD;"
                    f"sequence={_gff_escape(p.tsd.sequence_left)}\n"
                )
                fh.write(
                    f"{p.contig}\tDeepPLV\tTSD\t{r_start}\t{r_end}\t.\t+\t.\t"
                    f"ID={pid}.TSD_3p;Parent={pid};Name=TSD;"
                    f"sequence={_gff_escape(p.tsd.sequence_right)}\n"
                )

            for i, o in enumerate(p.orfs, start=1):
                orf_label = f"orf{i:05d}"
                name = _annotation_name(o)
                if _is_plv_hallmark(o):
                    score = o.family_bitscore
                    score_field = f"{score:.1f}"
                    attrs = (
                        f"ID={pid}.{orf_label};Parent={pid};"
                        f"Name={_gff_escape(name)};Orf={orf_label};"
                        f"hallmark={_gff_escape(o.family)}"
                    )
                elif o.best_pfam_name and not _use_pgap_fallback(o):
                    score_field = f"{o.best_pfam_bitscore:.1f}"
                    attrs = (
                        f"ID={pid}.{orf_label};Parent={pid};"
                        f"Name={_gff_escape(name)};Orf={orf_label};"
                        f"Pfam={_gff_escape(o.best_pfam_acc or o.best_pfam_name)}"
                    )
                elif _use_pgap_fallback(o):
                    score_field = f"{o.best_pgap_bitscore:.1f}"
                    attrs = (
                        f"ID={pid}.{orf_label};Parent={pid};"
                        f"Name={_gff_escape(name)};Orf={orf_label};"
                        f"PGAP={_gff_escape(o.best_pgap_acc)}"
                    )
                else:
                    score_field = "."
                    attrs = (
                        f"ID={pid}.{orf_label};Parent={pid};"
                        f"Name=hypothetical;Orf={orf_label}"
                    )
                if o.partial:
                    attrs += ";partial=true"
                fh.write(
                    f"{p.contig}\tDeepPLV\tCDS\t{o.start}\t{o.end}\t"
                    f"{score_field}\t{'+' if o.strand >= 0 else '-'}\t0\t{attrs}\n"
                )

@dataclass
class Candidate:
    contig: str
    contig_length: int
    start: int               
    end: int
    plv_score: float         
    max_win_score: float
    plv_id: str = ""
    orfs: list = field(default_factory=list)
    tir: Any = None
    tsd: Any = None
    families: list[str] = field(default_factory=list)
    gc: float = float("nan")
    biological_score: int = 0
    category: str = ""
    core_start: Optional[int] = None   
    core_end: Optional[int] = None
    tir_geometry: float = 0.0
    scan_start: Optional[int] = None  
    scan_end: Optional[int] = None
    boundary_status: str = "Window"
    boundary_unresolved: bool = False
    boundary_conflicts: int = 0
    partial_hallmarks: int = 0
    context_orfs: list[Orf] = field(default_factory=list, repr=False)
    independent_support_windows: int = 0
    tir_hallmark_distance_rejected: int = 0
    @property
    def length(self) -> int:
        return self.end-self.start+1

def validate_settings(cfg: dict) -> None:
    for window, step in (("window", "step"), ("refine_window", "refine_step")):
        if not isinstance(cfg[window], int) or cfg[window] < 128 or cfg[window] % 128:
            raise ValueError(f"{window} must be a multiple of 128 and >=128")
        if not isinstance(cfg[step], int) or not 0 < cfg[step] <= cfg[window]:
            raise ValueError(f"{step} must be in (0, {window}]")
    if not isinstance(cfg["batch_size"], int) or cfg["batch_size"] < 1:
        raise ValueError("batch_size must be positive")
    if not 0 < cfg["extend_score"] < cfg["min_score"] <= 1:
        raise ValueError("Require 0 < extend_score < min_score <= 1")
    if not 0 < cfg["min_score"] <= 1:
        raise ValueError("min_score must be in (0, 1]")
    if cfg["min_plv_length"] < 1 or cfg["max_plv_length"] < cfg["min_plv_length"]:
        raise ValueError("Invalid PLV length limits")
    if cfg["max_coarse_island"] < cfg["window"]:
        raise ValueError("max_coarse_island must be >= window")
    for name in ('orf_flank', 'orf_max_extension', 'adaptive_flank'):
        if not isinstance(cfg[name], int) or cfg[name] < 0:
            raise ValueError(f'{name} must be a nonnegative integer')
    if cfg['orf_flank'] < cfg['orf_max_extension']:
        raise ValueError('orf_flank must be >= orf_max_extension to avoid missing complete ORFs')
    if cfg['adaptive_step'] <= 0 or cfg['adaptive_step'] > cfg['refine_step']:
        raise ValueError('adaptive_step must be positive and <= refine_step')
    if (not isinstance(cfg['tir_max_hallmark_extension'], int)
            or cfg['tir_max_hallmark_extension'] <= 0):
        raise ValueError('tir_max_hallmark_extension must be a positive integer')


def cli(argv: list[str] | None = None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "-h" in argv or "--help" in argv:
        print(HELP_TEXT, end="")
        raise SystemExit(0)
    if "--version" in argv:
        print(f"DeepPLV {VERSION}")
        raise SystemExit(0)
    p = argparse.ArgumentParser(
        description="PLV identification in eukaryotic genome assemblies",
        usage=USAGE_TEXT.removeprefix("Usage: ").rstrip(),
        add_help=False,
    )
    p.add_argument("genome", type=Path, help="Genome FASTA (.fna/.fa/.fasta, optionally .gz)")
    p.add_argument("-db", "--db", required=True, type=Path,
                   help="Database directory (checkpoint and HMM databases)")
    p.add_argument("-g", "--gff", type=Path,
                   help="Host annotation .gff/.gff3/.gtf (optionally .gz)")
    p.add_argument("-p", "--prefix", type=str, default="DeepPLV",
                   help="Output filename and PLV identifier prefix (default: DeepPLV)")
    p.add_argument("-o", "--outdir", type=Path,
                   help="Output directory (default DeepPLV_YYYYMMDD)")
    p.add_argument("-t", "--threads", type=int, default=4,
                   help="CPU HMMER threads (default 4)")
    args = p.parse_args(argv)
    return args


def setup_log(path: Path):
    LOG.setLevel(logging.INFO)
    for old_handler in list(LOG.handlers):
        LOG.removeHandler(old_handler)
        old_handler.close()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(sys.stderr), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(fmt)
        LOG.addHandler(handler)


def find_weights(folder: Path) -> Path:
    matches = sorted(folder.glob("*.pt"))
    preferred = folder / "deepplv.pt"
    if preferred.is_file():
        return preferred
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one .pt checkpoint in {folder}, or deepplv.pt; found {len(matches)}")
    return matches[0]


def get_device(gpu: Any):
    if str(gpu).lower() == "cpu":
        return torch.device("cpu")
    if str(gpu).lower() == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    idx = int(gpu)
    if not torch.cuda.is_available() or idx >= torch.cuda.device_count() or idx < 0:
        raise ValueError(f"Requested CUDA GPU {idx} is unavailable")
    return torch.device(f"cuda:{idx}")


def load_model(checkpoint: Path, device: torch.device):
    try:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(f"Cannot safely load checkpoint {checkpoint}: {exc}") from exc
    if not isinstance(state, dict) or not isinstance(state.get("model"), dict):
        raise ValueError("Expected training checkpoint with model state_dict and config")
    cfg = state.get("config")
    if not isinstance(cfg, dict) or not isinstance(cfg.get("model"), dict) or not isinstance(cfg.get("data"), dict):
        raise ValueError("Checkpoint missing model/data training configuration")
    mcfg, dcfg = cfg["model"], cfg["data"]
    if mcfg.get("architecture") != "cnn_bilstm":
        raise ValueError(f"Checkpoint architecture {mcfg.get('architecture')!r} is not cnn_bilstm")
    if dcfg.get("strategy") != "multiclass" or dcfg.get("positive_label") != "PLV":
        raise ValueError("Use the selected multiclass CNN–BiLSTM PLV checkpoint")
    required_window = max(DEFAULTS["window"], DEFAULTS["refine_window"])
    if int(dcfg.get("max_window", 0)) < required_window:
        raise ValueError(
            f"Requested scan window ({required_window:,} bp) exceeds model training "
            f"max_window ({int(dcfg.get('max_window', 0)):,} bp)"
        )
    weights = state["model"]
    head_weight = weights.get("head.classifier.3.weight")
    if head_weight is None or head_weight.ndim != 2 or head_weight.shape[0] != 4:
        raise ValueError("Expected four output classes (NCLDV, PLV, Polintoviricetes, Virophage)")
    names = ("NCLDV", "PLV", "Polintoviricetes", "Virophage")
    model = build(mcfg, num_classes=4, strategy="multiclass")
    model.load_state_dict(weights, strict=True)
    model.to(device).eval()
    LOG.info("Model loaded | checkpoint=%s | epoch=%s | max_window=%s | device=%s",
             checkpoint.name, state.get("epoch"), dcfg["max_window"], device)
    return model, names.index("PLV")

def window_starts(length: int, width: int, step: int) -> Iterator[int]:
    """0-based starts; include tail window once, even on non-divisible contigs."""
    if length <= 0:
        return
    if length <= width:
        yield 0
        return
    last = length - width
    for x in range(0, last + 1, step):
        yield x
    if last % step:
        yield last

def _window_count(length: int, width: int, step: int) -> int:
    """Count starts generated by window_starts without materializing them."""
    if length <= 0:
        return 0
    take = min(width, length)
    if length <= take:
        return 1
    last = length - take
    return last // step + 1 + int(last % step != 0)


class ProgressBar:
    """Interactive progress bar or timestamped milestones for redirected runs."""

    def __init__(self, label: str, total: int, stream=None):
        self.label = label
        self.total = max(0, int(total))
        self.count = 0
        self.stream = stream if stream is not None else sys.stderr
        self.interactive = bool(getattr(self.stream, "isatty", lambda: False)())
        self.last_drawn = -1
        self.draw_interval = max(1, self.total // 200)
        self.next_report = 10
        if self.total:
            if self.interactive:
                self._draw(force=True)
            else:
                LOG.info('%s', self._line())

    def _line(self) -> str:
        fraction = self.count / self.total if self.total else 1.0
        fraction = min(1.0, fraction)
        width = 24
        filled = min(width, int(fraction * width))
        bar = '=' * filled + ' ' * (width - filled)
        return (f'{self.label} [{bar}] {100 * fraction:5.1f}% '
                f'({self.count:,}/{self.total:,})')

    def _draw(self, force: bool = False):
        if not self.interactive or not self.total:
            return
        if not force and self.count != self.total and self.count - self.last_drawn < self.draw_interval:
            return
        self.stream.write('\r' + self._line())
        self.stream.flush()
        self.last_drawn = self.count

    def update(self, amount: int = 1):
        if not self.total:
            return
        self.count = min(self.total, self.count + max(0, int(amount)))
        if self.interactive:
            self._draw()
        elif self.count < self.total:
            percent = 100.0 * self.count / self.total
            if percent >= self.next_report:
                LOG.info('%s', self._line())
                self.next_report = (int(percent // 10) + 1) * 10

    def close(self):
        if self.interactive and self.total:
            self.stream.write('\r\x1b[2K')
            self.stream.flush()
        if self.total == 0:
            LOG.info('%s | skipped (no eligible windows)', self.label)
        else:
            LOG.info('%s', self._line())
        self.interactive = False

def _expected_windows(fa, width: int, step: int, short_contig_min: Optional[int] = None) -> int:
    total = 0
    for rec in fa:
        length = len(rec)
        if length <= 0:
            continue
        if length < width:
            if short_contig_min is not None and length < short_contig_min:
                continue
            effective_width = length
        else:
            effective_width = width
        total += _window_count(length, effective_width, step)
    return total

def encode_batch(sequences: list[str], rc: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if not sequences:
        raise ValueError("Empty inference batch")
    max_len = max(len(s) for s in sequences)
    width = math.ceil(max_len / 128) * 128
    ids = np.full((len(sequences), width), 6, dtype=np.int64)
    lengths = np.empty(len(sequences), dtype=np.int64)
    for i, seq in enumerate(sequences):
        data = np.frombuffer(seq.upper().encode("ascii", "replace"), dtype=np.uint8)
        encoded = BASES[data]
        if rc:
            encoded = RC_IDS[encoded[::-1]]
        ids[i, :len(encoded)] = encoded
        lengths[i] = len(encoded)
    return torch.from_numpy(ids), torch.from_numpy(lengths)

class Scorer:
    def __init__(self, model, plv_index: int, device: torch.device, batch_size: int, rc_average: bool):
        self.model, self.positive, self.device = model, plv_index, device
        self.batch_size, self.rc_average = batch_size, rc_average

    @torch.inference_mode()
    def probabilities(self, seqs: list[str]) -> list[float]:
        ids, lengths = encode_batch(seqs, False)
        dev = self.device
        ids, lengths = ids.to(dev), lengths.to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            raw = self.model(ids, lengths)
            probs = raw.float().softmax(-1)[:, self.positive]
        if self.rc_average:
            rid, rlen = encode_batch(seqs, True)
            rid, rlen = rid.to(dev), rlen.to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                reverse = self.model(rid, rlen).float().softmax(-1)[:, self.positive]
            probs = (probs + reverse) / 2
        return probs.cpu().tolist()

    def score_windows(self, fa, contig: str, clen: int, start0: int, end0: int,
                      width: int, step: int, max_n: float,
                      progress: Optional[ProgressBar] = None,
                      batch_size: Optional[int] = None):
        """Score sequence windows across a genomic interval."""
        interval_len = end0 - start0
        if interval_len <= 0:
            return []
        take = min(width, interval_len)
        batch_limit = self.batch_size if batch_size is None else int(batch_size)
        if batch_limit < 1:
            raise ValueError("Window-scoring batch_size must be positive")
        sequences, coords = [], []
        def flush():
            if sequences:
                scores = self.probabilities(sequences)
                output = [(s, e, p) for (s, e), p in zip(coords, scores)]
                sequences.clear(); coords.clear()
                if progress is not None:
                    progress.update(len(output))
                return output
            return []
        for rel in window_starts(interval_len, take, step):
            s, e = start0 + rel, start0 + rel + take
            seq = fa.fetch(contig, (s + 1, e)).upper()
            if len(seq) != e - s:
                raise RuntimeError(f"FASTA fetch returned wrong length for {contig}:{s+1}-{e}")
            n_ambiguous = len(seq) - sum(seq.count(base) for base in "ACGT")
            if n_ambiguous / len(seq) > max_n:
                if progress is not None:
                    progress.update()
                continue
            coords.append((s, e))
            sequences.append(seq)
            if len(sequences) >= batch_limit:
                yield from flush()
        yield from flush()


def merge_intervals(records: list[tuple[int, int]], gap: int = 0) -> list[tuple[int, int]]:
    if not records:
        return []
    records = sorted(records)
    out = [list(records[0])]
    for s, e in records[1:]:
        if s <= out[-1][1] + gap:
            out[-1][1] = max(e, out[-1][1])
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]

def aggregate_window_evidence(windows: list[tuple[int,int,float]],
                              start0: int, end0: int,
                              high_threshold: float) -> tuple[Optional[float], Optional[tuple[int,int]]]:
    """Aggregate overlapping window scores into regional evidence."""
    size=end0-start0
    if size <= 0:
        return None, 0.0, None
    ds=np.zeros(size+1,dtype=np.float64)
    dw=np.zeros(size+1,dtype=np.float64)
    for start,end,prob in windows:
        if start>=end0 or end<=start0:
            continue
        w=end-start
        lo=start+int(w*0.15); hi=end-int(w*0.15)
        for ss,ee,weight in ((start,lo,.5),(lo,hi,1.0),(hi,end,.5)):
            a=max(ss,start0)-start0; b=min(ee,end0)-start0
            if b<=a:
                continue
            ds[a]+=float(prob)*weight; ds[b]-=float(prob)*weight
            dw[a]+=weight; dw[b]-=weight
    scores=np.cumsum(ds[:-1]); weights=np.cumsum(dw[:-1])
    covered=weights>1e-8
    if not np.any(covered):
        return None, 0.0, None
    local=np.zeros(size,dtype=np.float64)
    local[covered]=np.clip(scores[covered]/weights[covered],0,1)
    confidence=float(np.mean(local[covered]))
    strong=covered & (local>=high_threshold)
    indices=np.flatnonzero(strong)
    core=(start0+int(indices[0])+1, start0+int(indices[-1])+1) if len(indices) else None
    return confidence, core


def refresh_final_window_support(fa, scorer, candidates: list[Candidate], cfg: dict) -> None:
    """Recalculate model support on final marker-free candidates."""
    if not candidates:
        return
    unscorable = 0
    for c in candidates:
        windows=list(scorer.score_windows(
            fa,c.contig,c.contig_length,c.start-1,c.end,
            cfg['refine_window'],cfg['refine_step'],cfg['max_n_fraction']))
        regional,_=aggregate_window_evidence(
            windows,c.start-1,c.end,cfg['min_score'])
        if regional is None:
            c.plv_score=0.0
            c.max_win_score=0.0
            c.independent_support_windows=0
            unscorable += 1
            continue
        c.plv_score=float(regional)
        c.max_win_score=max((p for _,_,p in windows),default=0.0)
        c.independent_support_windows=_distinct_positive_windows(windows,cfg['min_score'],cfg['refine_step'])
    LOG.info('Marker-free candidate sequence screening complete | regions=%d | unscorable=%d',
             len(candidates), unscorable)


def split_supported_regions(windows, start: int, end: int, cfg: dict):
    relevant = sorted((s, e, p) for s, e, p in windows if s < end and e > start)
    splits = []
    run = []
    for s, e, p in relevant + [(end, end, 1.0)]:
        if p <= cfg['valley_score']:
            run.append((s, e))
            continue
        if len(run) >= cfg['valley_min_windows']:
            mid = (run[0][0] + run[-1][1]) // 2
            if (start + cfg['min_plv_length'] <= mid <= end - cfg['min_plv_length'] and
                any(x < run[0][0] and z >= cfg['min_score'] for x, _, z in relevant) and
                any(x > run[-1][0] and z >= cfg['min_score'] for x, _, z in relevant)):
                splits.append(mid)
        run.clear()
    bounds = [start] + sorted(set(splits)) + [end]
    return [(a, b) for a, b in zip(bounds, bounds[1:])
            if b - a >= cfg['min_plv_length']]

def scan_candidates(fa, scorer: Scorer, cfg: dict) -> list[Candidate]:
    """Original 8-kb discovery strategy, with a single clean progress bar."""
    results = []
    n_coarse = n_seed = n_contigs = n_fine = oversized = 0
    progress = ProgressBar("8-kb scan", _expected_windows(fa, cfg['window'], cfg['step']))
    try:
        for rec in fa:
            contig, length = rec.name, len(rec)
            if length == 0:
                continue
            n_contigs += 1
            islands = []
            for s, e, p in scorer.score_windows(
                    fa, contig, length, 0, length, cfg['window'], cfg['step'],
                    cfg['max_n_fraction'], progress=progress):
                n_coarse += 1
                if p < cfg['min_score']:
                    continue
                n_seed += 1
                if islands and s <= islands[-1][1] + cfg['coarse_merge_gap']:
                    islands[-1] = (islands[-1][0], max(e, islands[-1][1]))
                else:
                    islands.append((s, e))
            if not islands:
                continue
            ranges = []
            for s, e in islands:
                for sub in range(s, e, cfg['max_coarse_island']):
                    lo = max(0, sub - cfg['refine_flank'])
                    hi = min(length, min(e, sub + cfg['max_coarse_island']) + cfg['refine_flank'])
                    ranges.append((lo, hi))
            bounded = []
            for rs, re_ in sorted(ranges):
                if (bounded and rs <= bounded[-1][1]
                        and re_ - bounded[-1][0] <= cfg['max_coarse_island'] + 2 * cfg['refine_flank']):
                    bounded[-1] = (bounded[-1][0], max(bounded[-1][1], re_))
                else:
                    bounded.append((rs, re_))
            contig_regions = []
            fine_evidence = {}
            for rs, re_ in bounded:
                fine = list(scorer.score_windows(
                    fa, contig, length, rs, re_, cfg['refine_window'],
                    cfg['refine_step'], cfg['max_n_fraction']))
                n_fine += len(fine)
                for ss, ee, pp in fine:
                    fine_evidence[(ss, ee)] = pp
                if not fine:
                    continue
                ext = [(s, e) for s, e, p in fine if p >= cfg['extend_score']]
                groups = merge_intervals(ext, cfg['refined_merge_gap'])
                groups = [piece for a, b in groups for piece in split_supported_regions(fine, a, b, cfg)]
                for a, b in groups:
                    local = [p for s, e, p in fine if s < b and e > a]
                    if not local or max(local) < cfg['min_score']:
                        continue
                    if b - a < cfg['min_plv_length']:
                        continue
                    if b - a > cfg['max_plv_length']:
                        oversized += 1
                        continue
                    neural, core = aggregate_window_evidence(fine, a, b, cfg['min_score'])
                    if neural is None:
                        continue
                    cs, ce = core if core is not None else (a + 1, b)
                    contig_regions.append(Candidate(
                        contig, length, a + 1, b, neural, max(local),
                        core_start=cs, core_end=ce,
                        scan_start=a + 1, scan_end=b))
            contig_regions.sort(key=lambda x: (x.start, x.end))
            consolidated = []
            for cand in contig_regions:
                if consolidated and cand.start <= consolidated[-1].end + cfg['refined_merge_gap']:
                    old = consolidated[-1]
                    new_end = max(old.end, cand.end)
                    if new_end - old.start + 1 <= cfg['max_plv_length']:
                        old_len, add_len = old.length, cand.length
                        old.end = new_end
                        old.plv_score = (old.plv_score * old_len + cand.plv_score * add_len) / max(1, old_len + add_len)
                        old.max_win_score = max(old.max_win_score, cand.max_win_score)
                        old.core_start = min(old.core_start or old.start, cand.core_start or cand.start)
                        old.core_end = max(old.core_end or old.end, cand.core_end or cand.end)
                        old.scan_end = new_end
                        continue
                consolidated.append(cand)
            evidence = [(a, b, p) for (a, b), p in fine_evidence.items()]
            for cand in consolidated:
                overlapping = [(a, b, p) for a, b, p in evidence if a < cand.end and b >= cand.start]
                neural, core = aggregate_window_evidence(
                    overlapping, cand.start - 1, cand.end, cfg['min_score'])
                if neural is not None:
                    cand.plv_score = neural
                    cand.max_win_score = max((p for _, _, p in overlapping), default=0.0)
                    cand.core_start, cand.core_end = core if core else (cand.start, cand.end)
                    cand.scan_start, cand.scan_end = cand.start, cand.end
            results.extend(consolidated)
    finally:
        progress.close()
    LOG.info('Genome screening complete | mode=legacy | contigs=%s | coarse_windows=%s | '
             'seed_windows=%s | refined_windows=%s | regions=%s | oversized_excluded=%s',
             f'{n_contigs:,}', f'{n_coarse:,}', f'{n_seed:,}', f'{n_fine:,}',
             f'{len(results):,}', f'{oversized:,}')
    return results


def adaptive_refine_candidates(fa, scorer, candidates: list[Candidate], cfg: dict) -> None:
    if not cfg['adaptive_edge'] or not candidates:
        return
    width = cfg['refine_window']
    step = cfg['adaptive_step']
    flank = cfg['adaptive_flank']
    by_edge = defaultdict(list)
    batch_seqs, batch_meta = [], []

    def flush():
        if not batch_seqs:
            return
        scores = scorer.probabilities(batch_seqs)
        if len(scores) != len(batch_meta):
            raise RuntimeError('Adaptive inference returned an unexpected number of scores')
        for (key, start, end), probability in zip(batch_meta, scores):
            by_edge[key].append((start, end, probability))
        batch_seqs.clear()
        batch_meta.clear()

    for index, cand in enumerate(candidates):
        if cand.contig_length <= width:
            continue
        for side in ('left', 'right'):
            edge0 = cand.start - 1 if side == 'left' else cand.end
            anchor = edge0 if side == 'left' else edge0 - width
            first = max(0, anchor - flank)
            last = min(cand.contig_length - width, anchor + flank)
            if last <= first:
                continue
            interval = last + width - first
            take = min(width, interval)
            for rel in window_starts(interval, take, step):
                start0 = first + rel
                end0 = start0 + take
                seq = fa.fetch(cand.contig, (start0 + 1, end0)).upper()
                if len(seq) != end0 - start0:
                    raise RuntimeError(f'FASTA fetch returned wrong length for {cand.contig}:{start0 + 1}-{end0}')
                n_ambiguous = len(seq) - sum(seq.count(base) for base in 'ACGT')
                if n_ambiguous / len(seq) > cfg['max_n_fraction']:
                    continue
                batch_seqs.append(seq)
                batch_meta.append(((index, side), start0, end0))
                if len(batch_seqs) >= scorer.batch_size:
                    flush()
    flush()

    adjusted = 0
    for index, cand in enumerate(candidates):
        if cand.contig_length <= width:
            continue
        old_start, old_end = cand.start, cand.end
        for side in ('left', 'right'):
            edge0 = cand.start - 1 if side == 'left' else cand.end
            anchor = edge0 if side == 'left' else edge0 - width
            windows = sorted(by_edge.get((index, side), ()), key=lambda item: item[0])
            if len(windows) < 3:
                continue
            crossings = []
            for a, b in zip(windows, windows[1:]):
                if side == 'left' and a[2] < cfg['extend_score'] <= b[2]:
                    crossings.append((abs((a[0]+b[0])/2 - anchor), int(round((a[0]+b[0])/2))))
                elif side == 'right' and a[2] >= cfg['extend_score'] > b[2]:
                    crossings.append((abs((a[1]+b[1])/2 - edge0), int(round((a[1]+b[1])/2))))
            if not crossings:
                continue
            boundary = min(crossings)[1]
            if side == 'left':
                new_start = boundary + 1
                if (new_start < cand.end and new_start <= (cand.core_start or cand.end) and
                    cfg['min_plv_length'] <= cand.end - new_start + 1 <= cfg['max_plv_length']):
                    cand.start = new_start
            else:
                new_end = boundary
                if (new_end > cand.start and new_end >= (cand.core_end or cand.start) and
                    cfg['min_plv_length'] <= new_end - cand.start + 1 <= cfg['max_plv_length']):
                    cand.end = new_end
        if (cand.start, cand.end) != (old_start, old_end):
            cand.scan_start, cand.scan_end = cand.start, cand.end
            cand.boundary_unresolved = False
            adjusted += 1
    LOG.info('Adaptive boundary localization complete | regions=%d | adjusted=%d | step=%d bp',
             len(candidates), adjusted, step)

def tir_intersects_orf(tir: TirPair, orf: Orf) -> bool:
    return ((orf.start <= tir.left_end and orf.end >= tir.left_start) or
            (orf.start <= tir.right_end and orf.end >= tir.right_start))

def _tir_quality(t: TirPair) -> float:
    return 0.8 * (t.tir_identity / 100.0) + 0.2 * min(t.tir_length, 1000) / 1000.0

def _tsd_for_boundaries(fa, genome: Path, contig: str, length: int,
                        ls: int, re: int, cfg: dict):
    left = _fetch_seq(fa, genome, contig, max(1, ls - 50), ls - 1) if ls > 1 else ''
    right = _fetch_seq(fa, genome, contig, re + 1, min(length, re + 50)) if re < length else ''
    if not left or not right:
        return None
    return find_tsd(left, right, cfg['tsd_min'], cfg['tsd_max'], cfg['tsd_max_slide'])

def _candidate_hallmark_core(cand: Candidate) -> list[Orf]:
    """Return candidate-core ORFs supported by the PLV hallmark HMM only."""
    markers = [o for o in cand.orfs if _is_plv_hallmark(o)]
    if markers:
        return markers
    scan_start = cand.scan_start or cand.start
    scan_end = cand.scan_end or cand.end
    return [o for o in cand.context_orfs
            if _is_plv_hallmark(o) and o.start <= scan_end and o.end >= scan_start]

def select_tir_for_candidate(pairs, offset1: int, region_seq: str,
                             cand: Candidate, cfg: dict, fa=None, genome=None,
                             forbidden: set[tuple[int, int]] | None = None,
                             evaluation_cache: dict | None = None):
    """Select a structurally valid TIR pair close to the PLV-HMM hallmark core."""
    if evaluation_cache is not None and 'viable' in evaluation_cache:
        viable = [item for item in evaluation_cache['viable']
                  if forbidden is None or (item[1].left_start, item[1].right_end) not in forbidden]
        if not viable:
            cand.tir_geometry = 0.0
            return None, None
        winner = viable[0]
        cand.tir_geometry = winner[3]
        return winner[1], winner[2]
    viable = []
    scan_start = cand.scan_start or cand.start
    scan_end = cand.scan_end or cand.end
    scan_len = scan_end - scan_start + 1
    markers = _candidate_hallmark_core(cand)
    hallmark_start = min((o.start for o in markers), default=None)
    hallmark_end = max((o.end for o in markers), default=None)
    max_extension = cfg['tir_max_hallmark_extension']

    for t in pairs:
        if not (1 <= t.left_start <= t.left_end < t.right_start <=
                t.right_end <= len(region_seq)):
            continue
        ls, le = t.left_start + offset1 - 1, t.left_end + offset1 - 1
        rs, re = t.right_start + offset1 - 1, t.right_end + offset1 - 1
        if forbidden and (ls, re) in forbidden:
            continue
        span = re - ls + 1
        if not (cfg['tir_min_len'] <= t.tir_length <= cfg['tir_max_len'] and
                cfg['tir_min_len'] <= t.right_end - t.right_start + 1 <= cfg['tir_max_len'] and
                t.tir_identity >= cfg['tir_min_id'] and
                cfg['tir_min_insert'] <= t.insert_size <= cfg['tir_max_insert'] and
                cfg['min_plv_length'] <= span <= cfg['max_plv_length']):
            continue
        lseq = region_seq[t.left_start - 1:t.left_end]
        rseq = region_seq[t.right_start - 1:t.right_end]
        if _tir_is_low_complexity(lseq, cfg) or _tir_is_low_complexity(rseq, cfg):
            continue
        overlap = max(0, min(scan_end, re) - max(scan_start, ls) + 1)
        if overlap / max(1, scan_len) < cfg['min_tir_coverage']:
            continue

        absolute = TirPair(ls, le, rs, re, t.tir_length, t.insert_size,
                           t.tir_identity, t.score, t.matches, t.total,
                           t.gaps, t.tir_evalue)
        if any(tir_intersects_orf(absolute, o) for o in cand.context_orfs
               if _is_plv_hallmark(o)):
            continue

        distance_penalty = 0.0
        if markers:
            if any(not (le < o.start and o.end < rs) for o in markers):
                continue
            left_extension = max(0, hallmark_start - le - 1)
            right_extension = max(0, rs - hallmark_end - 1)
            max_gap = max(left_extension, right_extension)
            if max_gap > max_extension:
                if forbidden is not None:
                    forbidden.add((ls, re))
                cand.tir_hallmark_distance_rejected += 1
                continue
            distance_penalty = 1.5 * (
                0.7 * max_gap / max_extension
                + 0.3 * (left_extension + right_extension) / (2.0 * max_extension)
            )

        tsd = (_tsd_for_boundaries(fa, genome, cand.contig, cand.contig_length,
                                   ls, re, cfg) if fa is not None else None)
        edge_distance = abs(ls - scan_start) + abs(re - scan_end)
        geometry = max(0.0, 1.0 - edge_distance / max(10000, scan_len * 2))
        rank = (5.0 * _tir_quality(absolute)
                + (0.9 if tsd is not None and tsd.length >= 5 and tsd.mismatches == 0 else 0.0)
                + 0.7 * geometry
                - distance_penalty)
        viable.append((rank, absolute, tsd, geometry))

    viable.sort(key=lambda x: (x[0], x[1].tir_identity, -x[1].tir_length), reverse=True)
    if evaluation_cache is not None:
        evaluation_cache['viable'] = viable
    if not viable:
        cand.tir_geometry = 0.0
        return None, None
    winner = viable[0]
    cand.tir_geometry = winner[3]
    return winner[1], winner[2]

def _annotate_tir_context(fa, genome: Path, cand: Candidate, db: Path,
                          threads: int, cfg: dict) -> list[Orf]:
    import pyrodigal
    import pyhmmer
    globals()['pyhmmer'] = pyhmmer
    left = max(1, cand.start - cfg['orf_flank'])
    right = min(cand.contig_length, cand.end + cfg['orf_flank'])
    seq = _fetch_seq(fa, genome, cand.contig, left, right)
    genes = pyrodigal.GeneFinder(meta=True).find_genes(seq.encode('ascii'))
    found = {}
    for j, gene in enumerate(genes, 1):
        protein = gene.translate().rstrip('*')
        if not protein:
            continue
        orf = Orf(f'tir_{cand.contig}_{cand.start}_{j}', cand.contig,
                  left + int(gene.begin) - 1, left + int(gene.end) - 1,
                  int(gene.strand), protein,
                  bool(getattr(gene, 'partial_begin', False) or
                       getattr(gene, 'partial_end', False)))
        found[orf.orf_id] = orf
    if found:
        scan_hallmarks(found, db/'PLV_hallmarks.hmm', cfg['hmm_evalue'], threads)
        scan_nonplv_mcp(found, db/'MCP_nonPLV.hmm', cfg['hmm_evalue'], threads)
        classify_hallmarks(found, 0.0)
    return list(found.values())


def _blast_tir_region(job: tuple[int, str, int, str], directory: Path):
    index, sequence, left, _ = job
    fasta = directory / f'region_{index:08d}.fna'
    table = directory / f'hits_{index:08d}.tsv'
    try:
        with fasta.open('w', encoding='ascii') as handle:
            handle.write('>candidate\n')
            for offset in range(0, len(sequence), 80):
                handle.write(sequence[offset:offset + 80] + '\n')
        run_blastn_self(fasta, table)
        return left, sequence, parse_blastn_tabular(table)
    finally:
        fasta.unlink(missing_ok=True)
        table.unlink(missing_ok=True)

def refine_tir_tsd(fa, genome: Path, candidates: list[Candidate], cfg: dict,
                   db: Path | None = None, threads: int = 1):
    if not cfg['tir_tsd']:
        return
    if not candidates:
        LOG.info('TIR/TSD identification complete | evaluated=0 | TIR_supported=0')
        return
    if shutil.which('blastn') is None:
        raise RuntimeError('blastn executable is required for TIR/TSD refinement')
    hits = 0
    workers = min(max(1, int(threads)), len(candidates))
    with tempfile.TemporaryDirectory(prefix='DeepPLV_TIR_') as tmp:
        directory = Path(tmp)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            batch_size = max(1, workers * 2)
            for offset in range(0, len(candidates), batch_size):
                batch = candidates[offset:offset + batch_size]
                jobs = []
                for j, cand in enumerate(batch, offset):
                    cand.tir_hallmark_distance_rejected = 0
                    left = max(1, cand.start - cfg['max_tir_flank'])
                    right = min(cand.contig_length, cand.end + cfg['max_tir_flank'])
                    sequence = _fetch_seq(fa, genome, cand.contig, left, right)
                    jobs.append((j, sequence, left, cand.contig))
                results = list(executor.map(lambda job: _blast_tir_region(job, directory), jobs))
                for cand, (left, seq, pairs) in zip(batch, results):
                    forbidden: set[tuple[int, int]] = set()
                    evaluation_cache = {}
                    original = (cand.start, cand.end)
                    for _ in range(min(12, len(pairs))):
                        tir, tsd = select_tir_for_candidate(
                            pairs, left, seq, cand, cfg, fa, genome, forbidden,
                            evaluation_cache=evaluation_cache)
                        if tir is None:
                            break
                        current_left = max(1, original[0] - cfg['orf_flank'])
                        current_right = min(cand.contig_length, original[1] + cfg['orf_flank'])
                        if tir.left_start < current_left or tir.right_end > current_right:
                            if db is None:
                                forbidden.add((tir.left_start, tir.right_end))
                                continue
                            cand.start, cand.end = tir.left_start, tir.right_end
                            try:
                                new_orfs = _annotate_tir_context(fa, genome, cand, db, threads, cfg)
                            finally:
                                cand.start, cand.end = original
                        else:
                            new_orfs = cand.context_orfs
                        crossing = any(tir_intersects_orf(tir, o) for o in new_orfs
                                       if _is_plv_hallmark(o))
                        crossing = crossing or any(
                            _is_plv_hallmark(o) and
                            o.start <= (cand.scan_end or cand.end) and
                            o.end >= (cand.scan_start or cand.start) and
                            not (tir.left_end < o.start and o.end < tir.right_start)
                            for o in new_orfs)
                        if crossing:
                            forbidden.add((tir.left_start, tir.right_end))
                            continue
                        cand.context_orfs = new_orfs
                        cand.tir, cand.tsd = tir, tsd
                        cand.start, cand.end = tir.left_start, tir.right_end
                        _collect_full_interval_orfs(cand, new_orfs)
                        cand.gc = gc_of_seq(_fetch_seq(fa, genome, cand.contig, cand.start, cand.end))
                        hits += 1
                        break
    distance_rejected = sum(c.tir_hallmark_distance_rejected for c in candidates)
    unresolved_distance = sum(c.tir is None and c.tir_hallmark_distance_rejected > 0
                              for c in candidates)
    LOG.info('TIR/TSD identification complete | evaluated=%d | TIR_supported=%d | '
             'hallmark_distance_rejected_pairs=%d | no_TIR_after_distance_filter=%d',
             len(candidates), hits, distance_rejected, unresolved_distance)

def validate_tir_gene_boundaries(candidates: list[Candidate]) -> None:
    for c in candidates:
        if c.tir is None:
            continue
        conflict = next((o for o in c.context_orfs
                         if _is_plv_hallmark(o) and tir_intersects_orf(c.tir, o)), None)
        if conflict is not None:
            raise RuntimeError(
                f'TIR intersects ORF {conflict.orf_id} at '
                f'{c.contig}:{conflict.start}-{conflict.end}; '
                'the TIR boundary must be rejected before output')

def remove_host_overlaps(candidates:list[Candidate],host:dict,max_bp:int):
    kept=[]; excluded=0
    for c in candidates:
        bp=_host_overlap_bp(host.get(c.contig,()),c.start,c.end)
        if bp>max_bp:
            excluded+=1
            LOG.debug('Host gene overlap | contig=%s | start=%d | end=%d | bp=%d',c.contig,c.start,c.end,bp)
        else:
            kept.append(c)
    LOG.info('Host-gene exclusion complete | retained=%d | excluded=%d',len(kept),excluded)
    return kept

def _candidate_marker_coordinates(c: Candidate) -> set[tuple[str, int, int]]:
    return {(o.family, o.start, o.end) for o in c.orfs if _is_plv_hallmark(o)}

def _same_element(a: Candidate, b: Candidate) -> bool:
    """Only collapse convincing duplicates, not nested or overlapping insertions."""
    if a.contig != b.contig:
        return False
    intersection=max(0,min(a.end,b.end)-max(a.start,b.start)+1)
    if not intersection:
        return False
    reciprocal=intersection/max(a.length,b.length)
    if reciprocal>=0.90 and abs(a.start-b.start)<=1024 and abs(a.end-b.end)<=1024:
        return True
    shared=_candidate_marker_coordinates(a)&_candidate_marker_coordinates(b)
    return bool(shared and intersection/min(a.length,b.length)>=0.95)

def deduplicate_candidates(candidates: list[Candidate]):
    ordered = sorted(candidates, key=lambda c: (
        bool(set(c.families) & CORE_CAPSID),
        len(set(c.families) & CORE_CAPSID), bool(c.tir),
        len(c.families), c.max_win_score, -c.length), reverse=True)
    kept = []
    removed = 0
    for c in ordered:
        if any(_same_element(c, old) for old in kept):
            removed += 1
            continue
        kept.append(c)
    LOG.info('Duplicate resolution complete | input=%d | retained=%d | duplicates=%d',
             len(candidates), len(kept), removed)
    return kept

def enforce_nonoverlap(candidates: list[Candidate]) -> list[Candidate]:
    """Retain highest-priority intervals without clipping; 1-based inclusive."""
    ordered = sorted(candidates, key=lambda c: (
        c.category == 'PLV', c.biological_score,
        len(set(c.families) & CORE_CAPSID), len(c.families),
        bool(c.tir), c.max_win_score, -c.length), reverse=True)
    kept: list[Candidate] = []
    # Neighbors suffice: all previously retained intervals on a contig are disjoint.
    by_contig: dict[str, list[Candidate]] = defaultdict(list)
    starts: dict[str, list[int]] = defaultdict(list)
    rejected = 0
    for c in ordered:
        contig_starts = starts[c.contig]
        contig_intervals = by_contig[c.contig]
        idx = bisect_left(contig_starts, c.start)
        overlaps_previous = idx > 0 and contig_intervals[idx - 1].end >= c.start
        overlaps_next = idx < len(contig_intervals) and contig_intervals[idx].start <= c.end
        if overlaps_previous or overlaps_next:
            rejected += 1
            continue
        kept.append(c)
        contig_starts.insert(idx, c.start)
        contig_intervals.insert(idx, c)
    LOG.info('Final non-overlap filtering complete | retained=%d | overlaps_removed=%d',
             len(kept), rejected)
    return kept

def validate_retained_intervals(candidates: list[Candidate], host: dict | None = None) -> None:
    """Fail closed before output if any PLVs overlap each other or a host gene."""
    by_contig: dict[str, list[Candidate]] = defaultdict(list)
    for c in candidates:
        if not 1 <= c.start <= c.end <= c.contig_length:
            raise RuntimeError(f'Invalid retained interval: {c.contig}:{c.start}-{c.end}')
        if host and _host_overlap_bp(host.get(c.contig, ()), c.start, c.end):
            raise RuntimeError(f'Retained PLV overlaps a host gene: {c.contig}:{c.start}-{c.end}')
        by_contig[c.contig].append(c)
    for contig, items in by_contig.items():
        items.sort(key=lambda c: (c.start, c.end))
        for previous, current in zip(items, items[1:]):
            if previous.end >= current.start:
                raise RuntimeError(
                    f'Retained PLVs overlap: {contig}:{previous.start}-{previous.end} '
                    f'and {current.start}-{current.end}')
    LOG.info('Retained interval validation complete | PLVs=%d | coordinate_overlaps=0 | '
             'host_gene_overlaps=0', len(candidates))


def _marker_spans_near_boundary(c: Candidate, orfs: list[Orf], cfg: dict) -> tuple[int, int]:
    left, right = c.start, c.end
    for o in orfs:
        if not _is_plv_hallmark(o) or o.partial:
            continue
        if o.end < c.start or o.start > c.end:
            continue
        if o.start < c.start and c.start - o.start <= cfg['orf_max_extension']:
            left = min(left, o.start)
        if o.end > c.end and o.end - c.end <= cfg['orf_max_extension']:
            right = max(right, o.end)
    if right - left + 1 > cfg['max_plv_length']:
        return c.start, c.end
    return max(1, left), min(c.contig_length, right)


def _collect_full_interval_orfs(c: Candidate, predicted_orfs: list[Orf]) -> None:
    c.orfs = sorted((o for o in predicted_orfs if c.start <= o.start and o.end <= c.end
                     and (c.tir is None or not tir_intersects_orf(c.tir, o))),
                    key=lambda o: (o.start, o.end, o.strand))
    c.families = sorted({o.family for o in c.orfs if _is_plv_hallmark(o)},
                        key=_hallmark_sort_key)
    c.boundary_conflicts = sum(1 for o in predicted_orfs if _is_plv_hallmark(o)
        and o.start <= c.end and o.end >= c.start
        and (o.start < c.start or o.end > c.end))
    c.partial_hallmarks = sum(1 for o in c.orfs if _is_plv_hallmark(o) and o.partial)
    c.boundary_status = 'TIR' if c.tir is not None else 'Window'


def annotate_candidates(fa, genome: Path, candidates: list[Candidate], db: Path,
                        threads: int, cfg: dict, host: dict | None = None):
    """Predict ORFs, classify hallmark hits, and refine candidate boundaries."""
    if not candidates:
        LOG.info('Gene prediction and hallmark screening complete | regions=0 | orfs=0')
        return
    if not cfg['annotation']:
        raise ValueError('annotation=True is required for hallmark-based candidate classification')
    import pyrodigal
    import pyhmmer
    globals()['pyrodigal'] = pyrodigal
    globals()['pyhmmer'] = pyhmmer
    all_orfs: dict[str, Orf] = {}
    per_candidate_orfs: dict[int, list[Orf]] = {}
    flank = cfg['orf_flank']
    prediction_failures = 0
    for i, c in enumerate(candidates, 1):
        left = max(1, c.start-flank)
        right = min(c.contig_length, c.end+flank)
        seq = _fetch_seq(fa, genome, c.contig, left, right).upper()
        per_candidate_orfs[i] = []
        if len(seq) < 90:
            continue
        try:
            genes = pyrodigal.GeneFinder(meta=True).find_genes(seq.encode('ascii'))
        except Exception as exc:
            prediction_failures += 1
            LOG.debug('ORF prediction skipped | contig=%s | region=%d-%d | detail=%s',
                      c.contig, left, right, exc)
            continue
        for j, gene in enumerate(genes, 1):
            protein = gene.translate().rstrip('*')
            if not protein:
                continue
            start = left+int(gene.begin)-1
            end = left+int(gene.end)-1
            orf = Orf(f'cand{i:06d}_orf{j:05d}', c.contig, start, end,
                      int(gene.strand), protein,
                      bool(getattr(gene, 'partial_begin', False) or
                           getattr(gene, 'partial_end', False)))
            per_candidate_orfs[i].append(orf)
            all_orfs[orf.orf_id] = orf
    if all_orfs:
        scan_hallmarks(all_orfs, db/'PLV_hallmarks.hmm', cfg['hmm_evalue'], threads)
        scan_nonplv_mcp(all_orfs, db/'MCP_nonPLV.hmm', cfg['hmm_evalue'], threads)
        classify_hallmarks(all_orfs, 0.0)
    expanded = conflicts = partial = 0
    for i, c in enumerate(candidates, 1):
        original = (c.start, c.end)
        c.context_orfs = per_candidate_orfs[i]
        left, right = _marker_spans_near_boundary(c, per_candidate_orfs[i], cfg)
        if host and _host_overlap_bp(host.get(c.contig, ()), left, right) > cfg['host_gene_max_overlap_bp']:
            left, right = original
        c.start, c.end = left, right
        if left < original[0] or right > original[1]:
            expanded += 1
        _collect_full_interval_orfs(c, per_candidate_orfs[i])
        if c.boundary_unresolved and c.tir is None:
            c.boundary_status = 'Unresolved'
        c.gc = gc_of_seq(_fetch_seq(fa, genome, c.contig, c.start, c.end).upper())
        conflicts += c.boundary_conflicts
        partial += c.partial_hallmarks
        if c.boundary_conflicts:
            LOG.debug('Crossing hallmark ORF unresolved | contig=%s | region=%d-%d | count=%d',
                      c.contig, c.start, c.end, c.boundary_conflicts)
    LOG.info('ORF-aware boundary refinement complete | regions=%d | extended=%d | '
             'hallmark_boundary_conflicts=%d | partial_hallmark_orfs=%d | '
             'predicted_orfs=%d | prediction_failures=%d',
             len(candidates), expanded, conflicts, partial, len(all_orfs), prediction_failures)


def annotate_pfam_main(candidates: list[Candidate], db: Path, threads: int, cfg: dict) -> bool:
    pfam = db / 'Pfam-A.hmm'
    pgap_dir = db / 'hmm_PGAP'
    pfam_active = pfam.is_file()
    if pfam.exists() and not pfam_active:
        raise ValueError(f'Pfam database is not a regular file: {pfam}')
    if cfg['pgap_enabled'] and pgap_dir.exists() and not pgap_dir.is_dir():
        raise NotADirectoryError(f'PGAP database path is not a directory: {pgap_dir}')
    pgap_profiles = _pgap_profile_paths(pgap_dir) if cfg['pgap_enabled'] and pgap_dir.is_dir() else []
    pgap_active = bool(pgap_profiles)
    if pgap_active and not (db / 'hmm_PGAP.tsv').is_file():
        raise FileNotFoundError(f"PGAP metadata is required: {db / 'hmm_PGAP.tsv'}")
    LOG.info('Functional annotation databases | Pfam=%s | PGAP=%s',
             'available' if pfam_active else 'unavailable',
             'available' if pgap_active else 'unavailable')
    if not (pfam_active or pgap_active):
        return False
    orfs = [o for c in candidates for o in c.orfs]
    if not orfs:
        return True
    if pfam_active:
        scan_pfam(orfs, pfam, cfg['hmm_evalue'], threads)
    if pgap_active:
        targets = [o for o in orfs if not _is_plv_hallmark(o) and
                   (not cfg['pgap_unannotated_only'] or not o.best_pfam_name or
                    o.best_pfam_name.lower().startswith(('duf', 'unknown', 'uncharacterized', 'hypothetical')))]
        if targets:
            scan_pgap(targets, pgap_dir, cfg['hmm_evalue'], threads,
                      _load_pgap_labels(db))
    return True


def _distinct_positive_windows(windows: list[tuple[int, int, float]],
                               threshold: float, step: int) -> int:
    """Count spatially distinct positive windows, not redundant overlapping votes."""
    selected: list[float] = []
    for a, b, p in sorted(windows, key=lambda x: x[2], reverse=True):
        if p < threshold:
            break
        center = (a+b)/2
        if all(abs(center-old) >= max(step, (b-a)/2) for old in selected):
            selected.append(center)
    return len(selected)


def _tir_only_credible(c: Candidate, cfg: dict) -> bool:
    """Assess model and TIR support for hallmark-free candidates."""
    return bool(c.tir is not None
                and c.tir.tir_identity >= cfg['candidate_tir_only_min_id']
                and c.tir.tir_length >= cfg['candidate_tir_only_min_len']
                and c.tir_geometry >= cfg['candidate_tir_only_min_geometry']
                and c.max_win_score >= cfg['candidate_tir_only_min_model']
                and c.independent_support_windows >= cfg['candidate_tir_only_min_distinct_windows'])

def classify_candidates(candidates: list[Candidate], cfg: Optional[dict] = None):
    cfg = cfg if cfg is not None else DEFAULTS
    main, manual = [], []
    counts = Counter()
    for c in candidates:
        has_capsid = bool(set(c.families) & CORE_CAPSID)
        if has_capsid:
            c.category='PLV'; main.append(c)
        elif c.families:
            c.category='candPLV'; manual.append(c)
        elif c.tir is None:
            counts['no_capsid_no_tir_no_hallmark'] += 1
        elif _tir_only_credible(c, cfg):
            c.category='candPLV'; manual.append(c)
        else:
            counts['weak_tir_only'] += 1
    LOG.info('Evidence filtering complete | PLV=%d | candidate PLV=%d | discarded=%d',
             len(main), len(manual), sum(counts.values()))
    return main, manual

def calculate_plv_score(c: Candidate) -> int:
    """Calculate the biological evidence score."""
    families=set(c.families)
    capsid_count=len(families & CORE_CAPSID)
    n_accessory=len(families - CORE_CAPSID)
    tsd_bonus=1 if c.tsd is not None and c.tsd.mismatches == 0 else 0
    if capsid_count==2:
        if c.tir:
            score=96+min(3,n_accessory)+tsd_bonus
        else:
            score=92+min(3,n_accessory)
    elif capsid_count==1:
        if c.tir:
            score=89+min(2,n_accessory)+tsd_bonus
        else:
            score=85+min(3,n_accessory)
    elif c.tir is not None and n_accessory>=2:
        score=76+min(7,2*(n_accessory-2))+tsd_bonus
    elif c.tir is not None and n_accessory==1:
        score=69+min(4, n_accessory)+tsd_bonus
    elif c.tir is not None:
        score=40+tsd_bonus
    elif n_accessory >= 1:
        score=50+min(10, 3*(n_accessory-1))
    else:
        score=0
    c.biological_score=int(min(100,score))
    return c.biological_score

def summarize_confidence(c: Candidate):
    """HIGH >=90; MEDIUM 80-89; LOW <=79."""
    if c.biological_score >= 90:
        return 'HIGH'
    if c.biological_score >= 80:
        return 'MEDIUM'
    return 'LOW'

def to_plvs(candidates:list[Candidate]):
    return [Plv(c.plv_id,c.contig,c.contig_length,c.start,c.end,c.length,c.orfs,
                c.families,len(c.families),
                max((o.plv_mcp_bitscore for o in c.orfs),default=0.0),
                c.gc,'TIR' if c.tir else 'Window',c.boundary_status,c.tir,c.tsd)
            for c in candidates]

def write_summary(candidates:list[Candidate],path:Path):
    cols=['contig_id','plv_name','start','end','plv_length','gc','total_cds','n_hallmark',
          'hallmarks','plv_score','confidence','has_tir','boundary','tir_len',
          'tir_identity','tsd_len','tsd_left','tsd_right','tsd_conservation']
    with path.open('w',newline='',encoding='utf-8') as fh:
        writer=csv.DictWriter(fh,fieldnames=cols,delimiter='\t',lineterminator='\n')
        writer.writeheader()
        for c in candidates:
            tir=_tir_fields(c.tir)
            tsd=_tsd_fields(c.tsd)
            row=dict(contig_id=c.contig,plv_name=c.plv_id,start=c.start,end=c.end,
                     plv_length=c.length,gc='NA' if math.isnan(c.gc) else f'{c.gc:.2f}',
                     total_cds=len(c.orfs),n_hallmark=len(c.families),
                     hallmarks=','.join(c.families) or 'NA',plv_score=c.biological_score,
                     confidence=summarize_confidence(c),
                     has_tir='true' if c.tir else 'false', boundary=c.boundary_status,
                     tir_len=tir['tir_length'],tir_identity=tir['tir_identity_pct'])
            row.update(tsd)
            writer.writerow(row)

def write_outputs(main:list[Candidate],manual:list[Candidate],out:Path,prefix:str,genome:Path,fa, functional_annotation:bool=True):
    all_items=sorted(main+manual,key=lambda c:(-c.biological_score,
                   c.contig,c.start))
    write_summary(all_items,out/f'{prefix}.summary.tsv')
    if main:
        records = to_plvs(main)
        if functional_annotation:
            write_func_tsv(records, out/f'{prefix}.func.tsv')
        write_nucleotide_fasta(records, fa, genome, out/f'{prefix}.plv.fna')
        write_protein_fasta(records, out/f'{prefix}.plv.pep')
        write_cds_fasta(records, fa, genome, out/f'{prefix}.plv.cds')
        write_gff3(records, out/f'{prefix}.plv.gff3')
        write_marker_peps(records, out, prefix)
    if manual:
        (out/'candidate').mkdir(exist_ok=True)
        cand_dir=out/'candidate';cprefix=f'{prefix}.candPLV'
        cand_records=to_plvs(manual)
        if functional_annotation:
            write_func_tsv(cand_records,cand_dir/f'{cprefix}.func.tsv')
        write_nucleotide_fasta(cand_records,fa,genome,cand_dir/f'{cprefix}.fna')
        write_protein_fasta(cand_records,cand_dir/f'{cprefix}.pep')
        write_cds_fasta(cand_records,fa,genome,cand_dir/f'{cprefix}.cds')
        write_gff3(cand_records,cand_dir/f'{cprefix}.gff3')
        gff=cand_dir/f'{cprefix}.gff3'
        content=gff.read_text()
        content=content.replace('\tPLV\t','\tcandPLV\t').replace('Name=PLV;','Name=candPLV;')
        gff.write_text(content)
    LOG.info('Outputs written | main=%d | candidates=%d | folder=%s',len(main),len(manual),out)


def finish_no_plv(out: Path, genome: Path, started_at: float,
                  reason: str) -> None:
    LOG.info('No PLV or candidate PLV retained | genome=%s | reason=%s',
             genome, reason)
    LOG.info('DeepPLV completed with no PLV | elapsed=%.1f s | file=No_PLV.log',
             time.monotonic() - started_at)
    log_path = (out / 'run.log').resolve()
    for handler in list(LOG.handlers):
        handler.flush()
        if isinstance(handler, logging.FileHandler) and Path(handler.baseFilename) == log_path:
            LOG.removeHandler(handler)
            handler.close()
    (out / 'run.log').replace(out / 'No_PLV.log')

def main(argv=None):
    start_time=time.monotonic()
    args=cli(argv)
    args.genome=args.genome.expanduser()
    args.db=args.db.expanduser()
    args.gff=args.gff.expanduser() if args.gff is not None else None
    args.outdir=args.outdir.expanduser() if args.outdir is not None else None
    validate_settings(DEFAULTS)
    if args.threads<1:
        raise ValueError('--threads must be positive')
    if not args.genome.is_file():raise FileNotFoundError(args.genome)
    if not args.db.is_dir():raise NotADirectoryError(args.db)
    if args.gff is not None and not args.gff.is_file():raise FileNotFoundError(args.gff)
    if args.gff and not str(args.gff).lower().endswith(('.gff','.gff3','.gtf','.gff.gz','.gff3.gz','.gtf.gz')):
        raise ValueError('-g accepts .gff, .gff3 or .gtf (optionally .gz)')
    prefix=args.prefix or "DeepPLV"
    if not prefix or any(ch in prefix for ch in '/\\\t\n '):
        raise ValueError('Invalid --prefix; use a single identifier without whitespace or slashes')
    out=args.outdir or Path('DeepPLV_'+datetime.now().strftime('%Y%m%d'))
    stale_log_only = False
    if out.exists():
        if not out.is_dir():
            raise FileExistsError(f'Output path is not a directory: {out}')
        existing = list(out.iterdir())
        stale_log_only = (len(existing) == 1 and existing[0].name == 'run.log'
                          and existing[0].is_file())
        if existing and not stale_log_only:
            raise FileExistsError(
                f'Output directory already contains results: {out}. '
                'Use -o to select a fresh output directory.')
    out.mkdir(parents=True,exist_ok=True)
    setup_log(out/'run.log')
    if stale_log_only:
        LOG.info('Previous incomplete run detected; restarting in %s', out)
    import pyfastx
    LOG.info('DeepPLV v%s | genome=%s | database=%s | output=%s', VERSION, args.genome,args.db,out)
    LOG.info('Screening configuration | window=%d | step=%d | fine_window=%d | fine_step=%d | threshold=%.2f',
             DEFAULTS['window'], DEFAULTS['step'], DEFAULTS['refine_window'],
             DEFAULTS['refine_step'], DEFAULTS['min_score'])
    if args.gff is None:
        LOG.info('Host-gene exclusion skipped | no GFF/GTF annotation supplied')
    if not DEFAULTS['tir_tsd']:
        LOG.info('TIR/TSD identification disabled | hallmark-negative candidates cannot be retained')
    if not DEFAULTS['annotation']:
        raise RuntimeError('annotation=True is required by the current evidence retention policy')
    if DEFAULTS['tir_tsd'] and shutil.which('blastn') is None:
        raise RuntimeError('BLAST+ blastn is required for default terminal-repeat refinement')
    for name in ('PLV_hallmarks.hmm','MCP_nonPLV.hmm'):
        if not (args.db/name).is_file():
            raise FileNotFoundError(f'Missing database: {args.db/name}')
    weights=find_weights(args.db)
    device=get_device(DEFAULTS['gpu'])
    if device.type == 'cpu':
        torch.set_num_threads(max(1,args.threads))
        LOG.info('CPU inference selected | torch_threads=%d | batch_size=%d',args.threads,DEFAULTS['batch_size'])
    model,plv_index=load_model(weights,device)
    fa=pyfastx.Fasta(str(args.genome),build_index=True,uppercase=True)
    host={}
    if args.gff is not None:
        host=parse_host_gene_intervals(args.gff)
        if not host:raise RuntimeError('Host annotation contains no usable gene intervals')
        fasta_ids={x.name for x in fa}
        if not set(host).intersection(fasta_ids):
            raise RuntimeError('Annotation contig IDs do not match input FASTA identifiers')
    scorer=Scorer(model,plv_index,device,DEFAULTS['batch_size'],DEFAULTS['rc_average'])
    identification_start=time.monotonic()
    LOG.info('PLV identification started')
    predicted=scan_candidates(fa,scorer,DEFAULTS)
    if not predicted:
        finish_no_plv(out, args.genome, start_time,
                      'no candidate regions discovered')
        return 0
    adaptive_refine_candidates(fa,scorer,predicted,DEFAULTS)
    LOG.info('Gene prediction and hallmark identification started')
    annotate_candidates(fa,args.genome,predicted,args.db,args.threads,DEFAULTS,host)
    if DEFAULTS['tir_tsd']:
        LOG.info('TIR/TSD identification started')
    refine_tir_tsd(fa,args.genome,predicted,DEFAULTS,args.db,args.threads)
    validate_tir_gene_boundaries(predicted)
    for candidate in predicted:
        if candidate.tir is not None:
            candidate.boundary_status = 'TIR'
        elif candidate.boundary_unresolved:
            candidate.boundary_status = 'Unresolved'

    if args.gff is not None:
        predicted=remove_host_overlaps(predicted,host,DEFAULTS['host_gene_max_overlap_bp'])
    predicted=deduplicate_candidates(predicted)
    marker_free_tir=[c for c in predicted if not c.families and c.tir is not None]
    refresh_final_window_support(fa,scorer,marker_free_tir,DEFAULTS)
    main,manual=classify_candidates(predicted,DEFAULTS)
    for c in main+manual:
        calculate_plv_score(c)
    nonoverlap=enforce_nonoverlap(main+manual)
    validate_retained_intervals(nonoverlap, host if args.gff is not None else None)
    main=[c for c in nonoverlap if c.category=='PLV']
    manual=[c for c in nonoverlap if c.category!='PLV']
    if not main and not manual:
        finish_no_plv(out, args.genome, start_time,
                      'no candidate regions passed evidence filtering')
        return 0
    main.sort(key=lambda c:(-c.biological_score,c.contig,c.start))
    manual.sort(key=lambda c:(-c.biological_score,c.contig,c.start))
    for i,c in enumerate(main,1):
        c.plv_id=format_plv_id(prefix, i)
    for i,c in enumerate(manual,1):
        c.plv_id=format_plv_id(prefix, i, candidate=True)
    LOG.info('PLV identification complete | PLV=%d | candidate PLV=%d | elapsed=%.1f s',
             len(main),len(manual),time.monotonic()-identification_start)
    annotation_start=time.monotonic()
    LOG.info('Functional annotation started')
    functional_annotation=annotate_pfam_main(main+manual,args.db,args.threads,DEFAULTS)
    LOG.info('Functional annotation complete | elapsed=%.1f s',time.monotonic()-annotation_start)
    write_outputs(main,manual,out,prefix,args.genome,fa,functional_annotation)
    LOG.info('DeepPLV completed successfully | total=%.1f s',time.monotonic()-start_time)
    return 0

if __name__=='__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        LOG.exception('DeepPLV failed: %s',exc)
        sys.exit(2)
