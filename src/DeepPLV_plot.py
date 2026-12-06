#!/usr/bin/env python3
"""Publication-ready DeepPLV ORF architecture and optional macro-synteny plots."""
from __future__ import annotations

import argparse
import colorsys
import csv
import logging
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.colors import to_hex, to_rgb
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath

HELP_TEXT = """DeepPLV_plot.py - Generate ORF architecture and synteny plot.

Usage: DeepPLV_plot.py <DeepPLV_results> [OPTIONS]

Input:
  directory              DeepPLV output directory containing *.summary.tsv and GFF3 files

Options:
  -p, --prefix         Prefix for generated output files
  -o, --outdir         Specify output directory                          [default: input directory]
  -s, --synteny FILE   Text file specifying PLVs to compare
  -e, --evalue         Maximum BLASTP E-value                            [default: 1e-5]
  --min-identity       Minimum amino-acid identity (%)                   [default: 30]
  --min-coverage       Minimum query AND subject coverage (%)            [default: 50]
  --max-gap            Maximum intervening ORFs between anchors          [default: 5]
  --min-anchors        Minimum reciprocal anchors per collinear block    [default: 2]
  --pairing            Compare adjacent IDs or all pairs                 [default: adjacent]
  -t, --threads        BLASTP threads per pair                           [default: 1]
  -h, --help           Show this help message and exit
"""
USAGE_TEXT = "Usage: DeepPLV_plot.py <DeepPLV_results> [OPTIONS]\n"

FIGURE_WIDTH_MM = 180.0
FIGURE_WIDTH_IN = FIGURE_WIDTH_MM / 25.4
PAGE_TOP_MARGIN_IN = 0.18
PAGE_BOTTOM_MARGIN_IN = 0.16
TOP_SPACE_IN = 0.47
BOTTOM_SPACE_IN = 0.18
RIGHT_MARGIN_IN = 0.32
ROW_GAP_NO_SYNTENY_IN = 0.012
ROW_GAP_SYNTENY_IN = 0.34
ROW_LABEL_TOP_PAD_IN = 0.018
ANNOTATION_LABEL_LANE_GAP_IN = 0.020
ANNOTATION_ROTATION_DEG = 0.0
ORF_CENTER_OFFSET_IN = 0.13
ORF_BODY_HEIGHT_IN = 0.22
ORF_HEIGHT_IN = 0.17
ANNOTATION_LABEL_SIZE = 3.5
ANNOTATION_LABEL_MAX_CHARS = 18
ANNOTATION_LABEL_GAP_IN = 0.030
PLV_NAME_SIZE = 6.1
SUBTITLE_SIZE = 4.15
LENGTH_SIZE = 5.4
LEGEND_SIZE = 5.15
XMAX_PAD_FRAC = 0.055
HYPOTHETICAL = "#ECECEC"
TIR_COLOR = "#252525"
SYNTENY_COLOR = "#8997A2"
TEXT_COLOR = "#27343C"
AXIS_COLOR = "#000000"
FONT_FAMILY = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]

HALLMARK_COLORS = {
    "MCP": "#377FA3",
    "mCP": "#9CB83B",
    "ATPase": "#D76D32",
    "endonuc": "#C94F69",
    "MTase": "#6B8FC2",
    "pPolB": "#269A8A",
    "RVE": "#8E6BB0",
    "Tet": "#B77B5B",
    "Tlr6FP": "#6976B8",
    "YR": "#C08A31",
    "Lipase": "#4E9474",
    "Laminin_G_3": "#A55F91",
    "Peptidase_S74": "#8B9B4A",
    "SF3_Helicase": "#557C9B",
    "VLTF3": "#C25B4D",
}
FUNCTIONAL_COLOR_BY_NAME: dict[str, str] = {}


def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [ACTIVE_FONT],
        "font.size": ANNOTATION_LABEL_SIZE,
        "text.color": TEXT_COLOR,
        "axes.edgecolor": AXIS_COLOR,
        "axes.linewidth": 0.60,
        "xtick.color": AXIS_COLOR,
        "ytick.color": AXIS_COLOR,
        "pdf.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


AVAILABLE_FONTS = {entry.name for entry in fontManager.ttflist}
ACTIVE_FONT = next((name for name in FONT_FAMILY if name in AVAILABLE_FONTS), "DejaVu Sans")
configure_matplotlib()
FONT = FontProperties(family=ACTIVE_FONT)
FONT_BOLD = FontProperties(family=ACTIVE_FONT, weight="bold")
HALLMARK_NORMALIZED = defaultdict(list)
for _hallmark in HALLMARK_COLORS:
    HALLMARK_NORMALIZED[re.sub(r"[^a-z0-9]", "", _hallmark.lower())].append(_hallmark)

logger = logging.getLogger("DeepPLV_plot")


def configure_logging() -> None:
    """Configure concise application logging without third-party INFO noise."""
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        "%Y-%m-%d %H:%M:%S",
    )
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    logging.getLogger("fontTools.subset").setLevel(logging.WARNING)


def hallmark_match(value: str) -> str | None:
    value = str(value or "").strip()
    if value in HALLMARK_COLORS:
        return value
    matches = HALLMARK_NORMALIZED.get(normalize_name(value), [])
    return matches[0] if len(matches) == 1 else None


@dataclass
class Locus:
    name: str
    contig: str
    start: int
    end: int
    length: int
    summary_order: int
    orfs: list[dict]
    tirs: list[tuple[int, int]]


def short_name(value: str, max_chars: int = 24) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    text = re.sub(r"(?i)^(putative|probable|predicted|possible)\s+", "", text)
    text = re.sub(r"(?i)\s+(protein|domain-containing protein)$", "", text)
    text = text.split(";", 1)[0].split(",", 1)[0].strip()
    words = text.split()
    while len(" ".join(words)) > max_chars and len(words) > 1:
        words.pop()
    text = " ".join(words)
    return text[:max_chars - 1] + "…" if len(text) > max_chars else (text or "Unknown")


def bp_label(length: int) -> str:
    return f"{length / 1000:.1f} kb" if length >= 1000 else f"{length:,} bp"


def normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def parse_attrs(source: str) -> dict[str, str]:
    attrs = {}
    for entry in source.split(";"):
        if "=" in entry:
            key, value = entry.split("=", 1)
            attrs[key] = unquote(value)
    return attrs


def _summary_category(name: str) -> str:
    return "candidate" if re.search(r"PLVcand_\d+$", name, flags=re.IGNORECASE) else "main"


def read_summary(directory: Path) -> tuple[str, dict[str, list[dict]]]:
    files = sorted(directory.glob("*.summary.tsv"))
    if len(files) != 1:
        raise ValueError(f"Expected exactly one *.summary.tsv in {directory}; found {len(files)}")
    summary_path = files[0]
    prefix = summary_path.name[:-len(".summary.tsv")]
    with summary_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"plv_name", "contig_id", "start", "end", "plv_length", "has_tir"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Summary is missing required columns: {', '.join(sorted(missing))}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Summary contains no PLV records: {summary_path}")
    seen = set()
    groups = {"main": [], "candidate": []}
    for summary_order, row in enumerate(rows):
        name = row["plv_name"].strip()
        if not name or name in seen:
            raise ValueError(f"Missing or duplicated plv_name in summary: {name!r}")
        seen.add(name)
        try:
            start, end, length = int(row["start"]), int(row["end"]), int(row["plv_length"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid coordinates or length for {name}") from exc
        if start < 1 or end < start or length != end - start + 1:
            raise ValueError(f"Inconsistent coordinates/length for {name}: {start}-{end}, length={length}")
        row["_start"] = start
        row["_end"] = end
        row["_length"] = length
        row["_summary_order"] = summary_order
        row["_category"] = _summary_category(name)
        row["_has_tir"] = str(row.get("has_tir", "")).strip().lower() in {"true", "1", "yes"}
        groups[row["_category"]].append(row)
    return prefix, groups


def _read_gff(path: Path, expected: set[str]) -> tuple[dict[str, list[dict]], dict[str, list[tuple[int, int]]]]:
    orfs: dict[str, list[dict]] = defaultdict(list)
    tirs: dict[str, list[tuple[int, int]]] = defaultdict(list)
    if not path.is_file():
        raise FileNotFoundError(f"Required GFF3 is missing: {path}")
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 9:
                raise ValueError(f"Malformed GFF3 row at {path}:{line_no}")
            feature = parts[2]
            if feature not in {"CDS", "TIR"}:
                continue
            attrs = parse_attrs(parts[8])
            parent = attrs.get("Parent")
            if not parent and feature == "CDS":
                feature_id = attrs.get("ID", "")
                inferred_parent = feature_id.rsplit(".", 1)[0] if "." in feature_id else ""
                if inferred_parent in expected:
                    parent = inferred_parent
            if not parent:
                raise ValueError(f"Missing Parent attribute at {path}:{line_no}")
            if parent not in expected:
                raise ValueError(f"Unknown PLV Parent={parent!r} at {path}:{line_no}")
            try:
                start, end = int(parts[3]), int(parts[4])
            except ValueError as exc:
                raise ValueError(f"Invalid feature coordinates at {path}:{line_no}") from exc
            if start < 1 or end < start:
                raise ValueError(f"Invalid feature interval at {path}:{line_no}")
            if feature == "TIR":
                tirs[parent].append((start, end))
                continue
            orf_id = attrs.get("Orf")
            if not orf_id:
                match = re.search(r"\.((?:orf)\d+)$", attrs.get("ID", ""))
                orf_id = match.group(1) if match else f"orf{len(orfs[parent]) + 1:05d}"
            orfs[parent].append({
                "orf_id": orf_id,
                "start": start,
                "end": end,
                "strand": parts[6],
                "hallmark": attrs.get("hallmark", ""),
                "pfam": attrs.get("Pfam", ""),
                "pgap": attrs.get("PGAP", ""),
                "name": attrs.get("Name", "hypothetical"),
            })
    for parent in expected:
        orfs[parent].sort(key=lambda item: (item["start"], item["end"], item["orf_id"]))
    return orfs, tirs


def read_results(directory: Path):
    prefix, groups = read_summary(directory)
    all_loci: dict[str, Locus] = {}
    for category, category_rows in groups.items():
        if not category_rows:
            continue
        if category == "main":
            gff = directory / f"{prefix}.plv.gff3"
        else:
            gff = directory / "candidate" / f"{prefix}.candPLV.gff3"
        expected = {row["plv_name"] for row in category_rows}
        orfs, tirs = _read_gff(gff, expected)
        for row in category_rows:
            name = row["plv_name"]
            locus_orfs = orfs.get(name, [])
            locus_tirs = sorted(tirs.get(name, []))
            if row["_has_tir"] and len(locus_tirs) != 2:
                raise ValueError(f"{name} is marked has_tir=true but has {len(locus_tirs)} TIR features")
            if not row["_has_tir"] and locus_tirs:
                raise ValueError(f"{name} has TIR features but summary has_tir is false")
            for orf in locus_orfs:
                if not row["_start"] <= orf["start"] <= orf["end"] <= row["_end"]:
                    raise ValueError(f"{name}: CDS at {orf['start']}-{orf['end']} is outside summary coordinates")
                if any(orf["start"] <= tir_end and tir_start <= orf["end"]
                       for tir_start, tir_end in locus_tirs):
                    raise ValueError(f"{name}: CDS at {orf['start']}-{orf['end']} intersects a TIR")
            all_loci[name] = Locus(
                name=name, contig=row["contig_id"], start=row["_start"],
                end=row["_end"], length=row["_length"],
                summary_order=row["_summary_order"],
                orfs=locus_orfs, tirs=locus_tirs)
    main = [all_loci[row["plv_name"]] for row in groups["main"]]
    candidates = [all_loci[row["plv_name"]] for row in groups["candidate"]]
    return prefix, main, candidates


def _annotation_label(orf: dict) -> str:
    if orf.get("hallmark"):
        return str(orf["hallmark"]).strip()
    name = str(orf.get("name") or "").strip()
    if not name or name.lower() in {"hypothetical", "hypothetical protein"}:
        return ""
    return name


def _annotation_source(orf: dict) -> str:
    if orf.get("pfam"):
        return "Pfam"
    if orf.get("pgap"):
        return "PGAP"
    return ""


def build_functional_palette(loci: list[Locus]) -> None:
    """Assign deterministic colors to distinct non-hallmark annotations."""
    global FUNCTIONAL_COLOR_BY_NAME
    names = set()
    for locus in loci:
        for orf in locus.orfs:
            if orf.get("hallmark"):
                continue
            raw = _annotation_label(orf)
            if not raw:
                continue
            display = short_name(raw, ANNOTATION_LABEL_MAX_CHARS)
            if hallmark_match(raw) or hallmark_match(display):
                continue
            if _annotation_source(orf):
                names.add(normalize_name(raw))

    if not names:
        FUNCTIONAL_COLOR_BY_NAME = {}
        return

    reserved = [to_rgb(color) for color in HALLMARK_COLORS.values()]
    candidates = []
    for lightness in (0.52, 0.62, 0.72, 0.82):
        for saturation in (0.42, 0.56, 0.70):
            for hue_step in range(0, 360, 2):
                rgb = colorsys.hls_to_rgb(hue_step / 360.0, lightness, saturation)
                candidates.append(rgb)

    assigned: dict[str, str] = {}
    used = list(reserved)
    for name in sorted(names):
        best_index = max(
            range(len(candidates)),
            key=lambda index: min(
                sum((candidates[index][channel] - color[channel]) ** 2 for channel in range(3))
                for color in used
            ),
        )
        chosen = candidates.pop(best_index)
        used.append(chosen)
        assigned[name] = to_hex(chosen)
    FUNCTIONAL_COLOR_BY_NAME = assigned


def choose_color_and_label(orf: dict):
    raw_label = _annotation_label(orf)
    if not raw_label:
        return "", HYPOTHETICAL

    display_label = short_name(raw_label, ANNOTATION_LABEL_MAX_CHARS)
    canonical = hallmark_match(raw_label) or hallmark_match(display_label)
    if canonical:
        return canonical, HALLMARK_COLORS[canonical]

    if orf.get("hallmark"):
        return display_label, "#596F83"

    source = _annotation_source(orf)
    if source:
        color = FUNCTIONAL_COLOR_BY_NAME.get(normalize_name(raw_label), "#A6A6A6")
        return display_label, color
    return display_label, HYPOTHETICAL

def gene_shape(start: float, end: float, y: float, strand: str,
               height: float, tip: float):
    tip = min(tip, max(0.0, (end - start) * 0.42))
    if strand == "-":
        return [(start, y), (start + tip, y - height / 2),
                (end, y - height / 2), (end, y + height / 2),
                (start + tip, y + height / 2)]
    return [(start, y - height / 2), (end - tip, y - height / 2),
            (end, y), (end - tip, y + height / 2),
            (start, y + height / 2)]


def _subtitle(locus: Locus) -> str:
    contig = locus.contig
    if len(contig) > 34:
        contig = contig[:15] + "…" + contig[-15:]
    return f"{contig}: {locus.start:,}–{locus.end:,} bp"


def left_margin_in(loci: list[Locus]) -> float:
    widest = max((max(text_width_in(locus.name, PLV_NAME_SIZE, True),
                      text_width_in(_subtitle(locus), SUBTITLE_SIZE))
                  for locus in loci), default=1.2)
    return min(2.55, max(1.15, widest + 0.18))


def read_fasta(path: Path, allow_empty: bool = False) -> dict[str, str]:
    records = {}
    current = None
    chunks = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current is not None:
                    if current in records:
                        raise ValueError(f"Duplicated protein FASTA identifier: {current}")
                    records[current] = "".join(chunks)
                current = line[1:].split()[0]
                chunks = []
            elif current is None:
                raise ValueError(f"Sequence encountered before FASTA header in {path}")
            else:
                chunks.append(line)
    if current is not None:
        if current in records:
            raise ValueError(f"Duplicated protein FASTA identifier: {current}")
        records[current] = "".join(chunks)
    if not records and not allow_empty:
        raise ValueError(f"Protein FASTA is empty: {path}")
    return records


def locus_proteins(locus: Locus, proteins: dict[str, str]) -> dict[str, str]:
    result = {}
    for orf in locus.orfs:
        key = f"{locus.name}_{orf['orf_id']}"
        sequence = proteins.get(key, "")
        if sequence:
            result[key] = sequence
    return result


def write_pair_fasta(records: dict[str, str], path: Path) -> None:
    with path.open("w", encoding="ascii") as handle:
        for identifier, sequence in records.items():
            handle.write(f">{identifier}\n")
            for offset in range(0, len(sequence), 80):
                handle.write(sequence[offset:offset + 80] + "\n")


def parse_blast_hits(output: str, min_identity: float, min_coverage: float,
                     max_evalue: float) -> dict[tuple[str, str], dict]:
    hits = {}
    for line in output.splitlines():
        fields = line.split("\t")
        if len(fields) != 11:
            continue
        query, subject = fields[0], fields[1]
        try:
            identity = float(fields[2])
            qstart, qend, sstart, send, qlen, slen = map(int, fields[3:9])
            evalue, bitscore = map(float, fields[9:11])
        except ValueError:
            continue
        qcov = 100.0 * (abs(qend - qstart) + 1) / qlen if qlen else 0.0
        scov = 100.0 * (abs(send - sstart) + 1) / slen if slen else 0.0
        if (identity < min_identity or qcov < min_coverage or scov < min_coverage
                or evalue > max_evalue):
            continue
        hits[(query, subject)] = {
            "identity": identity, "qcov": qcov, "scov": scov,
            "evalue": evalue, "bitscore": bitscore,
        }
    return hits


def _best_hits(hits: dict[tuple[str, str], dict]) -> dict[str, tuple[str, dict]]:
    best = {}
    for (query, subject), data in hits.items():
        rank = (data["bitscore"], data["identity"], min(data["qcov"], data["scov"]), -data["evalue"])
        previous = best.get(query)
        if previous is None or rank > previous[1]["rank"]:
            best[query] = (subject, {**data, "rank": rank})
    return best


def run_blastp_pair(query_records: dict[str, str], subject_records: dict[str, str],
                    evalue: float, min_identity: float, min_coverage: float,
                    threads: int) -> dict[tuple[str, str], dict]:
    if not query_records or not subject_records:
        return {}
    executable = shutil.which("blastp")
    if executable is None:
        raise RuntimeError("BLAST+ blastp is required when --synteny is requested")
    with tempfile.TemporaryDirectory(prefix="deepplv_synteny_") as temp_dir:
        temp = Path(temp_dir)
        query_path, subject_path = temp / "query.faa", temp / "subject.faa"
        write_pair_fasta(query_records, query_path)
        write_pair_fasta(subject_records, subject_path)
        command = [
            executable, "-query", str(query_path), "-subject", str(subject_path),
            "-evalue", str(evalue), "-outfmt",
            "6 qseqid sseqid pident qstart qend sstart send qlen slen evalue bitscore",
            "-max_hsps", "1", "-max_target_seqs", str(max(1, len(subject_records))),
            "-num_threads", str(threads),
        ]
        try:
            completed = subprocess.run(command, check=True, text=True,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or "").strip()
            raise RuntimeError(f"BLASTP failed (exit {exc.returncode}): {detail}") from exc
    return parse_blast_hits(completed.stdout, min_identity, min_coverage, evalue)


def reciprocal_best_hits(first: dict[str, str], second: dict[str, str],
                         evalue: float, min_identity: float, min_coverage: float,
                         threads: int) -> list[dict]:
    forward = run_blastp_pair(first, second, evalue, min_identity, min_coverage, threads)
    reverse = run_blastp_pair(second, first, evalue, min_identity, min_coverage, threads)
    best_forward = _best_hits(forward)
    best_reverse = _best_hits(reverse)
    anchors = []
    for query, (subject, data) in best_forward.items():
        reverse_best = best_reverse.get(subject)
        if reverse_best and reverse_best[0] == query:
            reverse_data = reverse_best[1]
            anchors.append({
                "query": query, "subject": subject,
                "identity": min(data["identity"], reverse_data["identity"]),
                "query_coverage": min(data["qcov"], reverse_data["scov"]),
                "subject_coverage": min(data["scov"], reverse_data["qcov"]),
                "evalue": max(data["evalue"], reverse_data["evalue"]),
                "bitscore": min(data["bitscore"], reverse_data["bitscore"]),
            })
    return anchors


def _best_chain(anchors: list[dict], orientation: int, max_gap: int):
    ordered = sorted(
        anchors,
        key=lambda item: (
            item["query_index"],
            item["subject_index"] if orientation == 1 else -item["subject_index"],
        ),
    )
    if not ordered:
        return []
    paths = []
    scores = []
    for index, anchor in enumerate(ordered):
        best_path = [index]
        best_score = anchor["bitscore"]
        for previous in range(index):
            old = ordered[previous]
            q_gap = anchor["query_index"] - old["query_index"] - 1
            s_gap = (anchor["subject_index"] - old["subject_index"]) * orientation - 1
            if q_gap < 0 or s_gap < 0 or q_gap > max_gap or s_gap > max_gap:
                continue
            candidate_path = paths[previous] + [index]
            candidate_score = scores[previous] + anchor["bitscore"]
            if (len(candidate_path), candidate_score) > (len(best_path), best_score):
                best_path, best_score = candidate_path, candidate_score
        paths.append(best_path)
        scores.append(best_score)
    best_index = max(range(len(paths)), key=lambda i: (len(paths[i]), scores[i], -i))
    return [ordered[index] for index in paths[best_index]]


def find_collinear_blocks(anchors: list[dict], max_gap: int, min_anchors: int) -> list[list[dict]]:
    remaining = list(anchors)
    blocks = []
    while remaining:
        options = []
        for orientation in (1, -1):
            chain = _best_chain(remaining, orientation, max_gap)
            if len(chain) >= min_anchors:
                options.append((chain, sum(item["bitscore"] for item in chain), orientation))
        if not options:
            break
        chain, _, orientation = max(options, key=lambda item: (len(item[0]), item[1], item[2]))
        blocks.append([{**anchor, "orientation": orientation} for anchor in chain])
        selected = {(item["query"], item["subject"]) for item in chain}
        remaining = [item for item in remaining
                     if (item["query"], item["subject"]) not in selected]
    blocks.sort(key=lambda block: min(item["query_index"] for item in block))
    return blocks


def prepare_pair(locus_a: Locus, locus_b: Locus,
                 proteins: dict[str, str], args) -> dict:
    seq_a = locus_proteins(locus_a, proteins)
    seq_b = locus_proteins(locus_b, proteins)
    if not seq_a or not seq_b:
        return {"a": locus_a, "b": locus_b, "anchors": [], "blocks": [],
                "note": "Protein sequences unavailable for one or both loci"}
    hits = reciprocal_best_hits(seq_a, seq_b, args.evalue,
                                args.min_identity, args.min_coverage,
                                args.threads)
    index_a = {f"{locus_a.name}_{orf['orf_id']}": index
               for index, orf in enumerate(locus_a.orfs) if f"{locus_a.name}_{orf['orf_id']}" in seq_a}
    index_b = {f"{locus_b.name}_{orf['orf_id']}": index
               for index, orf in enumerate(locus_b.orfs) if f"{locus_b.name}_{orf['orf_id']}" in seq_b}
    anchors = []
    for hit in hits:
        if hit["query"] in index_a and hit["subject"] in index_b:
            anchors.append({
                **hit, "query_index": index_a[hit["query"]],
                "subject_index": index_b[hit["subject"]],
            })
    blocks = find_collinear_blocks(anchors, args.max_gap, args.min_anchors)
    if blocks:
        note = ""
    elif anchors:
        note = "Reciprocal hits found, but no collinear block met the gap/anchor thresholds"
    else:
        note = "No reciprocal protein hits passed the identity/coverage/E-value filters"
    return {"a": locus_a, "b": locus_b, "anchors": anchors, "blocks": blocks,
            "note": note}


def make_pairs(loci: list[Locus], pairing: str):
    if len(loci) < 2:
        return []
    if pairing == "all":
        return [(loci[i], loci[j]) for i in range(len(loci)) for j in range(i + 1, len(loci))]
    return list(zip(loci[:-1], loci[1:]))


def text_width_in(text: str, size: float, bold: bool = False) -> float:
    if not text:
        return 0.0
    prop = FONT_BOLD if bold else FONT
    return TextPath((0, 0), text, size=size, prop=prop).get_extents().width / 72.0


def layout_labels(locus: Locus, global_max: int, axis_width_in: float):
    axis_max = global_max * (1.0 + XMAX_PAD_FRAC)
    bp_per_in = axis_max / axis_width_in
    lane_rights: list[float] = []
    lane_heights: list[float] = []
    placed = []
    for orf in locus.orfs:
        label, _ = choose_color_and_label(orf)
        if not label:
            continue
        label = short_name(label, ANNOTATION_LABEL_MAX_CHARS)
        left = orf["start"] - locus.start
        right = orf["end"] - locus.start + 1
        center = (left + right) / 2.0
        label_width_in = text_width_in(label, ANNOTATION_LABEL_SIZE)
        label_height_in = max(0.0, TextPath((0, 0), label, size=ANNOTATION_LABEL_SIZE, prop=FONT).get_extents().height / 72.0)
        interval_width_bp = (label_width_in + ANNOTATION_LABEL_GAP_IN) * bp_per_in
        start_bp = center - interval_width_bp / 2.0
        end_bp = center + interval_width_bp / 2.0
        lane = next((i for i, last_right in enumerate(lane_rights) if start_bp >= last_right), len(lane_rights))
        if lane == len(lane_rights):
            lane_rights.append(end_bp)
            lane_heights.append(label_height_in)
        else:
            lane_rights[lane] = end_bp
            lane_heights[lane] = max(lane_heights[lane], label_height_in)
        placed.append((center, lane, label))

    offsets = []
    cumulative = 0.0
    for height in lane_heights:
        offsets.append(cumulative)
        cumulative += height + ANNOTATION_LABEL_LANE_GAP_IN
    label_area = (ROW_LABEL_TOP_PAD_IN + cumulative) if placed else 0.025
    return [(center, offsets[lane], label) for center, lane, label in placed], label_area


def draw_scale_and_legend(ax, axis_width_in: float) -> None:
    axis_max = ax.get_xlim()[1]
    bp_per_in = axis_max / axis_width_in
    scale = next(
        value for value in (10000, 5000, 2000, 1000, 500, 200, 100)
        if value <= axis_max * 0.20
    )
    y = 0.22
    ax.plot([0, scale], [y, y], lw=0.75, color=TIR_COLOR, clip_on=False)
    ax.plot([0, 0], [y - 0.042, y + 0.042], lw=0.75, color=TIR_COLOR, clip_on=False)
    ax.plot([scale, scale], [y - 0.042, y + 0.042], lw=0.75, color=TIR_COLOR, clip_on=False)

    cursor = scale + 0.08 * bp_per_in
    scale_label = bp_label(scale)
    ax.text(cursor, y, scale_label, ha="left", va="center", fontsize=5.0, color=TIR_COLOR, clip_on=False)
    cursor += (text_width_in(scale_label, 5.0) + 0.11) * bp_per_in

    swatch_w = 0.09 * bp_per_in
    swatch_h = 0.060
    ax.add_patch(patches.Rectangle(
        (cursor, y - swatch_h / 2), swatch_w, swatch_h,
        facecolor=HYPOTHETICAL, edgecolor="#58616C", linewidth=0.35,
        clip_on=False, zorder=8,
    ))
    cursor += swatch_w + 0.040 * bp_per_in
    hypothetical_label = "Hypothetical protein"
    ax.text(cursor, y, hypothetical_label, fontsize=LEGEND_SIZE, va="center", ha="left",
            color=TEXT_COLOR, clip_on=False)
    cursor += (text_width_in(hypothetical_label, LEGEND_SIZE) + 0.12) * bp_per_in

    arrow_len = 0.16 * bp_per_in
    arrow_tip_gap = 0.008 * bp_per_in
    ax.add_patch(patches.FancyArrowPatch(
        (cursor, y), (cursor + arrow_len, y), arrowstyle="-|>",
        mutation_scale=6.2, linewidth=1.0, color=TIR_COLOR, clip_on=False, zorder=9,
    ))
    right_start = cursor + 2 * arrow_len + arrow_tip_gap
    ax.add_patch(patches.FancyArrowPatch(
        (right_start, y), (cursor + arrow_len + arrow_tip_gap, y), arrowstyle="-|>",
        mutation_scale=6.2, linewidth=1.0, color=TIR_COLOR, clip_on=False, zorder=9,
    ))
    cursor = right_start + 0.040 * bp_per_in
    ax.text(cursor, y, "TIR", fontsize=LEGEND_SIZE, va="center", ha="left",
            color=TEXT_COLOR, clip_on=False)


def build_synteny_pairs(loci: list[Locus], proteins: dict[str, str], args) -> list[dict]:
    pairs = []
    for locus_a, locus_b in make_pairs(loci, args.pairing):
        pair = prepare_pair(locus_a, locus_b, proteins, args)
        details = f" | {pair['note']}" if pair.get("note") else ""
        logger.info(
            "Synteny | %s vs %s | RBH=%d | blocks=%d%s",
            locus_a.name, locus_b.name, len(pair["anchors"]),
            len(pair["blocks"]), details,
        )
        pairs.append(pair)
    return pairs


def read_synteny_selection(path: Path, available_loci: list[Locus]) -> list[Locus]:
    if path.suffix.lower() != ".txt":
        raise ValueError("The -s/--synteny option requires a .txt file; please specify a .txt file.")
    if not path.is_file():
        raise FileNotFoundError(f"Synteny selection file does not exist: {path}")
    lines = [
        line.strip() for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    by_name = {locus.name: locus for locus in available_loci}
    if not lines:
        selected = sorted(available_loci, key=lambda locus: locus.summary_order)
    else:
        if len(lines) != len(set(lines)):
            raise ValueError("The synteny selection file contains duplicated PLV IDs.")
        unknown = [name for name in lines if name not in by_name]
        if unknown:
            raise ValueError("Unknown PLV ID(s) in synteny selection file: " + ", ".join(unknown))
        selected = [by_name[name] for name in lines]
    if len(selected) < 2:
        raise ValueError("At least two PLV IDs are required for synteny analysis.")
    return selected


def _orf_body_interval(orf: dict, locus: Locus) -> tuple[float, float]:
    a = orf["start"] - locus.start
    b = orf["end"] - locus.start + 1
    tip = max(35.0, min(280.0, (b - a) * 0.30))
    tip = min(tip, max(0.0, (b - a) * 0.42))
    if orf["strand"] == "-":
        return a + tip, b
    return a, b - tip


def draw_synteny_links(ax, pairs: list[dict], y_positions: dict[str, float]) -> None:
    for pair in pairs:
        locus_a, locus_b = pair["a"], pair["b"]
        if not pair["blocks"]:
            continue
        y_a, y_b = y_positions[locus_a.name], y_positions[locus_b.name]
        if y_a < y_b:
            top_locus, bottom_locus = locus_a, locus_b
            top_index_key, bottom_index_key = "query_index", "subject_index"
            upper, lower = y_a + ORF_HEIGHT_IN / 2, y_b - ORF_HEIGHT_IN / 2
        else:
            top_locus, bottom_locus = locus_b, locus_a
            top_index_key, bottom_index_key = "subject_index", "query_index"
            upper, lower = y_b + ORF_HEIGHT_IN / 2, y_a - ORF_HEIGHT_IN / 2
        mid_y = (upper + lower) / 2.0
        for block in pair["blocks"]:
            for anchor in block:
                top_orf = top_locus.orfs[anchor[top_index_key]]
                bottom_orf = bottom_locus.orfs[anchor[bottom_index_key]]
                a0, a1 = _orf_body_interval(top_orf, top_locus)
                b0, b1 = _orf_body_interval(bottom_orf, bottom_locus)
                if anchor.get("orientation", 1) < 0:
                    b0, b1 = b1, b0
                vertices = [
                    (a0, upper), (a0, mid_y), (b0, mid_y), (b0, lower),
                    (b1, lower), (b1, mid_y), (a1, mid_y), (a1, upper),
                    (a0, upper),
                ]
                codes = [
                    MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                    MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
                    MplPath.CLOSEPOLY,
                ]
                ax.add_patch(patches.PathPatch(
                    MplPath(vertices, codes), facecolor=SYNTENY_COLOR,
                    edgecolor=SYNTENY_COLOR, linewidth=0.18, alpha=0.27, zorder=1,
                ))

def draw_architecture_figure(main: list[Locus], candidates: list[Locus],
                             synteny_pairs: list[dict] | None = None,
                             with_synteny: bool = False):
    loci = sorted(main + candidates, key=lambda locus: locus.summary_order)
    if not loci:
        raise ValueError("No main or candidate PLVs are available for plotting")

    global_max = max(1000, *(locus.length for locus in loci))
    axis_max = global_max * (1.0 + XMAX_PAD_FRAC)
    left = left_margin_in(loci)
    axis_width = FIGURE_WIDTH_IN - left - RIGHT_MARGIN_IN
    if axis_width < 3.4:
        raise ValueError("Figure labels leave insufficient space for the ORF architecture axis")

    row_gap = ROW_GAP_SYNTENY_IN if with_synteny else ROW_GAP_NO_SYNTENY_IN
    prepared = []
    y_positions: dict[str, float] = {}
    row_top = TOP_SPACE_IN
    for locus in loci:
        labels, label_area = layout_labels(locus, global_max, axis_width)
        y = row_top + label_area + ORF_CENTER_OFFSET_IN
        row_height = label_area + ORF_CENTER_OFFSET_IN + ORF_BODY_HEIGHT_IN + row_gap
        prepared.append({"locus": locus, "labels": labels, "y": y})
        y_positions[locus.name] = y
        row_top += row_height

    plot_height = row_top + BOTTOM_SPACE_IN
    page_height = PAGE_TOP_MARGIN_IN + plot_height + PAGE_BOTTOM_MARGIN_IN
    fig = plt.figure(figsize=(FIGURE_WIDTH_IN, page_height), facecolor="white")
    ax = fig.add_axes([left / FIGURE_WIDTH_IN, PAGE_BOTTOM_MARGIN_IN / page_height,
                       axis_width / FIGURE_WIDTH_IN, plot_height / page_height])
    ax.set_xlim(0, axis_max)
    ax.set_ylim(plot_height, 0)
    ax.axis("off")
    draw_scale_and_legend(ax, axis_width)

    if with_synteny and synteny_pairs:
        draw_synteny_links(ax, synteny_pairs, y_positions)

    for item in prepared:
        locus = item["locus"]
        y = item["y"]
        size = locus.length
        ax.plot([0, size], [y, y], color="#59636D", lw=0.55, zorder=2)
        for index, (start, end) in enumerate(locus.tirs):
            a, b = start - locus.start, end - locus.start + 1
            ax.plot([a, b], [y, y], color=TIR_COLOR, lw=1.8, zorder=6)
            tip = b if index == 0 else a
            ax.plot(tip, y, marker=">" if index == 0 else "<", color=TIR_COLOR,
                    markersize=5.0, linestyle="None", zorder=7)
        for orf in locus.orfs:
            a, b = orf["start"] - locus.start, orf["end"] - locus.start + 1
            _, color = choose_color_and_label(orf)
            tip = max(35.0, min(280.0, (b - a) * 0.30))
            ax.add_patch(patches.Polygon(
                gene_shape(a, b, y, orf["strand"], ORF_HEIGHT_IN, tip),
                closed=True, facecolor=color, edgecolor="#58616C",
                linewidth=0.30, zorder=4,
            ))
        for center, lane_offset, label in item["labels"]:
            text_y = y - ORF_HEIGHT_IN / 2 - 0.030 - lane_offset
            line_top = y - ORF_HEIGHT_IN / 2 - 0.004
            line_bottom = text_y + 0.012
            if line_bottom < line_top:
                ax.plot([center, center], [line_top, line_bottom], color="#6E7881", lw=0.28, zorder=7, clip_on=False)
            ax.text(center, text_y, label, fontsize=ANNOTATION_LABEL_SIZE,
                    rotation=ANNOTATION_ROTATION_DEG, rotation_mode="anchor",
                    ha="center", va="bottom", color=TEXT_COLOR,
                    clip_on=False, zorder=8)
        name_x = -global_max * 0.012
        ax.text(name_x, y - 0.025, locus.name, fontsize=PLV_NAME_SIZE,
                weight="bold", ha="right", va="center", color="#202833",
                clip_on=False, zorder=8)
        ax.text(name_x, y + 0.065, _subtitle(locus), fontsize=SUBTITLE_SIZE,
                alpha=0.70, ha="right", va="center", color="#48515A",
                clip_on=False, zorder=8)
        ax.text(size + global_max * 0.012, y, bp_label(size), fontsize=LENGTH_SIZE,
                weight="bold", ha="left", va="center", color=TEXT_COLOR,
                clip_on=False, zorder=8)
    return fig


def save_single_page_pdf(fig, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(output, format="pdf", bbox_inches=None, metadata={
            "Title": output.stem,
            "Creator": "DeepPLV_plot.py",
        })
    finally:
        plt.close(fig)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(add_help=False, usage=USAGE_TEXT)
    parser.add_argument("directory", nargs="?", type=Path,
                        help="DeepPLV output directory containing summary and GFF3 files")
    parser.add_argument("-p", "--prefix")
    parser.add_argument("-o", "--outdir", "--output", type=Path, dest="outdir")
    parser.add_argument(
        "-s", "--synteny", nargs="?", type=Path,
        const=Path("__MISSING_SYNTENY_FILE__"), default=None,
        metavar="FILE", help="Text file specifying PLVs for macro-synteny analysis",
    )
    parser.add_argument("-e", "--evalue", type=float, default=None)
    parser.add_argument("--min-identity", type=float, default=None)
    parser.add_argument("--min-coverage", type=float, default=None)
    parser.add_argument("--max-gap", type=int, default=None)
    parser.add_argument("--min-anchors", type=int, default=None)
    parser.add_argument("--pairing", choices=("adjacent", "all"), default=None)
    parser.add_argument("-t", "--threads", type=int, default=None)
    parser.add_argument("-h", "--help", action="store_true")
    args = parser.parse_args(argv)
    if args.help:
        print(HELP_TEXT, end="")
        raise SystemExit(0)
    if args.directory is None:
        parser.error("DeepPLV output directory is required")
    if args.synteny is not None:
        if args.synteny == Path("__MISSING_SYNTENY_FILE__") or args.synteny.suffix.lower() != ".txt":
            parser.error("The -s/--synteny option requires a .txt file; please specify a .txt file.")
        if not args.synteny.expanduser().is_file():
            parser.error(f"Synteny selection file does not exist: {args.synteny}")
    tuning_names = ("evalue", "min_identity", "min_coverage", "max_gap",
                    "min_anchors", "pairing", "threads")
    tuning_requested = any(getattr(args, name) is not None for name in tuning_names)
    if tuning_requested and args.synteny is None:
        parser.error("Synteny thresholds require -s/--synteny FILE")
    args.evalue = 1e-5 if args.evalue is None else args.evalue
    args.min_identity = 30.0 if args.min_identity is None else args.min_identity
    args.min_coverage = 50.0 if args.min_coverage is None else args.min_coverage
    args.max_gap = 5 if args.max_gap is None else args.max_gap
    args.min_anchors = 2 if args.min_anchors is None else args.min_anchors
    args.pairing = args.pairing or "adjacent"
    args.threads = 1 if args.threads is None else args.threads

    if args.evalue <= 0:
        parser.error("--evalue must be positive")
    if not 0 <= args.min_identity <= 100:
        parser.error("--min-identity must be between 0 and 100")
    if not 0 < args.min_coverage <= 100:
        parser.error("--min-coverage must be greater than 0 and at most 100")
    if args.max_gap < 0:
        parser.error("--max-gap must be nonnegative")
    if args.min_anchors < 2:
        parser.error("--min-anchors must be at least 2")
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    return args


def main(argv=None):
    configure_logging()
    args = parse_args(argv)
    directory = args.directory.expanduser().resolve()
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    logger.info("DeepPLV_plot started | input=%s", directory)
    detected_prefix, main_loci, candidate_loci = read_results(directory)
    logger.info(
        "Results loaded | prefix=%s | main=%d | candidate=%d",
        detected_prefix, len(main_loci), len(candidate_loci),
    )
    build_functional_palette(main_loci + candidate_loci)
    all_loci = sorted(main_loci + candidate_loci, key=lambda locus: locus.summary_order)
    synteny_loci = (
        read_synteny_selection(args.synteny.expanduser().resolve(), all_loci)
        if args.synteny is not None else None
    )
    output_prefix = args.prefix or detected_prefix
    if not output_prefix or any(char in output_prefix for char in "/\\\n\t "):
        raise ValueError("Invalid --prefix; use a single identifier without spaces or slashes")
    output_dir = args.outdir.expanduser().resolve() if args.outdir else directory
    output_pdf_override = None
    if output_dir.suffix.lower() == ".pdf":
        output_pdf_override = output_dir
        output_dir = output_dir.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    orf_pdf = output_pdf_override or (output_dir / f"{output_prefix}.orf.pdf")

    if not (main_loci or candidate_loci):
        raise ValueError("No main or candidate PLVs are available for plotting")

    # Always produce the compact ORF-only PDF first. It contains one tall page,
    # regardless of the number of retained loci.
    orf_figure = draw_architecture_figure(main_loci, candidate_loci, with_synteny=False)
    save_single_page_pdf(orf_figure, orf_pdf)
    logger.info("ORF plot written | file=%s", orf_pdf)

    if synteny_loci is not None:
        logger.info(
            "Synteny settings | selected=%d | pairing=%s | E-value=%g | identity>=%.1f%% "
            "| coverage>=%.1f%% | max_gap=%d | min_anchors=%d | threads=%d",
            len(synteny_loci), args.pairing, args.evalue, args.min_identity, args.min_coverage,
            args.max_gap, args.min_anchors, args.threads,
        )
        selected_names = {locus.name for locus in synteny_loci}
        selected_main = any(locus.name in selected_names for locus in main_loci)
        selected_candidates = any(locus.name in selected_names for locus in candidate_loci)
        proteins: dict[str, str] = {}
        if selected_main:
            protein_path = directory / f"{detected_prefix}.plv.pep"
            if not protein_path.is_file():
                raise FileNotFoundError(f"Main PLV protein FASTA is required for synteny: {protein_path}")
            proteins.update(read_fasta(protein_path, allow_empty=True))
        if selected_candidates:
            protein_path = directory / "candidate" / f"{detected_prefix}.candPLV.pep"
            if not protein_path.is_file():
                raise FileNotFoundError(f"Candidate PLV protein FASTA is required for synteny: {protein_path}")
            proteins.update(read_fasta(protein_path, allow_empty=True))

        pairs = build_synteny_pairs(synteny_loci, proteins, args)
        selected_names = {locus.name for locus in synteny_loci}
        synteny_main = [locus for locus in main_loci if locus.name in selected_names]
        synteny_candidates = [locus for locus in candidate_loci if locus.name in selected_names]
        synteny_figure = draw_architecture_figure(
            synteny_main, synteny_candidates, synteny_pairs=pairs, with_synteny=True)
        if not any(pair["blocks"] for pair in pairs):
            note = "No collinear synteny blocks passed the BLASTP filters"
        else:
            note = ""
        if note:
            # Keep the requested PDF but make the absence of anchor links explicit.
            ax = synteny_figure.axes[0]
            ax.text(0.5, 0.985, note, transform=ax.transAxes,
                    ha="center", va="top", fontsize=5.0, color="#6A737B")
        synteny_stem = orf_pdf.stem[:-4] if orf_pdf.stem.endswith(".orf") else orf_pdf.stem
        synteny_pdf = output_dir / f"{synteny_stem}.synteny.pdf"
        save_single_page_pdf(synteny_figure, synteny_pdf)
        logger.info("Synteny plot written | file=%s", synteny_pdf)
    logger.info("DeepPLV_plot completed")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        configure_logging()
        logger.error(str(exc))
        raise SystemExit(2)
