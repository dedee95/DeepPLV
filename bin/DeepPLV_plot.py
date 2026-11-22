#!/usr/bin/env python3
"""Wide-page, compact-row ORF architecture PDFs for DeepPLV results."""
from __future__ import annotations

import argparse
import csv
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

PAGE_WIDTH = 24.0      # Custom wide PDF, in inches
MIN_PAGE_HEIGHT = 3.8  # Minimum PDF page height in inches
MAX_PAGE_HEIGHT = None # Set to a number (inches) to re-enable pagination; None = unlimited
PLV_NAME_SIZE = 10.2
CONTIG_NAME_SIZE = 7.6
LENGTH_SIZE = 8.8
LABEL_SIZE = 7.2
MAX_LABEL_LANES = 2
SCALE_BAR = 5000
HYPOTHETICAL = '#ececec'
TIR_COLOR = '#252525'
HALLMARK_COLORS = {
    'MCP': '#4A91BC', 'mCP': '#A8CA38', 'ATPase': '#E96B2C',
    'pPolB': '#349F8F', 'RVE': '#986BB5', 'YR': '#CC8D45',
    'endonuc': '#DC5A79', 'MTase': '#638FC6', 'Tet': '#AD6B60',
    'Tlr6FP': '#6F70C8',
}

# Page/layout controls (inches for page geometry; y-units follow the same scale).
TOP_SPACE = .58
BOTTOM_SPACE = .20
PAGE_TOP_MARGIN = .22
PAGE_BOTTOM_MARGIN = .22
RIGHT_MARGIN_IN = .85
BASE_ROW_HEIGHT = .50
LABEL_LANE_STEP = .17
LABEL_OFFSET = .18
ROW_GAP = .04          # EDIT THIS: 0.00 very tight, 0.10 looser (inches)
NAME_CONTIG_DY = .15  # distance from PLV centerline to contig name (inches)
ORF_HEIGHT = .20
XMAX_PAD_FRAC = .06    # extra right-side plotting space beyond max PLV length

FONT = FontProperties(family='DejaVu Sans')
FONT_BOLD = FontProperties(family='DejaVu Sans', weight='bold')


def short_name(value: str, max_chars: int = 22) -> str:
    text = re.sub(r'\s+', ' ', str(value or '')).strip()
    text = re.sub(r'(?i)^(putative|probable|predicted|possible)\s+', '', text)
    text = re.sub(r'(?i)\s+(protein|domain-containing protein)$', '', text)
    text = text.split(';', 1)[0].split(',', 1)[0].strip()
    words = text.split()
    while len(' '.join(words)) > max_chars and len(words) > 1:
        words.pop()
    text = ' '.join(words)
    return (text[:max_chars - 1] + '…') if len(text) > max_chars else (text or 'Unknown')


def bp_label(n: int) -> str:
    return f'{n / 1000:.1f} kb' if n >= 1000 else f'{n:,} bp'


def parse_attrs(source: str) -> dict[str, str]:
    attrs = {}
    for entry in source.split(';'):
        if '=' in entry:
            key, value = entry.split('=', 1)
            attrs[key] = unquote(value)
    return attrs


def read_results(directory: Path):
    summaries = list(directory.glob('*.summary.tsv'))
    if len(summaries) != 1:
        raise ValueError(f'Expected exactly one *.summary.tsv in {directory}')
    prefix = summaries[0].name[:-len('.summary.tsv')]
    with summaries[0].open(newline='', encoding='utf-8') as fh:
        loci = list(csv.DictReader(fh, delimiter='\t'))
    orfs = defaultdict(list)
    tirs = defaultdict(list)
    paths = (directory / f'{prefix}.plv.gff3',
             directory / 'candidate' / f'{prefix}.candPLV.gff3')
    for path in paths:
        if not path.is_file():
            if path == paths[0]:
                raise FileNotFoundError(path)
            continue
        with path.open(encoding='utf-8') as fh:
            for line in fh:
                if not line.strip() or line.startswith('#'):
                    continue
                parts = line.rstrip('\n').split('\t')
                if len(parts) != 9 or parts[2] not in ('CDS', 'TIR'):
                    continue
                attrs = parse_attrs(parts[8])
                parent = attrs.get('Parent')
                if not parent:
                    continue
                start, end = int(parts[3]), int(parts[4])
                if parts[2] == 'TIR':
                    tirs[parent].append((start, end))
                else:
                    orfs[parent].append(dict(
                        start=start, end=end, strand=parts[6],
                        hallmark=attrs.get('hallmark'), pfam=attrs.get('Pfam'),
                        pgap=attrs.get('PGAP'), name=attrs.get('Name', 'hypothetical')))
    for locus in loci:
        name = locus['plv_name']
        arms = sorted(tirs[name])
        if locus.get('has_tir', '').lower() == 'true' and len(arms) != 2:
            raise ValueError(f'{name} should have exactly two TIR arms')
        for orf in orfs[name]:
            if any(orf['start'] <= end and start <= orf['end'] for start, end in arms):
                raise ValueError(f'{name}: CDS at {orf["start"]}-{orf["end"]} intersects TIR')
    return loci, orfs, tirs


def choose_color_and_label(orf: dict, palette: dict[str, str]):
    if orf.get('hallmark'):
        name = orf['hallmark']
        return name, HALLMARK_COLORS.get(name, '#7384A2')
    if orf.get('pfam') or orf.get('pgap'):
        name = short_name(orf.get('name', 'Unknown'))
        return name, palette[name]
    return '', HYPOTHETICAL


def gene_shape(a: float, b: float, y: float, strand: str, height: float, tip: float):
    tip = min(tip, max(0, (b - a) * .42))
    if strand == '-':
        return [(a, y), (a + tip, y - height / 2), (b, y - height / 2),
                (b, y + height / 2), (a + tip, y + height / 2)]
    return [(a, y - height / 2), (b - tip, y - height / 2), (b, y),
            (b - tip, y + height / 2), (a, y + height / 2)]


@lru_cache(maxsize=2048)
def text_width_in(text: str, size: float, bold: bool = False) -> float:
    # Use actual font outlines to estimate horizontal collisions, not character counts.
    if not text:
        return 0.0
    font = FONT_BOLD if bold else FONT
    return TextPath((0, 0), text, size=size, prop=font).get_extents().width / 72


def merge_consecutive_labels(locus: dict, orfs: list[dict], palette: dict[str, str]):
    """One annotation centered over each *consecutive* run of identical ORFs.

    Unannotated ORFs interrupt a run: genes on both sides of an unrelated
    intervening ORF must not be represented as one shared annotation.
    """
    left, end = int(locus['start']), int(locus['end'])
    runs = []
    for orf in sorted(orfs, key=lambda o: (o['start'], o['end'])):
        if not left <= orf['start'] <= orf['end'] <= end:
            continue
        label, _ = choose_color_and_label(orf, palette)
        if not label:
            # A hypothetical ORF breaks the preceding run.
            if runs:
                runs[-1]['closed'] = True
            continue
        if runs and not runs[-1]['closed'] and runs[-1]['label'] == label:
            runs[-1]['end'] = orf['end'] - left + 1
        else:
            runs.append(dict(start=orf['start'] - left,
                             end=orf['end'] - left + 1,
                             label=label, closed=False))
    for item in runs:
        item['center'] = (item['start'] + item['end']) / 2
        del item['closed']
    return runs


def layout_labels(locus: dict, orfs: list[dict], global_max: int,
                  palette: dict[str, str], axis_width_in: float):
    axis_max = global_max * (1.0 + XMAX_PAD_FRAC)
    bp_per_in = axis_max / axis_width_in
    margin = bp_per_in * .06
    lane_rights = [-float('inf')] * MAX_LABEL_LANES
    placed = []
    used_lanes = 0
    for run in merge_consecutive_labels(locus, orfs, palette):
        width = max(text_width_in(run['label'], LABEL_SIZE) + .08, .20) * bp_per_in
        half = width / 2
        preferred = min(max(run['center'], half + margin), axis_max - half - margin)

        candidates = []
        for lane, last_right in enumerate(lane_rights):
            shifted = max(preferred, last_right + margin + half)
            if shifted + half + margin <= axis_max:
                candidates.append((abs(shifted - preferred), lane, shifted))
        if candidates:
            _, lane, center = min(candidates, key=lambda x: (x[0], x[1]))
        else:
            # Fall back to the lane that yields the smallest overflow and clamp inside the axis.
            overflow = []
            for lane, last_right in enumerate(lane_rights):
                shifted = max(preferred, last_right + margin + half)
                overflow_amt = max(0.0, shifted + half + margin - axis_max)
                overflow.append((overflow_amt, abs(shifted - preferred), lane, shifted))
            _, _, lane, center = min(overflow, key=lambda x: (x[0], x[1], x[2]))
            center = min(max(center, half + margin), axis_max - half - margin)

        lane_rights[lane] = center + half
        used_lanes = max(used_lanes, lane + 1)
        placed.append((run['center'], center, lane, run['label']))
    return placed, max(1, used_lanes)


def left_margin_in(loci: list[dict]) -> float:
    widest = max((max(text_width_in(row['plv_name'], PLV_NAME_SIZE, True),
                      text_width_in(row.get('contig_id', ''), CONTIG_NAME_SIZE))
                  for row in loci), default=1.6)
    return min(4.4, max(2.20, widest + .40))


def draw_scale_and_legend(ax, global_max: int, axis_width_in: float):
    """Place the scale bar and compact legend using fixed physical spacing."""
    axis_max = global_max * (1.0 + XMAX_PAD_FRAC)
    bp_per_in = axis_max / axis_width_in
    def at(inches: float) -> float:
        return inches * bp_per_in

    scale = SCALE_BAR if global_max >= 10000 else (2000 if global_max >= 5000 else 1000)
    y = .30
    ax.plot([0, scale], [y, y], lw=1.05, color=TIR_COLOR, clip_on=False)
    ax.plot([0, 0], [y - .06, y + .06], lw=1.05, color=TIR_COLOR, clip_on=False)
    ax.plot([scale, scale], [y - .06, y + .06], lw=1.05, color=TIR_COLOR, clip_on=False)
    ax.text(scale / 2, .18, bp_label(scale), ha='center', va='bottom',
            fontsize=9, color=TIR_COLOR, clip_on=False)

    start_x = scale + at(.38)
    box_w = at(.16)
    box_h = .12
    ax.add_patch(patches.Rectangle((start_x, y - box_h / 2), box_w, box_h,
                                   facecolor=HYPOTHETICAL, edgecolor='#58616c',
                                   lw=.45, zorder=8, clip_on=False))
    ax.text(start_x + box_w + at(.10), y, 'Hypothetical protein',
            ha='left', va='center', fontsize=8.0, color='#252a30', clip_on=False)

    tir_x = start_x + at(1.52)
    tir_len = at(.30)
    ax.plot([tir_x, tir_x + tir_len], [y, y], color=TIR_COLOR, lw=2.05,
            zorder=8, clip_on=False)
    ax.plot(tir_x + tir_len, y, marker='>', color=TIR_COLOR, markersize=6.5,
            linestyle='None', zorder=9, clip_on=False)
    ax.text(tir_x + tir_len + at(.10), y, 'TIR',
            ha='left', va='center', fontsize=8.0, color='#252a30', clip_on=False)


def architecture_pdf(loci, orfs_by_name, tirs_by_name, output: Path, row_gap: float = ROW_GAP):
    if row_gap < 0:
        raise ValueError("Row gap must be nonnegative")
    if not loci:
        with PdfPages(output) as pdf:
            fig, ax = plt.subplots(figsize=(PAGE_WIDTH, MIN_PAGE_HEIGHT))
            ax.text(.5, .5, 'No retained PLVs', ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')
            pdf.savefig(fig)
            plt.close(fig)
        return

    global_max = max(1000, *(int(row['plv_length']) for row in loci))
    axis_max = global_max * (1.0 + XMAX_PAD_FRAC)
    named = {
        short_name(orf['name'])
        for row in loci for orf in orfs_by_name[row['plv_name']]
        if int(row['start']) <= orf['start'] <= orf['end'] <= int(row['end'])
        and not orf.get('hallmark') and (orf.get('pfam') or orf.get('pgap'))
    }
    cmap = plt.get_cmap('tab20b')
    palette = {name: cmap(i % cmap.N) for i, name in enumerate(sorted(named))}
    plot_left = left_margin_in(loci)
    axis_width_in = PAGE_WIDTH - plot_left - RIGHT_MARGIN_IN
    if axis_width_in <= 4.5:
        raise ValueError('Figure width is too narrow for locus labels')

    prepared = []
    for row in loci:
        labels, lanes = layout_labels(row, orfs_by_name[row['plv_name']],
                                      global_max, palette, axis_width_in)
        row_h = BASE_ROW_HEIGHT + LABEL_LANE_STEP * max(0, lanes - 1) + row_gap
        prepared.append((row, labels, lanes, row_h))

    if MAX_PAGE_HEIGHT is None:
        pages = [prepared]
    else:
        if MAX_PAGE_HEIGHT <= PAGE_TOP_MARGIN + PAGE_BOTTOM_MARGIN + TOP_SPACE + BOTTOM_SPACE:
            raise ValueError('MAX_PAGE_HEIGHT is too small for the fixed plot margins')
        available_height = MAX_PAGE_HEIGHT - PAGE_TOP_MARGIN - PAGE_BOTTOM_MARGIN - TOP_SPACE - BOTTOM_SPACE
        pages = []
        current, used = [], 0.0
        for item in prepared:
            item_h = item[3]
            if current and (used + item_h > available_height):
                pages.append(current)
                current, used = [], 0.0
            current.append(item)
            used += item_h
        if current:
            pages.append(current)

    with PdfPages(output) as pdf:
        for page in pages:
            plot_height_in = TOP_SPACE + sum(item[3] for item in page) + BOTTOM_SPACE
            page_height = max(MIN_PAGE_HEIGHT, PAGE_TOP_MARGIN + plot_height_in + PAGE_BOTTOM_MARGIN)
            fig = plt.figure(figsize=(PAGE_WIDTH, page_height), facecolor='white')
            ax = fig.add_axes([plot_left / PAGE_WIDTH, PAGE_BOTTOM_MARGIN / page_height,
                               axis_width_in / PAGE_WIDTH, plot_height_in / page_height])
            ax.set_xlim(0, axis_max)
            ax.set_ylim(plot_height_in, 0)
            ax.axis('off')

            draw_scale_and_legend(ax, global_max, axis_width_in)

            row_top = TOP_SPACE
            for row, labels, lanes, row_h in page:
                left, end = int(row['start']), int(row['end'])
                size = end - left + 1
                y = row_top + .29 + LABEL_LANE_STEP * max(0, lanes - 1)
                ax.plot([0, size], [y, y], color='#59636d', lw=.87, zorder=1)
                for j, (s, e) in enumerate(sorted(tirs_by_name[row['plv_name']])):
                    a, b = s - left, e - left + 1
                    ax.plot([a, b], [y, y], color=TIR_COLOR, lw=2.25, zorder=6)
                    tip = b if j == 0 else a
                    ax.plot(tip, y, marker='>' if j == 0 else '<', color=TIR_COLOR,
                            markersize=7.6, linestyle='None', zorder=7)
                for orf in sorted(orfs_by_name[row['plv_name']],
                                  key=lambda item: (item['start'], item['end'])):
                    if not left <= orf['start'] <= orf['end'] <= end:
                        continue
                    a, b = orf['start'] - left, orf['end'] - left + 1
                    _, color = choose_color_and_label(orf, palette)
                    tip = max(80., min(350., (b - a) * .30))
                    ax.add_patch(patches.Polygon(gene_shape(a, b, y, orf['strand'], ORF_HEIGHT, tip),
                                                 facecolor=color, edgecolor='#58616c',
                                                 lw=.45, zorder=4))
                for anchor, text_x, lane, label in labels:
                    text_y = y - LABEL_OFFSET - LABEL_LANE_STEP * lane
                    ax.plot([anchor, text_x], [y - ORF_HEIGHT / 2 - .02, text_y + .04],
                            lw=.5, color='#858585', zorder=5)
                    ax.text(text_x, text_y, label, fontsize=LABEL_SIZE, ha='center',
                            va='bottom', color='#252a30', clip_on=False, zorder=8)
                name_x = -global_max * .014
                ax.text(name_x, y - .020, row['plv_name'], fontsize=PLV_NAME_SIZE,
                        weight='bold', ha='right', va='center', color='#202833',
                        clip_on=False, zorder=8)
                ax.text(name_x, y + NAME_CONTIG_DY, row.get('contig_id', ''),
                        fontsize=CONTIG_NAME_SIZE, alpha=.60, ha='right',
                        va='center', color='#48515a', clip_on=False, zorder=8)
                ax.text(size + global_max * .015, y, bp_label(size),
                        fontsize=LENGTH_SIZE, weight='bold', ha='left', va='center',
                        clip_on=False, color='#252a30')
                row_top += row_h
            pdf.savefig(fig)
            plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Generate a DeepPLV ORF architecture PDF.')
    parser.add_argument('directory', nargs='?', type=Path)
    parser.add_argument('-i', '--input', type=Path, help='DeepPLV output directory')
    parser.add_argument('--prefix', help='Output PDF prefix (default: plot)')
    parser.add_argument('--row-gap', type=float, default=ROW_GAP, metavar='INCHES',
                        help=f'Extra distance between PLV rows in inches (default: {ROW_GAP})')
    parser.add_argument('-o', '--output', type=Path, help='Output directory or PDF file (default: input directory)')
    args = parser.parse_args(argv)
    if args.directory is not None and args.input is not None:
        parser.error('Specify a single input directory')
    directory = args.input or args.directory
    if directory is None:
        parser.error('DeepPLV output directory required (-i)')
    directory = directory.expanduser().resolve()
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    prefix = args.prefix or 'plot'
    if not prefix or any(ch in prefix for ch in '/\\\n\t'):
        raise ValueError('Invalid --prefix')
    if args.output is None:
        output = directory / f'{prefix}.orf.pdf'
    elif args.output.suffix.lower() == '.pdf':
        output = args.output.expanduser().resolve()
    else:
        output = args.output.expanduser().resolve() / f'{prefix}.orf.pdf'
    output.parent.mkdir(parents=True, exist_ok=True)
    loci, orfs, tirs = read_results(directory)
    architecture_pdf(loci, orfs, tirs, output, row_gap=args.row_gap)
    print(f'Wrote {output}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
