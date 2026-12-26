//! Publication-ready pure-Rust ORF architecture and macro-synteny PDF renderer.
//!
//! Faithfully reproduces `src/DeepPLV_plot.py` layout, deterministic hallmark + functional
//! color palette, multi-lane non-overlapping ORF labels, TIR arrowheads, scale bar/legend,
//! and cubic-Bezier synteny ribbons (powered in-process by `blastp-fast`).

pub mod font_metrics;

use deepplv_core::bio_blastp::{find_collinear_blocks, reciprocal_best_hits, RbhAnchor};
use deepplv_core::fasta::read_simple_fasta;
use deepplv_core::gff::url_unquote;
use deepplv_core::logging::{fmt_commas, Logger};
use deepplv_core::validate_prefix;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use font_metrics::{text_height_in, text_width_in, to_winansi};
use pdf_writer::{Content, Filter, Name, Pdf, Rect, Ref, Str};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

const FIGURE_WIDTH_MM: f64 = 180.0;
const FIGURE_WIDTH_IN: f64 = FIGURE_WIDTH_MM / 25.4;
const PAGE_TOP_MARGIN_IN: f64 = 0.18;
const PAGE_BOTTOM_MARGIN_IN: f64 = 0.16;
const TOP_SPACE_IN: f64 = 0.47;
const BOTTOM_SPACE_IN: f64 = 0.18;
const RIGHT_MARGIN_IN: f64 = 0.32;
const ROW_GAP_NO_SYNTENY_IN: f64 = 0.012;
const ROW_GAP_SYNTENY_IN: f64 = 0.34;
const ROW_LABEL_TOP_PAD_IN: f64 = 0.018;
const ANNOTATION_LABEL_LANE_GAP_IN: f64 = 0.020;
const ORF_CENTER_OFFSET_IN: f64 = 0.13;
const ORF_BODY_HEIGHT_IN: f64 = 0.22;
const ORF_HEIGHT_IN: f64 = 0.17;
const ANNOTATION_LABEL_SIZE: f64 = 3.5;
const ANNOTATION_LABEL_MAX_CHARS: usize = 18;
const ANNOTATION_LABEL_GAP_IN: f64 = 0.030;
const PLV_NAME_SIZE: f64 = 6.1;
const SUBTITLE_SIZE: f64 = 4.15;
const LENGTH_SIZE: f64 = 5.4;
const LEGEND_SIZE: f64 = 5.15;
const XMAX_PAD_FRAC: f64 = 0.055;

const HYPOTHETICAL: (f32, f32, f32) = (0xEC as f32 / 255.0, 0xEC as f32 / 255.0, 0xEC as f32 / 255.0);
const TIR_COLOR: (f32, f32, f32) = (0x25 as f32 / 255.0, 0x25 as f32 / 255.0, 0x25 as f32 / 255.0);
const SYNTENY_COLOR: (f32, f32, f32) = (0x89 as f32 / 255.0, 0x97 as f32 / 255.0, 0xA2 as f32 / 255.0);
const TEXT_COLOR: (f32, f32, f32) = (0x27 as f32 / 255.0, 0x34 as f32 / 255.0, 0x3C as f32 / 255.0);
const BACKBONE_COLOR: (f32, f32, f32) = (0x59 as f32 / 255.0, 0x63 as f32 / 255.0, 0x6D as f32 / 255.0);
const ORF_EDGE_COLOR: (f32, f32, f32) = (0x58 as f32 / 255.0, 0x61 as f32 / 255.0, 0x6C as f32 / 255.0);
const CALLOUT_COLOR: (f32, f32, f32) = (0x6E as f32 / 255.0, 0x78 as f32 / 255.0, 0x81 as f32 / 255.0);
const NAME_COLOR: (f32, f32, f32) = (0x20 as f32 / 255.0, 0x28 as f32 / 255.0, 0x33 as f32 / 255.0);
const SUBTITLE_COLOR: (f32, f32, f32) = (0x48 as f32 / 255.0, 0x51 as f32 / 255.0, 0x5A as f32 / 255.0);

const HALLMARK_COLORS: &[(&str, &str)] = &[
    ("MCP", "#377FA3"),
    ("mCP", "#9CB83B"),
    ("ATPase", "#D76D32"),
    ("endonuc", "#C94F69"),
    ("MTase", "#6B8FC2"),
    ("pPolB", "#269A8A"),
    ("RVE", "#8E6BB0"),
    ("Tet", "#B77B5B"),
    ("Tlr6FP", "#6976B8"),
    ("YR", "#C08A31"),
    ("Lipase", "#4E9474"),
    ("Laminin_G_3", "#A55F91"),
    ("Peptidase_S74", "#8B9B4A"),
    ("SF3_Helicase", "#557C9B"),
    ("VLTF3", "#C25B4D"),
];

#[derive(Debug, Clone)]
pub struct PlotConfig {
    pub directory: PathBuf,
    pub prefix: Option<String>,
    pub outdir: Option<PathBuf>,
    pub synteny: Option<PathBuf>,
    pub evalue: f64,
    pub min_identity: f64,
    pub min_coverage: f64,
    pub max_gap: usize,
    pub min_anchors: usize,
    pub pairing: String,
    pub threads: usize,
}

impl Default for PlotConfig {
    fn default() -> Self {
        Self {
            directory: PathBuf::new(),
            prefix: None,
            outdir: None,
            synteny: None,
            evalue: 1e-5,
            min_identity: 30.0,
            min_coverage: 50.0,
            max_gap: 5,
            min_anchors: 2,
            pairing: "adjacent".to_string(),
            threads: 1,
        }
    }
}

#[derive(Debug, Clone)]
struct PlotOrf {
    orf_id: String,
    start: usize,
    end: usize,
    strand: String,
    hallmark: String,
    pfam: String,
    pgap: String,
    name: String,
}

#[derive(Debug, Clone)]
struct Locus {
    name: String,
    contig: String,
    start: usize,
    end: usize,
    length: usize,
    summary_order: usize,
    orfs: Vec<PlotOrf>,
    tirs: Vec<(usize, usize)>,
}

struct SyntenyPair {
    a: Locus,
    b: Locus,
    blocks: Vec<Vec<RbhAnchor>>,
}

fn hex_to_rgb(hex: &str) -> (f32, f32, f32) {
    let h = hex.trim_start_matches('#');
    let r = u8::from_str_radix(&h[0..2], 16).unwrap_or(0) as f32 / 255.0;
    let g = u8::from_str_radix(&h[2..4], 16).unwrap_or(0) as f32 / 255.0;
    let b = u8::from_str_radix(&h[4..6], 16).unwrap_or(0) as f32 / 255.0;
    (r, g, b)
}

fn normalize_name(value: &str) -> String {
    value
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn hallmark_match(value: &str) -> Option<(&'static str, (f32, f32, f32))> {
    let v = value.trim();
    for &(name, hex) in HALLMARK_COLORS {
        if v == name {
            return Some((name, hex_to_rgb(hex)));
        }
    }
    let norm = normalize_name(v);
    let matches: Vec<(&'static str, &'static str)> = HALLMARK_COLORS
        .iter()
        .copied()
        .filter(|&(name, _)| normalize_name(name) == norm)
        .collect();
    if matches.len() == 1 {
        Some((matches[0].0, hex_to_rgb(matches[0].1)))
    } else {
        None
    }
}

fn short_name(value: &str, max_chars: usize) -> String {
    let collapsed = value.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut text = collapsed.as_str();
    let lower = text.to_ascii_lowercase();
    for pfx in ["putative ", "probable ", "predicted ", "possible "] {
        if lower.starts_with(pfx) {
            text = &text[pfx.len()..];
            break;
        }
    }
    let lower2 = text.to_ascii_lowercase();
    for sfx in [" domain-containing protein", " protein"] {
        if lower2.ends_with(sfx) {
            text = &text[..text.len() - sfx.len()];
            break;
        }
    }
    if let Some((before, _)) = text.split_once(';') {
        text = before;
    }
    if let Some((before, _)) = text.split_once(',') {
        text = before;
    }
    let text = text.trim();
    let mut words: Vec<&str> = text.split_whitespace().collect();
    while words.join(" ").chars().count() > max_chars && words.len() > 1 {
        words.pop();
    }
    let joined = words.join(" ");
    if joined.chars().count() > max_chars {
        let mut s: String = joined.chars().take(max_chars.saturating_sub(1)).collect();
        s.push('\u{2026}');
        s
    } else if joined.is_empty() {
        "Unknown".to_string()
    } else {
        joined
    }
}

fn bp_label(length: usize) -> String {
    if length >= 1000 {
        format!("{:.1} kb", length as f64 / 1000.0)
    } else {
        format!("{} bp", fmt_commas(length))
    }
}

fn subtitle(locus: &Locus) -> String {
    let contig = if locus.contig.chars().count() > 34 {
        let head: String = locus.contig.chars().take(15).collect();
        let tail: String = locus
            .contig
            .chars()
            .rev()
            .take(15)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        format!("{head}\u{2026}{tail}")
    } else {
        locus.contig.clone()
    };
    format!(
        "{}: {}\u{2013}{} bp",
        contig,
        fmt_commas(locus.start),
        fmt_commas(locus.end)
    )
}

fn annotation_label(orf: &PlotOrf) -> String {
    if !orf.hallmark.trim().is_empty() {
        return orf.hallmark.trim().to_string();
    }
    let n = orf.name.trim();
    if n.is_empty()
        || n.eq_ignore_ascii_case("hypothetical")
        || n.eq_ignore_ascii_case("hypothetical protein")
    {
        return String::new();
    }
    n.to_string()
}

fn annotation_source(orf: &PlotOrf) -> &'static str {
    if !orf.pfam.is_empty() {
        "Pfam"
    } else if !orf.pgap.is_empty() {
        "PGAP"
    } else {
        ""
    }
}

fn hls_to_rgb(h: f64, l: f64, s: f64) -> (f64, f64, f64) {
    if s == 0.0 {
        return (l, l, l);
    }
    let m2 = if l <= 0.5 { l * (1.0 + s) } else { l + s - l * s };
    let m1 = 2.0 * l - m2;
    let v = |mut hue: f64| -> f64 {
        hue = hue.rem_euclid(1.0);
        if hue < 1.0 / 6.0 {
            m1 + (m2 - m1) * hue * 6.0
        } else if hue < 0.5 {
            m2
        } else if hue < 2.0 / 3.0 {
            m1 + (m2 - m1) * (2.0 / 3.0 - hue) * 6.0
        } else {
            m1
        }
    };
    (v(h + 1.0 / 3.0), v(h), v(h - 1.0 / 3.0))
}

fn build_functional_palette(loci: &[Locus]) -> HashMap<String, (f32, f32, f32)> {
    let mut names: HashSet<String> = HashSet::new();
    for locus in loci {
        for orf in &locus.orfs {
            if !orf.hallmark.is_empty() {
                continue;
            }
            let raw = annotation_label(orf);
            if raw.is_empty() {
                continue;
            }
            let display = short_name(&raw, ANNOTATION_LABEL_MAX_CHARS);
            if hallmark_match(&raw).is_some() || hallmark_match(&display).is_some() {
                continue;
            }
            if !annotation_source(orf).is_empty() {
                names.insert(normalize_name(&raw));
            }
        }
    }
    if names.is_empty() {
        return HashMap::new();
    }
    let mut used: Vec<(f64, f64, f64)> = HALLMARK_COLORS
        .iter()
        .map(|&(_, hex)| {
            let (r, g, b) = hex_to_rgb(hex);
            (r as f64, g as f64, b as f64)
        })
        .collect();
    let mut candidates: Vec<(f64, f64, f64)> = Vec::new();
    for &l in &[0.52, 0.62, 0.72, 0.82] {
        for &s in &[0.42, 0.56, 0.70] {
            for hue_step in (0..360).step_by(2) {
                candidates.push(hls_to_rgb(hue_step as f64 / 360.0, l, s));
            }
        }
    }
    let mut sorted_names: Vec<String> = names.into_iter().collect();
    sorted_names.sort();
    let mut assigned = HashMap::new();
    for name in sorted_names {
        let mut best_idx = 0usize;
        let mut best_min_d2 = -1.0f64;
        for (i, c) in candidates.iter().enumerate() {
            let min_d2 = used
                .iter()
                .map(|u| (c.0 - u.0).powi(2) + (c.1 - u.1).powi(2) + (c.2 - u.2).powi(2))
                .fold(f64::INFINITY, f64::min);
            if min_d2 > best_min_d2 {
                best_min_d2 = min_d2;
                best_idx = i;
            }
        }
        let chosen = candidates.remove(best_idx);
        used.push(chosen);
        assigned.insert(name, (chosen.0 as f32, chosen.1 as f32, chosen.2 as f32));
    }
    assigned
}

fn choose_color_and_label(
    orf: &PlotOrf,
    palette: &HashMap<String, (f32, f32, f32)>,
) -> (String, (f32, f32, f32)) {
    let raw = annotation_label(orf);
    if raw.is_empty() {
        return (String::new(), HYPOTHETICAL);
    }
    let display = short_name(&raw, ANNOTATION_LABEL_MAX_CHARS);
    if let Some((canon, rgb)) = hallmark_match(&raw).or_else(|| hallmark_match(&display)) {
        return (canon.to_string(), rgb);
    }
    if !orf.hallmark.is_empty() {
        return (display, hex_to_rgb("#596F83"));
    }
    if !annotation_source(orf).is_empty() {
        let color = palette
            .get(&normalize_name(&raw))
            .copied()
            .unwrap_or_else(|| hex_to_rgb("#A6A6A6"));
        return (display, color);
    }
    (display, HYPOTHETICAL)
}

fn parse_attrs(source: &str) -> HashMap<String, String> {
    let mut attrs = HashMap::new();
    for entry in source.split(';') {
        if let Some((k, v)) = entry.split_once('=') {
            attrs.insert(k.to_string(), url_unquote(v));
        }
    }
    attrs
}

fn summary_category(name: &str) -> &'static str {
    let lower = name.to_ascii_lowercase();
    if let Some(pos) = lower.rfind("plvcand_") {
        let tail = &lower[pos + 8..];
        if !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()) {
            return "candidate";
        }
    }
    "main"
}

struct SummaryRow {
    plv_name: String,
    contig_id: String,
    start: usize,
    end: usize,
    length: usize,
    summary_order: usize,
    has_tir: bool,
}

fn read_summary(dir: &Path) -> Result<(String, Vec<SummaryRow>, Vec<SummaryRow>), String> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| e.to_string())?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .map(|n| n.ends_with(".summary.tsv"))
                    .unwrap_or(false)
        })
        .collect();
    files.sort();
    if files.len() != 1 {
        return Err(format!(
            "Expected exactly one *.summary.tsv in {}; found {}",
            dir.display(),
            files.len()
        ));
    }
    let summary_path = &files[0];
    let fname = summary_path.file_name().unwrap().to_str().unwrap();
    let prefix = fname.strip_suffix(".summary.tsv").unwrap().to_string();

    let f = File::open(summary_path).map_err(|e| e.to_string())?;
    let mut rdr = BufReader::new(f);
    let mut header = String::new();
    rdr.read_line(&mut header).map_err(|e| e.to_string())?;
    let cols: Vec<&str> = header
        .trim_start_matches('\u{feff}')
        .trim_end_matches(&['\r', '\n'][..])
        .split('\t')
        .collect();
    let col_idx = |name: &str| -> Result<usize, String> {
        cols.iter()
            .position(|&c| c == name)
            .ok_or_else(|| format!("Summary is missing required column: {name}"))
    };
    let i_name = col_idx("plv_name")?;
    let i_contig = col_idx("contig_id")?;
    let i_start = col_idx("start")?;
    let i_end = col_idx("end")?;
    let i_len = col_idx("plv_length")?;
    let i_tir = col_idx("has_tir")?;

    let mut seen = HashSet::new();
    let mut main = Vec::new();
    let mut cand = Vec::new();
    let mut order = 0usize;

    for line_res in rdr.lines() {
        let line = line_res.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        let name = parts.get(i_name).copied().unwrap_or("").trim().to_string();
        if name.is_empty() || !seen.insert(name.clone()) {
            return Err(format!("Missing or duplicated plv_name in summary: '{name}'"));
        }
        let contig_id = parts.get(i_contig).copied().unwrap_or("").trim().to_string();
        let start: usize = parts
            .get(i_start)
            .copied()
            .unwrap_or("")
            .parse()
            .map_err(|_| format!("Invalid coordinates for {name}"))?;
        let end: usize = parts
            .get(i_end)
            .copied()
            .unwrap_or("")
            .parse()
            .map_err(|_| format!("Invalid coordinates for {name}"))?;
        let length: usize = parts
            .get(i_len)
            .copied()
            .unwrap_or("")
            .parse()
            .map_err(|_| format!("Invalid length for {name}"))?;
        if start < 1 || end < start || length != end - start + 1 {
            return Err(format!(
                "Inconsistent coordinates/length for {name}: {start}-{end}, length={length}"
            ));
        }
        let has_tir = matches!(
            parts
                .get(i_tir)
                .copied()
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "true" | "1" | "yes"
        );
        let row = SummaryRow {
            plv_name: name.clone(),
            contig_id,
            start,
            end,
            length,
            summary_order: order,
            has_tir,
        };
        order += 1;
        if summary_category(&name) == "candidate" {
            cand.push(row);
        } else {
            main.push(row);
        }
    }
    if main.is_empty() && cand.is_empty() {
        return Err(format!(
            "Summary contains no PLV records: {}",
            summary_path.display()
        ));
    }
    Ok((prefix, main, cand))
}

fn read_gff(
    path: &Path,
    expected: &HashSet<String>,
) -> Result<(HashMap<String, Vec<PlotOrf>>, HashMap<String, Vec<(usize, usize)>>), String> {
    if !path.is_file() {
        return Err(format!("Required GFF3 is missing: {}", path.display()));
    }
    let f = File::open(path).map_err(|e| e.to_string())?;
    let rdr = BufReader::new(f);
    let mut orfs: HashMap<String, Vec<PlotOrf>> = HashMap::new();
    let mut tirs: HashMap<String, Vec<(usize, usize)>> = HashMap::new();

    for (line_no, line_res) in rdr.lines().enumerate() {
        let line = line_res.map_err(|e| e.to_string())?;
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() != 9 {
            return Err(format!("Malformed GFF3 row at {}:{}", path.display(), line_no + 1));
        }
        let feature = parts[2];
        if feature != "CDS" && feature != "TIR" {
            continue;
        }
        let attrs = parse_attrs(parts[8]);
        let mut parent = attrs.get("Parent").cloned().unwrap_or_default();
        if parent.is_empty() && feature == "CDS" {
            if let Some(id) = attrs.get("ID") {
                if let Some((inferred, _)) = id.rsplit_once('.') {
                    if expected.contains(inferred) {
                        parent = inferred.to_string();
                    }
                }
            }
        }
        if parent.is_empty() || !expected.contains(&parent) {
            return Err(format!(
                "Missing or unknown Parent='{parent}' at {}:{}",
                path.display(),
                line_no + 1
            ));
        }
        let start: usize = parts[3]
            .parse()
            .map_err(|_| format!("Invalid feature start at {}:{}", path.display(), line_no + 1))?;
        let end: usize = parts[4]
            .parse()
            .map_err(|_| format!("Invalid feature end at {}:{}", path.display(), line_no + 1))?;
        if start < 1 || end < start {
            return Err(format!(
                "Invalid feature interval at {}:{}",
                path.display(),
                line_no + 1
            ));
        }
        if feature == "TIR" {
            tirs.entry(parent).or_default().push((start, end));
            continue;
        }
        let orf_list = orfs.entry(parent).or_default();
        let orf_id = attrs
            .get("Orf")
            .cloned()
            .or_else(|| {
                attrs.get("ID").and_then(|id| {
                    id.rsplit_once('.')
                        .filter(|(_, tail)| tail.starts_with("orf"))
                        .map(|(_, tail)| tail.to_string())
                })
            })
            .unwrap_or_else(|| format!("orf{:05}", orf_list.len() + 1));
        orf_list.push(PlotOrf {
            orf_id,
            start,
            end,
            strand: parts[6].to_string(),
            hallmark: attrs.get("hallmark").cloned().unwrap_or_default(),
            pfam: attrs.get("Pfam").cloned().unwrap_or_default(),
            pgap: attrs.get("PGAP").cloned().unwrap_or_default(),
            name: attrs
                .get("Name")
                .cloned()
                .unwrap_or_else(|| "hypothetical".to_string()),
        });
    }
    for list in orfs.values_mut() {
        list.sort_by(|a, b| {
            a.start
                .cmp(&b.start)
                .then(a.end.cmp(&b.end))
                .then(a.orf_id.cmp(&b.orf_id))
        });
    }
    Ok((orfs, tirs))
}

fn read_results(dir: &Path) -> Result<(String, Vec<Locus>, Vec<Locus>), String> {
    let (prefix, main_rows, cand_rows) = read_summary(dir)?;
    let load_group = |rows: Vec<SummaryRow>, gff_path: PathBuf| -> Result<Vec<Locus>, String> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let expected: HashSet<String> = rows.iter().map(|r| r.plv_name.clone()).collect();
        let (mut orfs_map, mut tirs_map) = read_gff(&gff_path, &expected)?;
        let mut loci = Vec::with_capacity(rows.len());
        for row in rows {
            let locus_orfs = orfs_map.remove(&row.plv_name).unwrap_or_default();
            let mut locus_tirs = tirs_map.remove(&row.plv_name).unwrap_or_default();
            locus_tirs.sort_unstable();
            if row.has_tir && locus_tirs.len() != 2 {
                return Err(format!(
                    "{} is marked has_tir=true but has {} TIR features",
                    row.plv_name,
                    locus_tirs.len()
                ));
            }
            if !row.has_tir && !locus_tirs.is_empty() {
                return Err(format!(
                    "{} has TIR features but summary has_tir is false",
                    row.plv_name
                ));
            }
            for o in &locus_orfs {
                if !(row.start <= o.start && o.start <= o.end && o.end <= row.end) {
                    return Err(format!(
                        "{}: CDS at {}-{} is outside summary coordinates",
                        row.plv_name, o.start, o.end
                    ));
                }
                if locus_tirs
                    .iter()
                    .any(|&(ts, te)| o.start <= te && ts <= o.end)
                {
                    return Err(format!(
                        "{}: CDS at {}-{} intersects a TIR",
                        row.plv_name, o.start, o.end
                    ));
                }
            }
            loci.push(Locus {
                name: row.plv_name,
                contig: row.contig_id,
                start: row.start,
                end: row.end,
                length: row.length,
                summary_order: row.summary_order,
                orfs: locus_orfs,
                tirs: locus_tirs,
            });
        }
        Ok(loci)
    };

    let main = load_group(main_rows, dir.join(format!("{prefix}.plv.gff3")))?;
    let cands = load_group(
        cand_rows,
        dir.join("candidate").join(format!("{prefix}.candPLV.gff3")),
    )?;
    Ok((prefix, main, cands))
}

fn read_synteny_selection(path: &Path, available: &[Locus]) -> Result<Vec<Locus>, String> {
    if path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
        != Some("txt")
    {
        return Err(
            "The -s/--synteny option requires a .txt file; please specify a .txt file.".into(),
        );
    }
    if !path.is_file() {
        return Err(format!(
            "Synteny selection file does not exist: {}",
            path.display()
        ));
    }
    let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
    let lines: Vec<String> = text
        .lines()
        .map(|l| l.trim().to_string())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .collect();
    let by_name: HashMap<&str, &Locus> = available.iter().map(|l| (l.name.as_str(), l)).collect();
    let selected: Vec<Locus> = if lines.is_empty() {
        let mut all = available.to_vec();
        all.sort_by_key(|l| l.summary_order);
        all
    } else {
        let unique: HashSet<&str> = lines.iter().map(|s| s.as_str()).collect();
        if unique.len() != lines.len() {
            return Err("The synteny selection file contains duplicated PLV IDs.".into());
        }
        let unknown: Vec<&str> = lines
            .iter()
            .filter(|n| !by_name.contains_key(n.as_str()))
            .map(|s| s.as_str())
            .collect();
        if !unknown.is_empty() {
            return Err(format!(
                "Unknown PLV ID(s) in synteny selection file: {}",
                unknown.join(", ")
            ));
        }
        lines.iter().map(|n| by_name[n.as_str()].clone()).collect()
    };
    if selected.len() < 2 {
        return Err("At least two PLV IDs are required for synteny analysis.".into());
    }
    Ok(selected)
}

fn locus_proteins(locus: &Locus, proteins: &HashMap<String, String>) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for orf in &locus.orfs {
        let key = format!("{}_{}", locus.name, orf.orf_id);
        if let Some(seq) = proteins.get(&key) {
            if !seq.is_empty() {
                out.push((key, seq.clone()));
            }
        }
    }
    out
}

fn build_synteny_pairs(
    loci: &[Locus],
    proteins: &HashMap<String, String>,
    cfg: &PlotConfig,
    log: &Logger,
) -> Result<Vec<SyntenyPair>, String> {
    let mut raw_pairs: Vec<(Locus, Locus)> = Vec::new();
    if cfg.pairing == "all" {
        for i in 0..loci.len() {
            for j in (i + 1)..loci.len() {
                raw_pairs.push((loci[i].clone(), loci[j].clone()));
            }
        }
    } else {
        for w in loci.windows(2) {
            raw_pairs.push((w[0].clone(), w[1].clone()));
        }
    }

    let mut pairs = Vec::with_capacity(raw_pairs.len());
    for (a, b) in raw_pairs {
        let seq_a = locus_proteins(&a, proteins);
        let seq_b = locus_proteins(&b, proteins);
        if seq_a.is_empty() || seq_b.is_empty() {
            let note = "Protein sequences unavailable for one or both loci".to_string();
            log.info(&format!(
                "Synteny | {} vs {} | RBH=0 | blocks=0 | {}",
                a.name, b.name, note
            ));
            pairs.push(SyntenyPair {
                a,
                b,
                blocks: Vec::new(),
            });
            continue;
        }
        let hits = reciprocal_best_hits(
            &seq_a,
            &seq_b,
            cfg.evalue,
            cfg.min_identity,
            cfg.min_coverage,
            cfg.threads,
        )?;
        let set_a: HashSet<&str> = seq_a.iter().map(|(k, _)| k.as_str()).collect();
        let set_b: HashSet<&str> = seq_b.iter().map(|(k, _)| k.as_str()).collect();
        let idx_a: HashMap<String, usize> = a
            .orfs
            .iter()
            .enumerate()
            .filter_map(|(i, o)| {
                let k = format!("{}_{}", a.name, o.orf_id);
                if set_a.contains(k.as_str()) {
                    Some((k, i))
                } else {
                    None
                }
            })
            .collect();
        let idx_b: HashMap<String, usize> = b
            .orfs
            .iter()
            .enumerate()
            .filter_map(|(i, o)| {
                let k = format!("{}_{}", b.name, o.orf_id);
                if set_b.contains(k.as_str()) {
                    Some((k, i))
                } else {
                    None
                }
            })
            .collect();

        let mut anchors = Vec::new();
        for mut h in hits {
            if let (Some(&qi), Some(&si)) = (idx_a.get(&h.query), idx_b.get(&h.subject)) {
                h.query_index = qi;
                h.subject_index = si;
                anchors.push(h);
            }
        }
        let blocks = find_collinear_blocks(&anchors, cfg.max_gap, cfg.min_anchors);
        let note = if !blocks.is_empty() {
            String::new()
        } else if !anchors.is_empty() {
            "Reciprocal hits found, but no collinear block met the gap/anchor thresholds".to_string()
        } else {
            "No reciprocal protein hits passed the identity/coverage/E-value filters".to_string()
        };
        let details = if note.is_empty() {
            String::new()
        } else {
            format!(" | {note}")
        };
        log.info(&format!(
            "Synteny | {} vs {} | RBH={} | blocks={}{}",
            a.name,
            b.name,
            anchors.len(),
            blocks.len(),
            details
        ));
        pairs.push(SyntenyPair { a, b, blocks });
    }
    Ok(pairs)
}

fn left_margin_in(loci: &[Locus]) -> f64 {
    let widest = loci
        .iter()
        .map(|l| {
            text_width_in(&l.name, PLV_NAME_SIZE, true)
                .max(text_width_in(&subtitle(l), SUBTITLE_SIZE, false))
        })
        .fold(1.2f64, f64::max);
    (widest + 0.18).clamp(1.15, 2.55)
}

fn layout_labels(
    locus: &Locus,
    global_max: usize,
    axis_width_in: f64,
    palette: &HashMap<String, (f32, f32, f32)>,
) -> (Vec<(f64, f64, String)>, f64) {
    let axis_max = (global_max as f64) * (1.0 + XMAX_PAD_FRAC);
    let bp_per_in = axis_max / axis_width_in;
    let mut lane_rights: Vec<f64> = Vec::new();
    let mut lane_heights: Vec<f64> = Vec::new();
    let mut placed: Vec<(f64, usize, String)> = Vec::new();
    let label_h = text_height_in(ANNOTATION_LABEL_SIZE);

    for orf in &locus.orfs {
        let (label, _) = choose_color_and_label(orf, palette);
        if label.is_empty() {
            continue;
        }
        let label = short_name(&label, ANNOTATION_LABEL_MAX_CHARS);
        let left = (orf.start - locus.start) as f64;
        let right = (orf.end - locus.start + 1) as f64;
        let center = (left + right) / 2.0;
        let lw_in = text_width_in(&label, ANNOTATION_LABEL_SIZE, false);
        let interval_w_bp = (lw_in + ANNOTATION_LABEL_GAP_IN) * bp_per_in;
        let start_bp = center - interval_w_bp / 2.0;
        let end_bp = center + interval_w_bp / 2.0;
        let lane = lane_rights
            .iter()
            .position(|&last_r| start_bp >= last_r)
            .unwrap_or(lane_rights.len());
        if lane == lane_rights.len() {
            lane_rights.push(end_bp);
            lane_heights.push(label_h);
        } else {
            lane_rights[lane] = end_bp;
            lane_heights[lane] = lane_heights[lane].max(label_h);
        }
        placed.push((center, lane, label));
    }

    let mut offsets = Vec::with_capacity(lane_heights.len());
    let mut cum = 0.0f64;
    for h in lane_heights {
        offsets.push(cum);
        cum += h + ANNOTATION_LABEL_LANE_GAP_IN;
    }
    let label_area = if placed.is_empty() {
        0.025
    } else {
        ROW_LABEL_TOP_PAD_IN + cum
    };
    let out = placed
        .into_iter()
        .map(|(c, lane, lbl)| (c, offsets[lane], lbl))
        .collect();
    (out, label_area)
}

fn gene_shape(start: f64, end: f64, y: f64, strand: &str, height: f64, tip: f64) -> [(f64, f64); 5] {
    let tip = tip.min(((end - start) * 0.42).max(0.0));
    if strand == "-" {
        [
            (start, y),
            (start + tip, y - height / 2.0),
            (end, y - height / 2.0),
            (end, y + height / 2.0),
            (start + tip, y + height / 2.0),
        ]
    } else {
        [
            (start, y - height / 2.0),
            (end - tip, y - height / 2.0),
            (end, y),
            (end - tip, y + height / 2.0),
            (start, y + height / 2.0),
        ]
    }
}

fn orf_body_interval(orf: &PlotOrf, locus: &Locus) -> (f64, f64) {
    let a = (orf.start - locus.start) as f64;
    let b = (orf.end - locus.start + 1) as f64;
    let tip = ((b - a) * 0.30).clamp(35.0, 280.0).min(((b - a) * 0.42).max(0.0));
    if orf.strand == "-" {
        (a + tip, b)
    } else {
        (a, b - tip)
    }
}

#[derive(Clone, Copy)]
enum HAlign {
    Left,
    Center,
    Right,
}

#[derive(Clone, Copy)]
enum VAlign {
    Bottom,
    Center,
    Top,
}

#[allow(clippy::too_many_arguments)]
fn draw_text(
    c: &mut Content,
    x_pt: f32,
    y_pt: f32,
    text: &str,
    size_pt: f64,
    bold: bool,
    color: (f32, f32, f32),
    ha: HAlign,
    va: VAlign,
) {
    if text.is_empty() {
        return;
    }
    let w_pt = (text_width_in(text, size_pt, bold) * 72.0) as f32;
    let dx = match ha {
        HAlign::Left => 0.0,
        HAlign::Center => -w_pt / 2.0,
        HAlign::Right => -w_pt,
    };
    let cap_h = (size_pt * 0.72) as f32;
    let dy = match va {
        VAlign::Bottom => 0.0,
        VAlign::Center => -cap_h * 0.46,
        VAlign::Top => -cap_h,
    };
    let bytes = to_winansi(text);
    c.set_fill_rgb(color.0, color.1, color.2);
    c.begin_text();
    c.set_font(if bold { Name(b"F2") } else { Name(b"F1") }, size_pt as f32);
    c.next_line(x_pt + dx, y_pt + dy);
    c.show(Str(&bytes));
    c.end_text();
}

fn draw_arrow_head(c: &mut Content, center_x: f32, center_y: f32, right_pointing: bool, size_pt: f32) {
    let half_l = size_pt * 0.5;
    let half_w = size_pt * 0.52;
    let tip_x = if right_pointing {
        center_x + half_l
    } else {
        center_x - half_l
    };
    let base_x = if right_pointing {
        center_x - half_l
    } else {
        center_x + half_l
    };
    c.set_fill_rgb(TIR_COLOR.0, TIR_COLOR.1, TIR_COLOR.2);
    c.move_to(tip_x, center_y);
    c.line_to(base_x, center_y + half_w);
    c.line_to(base_x, center_y - half_w);
    c.close_path();
    c.fill_nonzero();
}

fn render_architecture_pdf(
    output: &Path,
    loci: &[Locus],
    palette: &HashMap<String, (f32, f32, f32)>,
    synteny_pairs: Option<&[SyntenyPair]>,
    note: Option<&str>,
) -> Result<(), String> {
    if loci.is_empty() {
        return Err("No main or candidate PLVs are available for plotting".into());
    }
    let with_synteny = synteny_pairs.is_some();
    let global_max = loci.iter().map(|l| l.length).max().unwrap_or(1000).max(1000);
    let axis_max = (global_max as f64) * (1.0 + XMAX_PAD_FRAC);
    let left_in = left_margin_in(loci);
    let axis_width_in = FIGURE_WIDTH_IN - left_in - RIGHT_MARGIN_IN;
    if axis_width_in < 3.4 {
        return Err("Figure labels leave insufficient space for the ORF architecture axis".into());
    }

    let row_gap = if with_synteny {
        ROW_GAP_SYNTENY_IN
    } else {
        ROW_GAP_NO_SYNTENY_IN
    };
    let mut prepared: Vec<(&Locus, Vec<(f64, f64, String)>, f64)> = Vec::with_capacity(loci.len());
    let mut y_positions: HashMap<&str, f64> = HashMap::new();
    let mut row_top = TOP_SPACE_IN;

    for locus in loci {
        let (labels, label_area) = layout_labels(locus, global_max, axis_width_in, palette);
        let y = row_top + label_area + ORF_CENTER_OFFSET_IN;
        let row_height = label_area + ORF_CENTER_OFFSET_IN + ORF_BODY_HEIGHT_IN + row_gap;
        prepared.push((locus, labels, y));
        y_positions.insert(locus.name.as_str(), y);
        row_top += row_height;
    }

    let plot_height_in = row_top + BOTTOM_SPACE_IN;
    let page_height_in = PAGE_TOP_MARGIN_IN + plot_height_in + PAGE_BOTTOM_MARGIN_IN;
    let page_w_pt = (FIGURE_WIDTH_IN * 72.0) as f32;
    let page_h_pt = (page_height_in * 72.0) as f32;

    let to_x = |bp: f64| -> f32 { ((left_in + (bp / axis_max) * axis_width_in) * 72.0) as f32 };
    let to_y = |y_in: f64| -> f32 { ((page_height_in - PAGE_TOP_MARGIN_IN - y_in) * 72.0) as f32 };
    let bp_per_in = axis_max / axis_width_in;

    let mut content = Content::new();

    // White background
    content.set_fill_rgb(1.0, 1.0, 1.0);
    content.rect(0.0, 0.0, page_w_pt, page_h_pt);
    content.fill_nonzero();

    // 1. Scale bar and legend (matches `draw_scale_and_legend`)
    {
        let scale = [10000usize, 5000, 2000, 1000, 500, 200, 100]
            .into_iter()
            .find(|&v| (v as f64) <= axis_max * 0.20)
            .unwrap_or(100) as f64;
        let y = 0.22;
        content.set_stroke_rgb(TIR_COLOR.0, TIR_COLOR.1, TIR_COLOR.2);
        content.set_line_width(0.75);
        content.move_to(to_x(0.0), to_y(y));
        content.line_to(to_x(scale), to_y(y));
        content.move_to(to_x(0.0), to_y(y - 0.042));
        content.line_to(to_x(0.0), to_y(y + 0.042));
        content.move_to(to_x(scale), to_y(y - 0.042));
        content.line_to(to_x(scale), to_y(y + 0.042));
        content.stroke();

        let mut cursor = scale + 0.08 * bp_per_in;
        let scale_lbl = bp_label(scale as usize);
        draw_text(
            &mut content,
            to_x(cursor),
            to_y(y),
            &scale_lbl,
            5.0,
            false,
            TIR_COLOR,
            HAlign::Left,
            VAlign::Center,
        );
        cursor += (text_width_in(&scale_lbl, 5.0, false) + 0.11) * bp_per_in;

        // Hypothetical swatch
        let swatch_w = 0.09 * bp_per_in;
        let swatch_h = 0.060;
        let sx = to_x(cursor);
        let sw = to_x(cursor + swatch_w) - sx;
        let sy_top = to_y(y - swatch_h / 2.0);
        let sy_bot = to_y(y + swatch_h / 2.0);
        content.set_fill_rgb(HYPOTHETICAL.0, HYPOTHETICAL.1, HYPOTHETICAL.2);
        content.set_stroke_rgb(ORF_EDGE_COLOR.0, ORF_EDGE_COLOR.1, ORF_EDGE_COLOR.2);
        content.set_line_width(0.35);
        content.rect(sx, sy_bot, sw, sy_top - sy_bot);
        content.fill_nonzero_and_stroke();

        cursor += swatch_w + 0.040 * bp_per_in;
        let hyp_lbl = "Hypothetical protein";
        draw_text(
            &mut content,
            to_x(cursor),
            to_y(y),
            hyp_lbl,
            LEGEND_SIZE,
            false,
            TEXT_COLOR,
            HAlign::Left,
            VAlign::Center,
        );
        cursor += (text_width_in(hyp_lbl, LEGEND_SIZE, false) + 0.12) * bp_per_in;

        // TIR legend opposing arrows
        let arrow_len = 0.16 * bp_per_in;
        let arrow_gap = 0.008 * bp_per_in;
        let left_tip = cursor + arrow_len;
        let right_tip = cursor + arrow_len + arrow_gap;
        let right_start = cursor + 2.0 * arrow_len + arrow_gap;
        content.set_stroke_rgb(TIR_COLOR.0, TIR_COLOR.1, TIR_COLOR.2);
        content.set_line_width(1.0);
        content.move_to(to_x(cursor), to_y(y));
        content.line_to(to_x(left_tip) - 3.0, to_y(y));
        content.move_to(to_x(right_start), to_y(y));
        content.line_to(to_x(right_tip) + 3.0, to_y(y));
        content.stroke();
        draw_arrow_head(&mut content, to_x(left_tip) - 2.2, to_y(y), true, 4.4);
        draw_arrow_head(&mut content, to_x(right_tip) + 2.2, to_y(y), false, 4.4);

        cursor = right_start + 0.040 * bp_per_in;
        draw_text(
            &mut content,
            to_x(cursor),
            to_y(y),
            "TIR",
            LEGEND_SIZE,
            false,
            TEXT_COLOR,
            HAlign::Left,
            VAlign::Center,
        );
    }

    // 2. Synteny cubic Bezier ribbons (zorder=1, drawn behind loci!)
    if let Some(pairs) = synteny_pairs {
        content.save_state();
        content.set_parameters(Name(b"GS27"));
        content.set_fill_rgb(SYNTENY_COLOR.0, SYNTENY_COLOR.1, SYNTENY_COLOR.2);
        content.set_stroke_rgb(SYNTENY_COLOR.0, SYNTENY_COLOR.1, SYNTENY_COLOR.2);
        content.set_line_width(0.18);

        for pair in pairs {
            if pair.blocks.is_empty() {
                continue;
            }
            let y_a = y_positions[pair.a.name.as_str()];
            let y_b = y_positions[pair.b.name.as_str()];
            let (top_locus, bot_locus, swap, upper, lower) = if y_a < y_b {
                (
                    &pair.a,
                    &pair.b,
                    false,
                    y_a + ORF_HEIGHT_IN / 2.0,
                    y_b - ORF_HEIGHT_IN / 2.0,
                )
            } else {
                (
                    &pair.b,
                    &pair.a,
                    true,
                    y_b + ORF_HEIGHT_IN / 2.0,
                    y_a - ORF_HEIGHT_IN / 2.0,
                )
            };
            let mid_y = (upper + lower) / 2.0;

            for block in &pair.blocks {
                for anchor in block {
                    let (top_idx, bot_idx) = if swap {
                        (anchor.subject_index, anchor.query_index)
                    } else {
                        (anchor.query_index, anchor.subject_index)
                    };
                    let top_orf = &top_locus.orfs[top_idx];
                    let bot_orf = &bot_locus.orfs[bot_idx];
                    let (a0, a1) = orf_body_interval(top_orf, top_locus);
                    let (mut b0, mut b1) = orf_body_interval(bot_orf, bot_locus);
                    if anchor.orientation < 0 {
                        std::mem::swap(&mut b0, &mut b1);
                    }
                    content.move_to(to_x(a0), to_y(upper));
                    content.cubic_to(
                        to_x(a0),
                        to_y(mid_y),
                        to_x(b0),
                        to_y(mid_y),
                        to_x(b0),
                        to_y(lower),
                    );
                    content.line_to(to_x(b1), to_y(lower));
                    content.cubic_to(
                        to_x(b1),
                        to_y(mid_y),
                        to_x(a1),
                        to_y(mid_y),
                        to_x(a1),
                        to_y(upper),
                    );
                    content.close_path();
                    content.fill_nonzero_and_stroke();
                }
            }
        }
        content.restore_state();
    }

    // 3. Draw each PLV row (backbone, TIRs, ORF polygons, callout labels, name/subtitle/length)
    for (locus, labels, y) in &prepared {
        let size = locus.length as f64;
        // Backbone line
        content.set_stroke_rgb(BACKBONE_COLOR.0, BACKBONE_COLOR.1, BACKBONE_COLOR.2);
        content.set_line_width(0.55);
        content.move_to(to_x(0.0), to_y(*y));
        content.line_to(to_x(size), to_y(*y));
        content.stroke();

        // TIR thick bars + arrowheads
        for (idx, &(ts, te)) in locus.tirs.iter().enumerate() {
            let a = (ts - locus.start) as f64;
            let b = (te - locus.start + 1) as f64;
            content.set_stroke_rgb(TIR_COLOR.0, TIR_COLOR.1, TIR_COLOR.2);
            content.set_line_width(1.8);
            content.move_to(to_x(a), to_y(*y));
            content.line_to(to_x(b), to_y(*y));
            content.stroke();
            let tip = if idx == 0 { b } else { a };
            draw_arrow_head(&mut content, to_x(tip), to_y(*y), idx == 0, 5.4);
        }

        // ORF arrow polygons
        content.set_stroke_rgb(ORF_EDGE_COLOR.0, ORF_EDGE_COLOR.1, ORF_EDGE_COLOR.2);
        content.set_line_width(0.30);
        for orf in &locus.orfs {
            let a = (orf.start - locus.start) as f64;
            let b = (orf.end - locus.start + 1) as f64;
            let (_, color) = choose_color_and_label(orf, palette);
            let tip = ((b - a) * 0.30).clamp(35.0, 280.0);
            let pts = gene_shape(a, b, *y, &orf.strand, ORF_HEIGHT_IN, tip);
            content.set_fill_rgb(color.0, color.1, color.2);
            content.move_to(to_x(pts[0].0), to_y(pts[0].1));
            for &(px, py) in &pts[1..] {
                content.line_to(to_x(px), to_y(py));
            }
            content.close_path();
            content.fill_nonzero_and_stroke();
        }

        // Above-ORF annotation labels + callout hairlines
        for (center, lane_offset, label) in labels {
            let text_y = *y - ORF_HEIGHT_IN / 2.0 - 0.030 - *lane_offset;
            let line_top = *y - ORF_HEIGHT_IN / 2.0 - 0.004;
            let line_bottom = text_y + 0.012;
            if line_bottom < line_top {
                content.set_stroke_rgb(CALLOUT_COLOR.0, CALLOUT_COLOR.1, CALLOUT_COLOR.2);
                content.set_line_width(0.28);
                content.move_to(to_x(*center), to_y(line_top));
                content.line_to(to_x(*center), to_y(line_bottom));
                content.stroke();
            }
            draw_text(
                &mut content,
                to_x(*center),
                to_y(text_y),
                label,
                ANNOTATION_LABEL_SIZE,
                false,
                TEXT_COLOR,
                HAlign::Center,
                VAlign::Bottom,
            );
        }

        // Left PLV name + subtitle, right length label
        let name_x = -(global_max as f64) * 0.012;
        draw_text(
            &mut content,
            to_x(name_x),
            to_y(*y - 0.025),
            &locus.name,
            PLV_NAME_SIZE,
            true,
            NAME_COLOR,
            HAlign::Right,
            VAlign::Center,
        );
        content.save_state();
        content.set_parameters(Name(b"GS70"));
        draw_text(
            &mut content,
            to_x(name_x),
            to_y(*y + 0.065),
            &subtitle(locus),
            SUBTITLE_SIZE,
            false,
            SUBTITLE_COLOR,
            HAlign::Right,
            VAlign::Center,
        );
        content.restore_state();

        draw_text(
            &mut content,
            to_x(size + (global_max as f64) * 0.012),
            to_y(*y),
            &bp_label(locus.length),
            LENGTH_SIZE,
            true,
            TEXT_COLOR,
            HAlign::Left,
            VAlign::Center,
        );
    }

    if let Some(msg) = note {
        if !msg.is_empty() {
            draw_text(
                &mut content,
                to_x(axis_max * 0.5),
                to_y(plot_height_in * 0.015),
                msg,
                5.0,
                false,
                hex_to_rgb("#6A737B"),
                HAlign::Center,
                VAlign::Top,
            );
        }
    }

    // Compress PDF content stream with FlateDecode
    let raw_stream = content.finish();
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&raw_stream).map_err(|e| e.to_string())?;
    let compressed = enc.finish().map_err(|e| e.to_string())?;

    // Assemble PDF 1.7 document
    let mut pdf = Pdf::new();
    let catalog_id = Ref::new(1);
    let pages_id = Ref::new(2);
    let page_id = Ref::new(3);
    let font_reg_id = Ref::new(4);
    let font_bold_id = Ref::new(5);
    let gs27_id = Ref::new(6);
    let gs70_id = Ref::new(7);
    let content_id = Ref::new(8);
    let info_id = Ref::new(9);

    pdf.catalog(catalog_id).pages(pages_id);
    pdf.pages(pages_id).kids([page_id]).count(1);

    {
        let mut page = pdf.page(page_id);
        page.parent(pages_id);
        page.media_box(Rect::new(0.0, 0.0, page_w_pt, page_h_pt));
        page.contents(content_id);
        let mut res = page.resources();
        {
            let mut fonts = res.fonts();
            fonts.pair(Name(b"F1"), font_reg_id);
            fonts.pair(Name(b"F2"), font_bold_id);
        }
        {
            let mut gs = res.ext_g_states();
            gs.pair(Name(b"GS27"), gs27_id);
            gs.pair(Name(b"GS70"), gs70_id);
        }
    }

    pdf.type1_font(font_reg_id)
        .base_font(Name(b"Helvetica"))
        .encoding_predefined(Name(b"WinAnsiEncoding"));
    pdf.type1_font(font_bold_id)
        .base_font(Name(b"Helvetica-Bold"))
        .encoding_predefined(Name(b"WinAnsiEncoding"));

    pdf.ext_graphics(gs27_id)
        .non_stroking_alpha(0.27)
        .stroking_alpha(0.27);
    pdf.ext_graphics(gs70_id)
        .non_stroking_alpha(0.70)
        .stroking_alpha(0.70);

    pdf.stream(content_id, &compressed)
        .filter(Filter::FlateDecode);

    let title = output
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("DeepPLV");
    pdf.document_info(info_id)
        .title(pdf_writer::TextStr(title))
        .creator(pdf_writer::TextStr("DeepPLV"));

    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    fs::write(output, pdf.finish())
        .map_err(|e| format!("Failed writing {}: {e}", output.display()))
}

pub fn run_plot(cfg: &PlotConfig) -> Result<(), String> {
    let log = Logger::stderr_only();
    let directory = fs::canonicalize(&cfg.directory)
        .map_err(|_| format!("DeepPLV output directory not found: {}", cfg.directory.display()))?;
    if !directory.is_dir() {
        return Err(format!("Not a directory: {}", directory.display()));
    }
    log.info(&format!("DeepPLV_plot started | input={}", directory.display()));
    let (detected_prefix, main_loci, cand_loci) = read_results(&directory)?;
    log.info(&format!(
        "Results loaded | prefix={} | main={} | candidate={}",
        detected_prefix,
        main_loci.len(),
        cand_loci.len()
    ));

    let mut all_loci: Vec<Locus> = main_loci
        .iter()
        .chain(cand_loci.iter())
        .cloned()
        .collect();
    all_loci.sort_by_key(|l| l.summary_order);
    if all_loci.is_empty() {
        return Err("No main or candidate PLVs are available for plotting".into());
    }
    let palette = build_functional_palette(&all_loci);

    let synteny_loci = match &cfg.synteny {
        Some(path) => Some(read_synteny_selection(path, &all_loci)?),
        None => None,
    };

    let output_prefix = match &cfg.prefix {
        Some(p) => validate_prefix(p)?,
        None => validate_prefix(&detected_prefix)?,
    };

    let mut output_dir = cfg.outdir.clone().unwrap_or_else(|| directory.clone());
    let mut output_pdf_override: Option<PathBuf> = None;
    if output_dir
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.eq_ignore_ascii_case("pdf"))
        .unwrap_or(false)
    {
        output_pdf_override = Some(output_dir.clone());
        output_dir = output_dir
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
    }
    fs::create_dir_all(&output_dir).map_err(|e| e.to_string())?;
    let orf_pdf = output_pdf_override.unwrap_or_else(|| output_dir.join(format!("{output_prefix}.orf.pdf")));

    render_architecture_pdf(&orf_pdf, &all_loci, &palette, None, None)?;
    log.info(&format!("ORF plot written | file={}", orf_pdf.display()));

    if let Some(syn_loci) = synteny_loci {
        log.info(&format!(
            "Synteny settings | selected={} | pairing={} | E-value={:e} | identity>={:.1}% \
             | coverage>={:.1}% | max_gap={} | min_anchors={} | threads={}",
            syn_loci.len(),
            cfg.pairing,
            cfg.evalue,
            cfg.min_identity,
            cfg.min_coverage,
            cfg.max_gap,
            cfg.min_anchors,
            cfg.threads
        ));
        let selected_names: HashSet<&str> = syn_loci.iter().map(|l| l.name.as_str()).collect();
        let need_main = main_loci.iter().any(|l| selected_names.contains(l.name.as_str()));
        let need_cand = cand_loci.iter().any(|l| selected_names.contains(l.name.as_str()));
        let mut proteins: HashMap<String, String> = HashMap::new();
        if need_main {
            let pp = directory.join(format!("{detected_prefix}.plv.pep"));
            if !pp.is_file() {
                return Err(format!(
                    "Main PLV protein FASTA is required for synteny: {}",
                    pp.display()
                ));
            }
            for (k, v) in read_simple_fasta(&pp)? {
                proteins.insert(k, v);
            }
        }
        if need_cand {
            let pp = directory
                .join("candidate")
                .join(format!("{detected_prefix}.candPLV.pep"));
            if !pp.is_file() {
                return Err(format!(
                    "Candidate PLV protein FASTA is required for synteny: {}",
                    pp.display()
                ));
            }
            for (k, v) in read_simple_fasta(&pp)? {
                proteins.insert(k, v);
            }
        }

        let pairs = build_synteny_pairs(&syn_loci, &proteins, cfg, &log)?;
        let note = if pairs.iter().any(|p| !p.blocks.is_empty()) {
            None
        } else {
            Some("No collinear synteny blocks passed the BLASTP filters")
        };
        let stem = orf_pdf
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(&output_prefix);
        let synteny_stem = stem.strip_suffix(".orf").unwrap_or(stem);
        let synteny_pdf = output_dir.join(format!("{synteny_stem}.synteny.pdf"));
        render_architecture_pdf(&synteny_pdf, &syn_loci, &palette, Some(&pairs), note)?;
        log.info(&format!(
            "Synteny plot written | file={}",
            synteny_pdf.display()
        ));
    }

    log.info("DeepPLV_plot completed");
    Ok(())
}
