//! Lineage classification pipeline (`DeepPLV classify`), native SVG summary plot, and
//! summary lineage merging.

use crate::fasta::read_simple_fasta;
use crate::logging::Logger;
use crate::{find_backbone_weights, find_svm_weights, validate_prefix};
use deepplv_nn::{DevicePreference, PlvModel};
use deepplv_svm::{LineageClassifier, NoveltyReference};
use sha1::{Digest, Sha1};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct ClassifyConfig {
    pub results: PathBuf,
    pub db: PathBuf,
    pub prefix: Option<String>,
    pub outdir: Option<PathBuf>,
    pub threads: usize,
    pub batch_size: usize,
    pub min_confidence: f64,
    pub ambiguous_margin: f64,
    pub device: DevicePreference,
}

fn is_candidate_id(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("plvcand_") || lower.contains("candplv_")
}

fn paths_overlap(a: &Path, b: &Path) -> bool {
    a == b || b.starts_with(a) || a.starts_with(b)
}

fn locate_files(
    results: &Path,
    prefix: Option<&str>,
) -> Result<(String, PathBuf, PathBuf, PathBuf), String> {
    if !results.is_dir() {
        return Err(format!(
            "DeepPLV result directory not found: {}",
            results.display()
        ));
    }
    let (prefix_str, summary) = match prefix {
        None => {
            let mut summaries: Vec<PathBuf> = fs::read_dir(results)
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
            summaries.sort();
            if summaries.len() != 1 {
                if results.join("No_PLV.log").is_file() && summaries.is_empty() {
                    return Err(
                        "DeepPLV reported no retained PLVs (No_PLV.log); nothing to classify"
                            .into(),
                    );
                }
                return Err(
                    "Cannot infer a unique prefix from *.summary.tsv; specify -p/--prefix".into(),
                );
            }
            let summary = summaries.remove(0);
            let fname = summary.file_name().unwrap().to_str().unwrap();
            let pfx = fname.strip_suffix(".summary.tsv").unwrap().to_string();
            (validate_prefix(&pfx)?, summary)
        }
        Some(p) => {
            let pfx = validate_prefix(p)?;
            let summary = results.join(format!("{pfx}.summary.tsv"));
            (pfx, summary)
        }
    };
    if !summary.is_file() {
        if results.join("No_PLV.log").is_file() {
            return Err(
                "DeepPLV reported no retained PLVs (No_PLV.log); nothing to classify".into(),
            );
        }
        return Err(format!("Missing DeepPLV summary: {}", summary.display()));
    }
    let main_fna = results.join(format!("{prefix_str}.plv.fna"));
    let cand_fna = results
        .join("candidate")
        .join(format!("{prefix_str}.candPLV.fna"));
    Ok((prefix_str, summary, main_fna, cand_fna))
}

fn read_summary_expected(path: &Path) -> Result<Vec<(String, usize)>, String> {
    let f = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let mut rdr = BufReader::new(f);
    let mut header = String::new();
    rdr.read_line(&mut header).map_err(|e| e.to_string())?;
    let cols: Vec<&str> = header
        .trim_start_matches('\u{feff}')
        .trim_end_matches(&['\r', '\n'][..])
        .split('\t')
        .collect();
    let unique: HashSet<&str> = cols.iter().copied().collect();
    if cols.is_empty() || unique.len() != cols.len() {
        return Err(format!(
            "Invalid or duplicate columns in DeepPLV summary: {}",
            path.display()
        ));
    }
    let idx_name = cols
        .iter()
        .position(|&c| c == "plv_name")
        .ok_or_else(|| format!("DeepPLV summary requires plv_name and plv_length: {}", path.display()))?;
    let idx_len = cols
        .iter()
        .position(|&c| c == "plv_length")
        .ok_or_else(|| format!("DeepPLV summary requires plv_name and plv_length: {}", path.display()))?;

    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for (i, line_res) in rdr.lines().enumerate() {
        let line = line_res.map_err(|e| e.to_string())?;
        if line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        let name = parts.get(idx_name).copied().unwrap_or("").trim();
        if name.is_empty() || !seen.insert(name.to_string()) {
            return Err(format!(
                "Blank or duplicate PLV ID in summary at row {}: '{name}'",
                i + 2
            ));
        }
        let len: usize = parts
            .get(idx_len)
            .copied()
            .unwrap_or("")
            .trim()
            .parse()
            .map_err(|_| format!("Invalid length for {name} in summary"))?;
        if len == 0 {
            return Err(format!("Invalid length for {name} in summary: {len}"));
        }
        out.push((name.to_string(), len));
    }
    if out.is_empty() {
        return Err(format!(
            "Summary has no retained PLV records: {}",
            path.display()
        ));
    }
    Ok(out)
}

struct PlvRecord {
    id: String,
    seq: String,
    length: usize,
}

fn read_records(
    main_fna: &Path,
    cand_fna: &Path,
    expected: &HashMap<String, usize>,
    log: &Logger,
) -> Result<Vec<PlvRecord>, String> {
    let cand_ids: HashSet<&str> = expected
        .keys()
        .filter(|k| is_candidate_id(k))
        .map(|s| s.as_str())
        .collect();
    let main_ids: HashSet<&str> = expected
        .keys()
        .filter(|k| !is_candidate_id(k))
        .map(|s| s.as_str())
        .collect();

    let mut seen: HashSet<String> = HashSet::new();
    let mut records: Vec<PlvRecord> = Vec::with_capacity(expected.len());

    for (source, source_ids, label) in [
        (main_fna, &main_ids, "main PLV"),
        (cand_fna, &cand_ids, "candidate PLV"),
    ] {
        if source_ids.is_empty() {
            if source.is_file() {
                let extra = read_simple_fasta(source)?;
                if let Some((name, _)) = extra.first() {
                    return Err(format!(
                        "Unexpected {label} FASTA record not present in summary: {name}"
                    ));
                }
            }
            continue;
        }
        if !source.is_file() {
            return Err(format!("Missing {label} FASTA: {}", source.display()));
        }
        for (name, seq) in read_simple_fasta(source)? {
            if !source_ids.contains(name.as_str()) {
                if expected.contains_key(&name) {
                    return Err(format!(
                        "{name} is stored in the wrong FASTA file: {}",
                        source.display()
                    ));
                }
                return Err(format!("FASTA ID not found in DeepPLV summary: {name}"));
            }
            if !seen.insert(name.clone()) {
                return Err(format!("Duplicate FASTA ID: {name}"));
            }
            let exp_len = expected[&name];
            if seq.is_empty() || seq.len() != exp_len {
                return Err(format!(
                    "Sequence length mismatch for {name}: FASTA={}, summary={exp_len}",
                    seq.len()
                ));
            }
            let invalid: HashSet<u8> = seq
                .bytes()
                .filter(|b| !matches!(b, b'A' | b'C' | b'G' | b'T' | b'N'))
                .collect();
            if !invalid.is_empty() {
                log.warning(&format!(
                    "{name} contains {} non-ACGTN character types; they will be encoded as N",
                    invalid.len()
                ));
            }
            let length = seq.len();
            records.push(PlvRecord {
                id: name,
                seq,
                length,
            });
        }
    }

    if seen.len() != expected.len() {
        let mut missing: Vec<&str> = expected
            .keys()
            .filter(|k| !seen.contains(k.as_str()))
            .map(|s| s.as_str())
            .collect();
        missing.sort();
        return Err(format!(
            "DeepPLV summary has {} records absent from FASTA; first={:?}",
            missing.len(),
            &missing[..missing.len().min(5)]
        ));
    }
    Ok(records)
}

/// Exact `DeepPLV_classify.py` window starts (differs slightly from scan tail rule).
fn classify_window_starts(length: usize, width: usize, step: usize) -> Vec<usize> {
    let mut starts = vec![0usize];
    while *starts.last().unwrap() + width < length {
        starts.push(*starts.last().unwrap() + step);
    }
    starts
}

fn embed_chunk(
    records: &[PlvRecord],
    model: &PlvModel,
    window_size: usize,
    batch_size: usize,
    threads: usize,
) -> Result<(Vec<Vec<f32>>, Vec<usize>), String> {
    let mut jobs: Vec<(usize, &[u8])> = Vec::new();
    for (ri, item) in records.iter().enumerate() {
        for start in classify_window_starts(item.length, window_size, window_size / 2) {
            let end = (start + window_size).min(item.length);
            let slice = &item.seq.as_bytes()[start..end];
            if slice.is_empty() {
                return Err(format!("Empty embedding window for {}", item.id));
            }
            jobs.push((ri, slice));
        }
    }

    let d = model.meta.hidden_dim;
    let mut acc_mean: Vec<Vec<Vec<f32>>> = vec![Vec::new(); records.len()];
    let mut acc_max: Vec<Vec<Vec<f32>>> = vec![Vec::new(); records.len()];
    let mut acc_w: Vec<Vec<f64>> = vec![Vec::new(); records.len()];

    let chunk_sz = batch_size.max(threads * 4);
    for chunk in jobs.chunks(chunk_sz) {
        let seqs: Vec<&[u8]> = chunk.iter().map(|&(_, s)| s).collect();
        let (means, maxima) = model.extract_rc_embeddings(&seqs, threads)?;
        for ((&(ri, seq), m), mx) in chunk.iter().zip(means).zip(maxima) {
            acc_mean[ri].push(m);
            acc_max[ri].push(mx);
            acc_w[ri].push(seq.len() as f64);
        }
    }

    let mut outputs = Vec::with_capacity(records.len());
    let mut counts = Vec::with_capacity(records.len());
    for ri in 0..records.len() {
        let ws = &acc_w[ri];
        if ws.is_empty() {
            return Err(format!("No embedding windows for {}", records[ri].id));
        }
        let w_sum: f64 = ws.iter().sum();
        let mut feat = vec![0.0f32; 2 * d];
        for j in 0..d {
            let mut m_acc = 0.0f64;
            let mut mx_val = f32::NEG_INFINITY;
            for wi in 0..ws.len() {
                m_acc += (acc_mean[ri][wi][j] as f64) * ws[wi];
                if acc_max[ri][wi][j] > mx_val {
                    mx_val = acc_max[ri][wi][j];
                }
            }
            feat[j] = (m_acc / w_sum) as f32;
            feat[d + j] = mx_val;
        }
        outputs.push(feat);
        counts.push(ws.len());
    }
    Ok((outputs, counts))
}

fn assign(
    probabilities: &[f64],
    names: &[String],
    min_confidence: f64,
    min_margin: f64,
    novelty: &NoveltyReference,
    x_scaled: &[f64],
) -> Result<(String, f64, f64, String), String> {
    if probabilities.len() != names.len() || names.len() < 2 {
        return Err("Probability vector does not match the classifier classes".into());
    }
    if probabilities.iter().any(|p| !p.is_finite()) {
        return Err("Classifier returned non-finite probabilities".into());
    }
    let mut indices: Vec<usize> = (0..probabilities.len()).collect();
    indices.sort_by(|&a, &b| probabilities[b].total_cmp(&probabilities[a]).then(a.cmp(&b)));
    let top = indices[0];
    let second = indices[1];
    let best = probabilities[top] * 100.0;
    let gap = (probabilities[top] - probabilities[second]) * 100.0;

    let assignment = if best < min_confidence {
        "Unclassified".to_string()
    } else if novelty.enabled && novelty.is_novel(x_scaled, &names[top])? {
        "Out-of-reference".to_string()
    } else if gap < min_margin {
        "Ambiguous".to_string()
    } else {
        names[top].clone()
    };

    let special = matches!(
        assignment.as_str(),
        "Unclassified" | "Ambiguous" | "Out-of-reference"
    );
    let others_slice = if special { &indices[..] } else { &indices[1..] };
    let others = others_slice
        .iter()
        .map(|&idx| format!("{} ({:.1}%)", names[idx], 100.0 * probabilities[idx]))
        .collect::<Vec<_>>()
        .join(", ");
    Ok((assignment, best, gap, others))
}

struct PlotItem {
    id: String,
    assignment: String,
    confidence: f64,
}

fn lineage_color(name: &str, idx: usize) -> &'static str {
    match name {
        "GKS3-Chi" => "#1f77b4",
        "Near-PGVV" => "#ff7f0e",
        "PGVV" => "#2ca02c",
        "SP" => "#d62728",
        "Trimcaps" => "#9467bd",
        "Ambiguous" => "#d49132",
        "Unclassified" => "#777777",
        "Out-of-reference" => "#b64a4a",
        _ => {
            const TAB10: [&str; 10] = [
                "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2",
                "#7f7f7f", "#bcbd22", "#17becf",
            ];
            TAB10[idx % 10]
        }
    }
}

fn svg_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Pure-Rust publication SVG matching `DeepPLV_classify.py:plot_summary` (two-panel bar + jittered scatter).
fn write_classification_svg(
    path: &Path,
    items: &[PlotItem],
    names: &[String],
    confidence_threshold: f64,
) -> Result<(), String> {
    if items.is_empty() {
        return Err("Cannot plot an empty classification result".into());
    }
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for it in items {
        *counts.entry(it.assignment.as_str()).or_insert(0) += 1;
    }
    let specials = ["Ambiguous", "Unclassified", "Out-of-reference"];
    let mut labels: Vec<String> = names
        .iter()
        .filter(|n| counts.get(n.as_str()).copied().unwrap_or(0) > 0)
        .cloned()
        .collect();
    for &sp in &specials {
        if counts.get(sp).copied().unwrap_or(0) > 0 {
            labels.push(sp.to_string());
        }
    }
    if labels.is_empty() {
        return Err("No classification categories are available for plotting".into());
    }

    let width_pt = 180.0 / 25.4 * 72.0; // 510.236 pt
    let height_mm = (7.5 * labels.len() as f64 + 15.0).max(51.0);
    let height_pt = height_mm / 25.4 * 72.0;

    let pad_top = 12.0;
    let pad_bottom = 26.0;
    let max_label_chars = labels.iter().map(|s| s.len()).max().unwrap_or(4);
    let left_margin = (max_label_chars as f64 * 4.2 + 12.0).clamp(44.0, 90.0);
    let mid_gap = (max_label_chars as f64 * 4.2 + 22.0).clamp(52.0, 96.0);
    let right_margin = 14.0;
    let avail_w = width_pt - left_margin - mid_gap - right_margin;
    let ax1_w = avail_w * (1.0 / 2.7);
    let ax2_w = avail_w * (1.7 / 2.7);
    let ax1_x0 = left_margin;
    let ax2_x0 = left_margin + ax1_w + mid_gap;
    let plot_y0 = pad_top;
    let plot_h = height_pt - pad_top - pad_bottom;
    let plot_y1 = plot_y0 + plot_h;
    let n_rows = labels.len();
    let row_step = plot_h / (n_rows as f64);
    let bar_h = (row_step * 0.72).min(24.0);

    let max_count = labels
        .iter()
        .map(|l| counts.get(l.as_str()).copied().unwrap_or(0))
        .max()
        .unwrap_or(1) as f64;
    let label_gap = (0.018 * max_count).max(0.12);
    let right_space = (0.065 * max_count).max(0.18);
    let x1_max = max_count + label_gap + right_space;

    let mut s = String::with_capacity(8192);
    use std::fmt::Write as _;
    let _ = writeln!(
        s,
        "<?xml version=\"1.0\" encoding=\"utf-8\" standalone=\"no\"?>\n\
         <svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width_pt:.2}pt\" height=\"{height_pt:.2}pt\" \
         viewBox=\"0 0 {width_pt:.2} {height_pt:.2}\">"
    );
    s.push_str(
        "<style>\
         text { font-family: Arial, Helvetica, 'Liberation Sans', 'DejaVu Sans', sans-serif; font-size: 6.3pt; fill: #27343C; }\
         .axis { stroke: #000000; stroke-width: 0.6; fill: none; }\
         .tick { stroke: #000000; stroke-width: 0.6; }\
         </style>\n",
    );
    let _ = writeln!(
        s,
        "<rect x=\"0\" y=\"0\" width=\"{width_pt:.2}\" height=\"{height_pt:.2}\" fill=\"#ffffff\"/>"
    );

    // Panel 1: horizontal bar chart
    for (idx, label) in labels.iter().enumerate() {
        let cy = plot_y0 + (idx as f64 + 0.5) * row_step;
        let count = counts.get(label.as_str()).copied().unwrap_or(0);
        let bw = (count as f64 / x1_max) * ax1_w;
        let color_idx = names.iter().position(|n| n == label).unwrap_or(idx);
        let fill = lineage_color(label, color_idx);
        let _ = writeln!(
            s,
            "<rect x=\"{ax1_x0:.2}\" y=\"{:.2}\" width=\"{bw:.2}\" height=\"{bar_h:.2}\" \
             fill=\"{fill}\" stroke=\"#000000\" stroke-width=\"0.35\"/>",
            cy - bar_h / 2.0
        );
        let tx = ax1_x0 + ((count as f64 + label_gap) / x1_max) * ax1_w;
        let _ = writeln!(
            s,
            "<text x=\"{tx:.2}\" y=\"{cy:.2}\" dominant-baseline=\"central\" text-anchor=\"start\">{count}</text>"
        );
        // Y tick and label
        let _ = writeln!(
            s,
            "<line class=\"tick\" x1=\"{:.2}\" y1=\"{cy:.2}\" x2=\"{ax1_x0:.2}\" y2=\"{cy:.2}\"/>",
            ax1_x0 - 2.4
        );
        let _ = writeln!(
            s,
            "<text x=\"{:.2}\" y=\"{cy:.2}\" dominant-baseline=\"central\" text-anchor=\"end\">{}</text>",
            ax1_x0 - 4.5,
            svg_escape(label)
        );
    }
    // Panel 1 axes & integer ticks
    let _ = writeln!(
        s,
        "<polyline class=\"axis\" points=\"{ax1_x0:.2},{plot_y0:.2} {ax1_x0:.2},{plot_y1:.2} {:.2},{plot_y1:.2}\"/>",
        ax1_x0 + ax1_w
    );
    let tick_step = if max_count <= 5.0 {
        1
    } else if max_count <= 20.0 {
        ((max_count / 4.0).ceil() as usize).max(1)
    } else {
        ((max_count / 5.0 / 5.0).ceil() as usize * 5).max(5)
    };
    let mut tv = 0usize;
    while (tv as f64) <= x1_max {
        let tx = ax1_x0 + (tv as f64 / x1_max) * ax1_w;
        let _ = writeln!(
            s,
            "<line class=\"tick\" x1=\"{tx:.2}\" y1=\"{plot_y1:.2}\" x2=\"{tx:.2}\" y2=\"{:.2}\"/>",
            plot_y1 + 2.4
        );
        let _ = writeln!(
            s,
            "<text x=\"{tx:.2}\" y=\"{:.2}\" text-anchor=\"middle\">{tv}</text>",
            plot_y1 + 10.5
        );
        tv += tick_step;
    }
    let _ = writeln!(
        s,
        "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\">Number of PLVs</text>",
        ax1_x0 + ax1_w / 2.0,
        height_pt - 4.0
    );

    // Panel 2: jittered scatter of top-class probabilities
    let thr_x = ax2_x0 + (confidence_threshold.clamp(0.0, 100.0) / 100.0) * ax2_w;
    let _ = writeln!(
        s,
        "<line x1=\"{thr_x:.2}\" y1=\"{plot_y0:.2}\" x2=\"{thr_x:.2}\" y2=\"{plot_y1:.2}\" \
         stroke=\"#777777\" stroke-width=\"0.65\" stroke-dasharray=\"3,2\"/>"
    );

    for (idx, label) in labels.iter().enumerate() {
        let cy = plot_y0 + (idx as f64 + 0.5) * row_step;
        let color_idx = names.iter().position(|n| n == label).unwrap_or(idx);
        let fill = lineage_color(label, color_idx);
        let _ = writeln!(
            s,
            "<line class=\"tick\" x1=\"{:.2}\" y1=\"{cy:.2}\" x2=\"{ax2_x0:.2}\" y2=\"{cy:.2}\"/>",
            ax2_x0 - 2.4
        );
        let _ = writeln!(
            s,
            "<text x=\"{:.2}\" y=\"{cy:.2}\" dominant-baseline=\"central\" text-anchor=\"end\">{}</text>",
            ax2_x0 - 4.5,
            svg_escape(label)
        );

        for it in items.iter().filter(|x| x.assignment == *label) {
            let digest = Sha1::digest(it.id.as_bytes());
            let h32 = u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]]);
            let jitter_norm = (((h32 % 1000) as f64) / 999.0 - 0.5) * 0.36;
            let py = cy + jitter_norm * row_step;
            let px = ax2_x0 + (it.confidence.clamp(0.0, 100.0) / 100.0) * ax2_w;
            let _ = writeln!(
                s,
                "<circle cx=\"{px:.2}\" cy=\"{py:.2}\" r=\"2.46\" fill=\"{fill}\" fill-opacity=\"0.7\"/>"
            );
        }
    }
    let _ = writeln!(
        s,
        "<polyline class=\"axis\" points=\"{ax2_x0:.2},{plot_y0:.2} {ax2_x0:.2},{plot_y1:.2} {:.2},{plot_y1:.2}\"/>",
        ax2_x0 + ax2_w
    );
    for tick in [0, 25, 50, 75, 100] {
        let tx = ax2_x0 + (tick as f64 / 100.0) * ax2_w;
        let _ = writeln!(
            s,
            "<line class=\"tick\" x1=\"{tx:.2}\" y1=\"{plot_y1:.2}\" x2=\"{tx:.2}\" y2=\"{:.2}\"/>",
            plot_y1 + 2.4
        );
        let _ = writeln!(
            s,
            "<text x=\"{tx:.2}\" y=\"{:.2}\" text-anchor=\"middle\">{tick}</text>",
            plot_y1 + 10.5
        );
    }
    let _ = writeln!(
        s,
        "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\">Top-class SVM probability (%)</text>",
        ax2_x0 + ax2_w / 2.0,
        height_pt - 4.0
    );

    s.push_str("</svg>\n");
    fs::write(path, s).map_err(|e| format!("Failed writing {}: {e}", path.display()))
}

pub fn run_classify(cfg: &ClassifyConfig) -> Result<PathBuf, String> {
    let started = Instant::now();
    if cfg.threads < 1 || cfg.batch_size < 1 {
        return Err("--threads and --batch-size must be positive".into());
    }
    if !(0.0..=100.0).contains(&cfg.min_confidence)
        || !(0.0..=100.0).contains(&cfg.ambiguous_margin)
    {
        return Err("Confidence and margin thresholds must be between 0 and 100".into());
    }

    let results = fs::canonicalize(&cfg.results)
        .map_err(|_| format!("DeepPLV result directory not found: {}", cfg.results.display()))?;
    let db = fs::canonicalize(&cfg.db)
        .map_err(|_| format!("Database not found: {}", cfg.db.display()))?;
    if !db.is_dir() {
        return Err(format!("Database not found: {}", db.display()));
    }

    let (prefix, summary_path, main_fna, cand_fna) =
        locate_files(&results, cfg.prefix.as_deref())?;
    let expected_vec = read_summary_expected(&summary_path)?;
    let expected: HashMap<String, usize> = expected_vec.iter().cloned().collect();
    let main_count = expected_vec
        .iter()
        .filter(|(n, _)| !is_candidate_id(n))
        .count();
    let cand_count = expected_vec.len() - main_count;
    if main_count > 0 && !main_fna.is_file() {
        return Err(format!("Missing main PLV FASTA: {}", main_fna.display()));
    }
    if cand_count > 0 && !cand_fna.is_file() {
        return Err(format!(
            "Missing candidate PLV FASTA: {}",
            cand_fna.display()
        ));
    }

    let checkpoint = find_backbone_weights(&db)?;
    let svm_path = find_svm_weights(&db)?;

    let output = match &cfg.outdir {
        Some(p) => {
            if p.is_absolute() {
                p.clone()
            } else {
                std::env::current_dir().map_err(|e| e.to_string())?.join(p)
            }
        }
        None => results.join("classification"),
    };
    if output == results || results.starts_with(&output) {
        return Err(
            "Classification output must not replace or contain the DeepPLV input directory".into(),
        );
    }
    if paths_overlap(&output, &db) {
        return Err(
            "Classification output must be separate from the model database directory".into(),
        );
    }
    if output.exists() && !output.is_dir() {
        return Err(format!(
            "Output path is not a directory: {}",
            output.display()
        ));
    }
    fs::create_dir_all(&output).map_err(|e| e.to_string())?;
    let log = Logger::with_file(&output.join("run.log"))?;

    log.info(&format!(
        "DeepPLV classification started | input={} | database={} | output={}",
        results.display(),
        db.display(),
        output.display()
    ));
    log.info(&format!(
        "Results loaded | prefix={} | main={} | candidate={}",
        prefix, main_count, cand_count
    ));
    log.info(&format!(
        "Input files | summary={} | main={} | candidate={}",
        summary_path.file_name().unwrap().to_string_lossy(),
        if main_fna.is_file() {
            main_fna.file_name().unwrap().to_string_lossy().into_owned()
        } else {
            "none".to_string()
        },
        if cand_fna.is_file() {
            cand_fna.file_name().unwrap().to_string_lossy().into_owned()
        } else {
            "none".to_string()
        },
    ));

    let classifier = LineageClassifier::load(&svm_path)?;
    let novelty = NoveltyReference::load(&db, &classifier)?;
    if !novelty.enabled {
        log.info("Out-of-reference detection disabled | no calibrated reference data found");
    }

    let model = PlvModel::load(&checkpoint, cfg.device)?;
    if model.meta.hidden_dim * 2 != 768 {
        return Err(format!(
            "Backbone feature dimension {} does not match SVM input size 768",
            model.meta.hidden_dim * 2
        ));
    }
    let max_window = model.meta.max_window;
    log.info(&format!(
        "Models validated | checkpoint={} | SVM={} | classes={} | device={}",
        checkpoint.file_name().unwrap().to_string_lossy(),
        svm_path.file_name().unwrap().to_string_lossy(),
        classifier.class_names.join(","),
        model.device
    ));
    log.info(&format!(
        "Feature extraction | window={} bp | step={} bp | RC=average | batch={}",
        max_window,
        max_window / 2,
        cfg.batch_size
    ));
    log.info(&format!(
        "Assignment policy | Unclassified if top<{:.1}% | Ambiguous if margin<{:.1} pp | OOD={}",
        cfg.min_confidence,
        cfg.ambiguous_margin,
        if novelty.enabled {
            "calibrated"
        } else {
            "disabled"
        }
    ));

    let records = read_records(&main_fna, &cand_fna, &expected, &log)?;
    let mut output_rows: Vec<(String, usize, String, String, String, String)> =
        Vec::with_capacity(records.len());
    let mut plot_items: Vec<PlotItem> = Vec::with_capacity(records.len());
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut total_windows = 0usize;
    let mut next_progress = 10usize;
    let record_chunk_size = 24usize;

    for chunk in records.chunks(record_chunk_size) {
        let (raw_features, win_counts) =
            embed_chunk(chunk, &model, max_window, cfg.batch_size, cfg.threads)?;
        total_windows += win_counts.iter().sum::<usize>();

        for (rec, feat) in chunk.iter().zip(raw_features.iter()) {
            if feat.len() != 768 || feat.iter().any(|v| !v.is_finite()) {
                return Err("Embedding extraction returned invalid mean+max features".into());
            }
            let scaled = classifier.transform_f32(feat)?;
            let probs = classifier.predict_proba_scaled(&scaled)?;
            let psum: f64 = probs.iter().sum();
            if probs.iter().any(|&p| p < -1e-8) || (psum - 1.0).abs() > 1e-4 {
                return Err(format!("Invalid SVM probability vector for {}", rec.id));
            }
            let (assignment, confidence, margin, others) = assign(
                &probs,
                &classifier.class_names,
                cfg.min_confidence,
                cfg.ambiguous_margin,
                &novelty,
                &scaled,
            )?;
            *counts.entry(assignment.clone()).or_insert(0) += 1;
            output_rows.push((
                rec.id.clone(),
                rec.length,
                assignment.clone(),
                format!("{confidence:.2}%"),
                format!("{margin:.2}"),
                others,
            ));
            plot_items.push(PlotItem {
                id: rec.id.clone(),
                assignment,
                confidence,
            });
        }

        let percent = 100.0 * (output_rows.len() as f64) / (expected.len() as f64);
        if percent >= next_progress as f64 && output_rows.len() < expected.len() {
            log.info(&format!(
                "Classification progress | sequences={}/{} | windows={} | {:.1}%",
                output_rows.len(),
                expected.len(),
                total_windows,
                percent
            ));
            next_progress = ((percent as usize / 10) + 1) * 10;
        }
    }

    let output_tsv = output.join(format!("{prefix}.classified.tsv"));
    let output_svg = output.join(format!("{prefix}.plot.svg"));
    let temp_tsv = output.join(format!("{prefix}.classified.tsv.tmp"));
    let temp_svg = output.join(format!("{prefix}.plot.svg.tmp"));

    {
        let f = File::create(&temp_tsv).map_err(|e| e.to_string())?;
        let mut w = BufWriter::new(f);
        writeln!(w, "plv_id\tlength\tlineage\tconfident\tmargin\tothers")
            .map_err(|e| e.to_string())?;
        for (id, len, lin, conf, marg, others) in &output_rows {
            writeln!(w, "{id}\t{len}\t{lin}\t{conf}\t{marg}\t{others}")
                .map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }
    write_classification_svg(
        &temp_svg,
        &plot_items,
        &classifier.class_names,
        cfg.min_confidence,
    )?;
    fs::rename(&temp_tsv, &output_tsv).map_err(|e| e.to_string())?;
    fs::rename(&temp_svg, &output_svg).map_err(|e| e.to_string())?;

    log.info(&format!(
        "Classification complete | PLVs={} | main={} | candidate={} | windows={} | elapsed={:.1} s",
        expected.len(),
        main_count,
        cand_count,
        total_windows,
        started.elapsed().as_secs_f64()
    ));
    for name in classifier
        .class_names
        .iter()
        .map(|s| s.as_str())
        .chain(["Ambiguous", "Unclassified", "Out-of-reference"])
    {
        let n = counts.get(name).copied().unwrap_or(0);
        log.info(&format!("Assignments | lineage={name} | n={n}"));
    }
    log.info(&format!(
        "Outputs written | {} | {} | run.log",
        output_tsv.file_name().unwrap().to_string_lossy(),
        output_svg.file_name().unwrap().to_string_lossy()
    ));

    Ok(output_tsv)
}

/// Merge `lineage` column from `<prefix>.classified.tsv` into `<prefix>.summary.tsv` right after `plv_name`.
pub fn merge_lineage(summary_path: &Path, classified_path: &Path) -> Result<(), String> {
    if !summary_path.is_file() {
        return Err(format!("Summary file not found: {}", summary_path.display()));
    }
    if !classified_path.is_file() {
        return Err(format!(
            "Classification file not found: {}",
            classified_path.display()
        ));
    }

    let mut assignments: HashMap<String, String> = HashMap::new();
    {
        let f = File::open(classified_path).map_err(|e| e.to_string())?;
        let mut rdr = BufReader::new(f);
        let mut hdr = String::new();
        rdr.read_line(&mut hdr).map_err(|e| e.to_string())?;
        let cols: Vec<&str> = hdr
            .trim_start_matches('\u{feff}')
            .trim_end_matches(&['\r', '\n'][..])
            .split('\t')
            .collect();
        let idx_id = cols
            .iter()
            .position(|&c| c == "plv_id")
            .ok_or("Classification table must contain plv_id and lineage columns")?;
        let idx_lin = cols
            .iter()
            .position(|&c| c == "lineage")
            .ok_or("Classification table must contain plv_id and lineage columns")?;
        for line_res in rdr.lines() {
            let line = line_res.map_err(|e| e.to_string())?;
            if line.trim().is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            let id = parts.get(idx_id).copied().unwrap_or("").trim();
            let lin = parts.get(idx_lin).copied().unwrap_or("");
            if id.is_empty() || assignments.contains_key(id) {
                return Err(format!(
                    "Blank or duplicated PLV ID in classification table: '{id}'"
                ));
            }
            assignments.insert(id.to_string(), lin.to_string());
        }
    }

    let fields: Vec<String>;
    let mut rows: Vec<Vec<String>> = Vec::new();
    {
        let f = File::open(summary_path).map_err(|e| e.to_string())?;
        let mut rdr = BufReader::new(f);
        let mut hdr = String::new();
        rdr.read_line(&mut hdr).map_err(|e| e.to_string())?;
        fields = hdr
            .trim_start_matches('\u{feff}')
            .trim_end_matches(&['\r', '\n'][..])
            .split('\t')
            .map(|s| s.to_string())
            .collect();
        for line_res in rdr.lines() {
            let line = line_res.map_err(|e| e.to_string())?;
            if line.trim().is_empty() {
                continue;
            }
            rows.push(line.split('\t').map(|s| s.to_string()).collect());
        }
    }

    let idx_plv_name = fields
        .iter()
        .position(|c| c == "plv_name")
        .ok_or("Summary table must contain a unique plv_name column")?;
    let existing_lin = fields.iter().position(|c| c == "lineage");

    let mut summary_ids = HashSet::new();
    for row in &rows {
        let id = row
            .get(idx_plv_name)
            .map(|s| s.trim())
            .unwrap_or("");
        if id.is_empty() || !summary_ids.insert(id.to_string()) {
            return Err("Summary table contains blank or duplicated plv_name values".into());
        }
        if !assignments.contains_key(id) {
            return Err(format!(
                "Cannot merge classification results: no lineage assignment for {id}"
            ));
        }
    }
    if assignments.len() != summary_ids.len() {
        return Err(
            "Cannot merge classification results: classification ID(s) absent from summary".into(),
        );
    }

    let mut new_fields: Vec<String> = fields
        .iter()
        .filter(|c| c.as_str() != "lineage")
        .cloned()
        .collect();
    let new_plv_idx = new_fields.iter().position(|c| c == "plv_name").unwrap();
    new_fields.insert(new_plv_idx + 1, "lineage".to_string());

    let tmp = summary_path.with_file_name(format!(
        "{}.tmp",
        summary_path.file_name().unwrap().to_string_lossy()
    ));
    {
        let f = File::create(&tmp).map_err(|e| e.to_string())?;
        let mut w = BufWriter::new(f);
        writeln!(w, "{}", new_fields.join("\t")).map_err(|e| e.to_string())?;
        for row in rows {
            let plv_id = row[idx_plv_name].trim().to_string();
            let lin = &assignments[&plv_id];
            let mut out_cols: Vec<String> = row
                .into_iter()
                .enumerate()
                .filter(|&(i, _)| Some(i) != existing_lin)
                .map(|(_, v)| v)
                .collect();
            out_cols.insert(new_plv_idx + 1, lin.clone());
            writeln!(w, "{}", out_cols.join("\t")).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }
    fs::rename(&tmp, summary_path).map_err(|e| e.to_string())?;
    Ok(())
}
