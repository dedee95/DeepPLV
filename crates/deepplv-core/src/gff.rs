//! Host eukaryotic GFF/GFF3/GTF gene-interval mask parsing and overlap queries.

use crate::logging::{fmt_commas, Logger};
use flate2::read::MultiGzDecoder;
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

const GFF_GENE_FEATURES: &[&str] = &[
    "gene",
    "pseudogene",
    "protein_coding_gene",
    "transposable_element_gene",
];

const GFF_TRANSCRIPT_FEATURES: &[&str] = &[
    "mrna",
    "transcript",
    "primary_transcript",
    "pseudogenic_transcript",
    "lncrna",
    "lnc_rna",
    "ncrna",
    "rrna",
    "trna",
    "snrna",
    "snorna",
    "mirna",
    "pre_mirna",
    "srna",
];

const GFF_GENE_ID_KEYS: &[&str] = &["gene_id", "geneid", "locus_tag"];
const GFF_TRANSCRIPT_ID_KEYS: &[&str] = &[
    "transcript_id",
    "transcriptid",
    "transcript",
    "mrna_id",
    "rna_id",
];

pub fn url_unquote(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h), Some(l)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((h << 4) | l);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn merge_intervals(intervals: &[(usize, usize)]) -> Vec<(usize, usize)> {
    if intervals.is_empty() {
        return Vec::new();
    }
    let mut ordered: Vec<(usize, usize)> = intervals
        .iter()
        .map(|&(s, e)| if s <= e { (s, e) } else { (e, s) })
        .collect();
    ordered.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (s, e) in ordered {
        if let Some(last) = merged.last_mut() {
            if s <= last.1 + 1 {
                if e > last.1 {
                    last.1 = e;
                }
                continue;
            }
        }
        merged.push((s, e));
    }
    merged
}

fn parse_annotation_attributes(attr_text: &str) -> HashMap<String, String> {
    let mut attrs = HashMap::new();
    let trimmed = attr_text.trim();
    if trimmed.is_empty() || trimmed == "." {
        return attrs;
    }
    for raw_part in trimmed.split(';') {
        let part = raw_part.trim();
        if part.is_empty() {
            continue;
        }
        let (k, v) = if let Some((k, v)) = part.split_once('=') {
            (k, v)
        } else {
            let mut it = part.splitn(2, char::is_whitespace);
            let Some(k) = it.next() else { continue };
            let Some(v) = it.next() else { continue };
            (k, v)
        };
        let key = k.trim().to_ascii_lowercase();
        let val_trimmed = v.trim().trim_matches('"').trim_matches('\'');
        let value = url_unquote(val_trimmed);
        if !key.is_empty() && !value.is_empty() {
            attrs.insert(key, value);
        }
    }
    attrs
}

fn first_attr<'a>(attrs: &'a HashMap<String, String>, keys: &[&str]) -> Option<&'a str> {
    for &k in keys {
        if let Some(v) = attrs.get(k) {
            if !v.is_empty() {
                return Some(v.as_str());
            }
        }
    }
    None
}

fn split_attr_ids(val: Option<&str>) -> Vec<String> {
    let Some(v) = val else { return Vec::new() };
    v.split(',')
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .collect()
}

fn extend_span(spans: &mut HashMap<(String, String), (usize, usize)>, key: (String, String), s: usize, e: usize) {
    spans
        .entry(key)
        .and_modify(|sp| {
            sp.0 = sp.0.min(s);
            sp.1 = sp.1.max(e);
        })
        .or_insert((s, e));
}

pub fn parse_host_gene_intervals(
    gff_path: &Path,
    log: &Logger,
) -> Result<HashMap<String, Vec<(usize, usize)>>, String> {
    let mut explicit_gene: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
    let mut explicit_tx: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
    let mut gene_spans: HashMap<(String, String), (usize, usize)> = HashMap::new();
    let mut tx_spans: HashMap<(String, String), (usize, usize)> = HashMap::new();
    let mut tx_to_genes: HashMap<(String, String), HashSet<String>> = HashMap::new();
    let mut explicit_gene_ids: HashSet<(String, String)> = HashSet::new();

    let mut n_rows = 0usize;
    let mut n_gene_rows = 0usize;
    let mut n_tx_rows = 0usize;
    let mut n_gene_id_rows = 0usize;
    let mut n_parent_rows = 0usize;

    let f = File::open(gff_path)
        .map_err(|e| format!("Cannot open GFF {}: {e}", gff_path.display()))?;
    let reader: Box<dyn BufRead> = if gff_path
        .to_string_lossy()
        .to_ascii_lowercase()
        .ends_with(".gz")
    {
        Box::new(BufReader::new(MultiGzDecoder::new(f)))
    } else {
        Box::new(BufReader::new(f))
    };

    for line_res in reader.lines() {
        let raw = line_res.map_err(|e| format!("Error reading {}: {e}", gff_path.display()))?;
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 5 {
            continue;
        }
        let Ok(s0) = cols[3].parse::<isize>() else { continue };
        let Ok(e0) = cols[4].parse::<isize>() else { continue };
        if s0 <= 0 || e0 <= 0 {
            continue;
        }
        let (start, end) = if s0 <= e0 {
            (s0 as usize, e0 as usize)
        } else {
            (e0 as usize, s0 as usize)
        };
        n_rows += 1;

        let contig = cols[0].to_string();
        let feature = cols[2].trim().to_ascii_lowercase();
        let attrs = parse_annotation_attributes(cols.get(8).copied().unwrap_or(""));

        let row_id = attrs.get("id").cloned();
        let parents = split_attr_ids(attrs.get("parent").map(|s| s.as_str()));
        let gene_id = first_attr(&attrs, GFF_GENE_ID_KEYS).map(|s| s.to_string());
        let tx_id = first_attr(&attrs, GFF_TRANSCRIPT_ID_KEYS).map(|s| s.to_string());

        if let Some(ref gid) = gene_id {
            n_gene_id_rows += 1;
            extend_span(&mut gene_spans, (contig.clone(), gid.clone()), start, end);
        }

        if GFF_GENE_FEATURES.contains(&feature.as_str()) || feature.ends_with("_gene") {
            explicit_gene.entry(contig.clone()).or_default().push((start, end));
            n_gene_rows += 1;
            if let Some(gid) = row_id.or(gene_id) {
                explicit_gene_ids.insert((contig.clone(), gid.clone()));
                extend_span(&mut gene_spans, (contig, gid), start, end);
            }
            continue;
        }

        let is_tx = GFF_TRANSCRIPT_FEATURES.contains(&feature.as_str())
            || feature.contains("transcript")
            || feature.ends_with("mrna");
        if is_tx {
            n_tx_rows += 1;
            explicit_tx.entry(contig.clone()).or_default().push((start, end));
            if let Some(tid) = row_id.or(tx_id) {
                extend_span(&mut tx_spans, (contig.clone(), tid.clone()), start, end);
                if let Some(ref gid) = gene_id {
                    tx_to_genes
                        .entry((contig.clone(), tid.clone()))
                        .or_default()
                        .insert(gid.clone());
                }
                for parent in parents {
                    tx_to_genes
                        .entry((contig.clone(), tid.clone()))
                        .or_default()
                        .insert(parent);
                }
            } else if let Some(gid) = gene_id {
                extend_span(&mut gene_spans, (contig, gid), start, end);
            }
            continue;
        }

        if let Some(tid) = tx_id {
            extend_span(&mut tx_spans, (contig.clone(), tid.clone()), start, end);
            if let Some(ref gid) = gene_id {
                tx_to_genes
                    .entry((contig.clone(), tid))
                    .or_default()
                    .insert(gid.clone());
            }
        }

        if !parents.is_empty() {
            n_parent_rows += 1;
            for parent in parents {
                if explicit_gene_ids.contains(&(contig.clone(), parent.clone())) {
                    extend_span(&mut gene_spans, (contig.clone(), parent), start, end);
                } else {
                    extend_span(&mut tx_spans, (contig.clone(), parent), start, end);
                }
            }
        }
    }

    for (tx_key, span) in &tx_spans {
        if let Some(parent_genes) = tx_to_genes.get(tx_key) {
            for gid in parent_genes {
                extend_span(&mut gene_spans, (tx_key.0.clone(), gid.clone()), span.0, span.1);
            }
        }
    }

    let mut intervals_by_contig: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
    for (c, ivs) in explicit_gene {
        intervals_by_contig.entry(c).or_default().extend(ivs);
    }
    for (c, ivs) in explicit_tx {
        intervals_by_contig.entry(c).or_default().extend(ivs);
    }
    for ((c, _), span) in &gene_spans {
        intervals_by_contig.entry(c.clone()).or_default().push(*span);
    }
    let mut n_orphan_tx = 0usize;
    for (tx_key, span) in &tx_spans {
        let has_parent = tx_to_genes
            .get(tx_key)
            .map(|s| !s.is_empty())
            .unwrap_or(false);
        if !has_parent {
            n_orphan_tx += 1;
            intervals_by_contig
                .entry(tx_key.0.clone())
                .or_default()
                .push(*span);
        }
    }

    let mut merged: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
    let mut total_intervals = 0usize;
    for (c, ivs) in intervals_by_contig {
        if !ivs.is_empty() {
            let m = merge_intervals(&ivs);
            total_intervals += m.len();
            merged.insert(c, m);
        }
    }

    log.info(&format!(
        "Host gene mask: parsed {} feature row(s); gene rows={}; transcript-like rows={}; \
         rows with gene_id={}; rows with Parent={}; reconstructed gene spans={}; \
         fallback transcript spans={}; collapsed to {} interval(s) on {} contig(s)",
        fmt_commas(n_rows),
        fmt_commas(n_gene_rows),
        fmt_commas(n_tx_rows),
        fmt_commas(n_gene_id_rows),
        fmt_commas(n_parent_rows),
        fmt_commas(gene_spans.len()),
        fmt_commas(n_orphan_tx),
        fmt_commas(total_intervals),
        fmt_commas(merged.len()),
    ));
    if merged.is_empty() {
        log.info("Host annotation contains no usable gene or transcript intervals");
    }
    Ok(merged)
}

pub fn host_overlap_bp(contig_intervals: &[(usize, usize)], start: usize, end: usize) -> usize {
    if contig_intervals.is_empty() || end < start {
        return 0;
    }
    let lo = contig_intervals.partition_point(|&(_, iv_end)| iv_end < start);
    let mut overlap = 0usize;
    for &(iv_start, iv_end) in &contig_intervals[lo..] {
        if iv_start > end {
            break;
        }
        let s = start.max(iv_start);
        let e = end.min(iv_end);
        if e >= s {
            overlap += e - s + 1;
        }
    }
    overlap
}
