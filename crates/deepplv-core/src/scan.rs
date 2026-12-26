//! Full DeepPLV `scan` pipeline: CNN-BiLSTM window scanning, adaptive boundary refinement,
//! Prodigal ORF calling, HMMER hallmark + competing MCP screening, BLASTN TIR/TSD refinement,
//! host-gene exclusion, deduplication, scoring, Pfam/PGAP functional annotation, and outputs.

use crate::bio_blastn::{blastn_self_tir, find_tsd, tir_is_low_complexity, TirPair, Tsd};
use crate::bio_hmmer::{digitize_proteins, hmm_profile_names, hmmsearch_file, hmmsearch_files};
use crate::bio_prodigal::find_genes_meta;
use crate::fasta::GenomeFasta;
use crate::gff::{host_overlap_bp, parse_host_gene_intervals};
use crate::logging::{fmt_commas, Logger, ProgressBar};
use crate::{
    cmp_hallmark, cmp_natural, find_backbone_weights, format_plv_id, gc_of_seq, is_core_capsid,
    revcomp, validate_prefix, Defaults, MCP_LABEL, PLV_HALLMARK_ORDER, VERSION,
};
use chrono::Local;
use deepplv_nn::{DevicePreference, PlvModel};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct ScanConfig {
    pub genome: PathBuf,
    pub db: PathBuf,
    pub gff: Option<PathBuf>,
    pub prefix: String,
    pub outdir: Option<PathBuf>,
    pub threads: usize,
    pub device: DevicePreference,
    pub defaults: Defaults,
}

#[derive(Debug, Clone)]
pub struct Orf {
    pub orf_id: String,
    pub contig: String,
    pub start: usize,
    pub end: usize,
    pub strand: i8,
    pub protein: String,
    pub partial: bool,
    pub hallmark_hits: HashMap<String, (f64, f64)>,
    pub family: Option<String>,
    pub family_bitscore: f64,
    pub family_evalue: f64,
    pub family_source: Option<&'static str>,
    pub plv_mcp_bitscore: f64,
    pub plv_mcp_evalue: f64,
    pub nonplv_mcp_bitscore: f64,
    pub nonplv_mcp_evalue: f64,
    pub nonplv_mcp_name: Option<String>,
    pub best_pfam_acc: Option<String>,
    pub best_pfam_name: Option<String>,
    pub best_pfam_bitscore: f64,
    pub best_pfam_evalue: f64,
    pub best_pgap_acc: Option<String>,
    pub best_pgap_name: Option<String>,
    pub best_pgap_label: Option<String>,
    pub best_pgap_bitscore: f64,
    pub best_pgap_evalue: f64,
}

impl Orf {
    fn new(
        orf_id: String,
        contig: String,
        start: usize,
        end: usize,
        strand: i8,
        protein: String,
        partial: bool,
    ) -> Self {
        Self {
            orf_id,
            contig,
            start,
            end,
            strand,
            protein,
            partial,
            hallmark_hits: HashMap::new(),
            family: None,
            family_bitscore: 0.0,
            family_evalue: f64::INFINITY,
            family_source: None,
            plv_mcp_bitscore: 0.0,
            plv_mcp_evalue: f64::INFINITY,
            nonplv_mcp_bitscore: 0.0,
            nonplv_mcp_evalue: f64::INFINITY,
            nonplv_mcp_name: None,
            best_pfam_acc: None,
            best_pfam_name: None,
            best_pfam_bitscore: 0.0,
            best_pfam_evalue: f64::INFINITY,
            best_pgap_acc: None,
            best_pgap_name: None,
            best_pgap_label: None,
            best_pgap_bitscore: 0.0,
            best_pgap_evalue: f64::INFINITY,
        }
    }

    fn is_plv_hallmark(&self) -> bool {
        self.family_source == Some("PLV_hallmark") && self.family.is_some()
    }

    fn use_pgap_fallback(&self) -> bool {
        if self.best_pgap_acc.is_none() {
            return false;
        }
        let Some(ref pfam_name) = self.best_pfam_name else {
            return true;
        };
        let lower = pfam_name.trim().to_ascii_lowercase();
        lower.starts_with("duf")
            || lower.starts_with("uncharacterized")
            || lower.starts_with("unknown")
            || lower.starts_with("hypothetical")
    }

    fn annotation_name(&self) -> &str {
        if self.is_plv_hallmark() {
            return self.family.as_deref().unwrap_or("hypothetical");
        }
        if self.use_pgap_fallback() {
            return self
                .best_pgap_label
                .as_deref()
                .or(self.best_pgap_name.as_deref())
                .or(self.best_pgap_acc.as_deref())
                .unwrap_or("hypothetical");
        }
        if let Some(ref pfam) = self.best_pfam_name {
            return pfam.as_str();
        }
        "hypothetical"
    }
}

#[derive(Debug, Clone)]
struct Candidate {
    contig: String,
    contig_length: usize,
    start: usize,
    end: usize,
    plv_score: f64,
    max_win_score: f64,
    plv_id: String,
    orfs: Vec<Orf>,
    tir: Option<TirPair>,
    tsd: Option<Tsd>,
    families: Vec<String>,
    gc: f64,
    biological_score: i32,
    category: &'static str,
    core_start: Option<usize>,
    core_end: Option<usize>,
    tir_geometry: f64,
    scan_start: Option<usize>,
    scan_end: Option<usize>,
    boundary_status: &'static str,
    boundary_unresolved: bool,
    boundary_conflicts: usize,
    partial_hallmarks: usize,
    context_orfs: Vec<Orf>,
    independent_support_windows: usize,
    tir_hallmark_distance_rejected: usize,
}

impl Candidate {
    fn length(&self) -> usize {
        self.end.saturating_sub(self.start) + 1
    }
}

fn window_starts(length: usize, width: usize, step: usize) -> Vec<usize> {
    if length == 0 {
        return Vec::new();
    }
    if length <= width {
        return vec![0];
    }
    let last = length - width;
    let mut starts = Vec::with_capacity(last / step + 2);
    let mut x = 0usize;
    while x <= last {
        starts.push(x);
        x += step;
    }
    if !last.is_multiple_of(step) {
        starts.push(last);
    }
    starts
}

fn window_count(length: usize, width: usize, step: usize) -> usize {
    if length == 0 {
        return 0;
    }
    let take = width.min(length);
    if length <= take {
        return 1;
    }
    let last = length - take;
    last / step + 1 + usize::from(!last.is_multiple_of(step))
}

fn expected_windows(fa: &GenomeFasta, width: usize, step: usize) -> usize {
    let mut total = 0usize;
    for rec in &fa.contigs {
        if rec.length == 0 {
            continue;
        }
        let eff = rec.length.min(width);
        total += window_count(rec.length, eff, step);
    }
    total
}

struct Scorer<'a> {
    model: &'a PlvModel,
    batch_size: usize,
    rc_average: bool,
    threads: usize,
}

impl<'a> Scorer<'a> {
    fn probabilities(&self, seqs: &[Vec<u8>]) -> Result<Vec<f64>, String> {
        let refs: Vec<&[u8]> = seqs.iter().map(|s| s.as_slice()).collect();
        let probs = self
            .model
            .predict_plv_probabilities(&refs, self.rc_average, self.threads)?;
        Ok(probs.into_iter().map(|p| p as f64).collect())
    }

    fn score_windows(
        &self,
        fa: &GenomeFasta,
        contig_idx: usize,
        start0: usize,
        end0: usize,
        width: usize,
        step: usize,
        max_n: f64,
        mut progress: Option<&mut ProgressBar<'_>>,
    ) -> Result<Vec<(usize, usize, f64)>, String> {
        let interval_len = end0.saturating_sub(start0);
        if interval_len == 0 {
            return Ok(Vec::new());
        }
        let take = width.min(interval_len);
        let batch_limit = self.batch_size.max(self.threads * 4);
        let mut results = Vec::new();
        let mut sequences: Vec<Vec<u8>> = Vec::with_capacity(batch_limit);
        let mut coords: Vec<(usize, usize)> = Vec::with_capacity(batch_limit);

        let flush = |sequences: &mut Vec<Vec<u8>>,
                     coords: &mut Vec<(usize, usize)>,
                     results: &mut Vec<(usize, usize, f64)>,
                     progress: &mut Option<&mut ProgressBar<'_>>|
         -> Result<(), String> {
            if sequences.is_empty() {
                return Ok(());
            }
            let scores = self.probabilities(sequences)?;
            for (&(s, e), p) in coords.iter().zip(scores) {
                results.push((s, e, p));
            }
            let n = coords.len();
            sequences.clear();
            coords.clear();
            if let Some(pb) = progress.as_deref_mut() {
                pb.update(n);
            }
            Ok(())
        };

        for rel in window_starts(interval_len, take, step) {
            let s = start0 + rel;
            let e = s + take;
            let seq = fa.fetch_by_index(contig_idx, s + 1, e)?;
            if seq.len() != e - s {
                return Err(format!(
                    "FASTA fetch returned wrong length for {}:{}-{}",
                    fa.contigs[contig_idx].name,
                    s + 1,
                    e
                ));
            }
            let acgt = seq
                .iter()
                .filter(|&&b| matches!(b, b'A' | b'C' | b'G' | b'T'))
                .count();
            let n_ambig = seq.len() - acgt;
            if (n_ambig as f64) / (seq.len() as f64) > max_n {
                if let Some(pb) = progress.as_deref_mut() {
                    pb.update(1);
                }
                continue;
            }
            coords.push((s, e));
            sequences.push(seq);
            if sequences.len() >= batch_limit {
                flush(&mut sequences, &mut coords, &mut results, &mut progress)?;
            }
        }
        flush(&mut sequences, &mut coords, &mut results, &mut progress)?;
        Ok(results)
    }
}

fn merge_intervals(records: &[(usize, usize)], gap: usize) -> Vec<(usize, usize)> {
    if records.is_empty() {
        return Vec::new();
    }
    let mut sorted = records.to_vec();
    sorted.sort_unstable();
    let mut out = vec![sorted[0]];
    for (s, e) in sorted.into_iter().skip(1) {
        let last = out.last_mut().unwrap();
        if s <= last.1 + gap {
            if e > last.1 {
                last.1 = e;
            }
        } else {
            out.push((s, e));
        }
    }
    out
}

fn aggregate_window_evidence(
    windows: &[(usize, usize, f64)],
    start0: usize,
    end0: usize,
    high_threshold: f64,
) -> (Option<f64>, Option<(usize, usize)>) {
    if end0 <= start0 {
        return (None, None);
    }
    let size = end0 - start0;
    let mut ds = vec![0.0f64; size + 1];
    let mut dw = vec![0.0f64; size + 1];
    for &(start, end, prob) in windows {
        if start >= end0 || end <= start0 {
            continue;
        }
        let w = end - start;
        let edge = (w as f64 * 0.15) as usize;
        let lo = start + edge;
        let hi = end - edge;
        for (ss, ee, weight) in [(start, lo, 0.5), (lo, hi, 1.0), (hi, end, 0.5)] {
            let a = ss.max(start0) - start0;
            let b = ee.min(end0).saturating_sub(start0);
            if b <= a {
                continue;
            }
            ds[a] += prob * weight;
            ds[b] -= prob * weight;
            dw[a] += weight;
            dw[b] -= weight;
        }
    }

    let mut cur_s = 0.0f64;
    let mut cur_w = 0.0f64;
    let mut sum_local = 0.0f64;
    let mut covered_count = 0usize;
    let mut first_strong: Option<usize> = None;
    let mut last_strong: Option<usize> = None;

    for i in 0..size {
        cur_s += ds[i];
        cur_w += dw[i];
        if cur_w > 1e-8 {
            let loc = (cur_s / cur_w).clamp(0.0, 1.0);
            sum_local += loc;
            covered_count += 1;
            if loc >= high_threshold {
                if first_strong.is_none() {
                    first_strong = Some(i);
                }
                last_strong = Some(i);
            }
        }
    }
    if covered_count == 0 {
        return (None, None);
    }
    let confidence = sum_local / (covered_count as f64);
    let core = match (first_strong, last_strong) {
        (Some(f), Some(l)) => Some((start0 + f + 1, start0 + l + 1)),
        _ => None,
    };
    (Some(confidence), core)
}

fn split_supported_regions(
    windows: &[(usize, usize, f64)],
    start: usize,
    end: usize,
    cfg: &Defaults,
) -> Vec<(usize, usize)> {
    let mut relevant: Vec<(usize, usize, f64)> = windows
        .iter()
        .copied()
        .filter(|&(s, e, _)| s < end && e > start)
        .collect();
    relevant.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

    let mut splits: Vec<usize> = Vec::new();
    let mut run: Vec<(usize, usize)> = Vec::new();
    let sentinel = (end, end, 1.0);
    for &(s, e, p) in relevant.iter().chain(std::iter::once(&sentinel)) {
        if p <= cfg.valley_score {
            run.push((s, e));
            continue;
        }
        if run.len() >= cfg.valley_min_windows {
            let mid = (run[0].0 + run[run.len() - 1].1) / 2;
            let has_left = relevant.iter().any(|&(x, _, z)| x < run[0].0 && z >= cfg.min_score);
            let has_right = relevant
                .iter()
                .any(|&(x, _, z)| x > run[run.len() - 1].0 && z >= cfg.min_score);
            if mid >= start + cfg.min_plv_length
                && mid + cfg.min_plv_length <= end
                && has_left
                && has_right
            {
                splits.push(mid);
            }
        }
        run.clear();
    }
    splits.sort_unstable();
    splits.dedup();
    let mut bounds = Vec::with_capacity(splits.len() + 2);
    bounds.push(start);
    bounds.extend(splits);
    bounds.push(end);
    bounds
        .windows(2)
        .filter_map(|w| {
            if w[1].saturating_sub(w[0]) >= cfg.min_plv_length {
                Some((w[0], w[1]))
            } else {
                None
            }
        })
        .collect()
}

fn scan_candidates(
    fa: &GenomeFasta,
    scorer: &Scorer<'_>,
    cfg: &Defaults,
    log: &Logger,
) -> Result<Vec<Candidate>, String> {
    let mut results: Vec<Candidate> = Vec::new();
    let mut n_coarse = 0usize;
    let mut n_seed = 0usize;
    let mut n_contigs = 0usize;
    let mut n_fine = 0usize;
    let mut oversized = 0usize;

    let total_expected = expected_windows(fa, cfg.window, cfg.step);
    let mut progress = ProgressBar::new("Window scan", total_expected, log);

    // Cross-contig coarse batching keeps all CPU threads saturated on fragmented assemblies
    // while keeping memory bounded and processing refined regions in exact contig order.
    let batch_limit = scorer.batch_size.max(scorer.threads * 4);
    let mut batch_seqs: Vec<Vec<u8>> = Vec::with_capacity(batch_limit);
    let mut batch_coords: Vec<(usize, usize, usize)> = Vec::with_capacity(batch_limit);
    let mut pending_islands: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();

    let flush_coarse = |batch_seqs: &mut Vec<Vec<u8>>,
                        batch_coords: &mut Vec<(usize, usize, usize)>,
                        pending_islands: &mut BTreeMap<usize, Vec<(usize, usize)>>,
                        n_coarse: &mut usize,
                        n_seed: &mut usize,
                        progress: &mut ProgressBar<'_>|
     -> Result<(), String> {
        if batch_seqs.is_empty() {
            return Ok(());
        }
        let scores = scorer.probabilities(batch_seqs)?;
        for (&(c_idx, s, e), p) in batch_coords.iter().zip(scores) {
            *n_coarse += 1;
            if p < cfg.min_score {
                continue;
            }
            *n_seed += 1;
            let islands = pending_islands.entry(c_idx).or_default();
            if let Some(last) = islands.last_mut() {
                if s <= last.1 + cfg.coarse_merge_gap {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            islands.push((s, e));
        }
        let n = batch_coords.len();
        batch_seqs.clear();
        batch_coords.clear();
        progress.update(n);
        Ok(())
    };

    let refine_contig = |contig_idx: usize,
                         islands: Vec<(usize, usize)>,
                         results: &mut Vec<Candidate>,
                         n_fine: &mut usize,
                         oversized: &mut usize|
     -> Result<(), String> {
        if islands.is_empty() {
            return Ok(());
        }
        let rec = &fa.contigs[contig_idx];
        let length = rec.length;

        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (s, e) in islands {
            let mut sub = s;
            while sub < e {
                let lo = sub.saturating_sub(cfg.refine_flank);
                let hi = (e.min(sub + cfg.max_coarse_island) + cfg.refine_flank).min(length);
                ranges.push((lo, hi));
                sub += cfg.max_coarse_island;
            }
        }
        ranges.sort_unstable();
        let mut bounded: Vec<(usize, usize)> = Vec::new();
        for (rs, re_) in ranges {
            if let Some(last) = bounded.last_mut() {
                if rs <= last.1 && re_ - last.0 <= cfg.max_coarse_island + 2 * cfg.refine_flank {
                    last.1 = last.1.max(re_);
                    continue;
                }
            }
            bounded.push((rs, re_));
        }

        let mut contig_regions: Vec<Candidate> = Vec::new();
        let mut fine_evidence: HashMap<(usize, usize), f64> = HashMap::new();
        for (rs, re_) in bounded {
            let fine = scorer.score_windows(
                fa,
                contig_idx,
                rs,
                re_,
                cfg.refine_window,
                cfg.refine_step,
                cfg.max_n_fraction,
                None,
            )?;
            *n_fine += fine.len();
            for &(ss, ee, pp) in &fine {
                fine_evidence.insert((ss, ee), pp);
            }
            if fine.is_empty() {
                continue;
            }
            let ext: Vec<(usize, usize)> = fine
                .iter()
                .filter(|&&(_, _, p)| p >= cfg.extend_score)
                .map(|&(s, e, _)| (s, e))
                .collect();
            let merged_ext = merge_intervals(&ext, cfg.refined_merge_gap);
            let mut groups = Vec::new();
            for (a, b) in merged_ext {
                groups.extend(split_supported_regions(&fine, a, b, cfg));
            }
            for (a, b) in groups {
                let mut local_max = f64::NEG_INFINITY;
                let mut has_local = false;
                for &(s, e, p) in &fine {
                    if s < b && e > a {
                        has_local = true;
                        if p > local_max {
                            local_max = p;
                        }
                    }
                }
                if !has_local || local_max < cfg.min_score {
                    continue;
                }
                let span = b - a;
                if span < cfg.min_plv_length {
                    continue;
                }
                if span > cfg.max_plv_length {
                    *oversized += 1;
                    continue;
                }
                let (Some(neural), core) =
                    aggregate_window_evidence(&fine, a, b, cfg.min_score)
                else {
                    continue;
                };
                let (cs, ce) = core.unwrap_or((a + 1, b));
                contig_regions.push(Candidate {
                    contig: rec.name.clone(),
                    contig_length: length,
                    start: a + 1,
                    end: b,
                    plv_score: neural,
                    max_win_score: local_max,
                    plv_id: String::new(),
                    orfs: Vec::new(),
                    tir: None,
                    tsd: None,
                    families: Vec::new(),
                    gc: f64::NAN,
                    biological_score: 0,
                    category: "",
                    core_start: Some(cs),
                    core_end: Some(ce),
                    tir_geometry: 0.0,
                    scan_start: Some(a + 1),
                    scan_end: Some(b),
                    boundary_status: "Window",
                    boundary_unresolved: false,
                    boundary_conflicts: 0,
                    partial_hallmarks: 0,
                    context_orfs: Vec::new(),
                    independent_support_windows: 0,
                    tir_hallmark_distance_rejected: 0,
                });
            }
        }

        contig_regions.sort_by(|a, b| a.start.cmp(&b.start).then(a.end.cmp(&b.end)));
        let mut consolidated: Vec<Candidate> = Vec::new();
        for cand in contig_regions {
            if let Some(old) = consolidated.last_mut() {
                if cand.start <= old.end + cfg.refined_merge_gap {
                    let new_end = old.end.max(cand.end);
                    if new_end - old.start + 1 <= cfg.max_plv_length {
                        let old_len = old.length() as f64;
                        let add_len = cand.length() as f64;
                        old.end = new_end;
                        old.plv_score =
                            (old.plv_score * old_len + cand.plv_score * add_len)
                                / (old_len + add_len).max(1.0);
                        old.max_win_score = old.max_win_score.max(cand.max_win_score);
                        old.core_start = Some(
                            old.core_start
                                .unwrap_or(old.start)
                                .min(cand.core_start.unwrap_or(cand.start)),
                        );
                        old.core_end = Some(
                            old.core_end
                                .unwrap_or(old.end)
                                .max(cand.core_end.unwrap_or(cand.end)),
                        );
                        old.scan_end = Some(new_end);
                        continue;
                    }
                }
            }
            consolidated.push(cand);
        }

        let evidence: Vec<(usize, usize, f64)> = fine_evidence
            .into_iter()
            .map(|((a, b), p)| (a, b, p))
            .collect();
        for cand in &mut consolidated {
            let overlapping: Vec<(usize, usize, f64)> = evidence
                .iter()
                .copied()
                .filter(|&(a, b, _)| a < cand.end && b >= cand.start)
                .collect();
            let (neural, core) =
                aggregate_window_evidence(&overlapping, cand.start - 1, cand.end, cfg.min_score);
            if let Some(neural) = neural {
                cand.plv_score = neural;
                cand.max_win_score = overlapping
                    .iter()
                    .map(|&(_, _, p)| p)
                    .fold(0.0f64, f64::max);
                let (cs, ce) = core.unwrap_or((cand.start, cand.end));
                cand.core_start = Some(cs);
                cand.core_end = Some(ce);
                cand.scan_start = Some(cand.start);
                cand.scan_end = Some(cand.end);
            }
        }
        results.extend(consolidated);
        Ok(())
    };

    for (contig_idx, rec) in fa.contigs.iter().enumerate() {
        let length = rec.length;
        if length == 0 {
            continue;
        }
        n_contigs += 1;
        let take = cfg.window.min(length);
        for rel in window_starts(length, take, cfg.step) {
            let s = rel;
            let e = s + take;
            let seq = fa.fetch_by_index(contig_idx, s + 1, e)?;
            if seq.len() != e - s {
                return Err(format!(
                    "FASTA fetch returned wrong length for {}:{}-{}",
                    rec.name,
                    s + 1,
                    e
                ));
            }
            let acgt = seq
                .iter()
                .filter(|&&b| matches!(b, b'A' | b'C' | b'G' | b'T'))
                .count();
            let n_ambig = seq.len() - acgt;
            if (n_ambig as f64) / (seq.len() as f64) > cfg.max_n_fraction {
                progress.update(1);
                continue;
            }
            batch_coords.push((contig_idx, s, e));
            batch_seqs.push(seq);
            if batch_seqs.len() >= batch_limit {
                flush_coarse(
                    &mut batch_seqs,
                    &mut batch_coords,
                    &mut pending_islands,
                    &mut n_coarse,
                    &mut n_seed,
                    &mut progress,
                )?;
                let ready: Vec<usize> = pending_islands
                    .keys()
                    .copied()
                    .take_while(|&k| k < contig_idx)
                    .collect();
                for k in ready {
                    if let Some(islands) = pending_islands.remove(&k) {
                        refine_contig(k, islands, &mut results, &mut n_fine, &mut oversized)?;
                    }
                }
            }
        }
    }

    flush_coarse(
        &mut batch_seqs,
        &mut batch_coords,
        &mut pending_islands,
        &mut n_coarse,
        &mut n_seed,
        &mut progress,
    )?;
    for (k, islands) in pending_islands {
        refine_contig(k, islands, &mut results, &mut n_fine, &mut oversized)?;
    }

    progress.close();
    log.info(&format!(
        "Genome screening complete | contigs={} | coarse_windows={} | seed_windows={} | \
         refined_windows={} | regions={} | oversized_excluded={}",
        fmt_commas(n_contigs),
        fmt_commas(n_coarse),
        fmt_commas(n_seed),
        fmt_commas(n_fine),
        fmt_commas(results.len()),
        fmt_commas(oversized),
    ));
    Ok(results)
}

fn adaptive_refine_candidates(
    fa: &GenomeFasta,
    scorer: &Scorer<'_>,
    candidates: &mut [Candidate],
    cfg: &Defaults,
    log: &Logger,
) -> Result<(), String> {
    if !cfg.adaptive_edge || candidates.is_empty() {
        return Ok(());
    }
    let width = cfg.refine_window;
    let step = cfg.adaptive_step;
    let flank = cfg.adaptive_flank;
    let batch_limit = scorer.batch_size.max(scorer.threads * 4);
    let mut by_edge: HashMap<(usize, u8), Vec<(usize, usize, f64)>> = HashMap::new();
    let mut batch_seqs: Vec<Vec<u8>> = Vec::with_capacity(batch_limit);
    let mut batch_meta: Vec<((usize, u8), usize, usize)> = Vec::with_capacity(batch_limit);

    let flush = |batch_seqs: &mut Vec<Vec<u8>>,
                 batch_meta: &mut Vec<((usize, u8), usize, usize)>,
                 by_edge: &mut HashMap<(usize, u8), Vec<(usize, usize, f64)>>|
     -> Result<(), String> {
        if batch_seqs.is_empty() {
            return Ok(());
        }
        let scores = scorer.probabilities(batch_seqs)?;
        if scores.len() != batch_meta.len() {
            return Err("Adaptive inference returned an unexpected number of scores".into());
        }
        for (&(key, s, e), p) in batch_meta.iter().zip(scores) {
            by_edge.entry(key).or_default().push((s, e, p));
        }
        batch_seqs.clear();
        batch_meta.clear();
        Ok(())
    };

    for (index, cand) in candidates.iter().enumerate() {
        if cand.contig_length <= width {
            continue;
        }
        let cidx = fa.contig_index(&cand.contig).unwrap();
        for side in [0u8, 1u8] {
            let edge0 = if side == 0 { cand.start - 1 } else { cand.end };
            let anchor = if side == 0 {
                edge0
            } else {
                edge0.saturating_sub(width)
            };
            let first = anchor.saturating_sub(flank);
            let last = (anchor + flank).min(cand.contig_length - width);
            if last <= first {
                continue;
            }
            let interval = last + width - first;
            let take = width.min(interval);
            for rel in window_starts(interval, take, step) {
                let start0 = first + rel;
                let end0 = start0 + take;
                let seq = fa.fetch_by_index(cidx, start0 + 1, end0)?;
                if seq.len() != end0 - start0 {
                    return Err(format!(
                        "FASTA fetch returned wrong length for {}:{}-{}",
                        cand.contig,
                        start0 + 1,
                        end0
                    ));
                }
                let acgt = seq
                    .iter()
                    .filter(|&&b| matches!(b, b'A' | b'C' | b'G' | b'T'))
                    .count();
                if ((seq.len() - acgt) as f64) / (seq.len() as f64) > cfg.max_n_fraction {
                    continue;
                }
                batch_seqs.push(seq);
                batch_meta.push(((index, side), start0, end0));
                if batch_seqs.len() >= batch_limit {
                    flush(&mut batch_seqs, &mut batch_meta, &mut by_edge)?;
                }
            }
        }
    }
    flush(&mut batch_seqs, &mut batch_meta, &mut by_edge)?;

    let mut adjusted = 0usize;
    for (index, cand) in candidates.iter_mut().enumerate() {
        if cand.contig_length <= width {
            continue;
        }
        let old = (cand.start, cand.end);
        for side in [0u8, 1u8] {
            let edge0 = if side == 0 { cand.start - 1 } else { cand.end };
            let anchor = if side == 0 {
                edge0
            } else {
                edge0.saturating_sub(width)
            };
            let Some(mut windows) = by_edge.remove(&(index, side)) else {
                continue;
            };
            windows.sort_by_key(|w| w.0);
            if windows.len() < 3 {
                continue;
            }
            let mut crossings: Vec<(f64, usize)> = Vec::new();
            for pair in windows.windows(2) {
                let a = pair[0];
                let b = pair[1];
                if side == 0 && a.2 < cfg.extend_score && b.2 >= cfg.extend_score {
                    let mid = (a.0 as f64 + b.0 as f64) / 2.0;
                    crossings.push(((mid - anchor as f64).abs(), py_round(mid) as usize));
                } else if side == 1 && a.2 >= cfg.extend_score && b.2 < cfg.extend_score {
                    let mid = (a.1 as f64 + b.1 as f64) / 2.0;
                    crossings.push(((mid - edge0 as f64).abs(), py_round(mid) as usize));
                }
            }
            if crossings.is_empty() {
                continue;
            }
            crossings.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)));
            let boundary = crossings[0].1;
            if side == 0 {
                let new_start = boundary + 1;
                if new_start < cand.end
                    && new_start <= cand.core_start.unwrap_or(cand.end)
                    && (cfg.min_plv_length..=cfg.max_plv_length)
                        .contains(&(cand.end - new_start + 1))
                {
                    cand.start = new_start;
                }
            } else {
                let new_end = boundary;
                if new_end > cand.start
                    && new_end >= cand.core_end.unwrap_or(cand.start)
                    && (cfg.min_plv_length..=cfg.max_plv_length)
                        .contains(&(new_end - cand.start + 1))
                {
                    cand.end = new_end;
                }
            }
        }
        if (cand.start, cand.end) != old {
            cand.scan_start = Some(cand.start);
            cand.scan_end = Some(cand.end);
            cand.boundary_unresolved = false;
            adjusted += 1;
        }
    }
    log.info(&format!(
        "Adaptive boundary localization complete | regions={} | adjusted={} | step={} bp",
        candidates.len(),
        adjusted,
        step
    ));
    Ok(())
}

/// Python-compatible round-half-to-even for non-negative floats.
#[inline]
fn py_round(x: f64) -> f64 {
    x.round_ties_even()
}

fn scan_hallmarks(
    orfs: &mut HashMap<String, Orf>,
    hmm_path: &Path,
    evalue: f64,
    threads: usize,
    log: &Logger,
) -> Result<(usize, usize), String> {
    let profile_names = hmm_profile_names(hmm_path)?;
    if !profile_names.iter().any(|n| n == MCP_LABEL) {
        return Err(format!(
            "{} does not contain an exact 'MCP' profile; \
             MCP is required in the reference HMM collection for competing-MCP annotation",
            hmm_path.display()
        ));
    }
    let (batch, skipped) = digitize_proteins(
        orfs.values()
            .map(|o| (o.orf_id.as_str(), o.protein.as_str())),
    );
    if skipped > 0 {
        log.info(&format!("HMM input preparation | skipped_orfs={skipped}"));
    }

    let mut n_hits = 0usize;
    let mut orfs_hit: HashSet<String> = HashSet::new();
    hmmsearch_file(hmm_path, &batch, evalue, threads, |hit| {
        if let Some(o) = orfs.get_mut(&hit.target_name) {
            let replace = match o.hallmark_hits.get(&hit.hmm_name) {
                None => true,
                Some(&(prev_score, _)) => hit.bitscore > prev_score,
            };
            if replace {
                o.hallmark_hits
                    .insert(hit.hmm_name.clone(), (hit.bitscore, hit.evalue));
            }
            n_hits += 1;
            orfs_hit.insert(hit.target_name);
        }
    })?;

    let missing_expected: Vec<&str> = PLV_HALLMARK_ORDER[..10]
        .iter()
        .copied()
        .filter(|name| !profile_names.iter().any(|p| p == name))
        .collect();
    if !missing_expected.is_empty() {
        log.info(&format!(
            "Hallmark database | missing_expected_profiles={}",
            missing_expected.join(", ")
        ));
    }
    Ok((n_hits, orfs_hit.len()))
}

fn scan_nonplv_mcp(
    orfs: &mut HashMap<String, Orf>,
    hmm_path: &Path,
    evalue: f64,
    threads: usize,
) -> Result<usize, String> {
    let (batch, _) = digitize_proteins(
        orfs.values()
            .map(|o| (o.orf_id.as_str(), o.protein.as_str())),
    );
    let mut n_hits = 0usize;
    let n_models = hmmsearch_file(hmm_path, &batch, evalue, threads, |hit| {
        if let Some(o) = orfs.get_mut(&hit.target_name) {
            if hit.bitscore > o.nonplv_mcp_bitscore {
                o.nonplv_mcp_bitscore = hit.bitscore;
                o.nonplv_mcp_evalue = hit.evalue;
                o.nonplv_mcp_name = Some(hit.hmm_name);
            }
            n_hits += 1;
        }
    })?;
    if n_models == 0 {
        return Err(format!("No HMM profiles found in {}", hmm_path.display()));
    }
    Ok(n_hits)
}

fn classify_hallmarks(orfs: &mut HashMap<String, Orf>, mcp_score_margin: f64) {
    for o in orfs.values_mut() {
        o.family = None;
        o.family_bitscore = 0.0;
        o.family_evalue = f64::INFINITY;
        o.family_source = None;
        o.plv_mcp_bitscore = 0.0;
        o.plv_mcp_evalue = f64::INFINITY;

        if let Some(&(score, ev)) = o.hallmark_hits.get(MCP_LABEL) {
            o.plv_mcp_bitscore = score;
            o.plv_mcp_evalue = ev;
            if o.nonplv_mcp_bitscore <= 0.0 || score > o.nonplv_mcp_bitscore + mcp_score_margin {
                o.family = Some(MCP_LABEL.to_string());
                o.family_bitscore = score;
                o.family_evalue = ev;
                o.family_source = Some("PLV_hallmark");
            }
        }

        if o.family.is_none() {
            let mut best: Option<(String, f64, f64)> = None;
            for (name, &(score, ev)) in &o.hallmark_hits {
                if name == MCP_LABEL {
                    continue;
                }
                let better = match &best {
                    None => true,
                    Some((_, bs, bev)) => {
                        score > *bs || (score == *bs && ev < *bev)
                    }
                };
                if better {
                    best = Some((name.clone(), score, ev));
                }
            }
            if let Some((name, score, ev)) = best {
                o.family = Some(name);
                o.family_bitscore = score;
                o.family_evalue = ev;
                o.family_source = Some("PLV_hallmark");
            }
        }
    }
}

fn tir_intersects_orf(tir: &TirPair, orf: &Orf) -> bool {
    (orf.start <= tir.left_end && orf.end >= tir.left_start)
        || (orf.start <= tir.right_end && orf.end >= tir.right_start)
}

fn marker_spans_near_boundary(c: &Candidate, orfs: &[Orf], cfg: &Defaults) -> (usize, usize) {
    let mut left = c.start;
    let mut right = c.end;
    for o in orfs {
        if !o.is_plv_hallmark() || o.partial {
            continue;
        }
        if o.end < c.start || o.start > c.end {
            continue;
        }
        if o.start < c.start && c.start - o.start <= cfg.orf_max_extension {
            left = left.min(o.start);
        }
        if o.end > c.end && o.end - c.end <= cfg.orf_max_extension {
            right = right.max(o.end);
        }
    }
    if right - left + 1 > cfg.max_plv_length {
        return (c.start, c.end);
    }
    (left.max(1), right.min(c.contig_length))
}

fn collect_full_interval_orfs(c: &mut Candidate, predicted_orfs: &[Orf]) {
    let mut orfs: Vec<Orf> = predicted_orfs
        .iter()
        .filter(|o| {
            c.start <= o.start
                && o.end <= c.end
                && c.tir.as_ref().map(|t| !tir_intersects_orf(t, o)).unwrap_or(true)
        })
        .cloned()
        .collect();
    orfs.sort_by(|a, b| {
        a.start
            .cmp(&b.start)
            .then(a.end.cmp(&b.end))
            .then(a.strand.cmp(&b.strand))
    });
    let mut fams: Vec<String> = orfs
        .iter()
        .filter(|o| o.is_plv_hallmark())
        .filter_map(|o| o.family.clone())
        .collect();
    fams.sort_by(|a, b| cmp_hallmark(a, b));
    fams.dedup();

    c.boundary_conflicts = predicted_orfs
        .iter()
        .filter(|o| {
            o.is_plv_hallmark()
                && o.start <= c.end
                && o.end >= c.start
                && (o.start < c.start || o.end > c.end)
        })
        .count();
    c.partial_hallmarks = orfs
        .iter()
        .filter(|o| o.is_plv_hallmark() && o.partial)
        .count();
    c.orfs = orfs;
    c.families = fams;
    c.boundary_status = if c.tir.is_some() { "TIR" } else { "Window" };
}

fn annotate_candidates(
    fa: &GenomeFasta,
    candidates: &mut [Candidate],
    db: &Path,
    threads: usize,
    cfg: &Defaults,
    host: &HashMap<String, Vec<(usize, usize)>>,
    log: &Logger,
) -> Result<(), String> {
    if candidates.is_empty() {
        log.info("Gene prediction and hallmark screening complete | regions=0 | orfs=0");
        return Ok(());
    }
    let flank = cfg.orf_flank;

    // Fetch sequences first, then call Prodigal in parallel across candidates
    let jobs: Vec<(usize, String, usize, Vec<u8>)> = candidates
        .iter()
        .enumerate()
        .map(|(idx, c)| {
            let left = c.start.saturating_sub(flank).max(1);
            let right = (c.end + flank).min(c.contig_length);
            let seq = fa.fetch(&c.contig, left, right)?;
            Ok((idx + 1, c.contig.clone(), left, seq))
        })
        .collect::<Result<Vec<_>, String>>()?;

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| format!("Failed building thread pool: {e}"))?;

    let per_cand_raw: Vec<(usize, Vec<Orf>)> = pool.install(|| {
        jobs.par_iter()
            .map(|(cand_idx, contig, left, seq)| {
                if seq.len() < 90 {
                    return (*cand_idx, Vec::new());
                }
                let genes = find_genes_meta(seq);
                let mut out = Vec::with_capacity(genes.len());
                for (j, g) in genes.into_iter().enumerate() {
                    let start = left + g.begin - 1;
                    let end = left + g.end - 1;
                    let orf_id = format!("cand{:06}_orf{:05}", cand_idx, j + 1);
                    out.push(Orf::new(
                        orf_id,
                        contig.clone(),
                        start,
                        end,
                        g.strand,
                        g.protein,
                        g.partial,
                    ));
                }
                (*cand_idx, out)
            })
            .collect()
    });

    let mut all_orfs: HashMap<String, Orf> = HashMap::new();
    let mut per_cand_ids: HashMap<usize, Vec<String>> = HashMap::new();
    for (cand_idx, orf_list) in per_cand_raw {
        let mut ids = Vec::with_capacity(orf_list.len());
        for o in orf_list {
            ids.push(o.orf_id.clone());
            all_orfs.insert(o.orf_id.clone(), o);
        }
        per_cand_ids.insert(cand_idx, ids);
    }

    if !all_orfs.is_empty() {
        scan_hallmarks(
            &mut all_orfs,
            &db.join("PLV_hallmarks.hmm"),
            cfg.hmm_evalue,
            threads,
            log,
        )?;
        scan_nonplv_mcp(
            &mut all_orfs,
            &db.join("MCP_nonPLV.hmm"),
            cfg.hmm_evalue,
            threads,
        )?;
        classify_hallmarks(&mut all_orfs, 0.0);
    }

    let mut expanded = 0usize;
    let mut conflicts = 0usize;
    let mut partial = 0usize;
    for (idx, c) in candidates.iter_mut().enumerate() {
        let cand_idx = idx + 1;
        let ids = per_cand_ids.get(&cand_idx).cloned().unwrap_or_default();
        let cand_orfs: Vec<Orf> = ids
            .iter()
            .filter_map(|id| all_orfs.get(id).cloned())
            .collect();
        let original = (c.start, c.end);
        let (mut left, mut right) = marker_spans_near_boundary(c, &cand_orfs, cfg);
        if let Some(h_ivs) = host.get(&c.contig) {
            if host_overlap_bp(h_ivs, left, right) > cfg.host_gene_max_overlap_bp {
                left = original.0;
                right = original.1;
            }
        }
        c.start = left;
        c.end = right;
        if left < original.0 || right > original.1 {
            expanded += 1;
        }
        c.context_orfs = cand_orfs.clone();
        collect_full_interval_orfs(c, &cand_orfs);
        if c.boundary_unresolved && c.tir.is_none() {
            c.boundary_status = "Unresolved";
        }
        let seq = fa.fetch(&c.contig, c.start, c.end)?;
        c.gc = gc_of_seq(&seq);
        conflicts += c.boundary_conflicts;
        partial += c.partial_hallmarks;
    }

    log.info(&format!(
        "ORF-aware boundary refinement complete | regions={} | extended={} | \
         hallmark_boundary_conflicts={} | partial_hallmark_orfs={} | predicted_orfs={} | \
         prediction_failures=0",
        candidates.len(),
        expanded,
        conflicts,
        partial,
        all_orfs.len(),
    ));
    Ok(())
}

fn tir_quality(t: &TirPair) -> f64 {
    0.8 * (t.tir_identity / 100.0) + 0.2 * (t.tir_length.min(1000) as f64) / 1000.0
}

fn tsd_for_boundaries(
    fa: &GenomeFasta,
    contig: &str,
    contig_length: usize,
    ls: usize,
    re: usize,
    cfg: &Defaults,
) -> Result<Option<Tsd>, String> {
    if ls <= 1 || re >= contig_length {
        return Ok(None);
    }
    let left = fa.fetch(contig, ls.saturating_sub(50).max(1), ls - 1)?;
    let right = fa.fetch(contig, re + 1, (re + 50).min(contig_length))?;
    if left.is_empty() || right.is_empty() {
        return Ok(None);
    }
    Ok(find_tsd(
        &left,
        &right,
        cfg.tsd_min,
        cfg.tsd_max,
        cfg.tsd_max_slide,
    ))
}

fn candidate_hallmark_core(cand: &Candidate) -> Vec<&Orf> {
    let markers: Vec<&Orf> = cand.orfs.iter().filter(|o| o.is_plv_hallmark()).collect();
    if !markers.is_empty() {
        return markers;
    }
    let scan_start = cand.scan_start.unwrap_or(cand.start);
    let scan_end = cand.scan_end.unwrap_or(cand.end);
    cand.context_orfs
        .iter()
        .filter(|o| o.is_plv_hallmark() && o.start <= scan_end && o.end >= scan_start)
        .collect()
}

type EvaluatedTir = (f64, TirPair, Option<Tsd>, f64);

fn evaluate_tirs_for_candidate(
    pairs: &[TirPair],
    offset1: usize,
    region_seq: &[u8],
    cand: &mut Candidate,
    cfg: &Defaults,
    fa: &GenomeFasta,
    forbidden: &mut HashSet<(usize, usize)>,
) -> Result<Vec<EvaluatedTir>, String> {
    let mut viable: Vec<EvaluatedTir> = Vec::new();
    let scan_start = cand.scan_start.unwrap_or(cand.start);
    let scan_end = cand.scan_end.unwrap_or(cand.end);
    let scan_len = scan_end - scan_start + 1;
    let markers: Vec<(usize, usize)> = candidate_hallmark_core(cand)
        .into_iter()
        .map(|o| (o.start, o.end))
        .collect();
    let hallmark_start = markers.iter().map(|&(s, _)| s).min();
    let hallmark_end = markers.iter().map(|&(_, e)| e).max();
    let max_ext = cfg.tir_max_hallmark_extension;

    for t in pairs {
        if !(1 <= t.left_start
            && t.left_start <= t.left_end
            && t.left_end < t.right_start
            && t.right_start <= t.right_end
            && t.right_end <= region_seq.len())
        {
            continue;
        }
        let ls = t.left_start + offset1 - 1;
        let le = t.left_end + offset1 - 1;
        let rs = t.right_start + offset1 - 1;
        let re = t.right_end + offset1 - 1;
        if forbidden.contains(&(ls, re)) {
            continue;
        }
        let span = re - ls + 1;
        let r_len = t.right_end - t.right_start + 1;
        if !(cfg.tir_min_len <= t.tir_length
            && t.tir_length <= cfg.tir_max_len
            && cfg.tir_min_len <= r_len
            && r_len <= cfg.tir_max_len
            && t.tir_identity >= cfg.tir_min_id
            && cfg.tir_min_insert <= t.insert_size
            && t.insert_size <= cfg.tir_max_insert
            && cfg.min_plv_length <= span
            && span <= cfg.max_plv_length)
        {
            continue;
        }
        let lseq = &region_seq[t.left_start - 1..t.left_end];
        let rseq = &region_seq[t.right_start - 1..t.right_end];
        if tir_is_low_complexity(
            lseq,
            cfg.tir_min_entropy,
            cfg.tir_max_kmer_frac,
            cfg.tir_max_tandem_frac,
            cfg.tir_max_tandem_period,
        ) || tir_is_low_complexity(
            rseq,
            cfg.tir_min_entropy,
            cfg.tir_max_kmer_frac,
            cfg.tir_max_tandem_frac,
            cfg.tir_max_tandem_period,
        ) {
            continue;
        }

        let ov_end = scan_end.min(re);
        let ov_start = scan_start.max(ls);
        let overlap = if ov_end >= ov_start {
            ov_end - ov_start + 1
        } else {
            0
        };
        if (overlap as f64) / (scan_len.max(1) as f64) < cfg.min_tir_coverage {
            continue;
        }

        let absolute = TirPair {
            left_start: ls,
            left_end: le,
            right_start: rs,
            right_end: re,
            tir_length: t.tir_length,
            insert_size: t.insert_size,
            tir_identity: t.tir_identity,
            score: t.score,
            matches: t.matches,
            total: t.total,
            gaps: t.gaps,
            tir_evalue: t.tir_evalue,
        };
        if cand
            .context_orfs
            .iter()
            .any(|o| o.is_plv_hallmark() && tir_intersects_orf(&absolute, o))
        {
            continue;
        }

        let mut distance_penalty = 0.0f64;
        if !markers.is_empty() {
            if markers.iter().any(|&(ms, me)| !(le < ms && me < rs)) {
                continue;
            }
            let left_ext = hallmark_start.unwrap().saturating_sub(le + 1);
            let right_ext = rs.saturating_sub(hallmark_end.unwrap() + 1);
            let max_gap = left_ext.max(right_ext);
            if max_gap > max_ext {
                forbidden.insert((ls, re));
                cand.tir_hallmark_distance_rejected += 1;
                continue;
            }
            distance_penalty = 1.5
                * (0.7 * (max_gap as f64) / (max_ext as f64)
                    + 0.3 * ((left_ext + right_ext) as f64) / (2.0 * max_ext as f64));
        }

        let tsd = tsd_for_boundaries(fa, &cand.contig, cand.contig_length, ls, re, cfg)?;
        let edge_dist = ls.abs_diff(scan_start) + re.abs_diff(scan_end);
        let geometry = (1.0 - (edge_dist as f64) / ((scan_len * 2).max(10000) as f64)).max(0.0);
        let tsd_bonus = match &tsd {
            Some(t) if t.length >= 5 && t.mismatches == 0 => 0.9,
            _ => 0.0,
        };
        let rank = 5.0 * tir_quality(&absolute) + tsd_bonus + 0.7 * geometry - distance_penalty;
        viable.push((rank, absolute, tsd, geometry));
    }

    viable.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then(b.1.tir_identity.total_cmp(&a.1.tir_identity))
            .then(a.1.tir_length.cmp(&b.1.tir_length))
    });
    Ok(viable)
}

fn annotate_tir_context(
    fa: &GenomeFasta,
    contig: &str,
    contig_length: usize,
    start: usize,
    end: usize,
    db: &Path,
    threads: usize,
    cfg: &Defaults,
    log: &Logger,
) -> Result<Vec<Orf>, String> {
    let left = start.saturating_sub(cfg.orf_flank).max(1);
    let right = (end + cfg.orf_flank).min(contig_length);
    let seq = fa.fetch(contig, left, right)?;
    let genes = find_genes_meta(&seq);
    let mut found: HashMap<String, Orf> = HashMap::new();
    for (j, g) in genes.into_iter().enumerate() {
        let orf = Orf::new(
            format!("tir_{contig}_{start}_{}", j + 1),
            contig.to_string(),
            left + g.begin - 1,
            left + g.end - 1,
            g.strand,
            g.protein,
            g.partial,
        );
        found.insert(orf.orf_id.clone(), orf);
    }
    if !found.is_empty() {
        scan_hallmarks(
            &mut found,
            &db.join("PLV_hallmarks.hmm"),
            cfg.hmm_evalue,
            threads,
            log,
        )?;
        scan_nonplv_mcp(
            &mut found,
            &db.join("MCP_nonPLV.hmm"),
            cfg.hmm_evalue,
            threads,
        )?;
        classify_hallmarks(&mut found, 0.0);
    }
    Ok(found.into_values().collect())
}

fn refine_tir_tsd(
    fa: &GenomeFasta,
    candidates: &mut [Candidate],
    cfg: &Defaults,
    db: &Path,
    threads: usize,
    log: &Logger,
) -> Result<(), String> {
    if !cfg.tir_tsd {
        return Ok(());
    }
    if candidates.is_empty() {
        log.info("TIR/TSD identification complete | evaluated=0 | TIR_supported=0");
        return Ok(());
    }

    // Fetch all TIR search windows and run in-process blastn-fast in parallel!
    let jobs: Vec<(usize, Vec<u8>)> = candidates
        .iter()
        .map(|c| {
            let left = c.start.saturating_sub(cfg.max_tir_flank).max(1);
            let right = (c.end + cfg.max_tir_flank).min(c.contig_length);
            let seq = fa.fetch(&c.contig, left, right)?;
            Ok((left, seq))
        })
        .collect::<Result<Vec<_>, String>>()?;

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| format!("Failed building TIR thread pool: {e}"))?;

    let all_pairs: Vec<Vec<TirPair>> = pool.install(|| {
        jobs.par_iter()
            .map(|(_, seq)| blastn_self_tir(seq))
            .collect::<Result<Vec<_>, String>>()
    })?;

    let mut hits = 0usize;
    for (cand, ((left, seq), pairs)) in candidates
        .iter_mut()
        .zip(jobs.into_iter().zip(all_pairs.into_iter()))
    {
        cand.tir_hallmark_distance_rejected = 0;
        let mut forbidden: HashSet<(usize, usize)> = HashSet::new();
        let original = (cand.start, cand.end);
        let viable =
            evaluate_tirs_for_candidate(&pairs, left, &seq, cand, cfg, fa, &mut forbidden)?;

        let mut tried = 0usize;
        for (_, tir, tsd, geom) in viable {
            if tried >= 12 {
                break;
            }
            if forbidden.contains(&(tir.left_start, tir.right_end)) {
                continue;
            }
            tried += 1;

            let current_left = original.0.saturating_sub(cfg.orf_flank).max(1);
            let current_right = (original.1 + cfg.orf_flank).min(cand.contig_length);
            let new_orfs = if tir.left_start < current_left || tir.right_end > current_right {
                annotate_tir_context(
                    fa,
                    &cand.contig,
                    cand.contig_length,
                    tir.left_start,
                    tir.right_end,
                    db,
                    threads,
                    cfg,
                    log,
                )?
            } else {
                cand.context_orfs.clone()
            };

            let scan_s = cand.scan_start.unwrap_or(cand.start);
            let scan_e = cand.scan_end.unwrap_or(cand.end);
            let crossing = new_orfs
                .iter()
                .any(|o| o.is_plv_hallmark() && tir_intersects_orf(&tir, o))
                || new_orfs.iter().any(|o| {
                    o.is_plv_hallmark()
                        && o.start <= scan_e
                        && o.end >= scan_s
                        && !(tir.left_end < o.start && o.end < tir.right_start)
                });
            if crossing {
                forbidden.insert((tir.left_start, tir.right_end));
                continue;
            }

            cand.tir_geometry = geom;
            cand.context_orfs = new_orfs.clone();
            cand.start = tir.left_start;
            cand.end = tir.right_end;
            cand.tir = Some(tir);
            cand.tsd = tsd;
            collect_full_interval_orfs(cand, &new_orfs);
            let sub = fa.fetch(&cand.contig, cand.start, cand.end)?;
            cand.gc = gc_of_seq(&sub);
            hits += 1;
            break;
        }
        if cand.tir.is_none() {
            cand.tir_geometry = 0.0;
        }
    }

    let distance_rejected: usize = candidates
        .iter()
        .map(|c| c.tir_hallmark_distance_rejected)
        .sum();
    let unresolved_distance = candidates
        .iter()
        .filter(|c| c.tir.is_none() && c.tir_hallmark_distance_rejected > 0)
        .count();
    log.info(&format!(
        "TIR/TSD identification complete | evaluated={} | TIR_supported={} | \
         hallmark_distance_rejected_pairs={} | no_TIR_after_distance_filter={}",
        candidates.len(),
        hits,
        distance_rejected,
        unresolved_distance
    ));
    Ok(())
}

fn validate_tir_gene_boundaries(candidates: &[Candidate]) -> Result<(), String> {
    for c in candidates {
        let Some(ref tir) = c.tir else { continue };
        for o in &c.context_orfs {
            if o.is_plv_hallmark() && tir_intersects_orf(tir, o) {
                return Err(format!(
                    "TIR intersects ORF {} at {}:{}-{}; the TIR boundary must be rejected before output",
                    o.orf_id, c.contig, o.start, o.end
                ));
            }
        }
    }
    Ok(())
}

fn remove_host_overlaps(
    candidates: Vec<Candidate>,
    host: &HashMap<String, Vec<(usize, usize)>>,
    max_bp: usize,
    log: &Logger,
) -> Vec<Candidate> {
    let mut kept = Vec::new();
    let mut excluded = 0usize;
    for c in candidates {
        let bp = host
            .get(&c.contig)
            .map(|ivs| host_overlap_bp(ivs, c.start, c.end))
            .unwrap_or(0);
        if bp > max_bp {
            excluded += 1;
        } else {
            kept.push(c);
        }
    }
    log.info(&format!(
        "Host-gene exclusion complete | retained={} | excluded={}",
        kept.len(),
        excluded
    ));
    kept
}

fn candidate_marker_coords(c: &Candidate) -> HashSet<(&str, usize, usize)> {
    c.orfs
        .iter()
        .filter(|o| o.is_plv_hallmark())
        .filter_map(|o| o.family.as_deref().map(|f| (f, o.start, o.end)))
        .collect()
}

fn same_element(a: &Candidate, b: &Candidate) -> bool {
    if a.contig != b.contig {
        return false;
    }
    let ov_end = a.end.min(b.end);
    let ov_start = a.start.max(b.start);
    if ov_end < ov_start {
        return false;
    }
    let inter = ov_end - ov_start + 1;
    let reciprocal = (inter as f64) / (a.length().max(b.length()) as f64);
    if reciprocal >= 0.90 && a.start.abs_diff(b.start) <= 1024 && a.end.abs_diff(b.end) <= 1024 {
        return true;
    }
    let ma = candidate_marker_coords(a);
    let mb = candidate_marker_coords(b);
    let has_shared = ma.iter().any(|x| mb.contains(x));
    has_shared && (inter as f64) / (a.length().min(b.length()) as f64) >= 0.95
}

fn deduplicate_candidates(mut candidates: Vec<Candidate>, log: &Logger) -> Vec<Candidate> {
    let input_n = candidates.len();
    candidates.sort_by(|a, b| {
        let a_cap = a.families.iter().filter(|f| is_core_capsid(f)).count();
        let b_cap = b.families.iter().filter(|f| is_core_capsid(f)).count();
        (b_cap > 0)
            .cmp(&(a_cap > 0))
            .then(b_cap.cmp(&a_cap))
            .then(b.tir.is_some().cmp(&a.tir.is_some()))
            .then(b.families.len().cmp(&a.families.len()))
            .then(b.max_win_score.total_cmp(&a.max_win_score))
            .then(a.length().cmp(&b.length()))
    });

    let mut kept: Vec<Candidate> = Vec::new();
    let mut removed = 0usize;
    for c in candidates {
        if kept.iter().any(|old| same_element(&c, old)) {
            removed += 1;
            continue;
        }
        kept.push(c);
    }
    log.info(&format!(
        "Duplicate resolution complete | input={} | retained={} | duplicates={}",
        input_n,
        kept.len(),
        removed
    ));
    kept
}

fn distinct_positive_windows(windows: &[(usize, usize, f64)], threshold: f64, step: usize) -> usize {
    let mut sorted = windows.to_vec();
    sorted.sort_by(|a, b| b.2.total_cmp(&a.2));
    let mut selected: Vec<f64> = Vec::new();
    for (a, b, p) in sorted {
        if p < threshold {
            break;
        }
        let center = (a as f64 + b as f64) / 2.0;
        let min_sep = (step as f64).max((b - a) as f64 / 2.0);
        if selected.iter().all(|&old| (center - old).abs() >= min_sep) {
            selected.push(center);
        }
    }
    selected.len()
}

fn refresh_final_window_support(
    fa: &GenomeFasta,
    scorer: &Scorer<'_>,
    candidates: &mut [Candidate],
    cfg: &Defaults,
    log: &Logger,
) -> Result<(), String> {
    let mut evaluated = 0usize;
    let mut unscorable = 0usize;
    for c in candidates.iter_mut() {
        if !c.families.is_empty() || c.tir.is_none() {
            continue;
        }
        evaluated += 1;
        let cidx = fa.contig_index(&c.contig).unwrap();
        let windows = scorer.score_windows(
            fa,
            cidx,
            c.start - 1,
            c.end,
            cfg.refine_window,
            cfg.refine_step,
            cfg.max_n_fraction,
            None,
        )?;
        let (regional, _) =
            aggregate_window_evidence(&windows, c.start - 1, c.end, cfg.min_score);
        if let Some(reg) = regional {
            c.plv_score = reg;
            c.max_win_score = windows.iter().map(|w| w.2).fold(0.0f64, f64::max);
            c.independent_support_windows =
                distinct_positive_windows(&windows, cfg.min_score, cfg.refine_step);
        } else {
            c.plv_score = 0.0;
            c.max_win_score = 0.0;
            c.independent_support_windows = 0;
            unscorable += 1;
        }
    }
    if evaluated > 0 {
        log.info(&format!(
            "Marker-free candidate sequence screening complete | regions={} | unscorable={}",
            evaluated, unscorable
        ));
    }
    Ok(())
}

fn tir_only_credible(c: &Candidate, cfg: &Defaults) -> bool {
    let Some(ref tir) = c.tir else { return false };
    tir.tir_identity >= cfg.candidate_tir_only_min_id
        && tir.tir_length >= cfg.candidate_tir_only_min_len
        && c.tir_geometry >= cfg.candidate_tir_only_min_geometry
        && c.max_win_score >= cfg.candidate_tir_only_min_model
        && c.independent_support_windows >= cfg.candidate_tir_only_min_distinct_windows
}

fn classify_candidates(
    candidates: Vec<Candidate>,
    cfg: &Defaults,
    log: &Logger,
) -> (Vec<Candidate>, Vec<Candidate>) {
    let mut main = Vec::new();
    let mut manual = Vec::new();
    let mut discarded = 0usize;
    for mut c in candidates {
        let has_capsid = c.families.iter().any(|f| is_core_capsid(f));
        if has_capsid {
            c.category = "PLV";
            main.push(c);
        } else if !c.families.is_empty() {
            c.category = "candPLV";
            manual.push(c);
        } else if tir_only_credible(&c, cfg) {
            c.category = "candPLV";
            manual.push(c);
        } else {
            discarded += 1;
        }
    }
    log.info(&format!(
        "Evidence filtering complete | PLV={} | candidate PLV={} | discarded={}",
        main.len(),
        manual.len(),
        discarded
    ));
    (main, manual)
}

fn calculate_plv_score(c: &mut Candidate) -> i32 {
    let capsid_count = c.families.iter().filter(|f| is_core_capsid(f)).count() as i32;
    let n_acc = c.families.len() as i32 - capsid_count;
    let tsd_bonus = match &c.tsd {
        Some(t) if t.mismatches == 0 => 1,
        _ => 0,
    };
    let score = if capsid_count == 2 {
        if c.tir.is_some() {
            96 + n_acc.min(3) + tsd_bonus
        } else {
            92 + n_acc.min(3)
        }
    } else if capsid_count == 1 {
        if c.tir.is_some() {
            89 + n_acc.min(2) + tsd_bonus
        } else {
            85 + n_acc.min(3)
        }
    } else if c.tir.is_some() && n_acc >= 2 {
        76 + (2 * (n_acc - 2)).min(7) + tsd_bonus
    } else if c.tir.is_some() && n_acc == 1 {
        69 + n_acc.min(4) + tsd_bonus
    } else if c.tir.is_some() {
        40 + tsd_bonus
    } else if n_acc >= 1 {
        50 + (3 * (n_acc - 1)).min(10)
    } else {
        0
    };
    c.biological_score = score.min(100);
    c.biological_score
}

fn summarize_confidence(score: i32) -> &'static str {
    if score >= 90 {
        "HIGH"
    } else if score >= 80 {
        "MEDIUM"
    } else {
        "LOW"
    }
}

fn enforce_nonoverlap(mut candidates: Vec<Candidate>, log: &Logger) -> Vec<Candidate> {
    candidates.sort_by(|a, b| {
        let a_cap = a.families.iter().filter(|f| is_core_capsid(f)).count();
        let b_cap = b.families.iter().filter(|f| is_core_capsid(f)).count();
        (b.category == "PLV")
            .cmp(&(a.category == "PLV"))
            .then(b.biological_score.cmp(&a.biological_score))
            .then(b_cap.cmp(&a_cap))
            .then(b.families.len().cmp(&a.families.len()))
            .then(b.tir.is_some().cmp(&a.tir.is_some()))
            .then(b.max_win_score.total_cmp(&a.max_win_score))
            .then(a.length().cmp(&b.length()))
    });

    let mut kept: Vec<Candidate> = Vec::new();
    let mut by_contig: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
    let mut rejected = 0usize;

    for c in candidates {
        let intervals = by_contig.entry(c.contig.clone()).or_default();
        let idx = intervals.partition_point(|&(s, _)| s < c.start);
        let ov_prev = idx > 0 && intervals[idx - 1].1 >= c.start;
        let ov_next = idx < intervals.len() && intervals[idx].0 <= c.end;
        if ov_prev || ov_next {
            rejected += 1;
            continue;
        }
        intervals.insert(idx, (c.start, c.end));
        kept.push(c);
    }
    log.info(&format!(
        "Final non-overlap filtering complete | retained={} | overlaps_removed={}",
        kept.len(),
        rejected
    ));
    kept
}

fn validate_retained_intervals(
    candidates: &[Candidate],
    host: Option<&HashMap<String, Vec<(usize, usize)>>>,
    log: &Logger,
) -> Result<(), String> {
    let mut by_contig: HashMap<&str, Vec<(usize, usize)>> = HashMap::new();
    for c in candidates {
        if !(1 <= c.start && c.start <= c.end && c.end <= c.contig_length) {
            return Err(format!(
                "Invalid retained interval: {}:{}-{}",
                c.contig, c.start, c.end
            ));
        }
        if let Some(h) = host {
            if let Some(ivs) = h.get(&c.contig) {
                if host_overlap_bp(ivs, c.start, c.end) > 0 {
                    return Err(format!(
                        "Retained PLV overlaps a host gene: {}:{}-{}",
                        c.contig, c.start, c.end
                    ));
                }
            }
        }
        by_contig
            .entry(&c.contig)
            .or_default()
            .push((c.start, c.end));
    }
    for (contig, mut ivs) in by_contig {
        ivs.sort_unstable();
        for w in ivs.windows(2) {
            if w[0].1 >= w[1].0 {
                return Err(format!(
                    "Retained PLVs overlap: {}:{}-{} and {}-{}",
                    contig, w[0].0, w[0].1, w[1].0, w[1].1
                ));
            }
        }
    }
    log.info(&format!(
        "Retained interval validation complete | PLVs={} | coordinate_overlaps=0 | \
         host_gene_overlaps=0",
        candidates.len()
    ));
    Ok(())
}

fn pgap_profile_paths(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    fn walk(d: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
        for entry in fs::read_dir(d)
            .map_err(|e| format!("Cannot read PGAP directory {}: {e}", d.display()))?
        {
            let p = entry.map_err(|e| e.to_string())?.path();
            if p.is_dir() {
                walk(&p, out)?;
            } else if p.is_file() {
                let lower = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if lower.ends_with(".hmm") || lower.ends_with(".hmm.gz") {
                    out.push(p);
                }
            }
        }
        Ok(())
    }
    walk(dir, &mut out)?;
    out.sort();
    Ok(out)
}

fn load_pgap_labels(db: &Path, log: &Logger) -> Result<HashMap<String, String>, String> {
    let path = db.join("hmm_PGAP.tsv");
    if !path.is_file() {
        return Err(format!(
            "PGAP profiles require their metadata table: {}",
            path.display()
        ));
    }
    let f = File::open(&path)
        .map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let mut rdr = BufReader::new(f);
    let mut header_line = String::new();
    rdr.read_line(&mut header_line)
        .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    let cleaned = header_line
        .trim_start_matches('\u{feff}')
        .trim_start_matches('#')
        .trim_end_matches(&['\r', '\n'][..]);
    let headers: Vec<String> = cleaned
        .split('\t')
        .map(|s| s.trim().to_ascii_lowercase())
        .collect();
    let idx_acc = headers.iter().position(|h| h == "ncbi_accession");
    let idx_label = headers.iter().position(|h| h == "label");
    if idx_acc.is_none() || idx_label.is_none() {
        return Err(format!(
            "Invalid hmm_PGAP.tsv header (need ncbi_accession and label): {}",
            path.display()
        ));
    }
    let idx_prod = headers.iter().position(|h| h == "product_name");
    let key_indices: Vec<usize> = ["ncbi_accession", "source_identifier", "hmm_name", "name_orig"]
        .iter()
        .filter_map(|&k| headers.iter().position(|h| h == k))
        .collect();

    let mut labels = HashMap::new();
    for line_res in rdr.lines() {
        let line = line_res.map_err(|e| e.to_string())?;
        let cols: Vec<&str> = line.split('\t').collect();
        let label_raw = cols
            .get(idx_label.unwrap())
            .copied()
            .unwrap_or("")
            .trim();
        let label = if !label_raw.is_empty() {
            label_raw
        } else {
            idx_prod
                .and_then(|i| cols.get(i).copied())
                .unwrap_or("")
                .trim()
        };
        if label.is_empty() || matches!(label, "." | "-" | "NA") {
            continue;
        }
        for &ki in &key_indices {
            if let Some(&val) = cols.get(ki) {
                let v = val.trim();
                if !v.is_empty() && !matches!(v, "." | "-" | "NA") {
                    labels.insert(v.to_string(), label.to_string());
                    if let Some(stem) = v.split('.').next() {
                        labels.insert(stem.to_string(), label.to_string());
                    }
                }
            }
        }
    }
    log.info(&format!(
        "PGAP annotation labels loaded | entries={}",
        labels.len()
    ));
    Ok(labels)
}

fn annotate_pfam_and_pgap(
    candidates: &mut [Candidate],
    db: &Path,
    threads: usize,
    cfg: &Defaults,
    log: &Logger,
) -> Result<bool, String> {
    let pfam = db.join("Pfam-A.hmm");
    let pgap_dir = db.join("hmm_PGAP");
    let pfam_active = pfam.is_file();
    if pfam.exists() && !pfam_active {
        return Err(format!("Pfam database is not a regular file: {}", pfam.display()));
    }
    if cfg.pgap_enabled && pgap_dir.exists() && !pgap_dir.is_dir() {
        return Err(format!(
            "PGAP database path is not a directory: {}",
            pgap_dir.display()
        ));
    }
    let pgap_profiles = if cfg.pgap_enabled && pgap_dir.is_dir() {
        pgap_profile_paths(&pgap_dir)?
    } else {
        Vec::new()
    };
    let pgap_active = !pgap_profiles.is_empty();
    if pgap_active && !db.join("hmm_PGAP.tsv").is_file() {
        return Err(format!(
            "PGAP metadata is required: {}",
            db.join("hmm_PGAP.tsv").display()
        ));
    }
    log.info(&format!(
        "Functional annotation databases | Pfam={} | PGAP={}",
        if pfam_active { "available" } else { "unavailable" },
        if pgap_active { "available" } else { "unavailable" },
    ));
    if !pfam_active && !pgap_active {
        return Ok(false);
    }

    // Collect references by synthetic unique key (cand_idx, orf_idx)
    let mut key_to_loc: HashMap<String, (usize, usize)> = HashMap::new();
    let mut seqs_for_pfam: Vec<(String, String)> = Vec::new();
    for (ci, c) in candidates.iter().enumerate() {
        for (oi, o) in c.orfs.iter().enumerate() {
            let k = format!("p{ci}_o{oi}");
            key_to_loc.insert(k.clone(), (ci, oi));
            seqs_for_pfam.push((k, o.protein.clone()));
        }
    }
    if seqs_for_pfam.is_empty() {
        return Ok(true);
    }

    if pfam_active {
        let (batch, _) = digitize_proteins(
            seqs_for_pfam
                .iter()
                .map(|(k, s)| (k.as_str(), s.as_str())),
        );
        hmmsearch_file(&pfam, &batch, cfg.hmm_evalue, threads, |hit| {
            if let Some(&(ci, oi)) = key_to_loc.get(&hit.target_name) {
                let o = &mut candidates[ci].orfs[oi];
                if hit.bitscore > o.best_pfam_bitscore {
                    let acc_rec = hit.hmm_acc.unwrap_or_else(|| hit.hmm_name.clone());
                    o.best_pfam_acc = Some(acc_rec);
                    o.best_pfam_name = Some(hit.hmm_name);
                    o.best_pfam_bitscore = hit.bitscore;
                    o.best_pfam_evalue = hit.evalue;
                }
            }
        })?;
    }

    if pgap_active {
        let mut pgap_targets: Vec<(String, String)> = Vec::new();
        for (ci, c) in candidates.iter().enumerate() {
            for (oi, o) in c.orfs.iter().enumerate() {
                if o.is_plv_hallmark() {
                    continue;
                }
                let unannotated = match &o.best_pfam_name {
                    None => true,
                    Some(n) => {
                        let l = n.to_ascii_lowercase();
                        l.starts_with("duf")
                            || l.starts_with("unknown")
                            || l.starts_with("uncharacterized")
                            || l.starts_with("hypothetical")
                    }
                };
                if !cfg.pgap_unannotated_only || unannotated {
                    pgap_targets.push((format!("p{ci}_o{oi}"), o.protein.clone()));
                }
            }
        }
        if !pgap_targets.is_empty() {
            let labels = load_pgap_labels(db, log)?;
            let (batch, _) = digitize_proteins(
                pgap_targets
                    .iter()
                    .map(|(k, s)| (k.as_str(), s.as_str())),
            );
            let mut count = 0usize;
            hmmsearch_files(&pgap_profiles, &batch, cfg.hmm_evalue, threads, |hit| {
                let acc = hit.hmm_acc.clone().unwrap_or_else(|| hit.hmm_name.clone());
                let label = labels
                    .get(&hit.hmm_name)
                    .or_else(|| labels.get(&acc))
                    .or_else(|| hit.hmm_name.split('.').next().and_then(|s| labels.get(s)))
                    .or_else(|| acc.split('.').next().and_then(|s| labels.get(s)))
                    .cloned()
                    .unwrap_or_else(|| hit.hmm_name.clone());
                if let Some(&(ci, oi)) = key_to_loc.get(&hit.target_name) {
                    let o = &mut candidates[ci].orfs[oi];
                    if hit.bitscore > o.best_pgap_bitscore {
                        o.best_pgap_acc = Some(acc);
                        o.best_pgap_name = Some(hit.hmm_name);
                        o.best_pgap_label = Some(label);
                        o.best_pgap_bitscore = hit.bitscore;
                        o.best_pgap_evalue = hit.evalue;
                    }
                    count += 1;
                }
            })?;
            log.info(&format!(
                "PGAP annotation scan complete | proteins={} | included_hits={} | profiles={}",
                batch.n(),
                count,
                pgap_profiles.len()
            ));
        }
    }

    Ok(true)
}

fn fmt_sci(v: f64) -> String {
    // Match Python `f"{v:.2e}"` (e.g., `1.23e-05` or `3.45e-12`)
    if v == 0.0 {
        return "0.00e+00".to_string();
    }
    let exp = v.abs().log10().floor() as i32;
    let mant = v / 10f64.powi(exp);
    if exp >= 0 {
        format!("{mant:.2}e+{exp:02}")
    } else {
        format!("{mant:.2}e-{:02}", -exp)
    }
}

fn gff_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for b in value.bytes() {
        let safe = b.is_ascii_alphanumeric()
            || matches!(b, b'.' | b'_' | b'-' | b':' | b'|' | b'+' | b'*');
        if safe {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn write_wrapped_seq(w: &mut impl Write, seq: &[u8]) -> Result<(), String> {
    for chunk in seq.chunks(80) {
        w.write_all(chunk).map_err(|e| e.to_string())?;
        w.write_all(b"\n").map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn write_summary(items: &[&Candidate], path: &Path) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("Cannot create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    writeln!(
        w,
        "contig_id\tplv_name\tstart\tend\tplv_length\tgc\ttotal_cds\tn_hallmark\t\
         hallmarks\tplv_score\tconfidence\thas_tir\tboundary\ttir_len\t\
         tir_identity\ttsd_len\ttsd_left\ttsd_right\ttsd_conservation"
    )
    .map_err(|e| e.to_string())?;
    for c in items {
        let gc = if c.gc.is_nan() {
            "NA".to_string()
        } else {
            format!("{:.2}", c.gc)
        };
        let hallmarks = if c.families.is_empty() {
            "NA".to_string()
        } else {
            c.families.join(",")
        };
        let has_tir = if c.tir.is_some() { "true" } else { "false" };
        let (tir_len, tir_id) = match &c.tir {
            Some(t) => (t.tir_length.to_string(), format!("{:.2}", t.tir_identity)),
            None => ("NA".to_string(), "NA".to_string()),
        };
        let (tsd_len, tsd_l, tsd_r, tsd_cons) = match &c.tsd {
            Some(t) => (
                t.length.to_string(),
                t.sequence_left.clone(),
                t.sequence_right.clone(),
                if t.mismatches == 0 {
                    "PERFECT"
                } else {
                    "IMPERFECT"
                },
            ),
            None => (
                "NA".to_string(),
                "NA".to_string(),
                "NA".to_string(),
                "NODETECT",
            ),
        };
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            c.contig,
            c.plv_id,
            c.start,
            c.end,
            c.length(),
            gc,
            c.orfs.len(),
            c.families.len(),
            hallmarks,
            c.biological_score,
            summarize_confidence(c.biological_score),
            has_tir,
            c.boundary_status,
            tir_len,
            tir_id,
            tsd_len,
            tsd_l,
            tsd_r,
            tsd_cons
        )
        .map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_func_tsv(plvs: &[&Candidate], path: &Path) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("Cannot create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    writeln!(
        w,
        "plv_name\torf\tstart\tend\tstrand\tname\thallmark\thallmark_bitscore\t\
         hallmark_evalue\tplv_mcp_bitscore\tnonplv_mcp_bitscore\tpfam_id\tpfam_name\t\
         pfam_bitscore\tpfam_evalue\tpgap_id\tpgap_name\tpgap_label\tpgap_bitscore\tpgap_evalue"
    )
    .map_err(|e| e.to_string())?;
    let mut ordered = plvs.to_vec();
    ordered.sort_by(|a, b| cmp_natural(&a.plv_id, &b.plv_id));
    for p in ordered {
        for (i, o) in p.orfs.iter().enumerate() {
            let is_hm = o.is_plv_hallmark();
            let hallmark = if is_hm {
                o.family.as_deref().unwrap_or("NA")
            } else {
                "NA"
            };
            let hm_bs = if is_hm && o.family_bitscore != 0.0 {
                format!("{:.1}", o.family_bitscore)
            } else {
                "NA".to_string()
            };
            let hm_ev = if is_hm && o.family_evalue.is_finite() {
                fmt_sci(o.family_evalue)
            } else {
                "NA".to_string()
            };
            let pmcp = if o.plv_mcp_bitscore != 0.0 {
                format!("{:.1}", o.plv_mcp_bitscore)
            } else {
                "NA".to_string()
            };
            let nmcp = if o.nonplv_mcp_bitscore != 0.0 {
                format!("{:.1}", o.nonplv_mcp_bitscore)
            } else {
                "NA".to_string()
            };
            let pf_bs = if o.best_pfam_bitscore != 0.0 {
                format!("{:.1}", o.best_pfam_bitscore)
            } else {
                "NA".to_string()
            };
            let pf_ev = if o.best_pfam_evalue.is_finite() {
                fmt_sci(o.best_pfam_evalue)
            } else {
                "NA".to_string()
            };
            let pg_bs = if o.best_pgap_acc.is_some() {
                format!("{:.1}", o.best_pgap_bitscore)
            } else {
                "NA".to_string()
            };
            let pg_ev = if o.best_pgap_acc.is_some() {
                fmt_sci(o.best_pgap_evalue)
            } else {
                "NA".to_string()
            };
            writeln!(
                w,
                "{}\torf{:05}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                p.plv_id,
                i + 1,
                o.start,
                o.end,
                if o.strand >= 0 { "+" } else { "-" },
                o.annotation_name(),
                hallmark,
                hm_bs,
                hm_ev,
                pmcp,
                nmcp,
                o.best_pfam_acc.as_deref().unwrap_or("NA"),
                o.best_pfam_name.as_deref().unwrap_or("NA"),
                pf_bs,
                pf_ev,
                o.best_pgap_acc.as_deref().unwrap_or("NA"),
                o.best_pgap_name.as_deref().unwrap_or("NA"),
                o.best_pgap_label.as_deref().unwrap_or("NA"),
                pg_bs,
                pg_ev,
            )
            .map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_nucleotide_fasta(
    plvs: &[&Candidate],
    fa: &GenomeFasta,
    path: &Path,
) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("Cannot create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    for p in plvs {
        let seq = fa.fetch(&p.contig, p.start, p.end)?;
        let method = if p.tir.is_some() { "TIR" } else { "Window" };
        writeln!(
            w,
            ">{} contig={} start={} end={} length={} boundary={}",
            p.plv_id,
            p.contig,
            p.start,
            p.end,
            p.length(),
            method
        )
        .map_err(|e| e.to_string())?;
        write_wrapped_seq(&mut w, &seq)?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_protein_fasta(plvs: &[&Candidate], path: &Path) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("Cannot create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    for p in plvs {
        for (i, o) in p.orfs.iter().enumerate() {
            let ann = o.annotation_name();
            let marker = if !ann.is_empty() {
                format!(" marker={ann}")
            } else {
                String::new()
            };
            writeln!(
                w,
                ">{}_orf{:05}{} length={}",
                p.plv_id,
                i + 1,
                marker,
                o.protein.len()
            )
            .map_err(|e| e.to_string())?;
            write_wrapped_seq(&mut w, o.protein.as_bytes())?;
        }
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_cds_fasta(plvs: &[&Candidate], fa: &GenomeFasta, path: &Path) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("Cannot create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    for p in plvs {
        for (i, o) in p.orfs.iter().enumerate() {
            let mut seq = fa.fetch(&o.contig, o.start, o.end)?;
            if o.strand < 0 {
                seq = revcomp(&seq);
            }
            let ann = o.annotation_name();
            let marker = if !ann.is_empty() {
                format!(" marker={ann}")
            } else {
                String::new()
            };
            writeln!(
                w,
                ">{}_orf{:05}{} length={}",
                p.plv_id,
                i + 1,
                marker,
                seq.len()
            )
            .map_err(|e| e.to_string())?;
            write_wrapped_seq(&mut w, &seq)?;
        }
    }
    w.flush().map_err(|e| e.to_string())
}

fn write_marker_peps(plvs: &[&Candidate], outdir: &Path, prefix: &str) -> Result<(), String> {
    let marker_dir = outdir.join("marker");
    fs::create_dir_all(&marker_dir).map_err(|e| e.to_string())?;
    let mut by_marker: HashMap<String, BTreeMap<String, &Orf>> = HashMap::new();
    for p in plvs {
        for o in &p.orfs {
            if !o.is_plv_hallmark() {
                continue;
            }
            let fam = o.family.as_ref().unwrap();
            let entry = by_marker.entry(fam.clone()).or_default();
            let replace = match entry.get(&p.plv_id) {
                None => true,
                Some(cur) => o.family_bitscore > cur.family_bitscore,
            };
            if replace {
                entry.insert(p.plv_id.clone(), o);
            }
        }
    }
    let mut markers: Vec<String> = by_marker.keys().cloned().collect();
    markers.sort_by(|a, b| cmp_hallmark(a, b));
    for marker in markers {
        let path = marker_dir.join(format!("{prefix}.{marker}.pep"));
        let f = File::create(&path).map_err(|e| format!("Cannot create {}: {e}", path.display()))?;
        let mut w = BufWriter::new(f);
        let mut items: Vec<(&String, &&Orf)> = by_marker[&marker].iter().collect();
        items.sort_by(|a, b| cmp_natural(a.0, b.0));
        for (plv_id, o) in items {
            writeln!(w, ">{plv_id}_{marker}").map_err(|e| e.to_string())?;
            write_wrapped_seq(&mut w, o.protein.as_bytes())?;
        }
        w.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn write_gff3(plvs: &[&Candidate], path: &Path, is_candidate: bool) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("Cannot create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    writeln!(w, "##gff-version 3").map_err(|e| e.to_string())?;
    let feat_type = if is_candidate { "candPLV" } else { "PLV" };
    for p in plvs {
        let pid = gff_escape(&p.plv_id);
        let method = if p.tir.is_some() { "TIR" } else { "Window" };
        writeln!(
            w,
            "{}\tDeepPLV\t{}\t{}\t{}\t.\t+\t.\tID={};Name={};boundary={}",
            p.contig,
            feat_type,
            p.start,
            p.end,
            pid,
            feat_type,
            gff_escape(method)
        )
        .map_err(|e| e.to_string())?;

        if let Some(ref tir) = p.tir {
            writeln!(
                w,
                "{}\tDeepPLV\tTIR\t{}\t{}\t{:.1}\t+\t.\tID={}.TIR_left;Parent={};Name=TIR",
                p.contig, tir.left_start, tir.left_end, tir.score, pid, pid
            )
            .map_err(|e| e.to_string())?;
            writeln!(
                w,
                "{}\tDeepPLV\tTIR\t{}\t{}\t{:.1}\t-\t.\tID={}.TIR_right;Parent={};Name=TIR",
                p.contig, tir.right_start, tir.right_end, tir.score, pid, pid
            )
            .map_err(|e| e.to_string())?;

            if let Some(ref tsd) = p.tsd {
                let l_end = tir.left_start - 1 - tsd.left_shift;
                let l_start = l_end - tsd.length + 1;
                let r_start = tir.right_end + 1 + tsd.right_shift;
                let r_end = r_start + tsd.length - 1;
                writeln!(
                    w,
                    "{}\tDeepPLV\tTSD\t{}\t{}\t.\t+\t.\tID={}.TSD_5p;Parent={};Name=TSD;sequence={}",
                    p.contig,
                    l_start,
                    l_end,
                    pid,
                    pid,
                    gff_escape(&tsd.sequence_left)
                )
                .map_err(|e| e.to_string())?;
                writeln!(
                    w,
                    "{}\tDeepPLV\tTSD\t{}\t{}\t.\t+\t.\tID={}.TSD_3p;Parent={};Name=TSD;sequence={}",
                    p.contig,
                    r_start,
                    r_end,
                    pid,
                    pid,
                    gff_escape(&tsd.sequence_right)
                )
                .map_err(|e| e.to_string())?;
            }
        }

        for (i, o) in p.orfs.iter().enumerate() {
            let orf_label = format!("orf{:05}", i + 1);
            let name = o.annotation_name();
            let (score_field, mut attrs) = if o.is_plv_hallmark() {
                (
                    format!("{:.1}", o.family_bitscore),
                    format!(
                        "ID={pid}.{orf_label};Parent={pid};Name={};Orf={orf_label};hallmark={}",
                        gff_escape(name),
                        gff_escape(o.family.as_deref().unwrap_or(""))
                    ),
                )
            } else if o.best_pfam_name.is_some() && !o.use_pgap_fallback() {
                let pf = o
                    .best_pfam_acc
                    .as_deref()
                    .or(o.best_pfam_name.as_deref())
                    .unwrap_or("");
                (
                    format!("{:.1}", o.best_pfam_bitscore),
                    format!(
                        "ID={pid}.{orf_label};Parent={pid};Name={};Orf={orf_label};Pfam={}",
                        gff_escape(name),
                        gff_escape(pf)
                    ),
                )
            } else if o.use_pgap_fallback() {
                (
                    format!("{:.1}", o.best_pgap_bitscore),
                    format!(
                        "ID={pid}.{orf_label};Parent={pid};Name={};Orf={orf_label};PGAP={}",
                        gff_escape(name),
                        gff_escape(o.best_pgap_acc.as_deref().unwrap_or(""))
                    ),
                )
            } else {
                (
                    ".".to_string(),
                    format!("ID={pid}.{orf_label};Parent={pid};Name=hypothetical;Orf={orf_label}"),
                )
            };
            if o.partial {
                attrs.push_str(";partial=true");
            }
            writeln!(
                w,
                "{}\tDeepPLV\tCDS\t{}\t{}\t{}\t{}\t0\t{}",
                p.contig,
                o.start,
                o.end,
                score_field,
                if o.strand >= 0 { "+" } else { "-" },
                attrs
            )
            .map_err(|e| e.to_string())?;
        }
    }
    w.flush().map_err(|e| e.to_string())
}

fn finish_no_plv(
    out: &Path,
    genome: &Path,
    started: Instant,
    reason: &str,
    log: &Logger,
) -> Result<(), String> {
    log.info(&format!(
        "No PLV or candidate PLV retained | genome={} | reason={}",
        genome.display(),
        reason
    ));
    log.info(&format!(
        "DeepPLV completed with no PLV | elapsed={:.1} s | file=No_PLV.log",
        started.elapsed().as_secs_f64()
    ));
    log.close_file();
    fs::rename(out.join("run.log"), out.join("No_PLV.log"))
        .map_err(|e| format!("Failed renaming run.log to No_PLV.log: {e}"))?;
    Ok(())
}

pub struct ScanResult {
    pub outdir: PathBuf,
    pub main_count: usize,
    pub candidate_count: usize,
}

pub fn run_scan(cfg_in: &ScanConfig) -> Result<ScanResult, String> {
    let start_time = Instant::now();
    let cfg = &cfg_in.defaults;
    if cfg_in.threads < 1 {
        return Err("--threads must be positive".into());
    }
    if !cfg_in.genome.is_file() {
        return Err(format!("Genome file not found: {}", cfg_in.genome.display()));
    }
    if !cfg_in.db.is_dir() {
        return Err(format!("Database directory not found: {}", cfg_in.db.display()));
    }
    if let Some(ref gff) = cfg_in.gff {
        if !gff.is_file() {
            return Err(format!("GFF file not found: {}", gff.display()));
        }
        let lower = gff.to_string_lossy().to_ascii_lowercase();
        let ok = [".gff", ".gff3", ".gtf", ".gff.gz", ".gff3.gz", ".gtf.gz"]
            .iter()
            .any(|ext| lower.ends_with(ext));
        if !ok {
            return Err("-g accepts .gff, .gff3 or .gtf (optionally .gz)".into());
        }
    }
    let prefix = validate_prefix(&cfg_in.prefix)?;
    let out = match &cfg_in.outdir {
        Some(p) => p.clone(),
        None => PathBuf::from(format!("DeepPLV_{}", Local::now().format("%Y%m%d"))),
    };

    let mut stale_log_only = false;
    if out.exists() {
        if !out.is_dir() {
            return Err(format!("Output path is not a directory: {}", out.display()));
        }
        let existing: Vec<PathBuf> = fs::read_dir(&out)
            .map_err(|e| e.to_string())?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        stale_log_only = existing.len() == 1
            && existing[0].file_name().and_then(|s| s.to_str()) == Some("run.log")
            && existing[0].is_file();
        if !existing.is_empty() && !stale_log_only {
            return Err(format!(
                "Output directory already contains results: {}. Use -o to select a fresh output directory.",
                out.display()
            ));
        }
    }
    fs::create_dir_all(&out).map_err(|e| format!("Cannot create {}: {e}", out.display()))?;
    let log = Logger::with_file(&out.join("run.log"))?;
    if stale_log_only {
        log.info(&format!(
            "Previous incomplete run detected; restarting in {}",
            out.display()
        ));
    }

    log.info(&format!(
        "DeepPLV v{} | genome={} | database={} | output={}",
        VERSION,
        cfg_in.genome.display(),
        cfg_in.db.display(),
        out.display()
    ));
    log.info(&format!(
        "Screening configuration | window={} | step={} | fine_window={} | fine_step={} | threshold={:.2}",
        cfg.window, cfg.step, cfg.refine_window, cfg.refine_step, cfg.min_score
    ));
    if cfg_in.gff.is_none() {
        log.info("Host-gene exclusion skipped | no GFF/GTF annotation supplied");
    }

    for name in ["PLV_hallmarks.hmm", "MCP_nonPLV.hmm"] {
        let p = cfg_in.db.join(name);
        if !p.is_file() {
            return Err(format!("Missing database: {}", p.display()));
        }
    }

    let weights = find_backbone_weights(&cfg_in.db)?;
    let model = PlvModel::load(&weights, cfg_in.device)?;
    let req_win = cfg.window.max(cfg.refine_window);
    if model.meta.max_window < req_win {
        return Err(format!(
            "Requested scan window ({} bp) exceeds model training max_window ({} bp)",
            fmt_commas(req_win),
            fmt_commas(model.meta.max_window)
        ));
    }
    if matches!(model.device, deepplv_nn::ActiveDevice::Cpu) {
        log.info(&format!(
            "CPU inference selected | backend={} | threads={} | batch_size={}",
            deepplv_nn::CPU_BACKEND_NAME,
            cfg_in.threads,
            cfg.batch_size
        ));
    }
    log.info(&format!(
        "Model loaded | checkpoint={} | epoch={} | max_window={} | device={}",
        weights
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("deepplv.safetensors"),
        model.meta.epoch,
        model.meta.max_window,
        model.device
    ));

    let fa = GenomeFasta::open(&cfg_in.genome)?;
    let mut host: HashMap<String, Vec<(usize, usize)>> = HashMap::new();
    if let Some(ref gff_path) = cfg_in.gff {
        host = parse_host_gene_intervals(gff_path, &log)?;
        if host.is_empty() {
            return Err("Host annotation contains no usable gene intervals".into());
        }
        let has_match = fa.contigs.iter().any(|c| host.contains_key(&c.name));
        if !has_match {
            return Err("Annotation contig IDs do not match input FASTA identifiers".into());
        }
    }

    let scorer = Scorer {
        model: &model,
        batch_size: cfg.batch_size,
        rc_average: cfg.rc_average,
        threads: cfg_in.threads,
    };

    let id_start = Instant::now();
    log.info("PLV identification started");
    let mut predicted = scan_candidates(&fa, &scorer, cfg, &log)?;
    if predicted.is_empty() {
        finish_no_plv(
            &out,
            &cfg_in.genome,
            start_time,
            "no candidate regions discovered",
            &log,
        )?;
        return Ok(ScanResult {
            outdir: out,
            main_count: 0,
            candidate_count: 0,
        });
    }

    adaptive_refine_candidates(&fa, &scorer, &mut predicted, cfg, &log)?;
    log.info("Gene prediction and hallmark identification started");
    annotate_candidates(&fa, &mut predicted, &cfg_in.db, cfg_in.threads, cfg, &host, &log)?;
    if cfg.tir_tsd {
        log.info("TIR/TSD identification started");
    }
    refine_tir_tsd(&fa, &mut predicted, cfg, &cfg_in.db, cfg_in.threads, &log)?;
    validate_tir_gene_boundaries(&predicted)?;
    for c in &mut predicted {
        if c.tir.is_some() {
            c.boundary_status = "TIR";
        } else if c.boundary_unresolved {
            c.boundary_status = "Unresolved";
        }
    }

    if cfg_in.gff.is_some() {
        predicted = remove_host_overlaps(predicted, &host, cfg.host_gene_max_overlap_bp, &log);
    }
    predicted = deduplicate_candidates(predicted, &log);
    refresh_final_window_support(&fa, &scorer, &mut predicted, cfg, &log)?;
    let (main_raw, manual_raw) = classify_candidates(predicted, cfg, &log);
    let mut combined: Vec<Candidate> = main_raw.into_iter().chain(manual_raw).collect();
    for c in &mut combined {
        calculate_plv_score(c);
    }
    let nonoverlap = enforce_nonoverlap(combined, &log);
    validate_retained_intervals(
        &nonoverlap,
        if cfg_in.gff.is_some() {
            Some(&host)
        } else {
            None
        },
        &log,
    )?;

    let mut main: Vec<Candidate> = Vec::new();
    let mut manual: Vec<Candidate> = Vec::new();
    for c in nonoverlap {
        if c.category == "PLV" {
            main.push(c);
        } else {
            manual.push(c);
        }
    }
    if main.is_empty() && manual.is_empty() {
        finish_no_plv(
            &out,
            &cfg_in.genome,
            start_time,
            "no candidate regions passed evidence filtering",
            &log,
        )?;
        return Ok(ScanResult {
            outdir: out,
            main_count: 0,
            candidate_count: 0,
        });
    }

    main.sort_by(|a, b| {
        b.biological_score
            .cmp(&a.biological_score)
            .then_with(|| a.contig.cmp(&b.contig))
            .then_with(|| a.start.cmp(&b.start))
    });
    manual.sort_by(|a, b| {
        b.biological_score
            .cmp(&a.biological_score)
            .then_with(|| a.contig.cmp(&b.contig))
            .then_with(|| a.start.cmp(&b.start))
    });
    for (i, c) in main.iter_mut().enumerate() {
        c.plv_id = format_plv_id(&prefix, i + 1, false);
    }
    for (i, c) in manual.iter_mut().enumerate() {
        c.plv_id = format_plv_id(&prefix, i + 1, true);
    }

    log.info(&format!(
        "PLV identification complete | PLV={} | candidate PLV={} | elapsed={:.1} s",
        main.len(),
        manual.len(),
        id_start.elapsed().as_secs_f64()
    ));

    let ann_start = Instant::now();
    log.info("Functional annotation started");
    let mut all_for_ann: Vec<Candidate> = main.into_iter().chain(manual).collect();
    let functional_annotation =
        annotate_pfam_and_pgap(&mut all_for_ann, &cfg_in.db, cfg_in.threads, cfg, &log)?;
    log.info(&format!(
        "Functional annotation complete | elapsed={:.1} s",
        ann_start.elapsed().as_secs_f64()
    ));

    let mut main_final: Vec<Candidate> = Vec::new();
    let mut manual_final: Vec<Candidate> = Vec::new();
    for c in all_for_ann {
        if c.category == "PLV" {
            main_final.push(c);
        } else {
            manual_final.push(c);
        }
    }

    // Write outputs
    let mut all_refs: Vec<&Candidate> = main_final.iter().chain(manual_final.iter()).collect();
    all_refs.sort_by(|a, b| {
        b.biological_score
            .cmp(&a.biological_score)
            .then_with(|| a.contig.cmp(&b.contig))
            .then_with(|| a.start.cmp(&b.start))
    });
    write_summary(&all_refs, &out.join(format!("{prefix}.summary.tsv")))?;

    if !main_final.is_empty() {
        let mrefs: Vec<&Candidate> = main_final.iter().collect();
        if functional_annotation {
            write_func_tsv(&mrefs, &out.join(format!("{prefix}.func.tsv")))?;
        }
        write_nucleotide_fasta(&mrefs, &fa, &out.join(format!("{prefix}.plv.fna")))?;
        write_protein_fasta(&mrefs, &out.join(format!("{prefix}.plv.pep")))?;
        write_cds_fasta(&mrefs, &fa, &out.join(format!("{prefix}.plv.cds")))?;
        write_gff3(&mrefs, &out.join(format!("{prefix}.plv.gff3")), false)?;
        write_marker_peps(&mrefs, &out, &prefix)?;
    }

    if !manual_final.is_empty() {
        let cand_dir = out.join("candidate");
        fs::create_dir_all(&cand_dir).map_err(|e| e.to_string())?;
        let cprefix = format!("{prefix}.candPLV");
        let crefs: Vec<&Candidate> = manual_final.iter().collect();
        if functional_annotation {
            write_func_tsv(&crefs, &cand_dir.join(format!("{cprefix}.func.tsv")))?;
        }
        write_nucleotide_fasta(&crefs, &fa, &cand_dir.join(format!("{cprefix}.fna")))?;
        write_protein_fasta(&crefs, &cand_dir.join(format!("{cprefix}.pep")))?;
        write_cds_fasta(&crefs, &fa, &cand_dir.join(format!("{cprefix}.cds")))?;
        write_gff3(&crefs, &cand_dir.join(format!("{cprefix}.gff3")), true)?;
    }

    log.info(&format!(
        "Outputs written | main={} | candidates={} | folder={}",
        main_final.len(),
        manual_final.len(),
        out.display()
    ));
    log.info(&format!(
        "DeepPLV completed successfully | total={:.1} s",
        start_time.elapsed().as_secs_f64()
    ));

    Ok(ScanResult {
        outdir: out,
        main_count: main_final.len(),
        candidate_count: manual_final.len(),
    })
}
