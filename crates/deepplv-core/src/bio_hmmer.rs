//! In-process HMMER 3.4 `hmmsearch` backed by `hmmer-fast`.
//!
//! Matches `pyhmmer.hmmsearch(hmms, seqs, cpus=threads, E=evalue, incE=evalue)` with
//! streaming model groups so large databases (Pfam-A, PGAP) keep peak RAM low.

use flate2::read::MultiGzDecoder;
use hmmer_fast::alphabet::{IGNORED, ILLEGAL, SENTINEL, SEQ_INMAP};
use hmmer_fast::engine::Engine;
use hmmer_fast::hmm::{Hmm, HmmReader};
use hmmer_fast::model::ModelCtx;
use hmmer_fast::pipeline::{Mode, PliConfig};
use hmmer_fast::seqio::SeqBatch;
use hmmer_fast::simd::detect;
use hmmer_fast::tophits::TopHits;
use hmmer_fast::types::IS_INCLUDED;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct HmmHit {
    pub hmm_name: String,
    pub hmm_acc: Option<String>,
    pub target_name: String,
    pub bitscore: f64,
    pub evalue: f64,
}

/// Digitize `(name, protein)` sequences into an in-memory HMMER `SeqBatch`, skipping
/// any sequence containing illegal residues (matching `pyhmmer.easel.TextSequence.digitize`).
pub fn digitize_proteins<'a, I>(proteins: I) -> (SeqBatch, usize)
where
    I: IntoIterator<Item = (&'a str, &'a str)>,
{
    let mut batch = SeqBatch::default();
    batch.dsq.push(SENTINEL);
    let mut skipped = 0usize;

    for (name, seq) in proteins {
        let mut encoded = Vec::with_capacity(seq.len());
        let mut ok = true;
        for &b in seq.as_bytes() {
            let code = SEQ_INMAP[b as usize];
            if code == IGNORED {
                continue;
            }
            if code == ILLEGAL {
                ok = false;
                break;
            }
            encoded.push(code);
        }
        if !ok || encoded.is_empty() {
            skipped += 1;
            continue;
        }
        let off = batch.dsq.len() - 1; // points to leading SENTINEL
        batch.names.push(name.to_string());
        batch.descs.push(String::new());
        batch.off.push(off);
        batch.len.push(encoded.len());
        batch.dsq.extend_from_slice(&encoded);
        batch.dsq.push(SENTINEL);
    }
    (batch, skipped)
}

pub fn read_hmms_from_path(path: &Path) -> Result<Vec<Hmm>, String> {
    let f = File::open(path).map_err(|e| format!("Cannot open HMM file {}: {e}", path.display()))?;
    let path_str = path.to_string_lossy();
    let reader: Box<dyn BufRead> = if path_str.to_ascii_lowercase().ends_with(".gz") {
        Box::new(BufReader::with_capacity(1 << 20, MultiGzDecoder::new(f)))
    } else {
        Box::new(BufReader::with_capacity(1 << 20, f))
    };
    let mut hr = HmmReader::new(reader, &path_str);
    let mut hmms = Vec::new();
    while let Some(h) = hr.read().map_err(|e| e.0)? {
        hmms.push(h);
    }
    Ok(hmms)
}

pub fn hmm_profile_names(path: &Path) -> Result<Vec<String>, String> {
    let hmms = read_hmms_from_path(path)?;
    if hmms.is_empty() {
        return Err(format!("No HMM profiles found in {}", path.display()));
    }
    Ok(hmms.into_iter().map(|h| h.name).collect())
}

fn normalize_acc(acc: Option<&str>) -> Option<String> {
    acc.map(|s| s.split('.').next().unwrap_or(s).to_string())
        .filter(|s| !s.is_empty())
}

fn search_model_group(
    eng: &Engine,
    hmms: &[Hmm],
    batch: &SeqBatch,
    evalue: f64,
    on_hit: &mut impl FnMut(HmmHit),
) {
    if hmms.is_empty() || batch.n() == 0 {
        return;
    }
    let g_n = hmms.len();
    let models: Vec<ModelCtx> = hmms
        .iter()
        .enumerate()
        .map(|(i, h)| ModelCtx::new(i, h, eng.isa))
        .collect();

    let mut base_cfg = PliConfig::new(Mode::Search);
    base_cfg.e = evalue;
    base_cfg.inc_e = evalue;
    let cfgs: Vec<PliConfig> = vec![base_cfg; g_n];

    let res = eng.run(&models, &cfgs, batch, 0);
    let mut ths: Vec<TopHits> = (0..g_n).map(|_| TopHits::new()).collect();
    for (g, _s, h) in res.hits {
        ths[g].push(h);
    }

    let nseqs = batch.n() as u64;
    let nres = batch.residues() as u64;
    for (g, (h_meta, th)) in hmms.iter().zip(ths.iter_mut()).enumerate() {
        let mut pli = cfgs[g].clone();
        let mut st = res.per_model[g].clone();
        st.nmodels = 1;
        st.nnodes = h_meta.m as u64;
        st.nseqs = nseqs;
        st.nres = nres;
        th.sort_by_sortkey();
        th.threshold(&mut pli, &st);
        let acc = normalize_acc(h_meta.acc.as_deref());
        for hit in &th.hits {
            if (hit.flags & IS_INCLUDED) == 0 {
                continue;
            }
            let ev = hit.lnp.exp() * pli.z;
            on_hit(HmmHit {
                hmm_name: h_meta.name.clone(),
                hmm_acc: acc.clone(),
                target_name: hit.name.clone(),
                bitscore: hit.score as f64,
                evalue: ev,
            });
        }
    }
}

/// Stream an HMM file (possibly huge, like Pfam-A.hmm) in bounded memory groups.
pub fn hmmsearch_file(
    hmm_path: &Path,
    batch: &SeqBatch,
    evalue: f64,
    threads: usize,
    mut on_hit: impl FnMut(HmmHit),
) -> Result<usize, String> {
    let f = File::open(hmm_path)
        .map_err(|e| format!("Cannot open HMM file {}: {e}", hmm_path.display()))?;
    let path_str = hmm_path.to_string_lossy();
    let reader: Box<dyn BufRead> = if path_str.to_ascii_lowercase().ends_with(".gz") {
        Box::new(BufReader::with_capacity(1 << 20, MultiGzDecoder::new(f)))
    } else {
        Box::new(BufReader::with_capacity(1 << 20, f))
    };
    let mut hr = HmmReader::new(reader, &path_str);
    let eng = Engine {
        isa: detect(),
        threads: threads.max(1),
        gpu: None,
    };

    const GROUP_BUDGET_BYTES: usize = 64 << 20;
    const MAX_MODELS_PER_GROUP: usize = 64;
    let mut group: Vec<Hmm> = Vec::with_capacity(MAX_MODELS_PER_GROUP);
    let mut group_bytes = 0usize;
    let mut total_models = 0usize;

    while let Some(h) = hr.read().map_err(|e| e.0)? {
        total_models += 1;
        let b = ModelCtx::approx_bytes(h.m);
        if !group.is_empty()
            && (group_bytes + b > GROUP_BUDGET_BYTES || group.len() >= MAX_MODELS_PER_GROUP)
        {
            search_model_group(&eng, &group, batch, evalue, &mut on_hit);
            group.clear();
            group_bytes = 0;
        }
        group_bytes += b;
        group.push(h);
    }
    if !group.is_empty() {
        search_model_group(&eng, &group, batch, evalue, &mut on_hit);
    }
    Ok(total_models)
}

/// Stream a list of individual HMM files (e.g. `hmm_PGAP/*.hmm`) in bounded model groups.
pub fn hmmsearch_files(
    hmm_paths: &[std::path::PathBuf],
    batch: &SeqBatch,
    evalue: f64,
    threads: usize,
    mut on_hit: impl FnMut(HmmHit),
) -> Result<usize, String> {
    let eng = Engine {
        isa: detect(),
        threads: threads.max(1),
        gpu: None,
    };
    const GROUP_BUDGET_BYTES: usize = 64 << 20;
    const MAX_MODELS_PER_GROUP: usize = 64;
    let mut group: Vec<Hmm> = Vec::with_capacity(MAX_MODELS_PER_GROUP);
    let mut group_bytes = 0usize;
    let mut total_models = 0usize;

    for path in hmm_paths {
        let hmms = read_hmms_from_path(path)?;
        for h in hmms {
            total_models += 1;
            let b = ModelCtx::approx_bytes(h.m);
            if !group.is_empty()
                && (group_bytes + b > GROUP_BUDGET_BYTES || group.len() >= MAX_MODELS_PER_GROUP)
            {
                search_model_group(&eng, &group, batch, evalue, &mut on_hit);
                group.clear();
                group_bytes = 0;
            }
            group_bytes += b;
            group.push(h);
        }
    }
    if !group.is_empty() {
        search_model_group(&eng, &group, batch, evalue, &mut on_hit);
    }
    Ok(total_models)
}
