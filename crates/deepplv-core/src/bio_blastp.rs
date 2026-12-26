//! In-process protein-protein BLASTP + reciprocal best hits + collinear block chaining
//! backed by `blastp-fast` (zero subprocess spawning or temporary files).

use blastp_fast::alphabet::encode_residue;
use blastp_fast::db::{SubjectSet, SubjectSource};
use blastp_fast::engine::{prelim_cpu, query_batches};
use blastp_fast::prelim::PrelimSearcher;
use blastp_fast::setup::{self, QuerySetup};
use blastp_fast::tb_engine::traceback_parallel;
use blastp_fast::traceback::SubjectSeqs;
use blastp_fast::types::{HspList, Query, SearchOptions};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct BlastpHit {
    pub identity: f64,
    pub qcov: f64,
    pub scov: f64,
    pub evalue: f64,
    pub bitscore: f64,
}

#[derive(Debug, Clone)]
pub struct RbhAnchor {
    pub query: String,
    pub subject: String,
    pub identity: f64,
    pub query_coverage: f64,
    pub subject_coverage: f64,
    pub evalue: f64,
    pub bitscore: f64,
    pub query_index: usize,
    pub subject_index: usize,
    pub orientation: i32,
}

struct SubjectsRef<'a>(&'a SubjectSet);

impl SubjectSeqs for SubjectsRef<'_> {
    fn subject(&self, oid: u32) -> &[u8] {
        self.0.seq(oid)
    }
}

fn encode_protein_query(id: &str, aa: &str) -> Query {
    let mut seq = Vec::with_capacity(aa.len());
    for &b in aa.as_bytes() {
        if b.is_ascii_alphabetic() || b == b'*' {
            seq.push(encode_residue(b));
        }
    }
    Query {
        id: id.to_string(),
        title: id.to_string(),
        seq,
    }
}

pub fn run_blastp_pair(
    query_records: &[(String, String)],
    subject_records: &[(String, String)],
    evalue: f64,
    min_identity: f64,
    min_coverage: f64,
    threads: usize,
) -> Result<HashMap<(String, String), BlastpHit>, String> {
    if query_records.is_empty() || subject_records.is_empty() {
        return Ok(HashMap::new());
    }
    let queries: Vec<Query> = query_records
        .iter()
        .map(|(id, seq)| encode_protein_query(id, seq))
        .collect();
    let subj_queries: Vec<Query> = subject_records
        .iter()
        .map(|(id, seq)| encode_protein_query(id, seq))
        .collect();
    let subjects = SubjectSet::new("subject", subj_queries);

    let mut opts = SearchOptions::default();
    opts.evalue = evalue;
    opts.max_hsps = Some(1);
    opts.max_target_seqs = subject_records.len().max(1);

    let src = setup::SubjectSource {
        total_length: subjects.total_length(),
        num_seqs: subjects.num_seqs() as i64,
        avg_seq_len: (subjects.total_length() / (subjects.num_seqs().max(1) as i64)) as i32,
        min_seq_len: subjects.min_seq_len() as i32,
        first_seq_len: if subjects.num_seqs() > 0 {
            subjects.seq_len(0) as i32
        } else {
            0
        },
    };

    let threads = threads.max(1);
    let lens: Vec<usize> = queries.iter().map(|q| q.seq.len()).collect();
    let subj_ref = SubjectsRef(&subjects);
    let mut hits: HashMap<(String, String), BlastpHit> = HashMap::new();

    for range in query_batches(&lens, 10000) {
        let batch = &queries[range.clone()];
        let mut setups = Vec::with_capacity(batch.len());
        for q in batch {
            setups.push(QuerySetup::with_source(&opts, q, src)?);
        }
        let mut searchers = Vec::with_capacity(batch.len());
        for (q, s) in batch.iter().zip(&setups) {
            searchers.push(PrelimSearcher::new(&opts, s, &q.seq)?);
        }
        let collectors = prelim_cpu(&searchers, &subjects, threads);
        drop(searchers);
        let cbs = opts.comp_based_stats > 0;
        let prelim: Vec<Vec<HspList>> = collectors.into_iter().map(|c| c.finish(cbs)).collect();
        let pairs: Vec<(&QuerySetup, &Query)> = setups.iter().zip(batch.iter()).collect();
        let results = traceback_parallel(&pairs, &subj_ref, prelim, &opts, threads)?;

        for (q, r) in batch.iter().zip(&results) {
            let qlen = q.seq.len();
            if qlen == 0 {
                continue;
            }
            for hl in r.hits.iter().take(opts.max_target_seqs) {
                let s_idx = hl.oid as usize;
                let s_id = &subject_records[s_idx].0;
                let slen = subjects.seq_len(hl.oid);
                if slen == 0 {
                    continue;
                }
                for hsp in hl.hsps.iter().take(opts.max_hsps.unwrap_or(usize::MAX)) {
                    let aln_len: usize = match &hsp.gap_info {
                        Some(ed) => ed.ops.iter().map(|&(_, cnt)| cnt as usize).sum(),
                        None => (hsp.query.end - hsp.query.offset).max(0) as usize,
                    };
                    if aln_len == 0 {
                        continue;
                    }
                    let identity = 100.0 * (hsp.num_ident as f64) / (aln_len as f64);
                    let qspan = (hsp.query.end - hsp.query.offset).max(0) as f64;
                    let sspan = (hsp.subject.end - hsp.subject.offset).max(0) as f64;
                    let qcov = 100.0 * qspan / (qlen as f64);
                    let scov = 100.0 * sspan / (slen as f64);
                    if identity < min_identity
                        || qcov < min_coverage
                        || scov < min_coverage
                        || hsp.evalue > evalue
                    {
                        continue;
                    }
                    hits.insert(
                        (q.id.clone(), s_id.clone()),
                        BlastpHit {
                            identity,
                            qcov,
                            scov,
                            evalue: hsp.evalue,
                            bitscore: hsp.bit_score,
                        },
                    );
                }
            }
        }
    }
    Ok(hits)
}

fn best_hits(hits: &HashMap<(String, String), BlastpHit>) -> HashMap<String, (String, BlastpHit)> {
    let mut best: HashMap<String, (String, BlastpHit)> = HashMap::new();
    for ((q, s), data) in hits {
        let rank = (
            data.bitscore,
            data.identity,
            data.qcov.min(data.scov),
            -data.evalue,
        );
        let replace = match best.get(q) {
            None => true,
            Some((_, prev)) => {
                let prev_rank = (
                    prev.bitscore,
                    prev.identity,
                    prev.qcov.min(prev.scov),
                    -prev.evalue,
                );
                rank > prev_rank
            }
        };
        if replace {
            best.insert(q.clone(), (s.clone(), data.clone()));
        }
    }
    best
}

pub fn reciprocal_best_hits(
    first: &[(String, String)],
    second: &[(String, String)],
    evalue: f64,
    min_identity: f64,
    min_coverage: f64,
    threads: usize,
) -> Result<Vec<RbhAnchor>, String> {
    let forward = run_blastp_pair(first, second, evalue, min_identity, min_coverage, threads)?;
    let reverse = run_blastp_pair(second, first, evalue, min_identity, min_coverage, threads)?;
    let best_fwd = best_hits(&forward);
    let best_rev = best_hits(&reverse);

    let mut anchors = Vec::new();
    for (query, (subject, data)) in &best_fwd {
        if let Some((rev_target, rev_data)) = best_rev.get(subject) {
            if rev_target == query {
                anchors.push(RbhAnchor {
                    query: query.clone(),
                    subject: subject.clone(),
                    identity: data.identity.min(rev_data.identity),
                    query_coverage: data.qcov.min(rev_data.scov),
                    subject_coverage: data.scov.min(rev_data.qcov),
                    evalue: data.evalue.max(rev_data.evalue),
                    bitscore: data.bitscore.min(rev_data.bitscore),
                    query_index: 0,
                    subject_index: 0,
                    orientation: 1,
                });
            }
        }
    }
    Ok(anchors)
}

fn best_chain(anchors: &[RbhAnchor], orientation: i32, max_gap: usize) -> Vec<RbhAnchor> {
    if anchors.is_empty() {
        return Vec::new();
    }
    let mut ordered: Vec<RbhAnchor> = anchors.to_vec();
    ordered.sort_by(|a, b| {
        a.query_index.cmp(&b.query_index).then_with(|| {
            if orientation == 1 {
                a.subject_index.cmp(&b.subject_index)
            } else {
                b.subject_index.cmp(&a.subject_index)
            }
        })
    });

    let mut paths: Vec<Vec<usize>> = Vec::with_capacity(ordered.len());
    let mut scores: Vec<f64> = Vec::with_capacity(ordered.len());
    for (index, anchor) in ordered.iter().enumerate() {
        let mut best_path = vec![index];
        let mut best_score = anchor.bitscore;
        for prev in 0..index {
            let old = &ordered[prev];
            let q_gap = (anchor.query_index as isize) - (old.query_index as isize) - 1;
            let s_gap =
                ((anchor.subject_index as isize) - (old.subject_index as isize)) * (orientation as isize) - 1;
            if q_gap < 0 || s_gap < 0 || q_gap > max_gap as isize || s_gap > max_gap as isize {
                continue;
            }
            let cand_len = paths[prev].len() + 1;
            let cand_score = scores[prev] + anchor.bitscore;
            if cand_len > best_path.len() || (cand_len == best_path.len() && cand_score > best_score) {
                let mut cp = paths[prev].clone();
                cp.push(index);
                best_path = cp;
                best_score = cand_score;
            }
        }
        paths.push(best_path);
        scores.push(best_score);
    }

    let mut best_idx = 0usize;
    for i in 1..paths.len() {
        let better = (paths[i].len() > paths[best_idx].len())
            || (paths[i].len() == paths[best_idx].len() && scores[i] > scores[best_idx]);
        if better {
            best_idx = i;
        }
    }
    paths[best_idx].iter().map(|&i| ordered[i].clone()).collect()
}

pub fn find_collinear_blocks(
    anchors: &[RbhAnchor],
    max_gap: usize,
    min_anchors: usize,
) -> Vec<Vec<RbhAnchor>> {
    let mut remaining: Vec<RbhAnchor> = anchors.to_vec();
    let mut blocks: Vec<Vec<RbhAnchor>> = Vec::new();

    while !remaining.is_empty() {
        let mut best_opt: Option<(Vec<RbhAnchor>, f64, i32)> = None;
        for orientation in [1, -1] {
            let chain = best_chain(&remaining, orientation, max_gap);
            if chain.len() >= min_anchors {
                let sc: f64 = chain.iter().map(|a| a.bitscore).sum();
                let better = match &best_opt {
                    None => true,
                    Some((bc, bs, bo)) => {
                        chain.len() > bc.len()
                            || (chain.len() == bc.len() && sc > *bs)
                            || (chain.len() == bc.len() && sc == *bs && orientation > *bo)
                    }
                };
                if better {
                    best_opt = Some((chain, sc, orientation));
                }
            }
        }
        let Some((mut chain, _, orientation)) = best_opt else {
            break;
        };
        for a in &mut chain {
            a.orientation = orientation;
        }
        let selected: std::collections::HashSet<(String, String)> = chain
            .iter()
            .map(|a| (a.query.clone(), a.subject.clone()))
            .collect();
        blocks.push(chain);
        remaining.retain(|a| !selected.contains(&(a.query.clone(), a.subject.clone())));
    }

    blocks.sort_by_key(|b| b.iter().map(|a| a.query_index).min().unwrap_or(0));
    blocks
}
