//! Differential test of the traceback stage against the NCBI C-core oracle: the collected
//! prelim hit lists (`C` / `CH` records of `--dump prelim`) are fed into
//! `traceback::traceback_batch`, batch by batch (`P B<n> queries a..b` of `--dump params`),
//! and every final HSP is compared with the `F` records of `--dump final` (order, scores,
//! e-values and bit scores to the last bit, identities, comp_adjustment_method, edit script).
//!
//! Env: `BLASTP_FAST_ORACLE_DUMP` (made with `--dump params,prelim,final`),
//! `BLASTP_FAST_ORACLE_QUERIES`, `BLASTP_FAST_ORACLE_DB`, optional `BLASTP_FAST_ORACLE_OPTS`
//! (space separated: `cbs=N`, `sw`, `max_target_seqs=N`, `max_hsps=N`, `evalue=X`,
//! `matrix=NAME`). Skips when unset. With `BLASTP_FAST_TRACEBACK_TSV=<file>` the final HSPs
//! are written there (`qid oid qstart qend sstart send evalue bitscore score nident`, 1-based)
//! instead of being compared, for options the oracle does not implement (`sw`, `max_hsps`).

mod prelim_util;

use blastp_fast::setup::QuerySetup;
use blastp_fast::traceback::traceback_batch;
use blastp_fast::types::{DbStats, EditOp, Hsp, HspList, Query, SearchOptions, Seg};
use prelim_util::{read_db, read_fasta};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn edit_string(h: &Hsp) -> String {
    let ops = &h.gap_info.as_ref().expect("final HSP without edit script").ops;
    ops.iter()
        .map(|(op, n)| {
            let c = match op {
                EditOp::Sub => 'M',
                EditOp::Del => 'D',
                EditOp::Ins => 'I',
            };
            format!("{c}{n}")
        })
        .collect::<Vec<_>>()
        .join(",")
}

/// One `F` record without qidx/rank, e-value and bit score as bit patterns.
fn final_rec(oid: u32, i: usize, h: &Hsp) -> String {
    format!(
        "{oid}\t{i}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:016x}\t{:016x}\t{}\t{}\t{}",
        h.score,
        h.query.offset,
        h.query.end,
        h.subject.offset,
        h.subject.end,
        h.query.gapped_start,
        h.subject.gapped_start,
        h.evalue.to_bits(),
        h.bit_score.to_bits(),
        h.num_ident,
        h.comp_adjustment_method,
        edit_string(h)
    )
}

fn oracle_final_rec(f: &[&str]) -> String {
    let bits = |s: &str| s.parse::<f64>().unwrap().to_bits();
    format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:016x}\t{:016x}\t{}\t{}\t{}",
        f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11],
        bits(f[12]),
        bits(f[13]),
        f[14],
        f[15],
        f.get(16).copied().unwrap_or("")
    )
}

fn prelim_hsp(f: &[&str]) -> Hsp {
    let n = |k: usize| f[k].parse::<i32>().unwrap();
    Hsp {
        score: n(0),
        query: Seg { offset: n(1), end: n(2), gapped_start: n(5) },
        subject: Seg { offset: n(3), end: n(4), gapped_start: n(6) },
        evalue: f[7].parse().unwrap(),
        ..Default::default()
    }
}

#[test]
fn final_lists_match_oracle() {
    let (Ok(dump), Ok(qpath), Ok(dbpath)) = (
        std::env::var("BLASTP_FAST_ORACLE_DUMP"),
        std::env::var("BLASTP_FAST_ORACLE_QUERIES"),
        std::env::var("BLASTP_FAST_ORACLE_DB"),
    ) else {
        eprintln!("skipped: BLASTP_FAST_ORACLE_DUMP / _QUERIES / _DB not set");
        return;
    };
    let mut opts = SearchOptions::default();
    for o in std::env::var("BLASTP_FAST_ORACLE_OPTS").unwrap_or_default().split_whitespace() {
        if o == "sw" {
            opts.use_sw_tback = true;
        } else if let Some(v) = o.strip_prefix("cbs=") {
            opts.comp_based_stats = v.parse().unwrap();
        } else if let Some(v) = o.strip_prefix("max_target_seqs=") {
            opts.max_target_seqs = v.parse().unwrap();
        } else if let Some(v) = o.strip_prefix("max_hsps=") {
            opts.max_hsps = Some(v.parse().unwrap());
        } else if let Some(v) = o.strip_prefix("evalue=") {
            opts.evalue = v.parse().unwrap();
        } else if let Some(v) = o.strip_prefix("matrix=") {
            opts.matrix = v.to_string();
        } else {
            panic!("unknown option {o}");
        }
    }

    let text = std::fs::read_to_string(&dump).unwrap();
    let mut batches: Vec<(usize, usize)> = Vec::new();
    let mut prelim: BTreeMap<usize, Vec<HspList>> = BTreeMap::new();
    let mut expected: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "P" if f[1].starts_with('B') && f[2] == "queries" => {
                let (a, b) = f[3].split_once("..").unwrap();
                batches.push((a.parse().unwrap(), b.parse().unwrap()));
            }
            "C" => {
                let q: usize = f[1].parse().unwrap();
                prelim.entry(q).or_default().push(HspList {
                    oid: f[3].parse().unwrap(),
                    query_index: 0,
                    hsps: Vec::new(),
                    best_evalue: f[5].parse().unwrap(),
                });
            }
            "CH" => {
                let q: usize = f[1].parse().unwrap();
                let last = prelim.get_mut(&q).unwrap().last_mut().unwrap();
                assert_eq!(last.oid, f[2].parse::<u32>().unwrap());
                last.hsps.push(prelim_hsp(&f[4..]));
            }
            "F" => {
                expected.entry(f[1].parse().unwrap()).or_default().push(oracle_final_rec(&f));
            }
            _ => {}
        }
    }
    assert!(!batches.is_empty(), "dump has no `P B<n> queries` records (use --dump params,prelim,final)");

    let queries: Vec<Query> = read_fasta(&PathBuf::from(qpath))
        .into_iter()
        .map(|(id, seq)| Query { id, title: String::new(), seq })
        .collect();
    let db = read_db(&PathBuf::from(dbpath));
    let total_length: i64 = db.iter().map(|s| s.len() as i64).sum();
    let stats = DbStats { total_length, num_seqs: db.len() as i64 };
    let avg = total_length / db.len() as i64;
    let setups: Vec<QuerySetup> = queries.iter().map(|q| QuerySetup::new(&opts, q, stats, avg).unwrap()).collect();

    let tsv_path = std::env::var("BLASTP_FAST_TRACEBACK_TSV").ok();
    let mut tsv = String::new();
    let (mut n_same, mut n_total, mut n_hits) = (0usize, 0usize, 0usize);
    let mut problems = Vec::new();
    for &(a, b) in &batches {
        let batch: Vec<(&QuerySetup, &Query)> = (a..=b).map(|i| (&setups[i], &queries[i])).collect();
        let lists: Vec<Vec<HspList>> = (a..=b).map(|i| prelim.remove(&i).unwrap_or_default()).collect();
        let results = traceback_batch(&batch, &db, lists, &opts).unwrap();
        for (k, r) in results.iter().enumerate() {
            let qi = a + k;
            let mine: Vec<String> = r
                .hits
                .iter()
                .flat_map(|l| l.hsps.iter().enumerate().map(move |(i, h)| final_rec(l.oid, i, h)))
                .collect();
            n_hits += r.hits.len();
            if tsv_path.is_some() {
                for l in &r.hits {
                    for h in &l.hsps {
                        tsv += &format!(
                            "{}\t{}\t{}\t{}\t{}\t{}\t{:e}\t{}\t{}\t{}\n",
                            queries[qi].id,
                            l.oid,
                            h.query.offset + 1,
                            h.query.end,
                            h.subject.offset + 1,
                            h.subject.end,
                            h.evalue,
                            h.bit_score,
                            h.score,
                            h.num_ident
                        );
                    }
                }
                continue;
            }
            let exp = expected.remove(&qi).unwrap_or_default();
            n_total += exp.len().max(mine.len());
            n_same += mine.iter().zip(&exp).filter(|(x, y)| x == y).count();
            if mine != exp {
                let first = mine.iter().zip(&exp).position(|(x, y)| x != y);
                let show = |v: &Vec<String>, i: Option<usize>| i.and_then(|i| v.get(i).cloned());
                problems.push(format!(
                    "{}: mine {} vs oracle {} HSPs; first diff at {first:?}\n  mine   {:?}\n  oracle {:?}",
                    queries[qi].id,
                    mine.len(),
                    exp.len(),
                    show(&mine, first),
                    show(&exp, first)
                ));
            }
        }
    }
    if let Some(p) = tsv_path {
        std::fs::write(&p, tsv).unwrap();
        eprintln!("wrote {n_hits} hits to {p}");
        return;
    }
    assert!(expected.is_empty(), "oracle has final records for queries outside every batch");
    eprintln!("final HSPs identical: {n_same} / {n_total} ({n_hits} hits)");
    assert!(
        problems.is_empty(),
        "{} queries differ:\n{}",
        problems.len(),
        problems.iter().take(10).cloned().collect::<Vec<_>>().join("\n")
    );
}
