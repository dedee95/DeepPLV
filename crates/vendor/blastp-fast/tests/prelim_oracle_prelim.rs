//! Differential test of the whole prelim stage against the NCBI C-core oracle
//! (`--dump prelim`, one query per batch): per-subject HSP lists written to the HSP stream
//! (`W` records) and the collected prelim hit list in read order (`C` / `CH` records).
//!
//! Env: `BLASTP_FAST_ORACLE_DUMP`, `BLASTP_FAST_ORACLE_QUERIES`, `BLASTP_FAST_ORACLE_DB`,
//! optional `BLASTP_FAST_ORACLE_OPTS` (space separated: `ungapped`, `cbs=N`,
//! `max_target_seqs=N`, `window=N`). Skips when unset.

mod prelim_util;

use blastp_fast::prelim::{PrelimCollector, PrelimSearcher};
use blastp_fast::setup::QuerySetup;
use blastp_fast::types::{DbStats, Hsp, Query, SearchOptions};
use prelim_util::{read_db, read_fasta};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn hsp_rec(h: &Hsp) -> (i32, i32, i32, i32, i32, i32, i32, u64) {
    (
        h.score,
        h.query.offset,
        h.query.end,
        h.subject.offset,
        h.subject.end,
        h.query.gapped_start,
        h.subject.gapped_start,
        h.evalue.to_bits(),
    )
}

fn parse_hsp(f: &[&str]) -> (i32, i32, i32, i32, i32, i32, i32, u64) {
    let n = |k: usize| f[k].parse::<i32>().unwrap();
    (n(0), n(1), n(2), n(3), n(4), n(5), n(6), f[7].parse::<f64>().unwrap().to_bits())
}

type Rec = (i32, i32, i32, i32, i32, i32, i32, u64);

#[test]
fn prelim_lists_match_oracle() {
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
        if o == "ungapped" {
            opts.ungapped = true;
        } else if let Some(v) = o.strip_prefix("window=") {
            opts.window_size = v.parse().unwrap();
        } else if let Some(v) = o.strip_prefix("max_target_seqs=") {
            opts.max_target_seqs = v.parse().unwrap();
        } else if let Some(v) = o.strip_prefix("cbs=") {
            opts.comp_based_stats = v.parse().unwrap();
        } else {
            panic!("unknown option {o}");
        }
    }

    let text = std::fs::read_to_string(&dump).unwrap();
    let mut w_exp: BTreeMap<(usize, u32), Vec<Rec>> = BTreeMap::new();
    let mut c_exp: BTreeMap<usize, Vec<(u32, Vec<Rec>)>> = BTreeMap::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "W" => {
                let key = (f[1].parse().unwrap(), f[2].parse().unwrap());
                w_exp.entry(key).or_default().push(parse_hsp(&f[4..]));
            }
            "C" => {
                c_exp
                    .entry(f[1].parse().unwrap())
                    .or_default()
                    .push((f[3].parse().unwrap(), Vec::new()));
            }
            "CH" => {
                let q: usize = f[1].parse().unwrap();
                let last = c_exp.get_mut(&q).unwrap().last_mut().unwrap();
                assert_eq!(last.0, f[2].parse::<u32>().unwrap());
                last.1.push(parse_hsp(&f[4..]));
            }
            _ => {}
        }
    }

    let queries = read_fasta(&PathBuf::from(qpath));
    let db = read_db(&PathBuf::from(dbpath));
    let total_length: i64 = db.iter().map(|s| s.len() as i64).sum();
    let stats = DbStats {
        total_length,
        num_seqs: db.len() as i64,
    };
    let avg = total_length / db.len() as i64;

    let mut problems = Vec::new();
    let mut n_lists = 0;
    for (qi, (qid, seq)) in queries.iter().enumerate() {
        let query = Query {
            id: qid.clone(),
            title: String::new(),
            seq: seq.clone(),
        };
        let mut setup = QuerySetup::new(&opts, &query, stats, avg).unwrap();
        // blastp leaves hit_options->do_sum_stats FALSE even for -ungapped (calloc'd C++
        // options, no SetSumStatisticsMode); the oracle reports do_sum_stats 0.
        setup.do_sum_stats = false;
        let searcher = PrelimSearcher::new(&opts, &setup, seq).unwrap();
        let mut ws = searcher.new_workspace();
        let mut coll = PrelimCollector::new(setup.prelim_hitlist_size);
        for (oid, s) in db.iter().enumerate() {
            let got = searcher.search_subject(&mut ws, oid as u32, s);
            let exp = w_exp.remove(&(qi, oid as u32));
            let got_recs = got.as_ref().map(|l| l.hsps.iter().map(hsp_rec).collect::<Vec<_>>());
            if got_recs != exp {
                problems.push(format!("{qid} oid {oid}: W mine {got_recs:?} oracle {exp:?}"));
            }
            if let Some(l) = got {
                n_lists += 1;
                coll.add(l);
            }
        }
        let fin = coll.finish(setup.comp_based_stats != 0);
        let got: Vec<(u32, Vec<Rec>)> = fin
            .iter()
            .map(|l| (l.oid, l.hsps.iter().map(hsp_rec).collect()))
            .collect();
        let exp = c_exp.remove(&qi).unwrap_or_default();
        if got != exp {
            let first = got.iter().zip(&exp).position(|(a, b)| a != b);
            problems.push(format!(
                "{qid}: collected {} vs oracle {} lists, first diff {first:?}",
                got.len(),
                exp.len()
            ));
        }
        eprintln!("{qid}: {} prelim lists kept", got.len());
    }
    assert!(
        problems.is_empty(),
        "{} problems:\n{}",
        problems.len(),
        problems.iter().take(20).cloned().collect::<Vec<_>>().join("\n")
    );
    eprintln!("{n_lists} per-subject HSP lists and all collected lists identical");
}
