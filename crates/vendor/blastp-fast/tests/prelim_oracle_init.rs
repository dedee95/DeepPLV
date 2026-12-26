//! Differential test of the word finder against the NCBI C-core oracle (`--dump params,init`
//! with one query per batch). For every (query, subject) the initial hits must match the
//! oracle's `I` records exactly, in order.
//!
//! Env: `BLASTP_FAST_ORACLE_DUMP` (oracle stdout), `BLASTP_FAST_ORACLE_QUERIES` (query FASTA),
//! `BLASTP_FAST_ORACLE_DB` (v4 protein db prefix). Skips when unset.

mod prelim_util;

use blastp_fast::lookup::AaLookup;
use blastp_fast::ungapped::{aa_word_finder, UngappedCutoffs, WordFinderScratch};
use prelim_util::{blosum62, read_db, read_fasta};
use std::collections::HashMap;
use std::path::PathBuf;

#[test]
fn init_hits_match_oracle() {
    let (Ok(dump), Ok(qpath), Ok(dbpath)) = (
        std::env::var("BLASTP_FAST_ORACLE_DUMP"),
        std::env::var("BLASTP_FAST_ORACLE_QUERIES"),
        std::env::var("BLASTP_FAST_ORACLE_DB"),
    ) else {
        eprintln!("skipped: BLASTP_FAST_ORACLE_DUMP / _QUERIES / _DB not set");
        return;
    };
    let text = std::fs::read_to_string(&dump).unwrap();
    let mut xdrop: HashMap<usize, i32> = HashMap::new();
    let mut cutoff: HashMap<usize, i32> = HashMap::new();
    let mut expected: HashMap<usize, Vec<(usize, String)>> = HashMap::new();
    let mut window = 40;
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "P" if f[2] == "window_size" => window = f[3].parse().unwrap(),
            "P" if f[1].parse::<usize>().is_ok() => {
                let q = f[1].parse().unwrap();
                match f[2] {
                    "word.x_dropoff" => {
                        xdrop.insert(q, f[3].parse().unwrap());
                    }
                    "word.cutoff_score" => {
                        cutoff.insert(q, f[3].parse().unwrap());
                    }
                    _ => {}
                }
            }
            "I" => {
                let q: usize = f[1].parse().unwrap();
                let oid: usize = f[2].parse().unwrap();
                expected.entry(q).or_default().push((oid, f[3..].join("\t")));
            }
            _ => {}
        }
    }
    let queries = read_fasta(&PathBuf::from(qpath));
    let db = read_db(&PathBuf::from(dbpath));
    let m = blosum62();

    let mut total = 0usize;
    let mut bad_subjects = Vec::new();
    for (qi, (qid, q)) in queries.iter().enumerate() {
        let cut = UngappedCutoffs {
            x_dropoff: xdrop[&qi],
            cutoff_score: cutoff[&qi],
        };
        let lut = AaLookup::new(&m, q, &[(0, q.len() as i32 - 1)], 3, 11).unwrap();
        let mut ws = WordFinderScratch::new(&lut, q.len() as i32, window);
        let mut mine: Vec<(usize, String)> = Vec::new();
        for (oid, s) in db.iter().enumerate() {
            aa_word_finder(&lut, q, s, cut, &mut ws);
            for (i, h) in ws.init_hits.iter().enumerate() {
                let u = h.ungapped.unwrap();
                mine.push((
                    oid,
                    format!(
                        "{i}\t{}\t{}\t{}\t{}\t{}\t{}",
                        h.q_off, h.s_off, u.q_start, u.s_start, u.length, u.score
                    ),
                ));
            }
        }
        let exp = expected.remove(&qi).unwrap_or_default();
        total += exp.len();
        if mine != exp {
            let first = mine
                .iter()
                .zip(&exp)
                .position(|(a, b)| a != b)
                .unwrap_or(mine.len().min(exp.len()));
            bad_subjects.push(format!(
                "{qid}: mine {} vs oracle {} records; first diff at {first}: {:?} vs {:?}",
                mine.len(),
                exp.len(),
                mine.get(first),
                exp.get(first)
            ));
        }
        eprintln!("{qid}: {} init hits", mine.len());
    }
    assert!(bad_subjects.is_empty(), "{}", bad_subjects.join("\n"));
    eprintln!("all {total} initial hits identical");
}
