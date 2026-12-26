//! Timing of the word finder over a whole database (ignored; run explicitly).
//! Env: `BLASTP_FAST_TESTDATA` (bench10.fasta, swissprot.*).

mod prelim_util;

use blastp_fast::lookup::AaLookup;
use blastp_fast::ungapped::{aa_word_finder, UngappedCutoffs, WordFinderScratch};
use prelim_util::{blosum62, read_db, read_fasta};
use std::path::PathBuf;
use std::time::Instant;

#[test]
#[ignore]
fn word_finder_throughput() {
    let Ok(data) = std::env::var("BLASTP_FAST_TESTDATA") else {
        eprintln!("skipped: BLASTP_FAST_TESTDATA not set");
        return;
    };
    let data = PathBuf::from(data);
    let queries = read_fasta(&data.join("bench10.fasta"));
    let db = read_db(&data.join("swissprot"));
    let m = blosum62();
    let cut = UngappedCutoffs { x_dropoff: 16, cutoff_score: 41 };
    let t0 = Instant::now();
    let mut n = 0usize;
    let mut residues = 0usize;
    for (_, q) in &queries {
        let lut = AaLookup::new(&m, q, &[(0, q.len() as i32 - 1)], 3, 11).unwrap();
        let mut ws = WordFinderScratch::new(&lut, q.len() as i32, 40);
        residues += q.len();
        for s in &db {
            aa_word_finder(&lut, q, s, cut, &mut ws);
            n += ws.init_hits.len();
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    eprintln!("{} queries ({residues} aa), {n} init hits, {dt:.2} s", queries.len());
}

#[test]
#[ignore]
fn scan_only_throughput() {
    let Ok(data) = std::env::var("BLASTP_FAST_TESTDATA") else {
        return;
    };
    let data = PathBuf::from(data);
    let queries = read_fasta(&data.join("bench10.fasta"));
    let db = read_db(&data.join("swissprot"));
    let m = blosum62();
    let t0 = Instant::now();
    let mut hits = 0usize;
    let mut pos = 0usize;
    let mut entries = 0usize;
    for (_, q) in &queries {
        let lut = AaLookup::new(&m, q, &[(0, q.len() as i32 - 1)], 3, 11).unwrap();
        entries += lut.hits.len();
        for s in &db {
            if s.len() < 3 {
                continue;
            }
            let mut index = ((s[0] as u32) << 5) | s[1] as u32;
            for &c in &s[2..] {
                index = ((index << 5) | c as u32) & lut.mask;
                pos += 1;
                if lut.pv_test(index) {
                    hits += lut.cell(index).len();
                }
            }
        }
    }
    let dt = t0.elapsed().as_secs_f64();
    eprintln!("scan only: {pos} positions, {hits} word hits, {entries} lookup entries, {dt:.2} s");
}
