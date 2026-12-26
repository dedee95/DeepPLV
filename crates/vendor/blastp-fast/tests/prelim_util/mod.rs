//! Shared helpers for the prelim integration tests: BLOSUM62 as the BLAST core holds it,
//! FASTA and BLAST v4 protein volume readers.
#![allow(dead_code)]

use blastp_fast::alphabet::{encode, AA_SIZE};
use blastp_fast::lookup::ScoreMatrix;
use std::path::Path;

const SYMBOLS: &[u8] = b"ARNDCQEGHILKMFPSTWYVBJZX*";
#[rustfmt::skip]
const BLOSUM62: [i32; 625] = [
 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0,-2,-1,-1,-1,-4,
-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3,-1,-2, 0,-1,-4,
-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3, 4,-3, 0,-1,-4,
-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3, 4,-3, 1,-1,-4,
 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1,-3,-1,-3,-1,-4,
-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2, 0,-2, 4,-1,-4,
-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2, 1,-3, 4,-1,-4,
 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3,-1,-4,-2,-1,-4,
-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3, 0,-3, 0,-1,-4,
-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3,-3, 3,-3,-1,-4,
-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1,-4, 3,-3,-1,-4,
-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2, 0,-3, 1,-1,-4,
-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1,-3, 2,-1,-1,-4,
-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1,-3, 0,-3,-1,-4,
-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2,-2,-3,-1,-1,-4,
 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2, 0,-2, 0,-1,-4,
 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0,-1,-1,-1,-1,-4,
-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3,-4,-2,-2,-1,-4,
-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1,-3,-1,-2,-1,-4,
 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4,-3, 2,-2,-1,-4,
-2,-1, 4, 4,-3, 0, 1,-1, 0,-3,-4, 0,-3,-3,-2, 0,-1,-4,-3,-3, 4,-3, 0,-1,-4,
-1,-2,-3,-3,-1,-2,-3,-4,-3, 3, 3,-3, 2, 0,-3,-2,-1,-2,-1, 2,-3, 3,-3,-1,-4,
-1, 0, 0, 1,-3, 4, 4,-2, 0,-3,-3, 1,-1,-3,-1, 0,-1,-2,-2,-2, 0,-3, 4,-1,-4,
-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-4,
-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4, 1,
];

/// BlastScoreBlkProteinMatrixLoad for BLOSUM62 (test-only stand-in for matrix.rs).
pub fn blosum62() -> ScoreMatrix {
    let code = |c: u8| encode(&[c])[0] as usize;
    let mut m = [[i16::MIN as i32; AA_SIZE]; AA_SIZE];
    let idx = |r: usize| SYMBOLS.iter().position(|&s| code(s) == r);
    let (u, o, gap, x, c) = (code(b'U'), code(b'O'), 0usize, code(b'X'), code(b'C'));
    for (i, row) in m.iter_mut().enumerate().take(AA_SIZE) {
        for (j, cell) in row.iter_mut().enumerate().take(AA_SIZE) {
            if [u, o, gap].contains(&i) || [u, o, gap].contains(&j) {
                continue;
            }
            *cell = match (idx(i), idx(j)) {
                (Some(a), Some(b)) => BLOSUM62[a * 25 + b],
                _ => -4,
            };
        }
    }
    #[allow(clippy::needless_range_loop)]
    for i in 0..AA_SIZE {
        m[u][i] = m[c][i];
        m[i][u] = m[i][c];
        m[o][i] = m[x][i];
        m[i][o] = m[i][x];
    }
    m
}

pub fn read_fasta(path: &Path) -> Vec<(String, Vec<u8>)> {
    let text = std::fs::read_to_string(path).unwrap();
    let mut out: Vec<(String, Vec<u8>)> = Vec::new();
    for line in text.lines() {
        if let Some(h) = line.strip_prefix('>') {
            out.push((h.split_whitespace().next().unwrap_or("").to_string(), Vec::new()));
        } else {
            out.last_mut().unwrap().1.extend(encode(line.trim().as_bytes()));
        }
    }
    out
}

/// Minimal BLAST v4 protein volume reader (.pin offsets + .psq bytes).
pub fn read_db(base: &Path) -> Vec<Vec<u8>> {
    let pin = std::fs::read(base.with_extension("pin")).unwrap();
    let psq = std::fs::read(base.with_extension("psq")).unwrap();
    let be = |p: usize| u32::from_be_bytes(pin[p..p + 4].try_into().unwrap()) as usize;
    assert_eq!(be(0), 4);
    let mut p = 8;
    let tl = be(p);
    p += 4 + tl;
    let sl = be(p);
    p += 4 + sl;
    let n = be(p);
    p += 4 + 8 + 4;
    let seq_off = p + (n + 1) * 4;
    (0..n)
        .map(|i| {
            let a = be(seq_off + 4 * i);
            let b = be(seq_off + 4 * (i + 1));
            psq[a..b - 1].to_vec()
        })
        .collect()
}

