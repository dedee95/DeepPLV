//! Reference check of the word finder: every HSP that the real blastp 2.9.0 reports for an
//! `-ungapped -comp_based_stats 0` search must be one of our initial hits (same query/subject
//! range and raw score). Needs env `BLASTP_FAST_TESTDATA` (queries) and
//! `BLASTP_FAST_REFDIR` (a v4 protein db `sp20k.*`, its FASTA, and `k20_ungap.tsv`).

mod prelim_util;

use blastp_fast::lookup::AaLookup;
use blastp_fast::ungapped::{aa_word_finder, UngappedCutoffs, WordFinderScratch};
use prelim_util::{blosum62, read_db, read_fasta};
use std::collections::HashMap;
use std::path::PathBuf;

#[test]
fn reference_ungapped_hsps_are_initial_hits() {
    let (Ok(data), Ok(refdir)) = (
        std::env::var("BLASTP_FAST_TESTDATA"),
        std::env::var("BLASTP_FAST_REFDIR"),
    ) else {
        eprintln!("skipped: BLASTP_FAST_TESTDATA / BLASTP_FAST_REFDIR not set");
        return;
    };
    let refdir = PathBuf::from(refdir);
    let queries = read_fasta(&PathBuf::from(data).join("bench10.fasta"));
    let db = read_db(&refdir.join("sp20k"));
    let ids: HashMap<String, usize> = read_fasta(&refdir.join("sp20k.fasta"))
        .into_iter()
        .enumerate()
        .map(|(i, (id, _))| (id, i))
        .collect();
    let tsv = std::fs::read_to_string(refdir.join("k20_ungap.tsv")).unwrap();
    let m = blosum62();

    #[allow(clippy::type_complexity)]
    let mut wanted: HashMap<(String, usize), Vec<(i32, i32, i32, i32, i32)>> = HashMap::new();
    for line in tsv.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        let n = |k: usize| f[k].parse::<i32>().unwrap();
        wanted
            .entry((f[0].to_string(), ids[f[1]]))
            .or_default()
            .push((n(6) - 1, n(7), n(8) - 1, n(9), n(12)));
    }

    let mut checked = 0;
    for (qid, q) in &queries {
        let lut = AaLookup::new(&m, q, &[(0, q.len() as i32 - 1)], 3, 11).unwrap();
        let mut ws = WordFinderScratch::new(&lut, q.len() as i32, 40);
        for xdrop in [15, 16] {
            let mut missing = Vec::new();
            for ((wq, oid), hsps) in &wanted {
                if wq != qid {
                    continue;
                }
                let cut = UngappedCutoffs { x_dropoff: xdrop, cutoff_score: 1 };
                aa_word_finder(&lut, q, &db[*oid], cut, &mut ws);
                for h in hsps {
                    let found = ws.init_hits.iter().any(|ih| {
                        let u = ih.ungapped.unwrap();
                        (u.q_start, u.q_start + u.length, u.s_start, u.s_start + u.length, u.score)
                            == *h
                    });
                    if !found {
                        missing.push((*oid, *h));
                    }
                }
            }
            if missing.is_empty() {
                checked += wanted.iter().filter(|((wq, _), _)| wq == qid).map(|(_, v)| v.len()).sum::<usize>();
                eprintln!("{qid}: all reference HSPs found with x_dropoff {xdrop}");
                break;
            }
            assert!(xdrop != 16, "{qid}: missing reference HSPs {missing:?}");
        }
    }
    assert_eq!(checked, tsv.lines().count());
}
