//! Feeds the oracle's initial hits (`ncbi_oracle --dump params,init,prelim`) into
//! `get_gapped_score` (+ common-endpoint purge and score sort, as blast_engine.c does) and
//! compares with the oracle's prelim HSP lists (`W` lines, written after the prelim e-value
//! reap). Without e-values here, each oracle list must equal a prefix of ours by score, and every
//! HSP we keep beyond it must score strictly lower than the oracle's last one.
//!
//! Env: BLASTP_FAST_ALIGN_ORACLE = directory with `oracle_dump.txt`, `query.fasta`, `db.fasta`
//! and `blosum62.txt` (28x28 matrix); skipped when unset.

use blastp_fast::alphabet::encode;
use blastp_fast::gapalign::{get_gapped_score, GapAligner, GapCosts, GappedScoreParams, ScoreMatrix};
use blastp_fast::hits::{hsp_list_purge_hsps_with_common_endpoints, hsp_list_sort_by_score};
use blastp_fast::itree::IntervalTree;
use blastp_fast::types::{HspList, InitHsp, UngappedData};
use std::collections::{BTreeMap, HashMap};

fn read_fasta(path: &str) -> Vec<Vec<u8>> {
    let text = std::fs::read_to_string(path).unwrap();
    let mut out = Vec::new();
    let mut cur: Option<Vec<u8>> = None;
    for line in text.lines() {
        if line.starts_with('>') {
            if let Some(c) = cur.take() {
                out.push(c);
            }
            cur = Some(Vec::new());
        } else if let Some(c) = cur.as_mut() {
            c.extend(encode(line.trim().as_bytes()));
        }
    }
    if let Some(c) = cur {
        out.push(c);
    }
    out
}

#[test]
fn prelim_gapped_vs_oracle() {
    let Ok(dir) = std::env::var("BLASTP_FAST_ALIGN_ORACLE") else {
        eprintln!("BLASTP_FAST_ALIGN_ORACLE unset; skipping");
        return;
    };
    let queries = read_fasta(&format!("{}/query.fasta", dir));
    let db = read_fasta(&format!("{}/db.fasta", dir));
    let mvals: Vec<i32> = std::fs::read_to_string(format!("{}/blosum62.txt", dir)).unwrap().split_ascii_whitespace().map(|t| t.parse().unwrap()).collect();
    let mut matrix: ScoreMatrix = [[0; 28]; 28];
    for i in 0..28 {
        matrix[i].copy_from_slice(&mvals[i * 28..(i + 1) * 28]);
    }
    let dump = std::fs::read_to_string(format!("{}/oracle_dump.txt", dir)).unwrap();

    let mut gap_open = None;
    let mut gap_extend = None;
    let mut xdrop = None;
    let mut expect = None;
    let mut cutoff: HashMap<usize, i32> = HashMap::new();
    let mut init: BTreeMap<(usize, usize), Vec<InitHsp>> = BTreeMap::new();
    let mut oracle: HashMap<(usize, usize), Vec<[i32; 7]>> = HashMap::new();
    for line in dump.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        match f[0] {
            "P" => match (f[1], f[2]) {
                ("B0", "prelim.gap_open") => gap_open = Some(f[3].parse::<i32>().unwrap()),
                ("B0", "prelim.gap_extend") => gap_extend = Some(f[3].parse::<i32>().unwrap()),
                ("B0", "prelim.gap_x_dropoff") => xdrop = Some(f[3].parse::<i32>().unwrap()),
                ("B0", "options.expect") => expect = Some(f[3].parse::<f64>().unwrap()),
                (q, "hit.after_word.cutoff_score") => {
                    cutoff.insert(q.parse().unwrap(), f[3].parse().unwrap());
                }
                _ => {}
            },
            "I" => {
                let v: Vec<i32> = f[1..].iter().map(|x| x.parse().unwrap()).collect();
                init.entry((v[0] as usize, v[1] as usize)).or_default().push(InitHsp {
                    q_off: v[3],
                    s_off: v[4],
                    ungapped: Some(UngappedData { q_start: v[5], s_start: v[6], length: v[7], score: v[8] }),
                });
            }
            "W" => {
                let q: usize = f[1].parse().unwrap();
                let oid: usize = f[2].parse().unwrap();
                let v: Vec<i32> = f[4..11].iter().map(|x| x.parse().unwrap()).collect();
                oracle.entry((q, oid)).or_default().push([v[0], v[1], v[2], v[3], v[4], v[5], v[6]]);
            }
            _ => {}
        }
    }
    let costs = GapCosts { gap_open: gap_open.unwrap(), gap_extend: gap_extend.unwrap(), x_dropoff: xdrop.unwrap() };
    let restricted_align = expect.unwrap() <= 10.0;

    let mut al = GapAligner::new();
    let mut tree = IntervalTree::new(0, 1, 0, 1);
    let (mut pairs, mut exact, mut prefix, mut ours_only, mut bad) = (0, 0, 0, 0, 0);
    let mut seen = 0;
    for (&(q, oid), hits) in &init {
        pairs += 1;
        let params = GappedScoreParams { costs, cutoff_score: cutoff[&q], restricted_align, low_score: None, min_diag_separation: 0, context: 0 };
        let mut hl = HspList::default();
        get_gapped_score(&mut al, &mut tree, &queries[q], &db[oid], &matrix, &params, hits, &mut hl);
        hsp_list_purge_hsps_with_common_endpoints(&mut hl);
        hsp_list_sort_by_score(&mut hl);
        let ours: Vec<[i32; 7]> = hl
            .hsps
            .iter()
            .map(|h| [h.score, h.query.offset, h.query.end, h.subject.offset, h.subject.end, h.query.gapped_start, h.subject.gapped_start])
            .collect();
        let theirs = oracle.get(&(q, oid)).cloned().unwrap_or_default();
        if !theirs.is_empty() {
            seen += 1;
        }
        let ok = if ours == theirs {
            exact += 1;
            true
        } else if theirs.is_empty() {
            ours_only += 1;
            true
        } else if ours.len() > theirs.len() && ours[..theirs.len()] == theirs[..] && ours[theirs.len()][0] < theirs.last().unwrap()[0] {
            prefix += 1;
            true
        } else {
            false
        };
        if !ok {
            bad += 1;
            if bad <= 10 {
                eprintln!("q {} oid {}:\n  oracle {:?}\n  ours   {:?}", q, oid, theirs, ours);
            }
        }
    }
    let oracle_pairs = oracle.len();
    eprintln!(
        "pairs with init hits {}, exact {}, oracle-prefix {}, ours-only (all reaped) {}, mismatches {}; oracle lists {} (matched to init {})",
        pairs, exact, prefix, ours_only, bad, oracle_pairs, seen
    );
    assert_eq!(seen, oracle_pairs, "oracle HSP lists without init hits");
    assert_eq!(bad, 0);
}
