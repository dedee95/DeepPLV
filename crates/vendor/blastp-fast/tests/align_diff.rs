//! Differential test against the NCBI C gapped-alignment primitives. Set
//! BLASTP_FAST_ALIGN_DIFF to a directory holding `matrices.txt`, `cases.txt` and the C
//! driver output `c_out.txt` (see the align worker's report); skipped when unset.

use blastp_fast::gapalign::{
    gapped_alignment_with_traceback, get_gapped_score, get_offsets_for_gapped_alignment, get_start_for_gapped_alignment, GapAligner, GapCosts,
    GappedScoreParams, ScoreMatrix,
};
use blastp_fast::hits::{hsp_list_purge_hsps_with_common_endpoints, hsp_list_sort_by_score};
use blastp_fast::itree::IntervalTree;
use blastp_fast::types::{EditOp, Hsp, HspList, InitHsp, Seg, UngappedData};
use std::fmt::Write as _;

struct Tok<'a>(std::str::SplitAsciiWhitespace<'a>);
impl Tok<'_> {
    fn i(&mut self) -> i32 {
        self.0.next().unwrap().parse().unwrap()
    }
    fn try_i(&mut self) -> Option<i32> {
        self.0.next().map(|t| t.parse().unwrap())
    }
}

fn read_matrices(text: &str) -> Vec<ScoreMatrix> {
    let v: Vec<i32> = text.split_ascii_whitespace().map(|t| t.parse().unwrap()).collect();
    v.chunks(28 * 28)
        .map(|c| {
            let mut m = [[0i32; 28]; 28];
            for i in 0..28 {
                m[i].copy_from_slice(&c[i * 28..(i + 1) * 28]);
            }
            m
        })
        .collect()
}

fn esp_str(e: &Option<blastp_fast::types::EditScript>) -> String {
    match e {
        None => " esp=null".into(),
        Some(e) => {
            let mut s = format!(" esp={}:", e.ops.len());
            for (k, (op, n)) in e.ops.iter().enumerate() {
                let c = match op {
                    EditOp::Del => 'D',
                    EditOp::Sub => 'S',
                    EditOp::Ins => 'I',
                };
                write!(s, "{}{}{}", if k > 0 { "," } else { "" }, n, c).unwrap();
            }
            s
        }
    }
}

fn run_cases(mats: &[ScoreMatrix], cases: &str) -> String {
    let mut out = String::new();
    let mut t = Tok(cases.split_ascii_whitespace());
    let mut al = GapAligner::new();
    let mut tree = IntervalTree::new(0, 1, 0, 1);
    while let Some(id) = t.try_i() {
        let mi = t.i() as usize;
        let (go, ge, xd, qs, ss) = (t.i(), t.i(), t.i(), t.i(), t.i());
        let ql = t.i() as usize;
        let q: Vec<u8> = (0..ql).map(|_| t.i() as u8).collect();
        let sl = t.i() as usize;
        let s: Vec<u8> = (0..sl).map(|_| t.i() as u8).collect();
        let (cutoff, restricted, nhits) = (t.i(), t.i(), t.i());
        let hits: Vec<InitHsp> = (0..nhits)
            .map(|_| {
                let (qo, so, uq, us, ln, sc) = (t.i(), t.i(), t.i(), t.i(), t.i(), t.i());
                InitHsp { q_off: qo, s_off: so, ungapped: Some(UngappedData { q_start: uq, s_start: us, length: ln, score: sc }) }
            })
            .collect();
        let m = &mats[mi];
        let costs = GapCosts { gap_open: go, gap_extend: ge, x_dropoff: xd };
        let (qs_u, ss_u) = (qs as usize, ss as usize);

        let e = al.semi_gapped_align(&q[..=qs_u], &s[..=ss_u], true, m, &costs);
        writeln!(out, "{} semirev {} {} {}", id, e.score, e.a_offset, e.b_offset).unwrap();
        let e = al.semi_gapped_align(&q[qs_u + 1..], &s[ss_u + 1..], false, m, &costs);
        writeln!(out, "{} semifwd {} {} {}", id, e.score, e.a_offset, e.b_offset).unwrap();
        let e = al.restricted_gapped_align(&q[..=qs_u], &s[..=ss_u], true, m, &costs);
        writeln!(out, "{} restrev {} {} {}", id, e.score, e.a_offset, e.b_offset).unwrap();
        let e = al.restricted_gapped_align(&q[qs_u + 1..], &s[ss_u + 1..], false, m, &costs);
        writeln!(out, "{} restfwd {} {} {}", id, e.score, e.a_offset, e.b_offset).unwrap();

        let g = gapped_alignment_with_traceback(&mut al, &q, &s, qs, ss, m, &costs);
        writeln!(out, "{} tback {} {} {} {} {}{}", id, g.score, g.query_start, g.query_stop, g.subject_start, g.subject_stop, esp_str(&g.edit_script)).unwrap();

        for (i, h) in hits.iter().enumerate() {
            let u = h.ungapped.unwrap();
            let st = get_start_for_gapped_alignment(&q, &s, m, u.q_start, u.length, u.s_start, u.length);
            let hsp = Hsp {
                query: Seg { offset: u.q_start, end: u.q_start + u.length, gapped_start: 0 },
                subject: Seg { offset: u.s_start, end: u.s_start + u.length, gapped_start: 0 },
                ..Hsp::default()
            };
            match get_offsets_for_gapped_alignment(&q, &s, m, &hsp) {
                Some((qr, sr)) => {
                    writeln!(out, "{} start {} {} 1 {}", id, i, st, qr).unwrap();
                    writeln!(out, "{} startsr {} {}", id, i, sr).unwrap();
                }
                None => writeln!(out, "{} start {} {} 0 -1", id, i, st).unwrap(),
            }
        }

        let params = GappedScoreParams { costs, cutoff_score: cutoff, restricted_align: restricted != 0, low_score: None, min_diag_separation: 0, context: 0 };
        let mut hl = HspList::default();
        let ext = get_gapped_score(&mut al, &mut tree, &q, &s, m, &params, &hits, &mut hl);
        let n = if nhits == 0 { -1 } else { hl.hsps.len() as i32 };
        writeln!(out, "{} gapped ext={} n={}", id, ext, n).unwrap();
        for h in &hl.hsps {
            writeln!(
                out,
                "{} hsp {} {} {} {} {} {} {} {}",
                id, h.score, h.query.offset, h.query.end, h.subject.offset, h.subject.end, h.query.gapped_start, h.subject.gapped_start, h.context
            )
            .unwrap();
        }
        if nhits > 0 {
            hsp_list_purge_hsps_with_common_endpoints(&mut hl);
            hsp_list_sort_by_score(&mut hl);
            for h in &hl.hsps {
                writeln!(out, "{} purged {} {} {} {} {}", id, h.score, h.query.offset, h.query.end, h.subject.offset, h.subject.end).unwrap();
            }
        }
    }
    out
}

#[test]
fn align_diff_against_c() {
    let Ok(dir) = std::env::var("BLASTP_FAST_ALIGN_DIFF") else {
        eprintln!("BLASTP_FAST_ALIGN_DIFF unset; skipping");
        return;
    };
    let cases_name = std::env::var("BLASTP_FAST_ALIGN_CASES").unwrap_or_else(|_| "cases.txt".into());
    let c_name = std::env::var("BLASTP_FAST_ALIGN_COUT").unwrap_or_else(|_| "c_out.txt".into());
    let mats = read_matrices(&std::fs::read_to_string(format!("{}/matrices.txt", dir)).unwrap());
    let cases = std::fs::read_to_string(format!("{}/{}", dir, cases_name)).unwrap();
    let expected = std::fs::read_to_string(format!("{}/{}", dir, c_name)).unwrap();
    let got = run_cases(&mats, &cases);
    let mut bad = 0;
    for (k, (e, g)) in expected.lines().zip(got.lines()).enumerate() {
        if e != g {
            if bad < 20 {
                eprintln!("line {}:\n  C:    {}\n  Rust: {}", k + 1, e, g);
            }
            bad += 1;
        }
    }
    let (ne, ng) = (expected.lines().count(), got.lines().count());
    eprintln!("compared {} lines (C {}, Rust {}), {} mismatches", ne.min(ng), ne, ng, bad);
    assert_eq!(ne, ng, "line count differs");
    assert_eq!(bad, 0);
}
