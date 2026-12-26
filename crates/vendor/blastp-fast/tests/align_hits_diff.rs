//! Differential test of the hit-list / HSP-list management (blast_hits.c) against the C driver.
//! Set BLASTP_FAST_ALIGN_DIFF to a directory holding `hits_cases.txt` and `hits_c.txt`;
//! skipped when unset.

use blastp_fast::hits::{
    hsp_list_purge_hsps_with_common_endpoints, hsp_list_reap_by_evalue, hsp_list_sort_by_evalue, hsp_list_sort_by_score, trim_hsp_list_by_max_hsps,
    HitList,
};
use blastp_fast::types::{Hsp, HspList, Seg};
use std::fmt::Write as _;

struct Tok<'a>(std::str::SplitAsciiWhitespace<'a>);
impl Tok<'_> {
    fn i(&mut self) -> i32 {
        self.0.next().unwrap().parse().unwrap()
    }
    fn f(&mut self) -> f64 {
        self.0.next().unwrap().parse().unwrap()
    }
}

fn read_list(t: &mut Tok) -> HspList {
    let oid = t.i() as u32;
    let n = t.i();
    let hsps = (0..n)
        .map(|_| {
            let tag = t.i();
            let evalue = t.f();
            let score = t.i();
            let context = t.i();
            let (qo, qe, so, se) = (t.i(), t.i(), t.i(), t.i());
            Hsp {
                num_ident: tag,
                evalue,
                score,
                context,
                query: Seg { offset: qo, end: qe, gapped_start: 0 },
                subject: Seg { offset: so, end: se, gapped_start: 0 },
                ..Hsp::default()
            }
        })
        .collect();
    HspList { oid, hsps, ..HspList::default() }
}

fn print_list(out: &mut String, id: i32, tag: &str, l: &HspList) {
    write!(out, "{} {} oid={} n={}:", id, tag, l.oid, l.hsps.len()).unwrap();
    for h in &l.hsps {
        write!(out, " {}", h.num_ident).unwrap();
    }
    out.push('\n');
}

#[test]
fn hits_diff_against_c() {
    let Ok(dir) = std::env::var("BLASTP_FAST_ALIGN_DIFF") else {
        eprintln!("BLASTP_FAST_ALIGN_DIFF unset; skipping");
        return;
    };
    let cases = std::fs::read_to_string(format!("{}/hits_cases.txt", dir)).unwrap();
    let expected = std::fs::read_to_string(format!("{}/hits_c.txt", dir)).unwrap();
    let mut t = Tok(cases.split_ascii_whitespace());
    let mut out = String::new();
    while let Some(tok) = t.0.next() {
        let id: i32 = tok.parse().unwrap();
        let (kind, size, nlists) = (t.i(), t.i(), t.i());
        if kind == 0 {
            let mut hl = HitList::new(size as usize);
            for k in 0..nlists {
                let mut l = read_list(&mut t);
                hsp_list_sort_by_score(&mut l);
                hl.update(l);
                writeln!(out, "{} upd {} count={} low={} heap={}", id, k, hl.hsp_lists.len(), hl.low_score, hl.heapified as i32).unwrap();
            }
            for l in &hl.hsp_lists {
                print_list(&mut out, id, "heap", l);
            }
            hl.sort_by_evalue();
            for l in &hl.hsp_lists {
                print_list(&mut out, id, "sorted", l);
            }
            hl.reverse_sort();
            for l in &hl.hsp_lists {
                print_list(&mut out, id, "rev", l);
            }
            hl.reverse_order();
            for l in &hl.hsp_lists {
                print_list(&mut out, id, "revorder", l);
            }
        } else {
            let mut l = read_list(&mut t);
            let mut l2 = l.clone();
            let cnt = hsp_list_purge_hsps_with_common_endpoints(&mut l);
            writeln!(out, "{} purge cnt={}", id, cnt).unwrap();
            print_list(&mut out, id, "purged", &l);
            hsp_list_sort_by_score(&mut l);
            print_list(&mut out, id, "byscore", &l);
            hsp_list_sort_by_evalue(&mut l2);
            print_list(&mut out, id, "byevalue", &l2);
            hsp_list_reap_by_evalue(&mut l2, 1e-5);
            print_list(&mut out, id, "reaped", &l2);
            trim_hsp_list_by_max_hsps(&mut l2, size as usize);
            print_list(&mut out, id, "trim", &l2);
        }
    }
    let mut bad = 0;
    for (k, (e, g)) in expected.lines().zip(out.lines()).enumerate() {
        if e != g {
            if bad < 20 {
                eprintln!("line {}:\n  C:    {}\n  Rust: {}", k + 1, e, g);
            }
            bad += 1;
        }
    }
    let (ne, ng) = (expected.lines().count(), out.lines().count());
    eprintln!("compared {} lines (C {}, Rust {}), {} mismatches", ne.min(ng), ne, ng, bad);
    assert_eq!(ne, ng);
    assert_eq!(bad, 0);
}
