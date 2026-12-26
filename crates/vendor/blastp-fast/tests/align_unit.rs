//! Hand-checked unit tests for gapalign / itree / hits.

use blastp_fast::alphabet::encode;
use blastp_fast::gapalign::{gapped_alignment_with_traceback, prelim_edit_block_to_gap_edit_script, GapAligner, GapCosts, PrelimEditBlock, ScoreMatrix};
use blastp_fast::hits::{evalue_comp, hsp_calc_length_and_gaps, hsp_get_num_identities_and_positives, hsp_list_purge_hsps_with_common_endpoints, HitList};
use blastp_fast::itree::{IndexMethod, IntervalTree};
use blastp_fast::types::{EditOp, EditScript, Hsp, HspList, Seg};
use std::cmp::Ordering;

fn simple_matrix() -> ScoreMatrix {
    let mut m = [[-4i32; 28]; 28];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 5;
        row[0] = -32768;
    }
    m[0].fill(-32768);
    m
}

fn hsp(score: i32, q: (i32, i32), s: (i32, i32)) -> Hsp {
    Hsp {
        score,
        query: Seg { offset: q.0, end: q.1, gapped_start: q.0 },
        subject: Seg { offset: s.0, end: s.1, gapped_start: s.0 },
        ..Hsp::default()
    }
}

#[test]
fn semi_gapped_identity() {
    let m = simple_matrix();
    let a = encode(b"AAAA");
    let mut al = GapAligner::new();
    let costs = GapCosts { gap_open: 5, gap_extend: 2, x_dropoff: 20 };
    let e = al.semi_gapped_align(&a, &a, false, &m, &costs);
    assert_eq!((e.score, e.a_offset, e.b_offset), (20, 4, 4));
    let e = al.semi_gapped_align(&a, &a, true, &m, &costs);
    assert_eq!((e.score, e.a_offset, e.b_offset), (20, 4, 4));
    let e = al.semi_gapped_align(&[], &a, false, &m, &costs);
    assert_eq!((e.score, e.a_offset, e.b_offset), (0, 0, 0));
}

#[test]
fn traceback_single_gap() {
    let m = simple_matrix();
    let q = encode(b"AAAAAWWWWW");
    let s = encode(b"AAAAAGGWWWWW");
    let mut al = GapAligner::new();
    let costs = GapCosts { gap_open: 5, gap_extend: 2, x_dropoff: 20 };
    let g = gapped_alignment_with_traceback(&mut al, &q, &s, 0, 0, &m, &costs);
    assert_eq!(g.score, 50 - (5 + 2 * 2));
    assert_eq!((g.query_start, g.query_stop, g.subject_start, g.subject_stop), (0, 10, 0, 12));
    assert_eq!(g.edit_script.unwrap().ops, vec![(EditOp::Sub, 5), (EditOp::Del, 2), (EditOp::Sub, 5)]);
}

#[test]
fn edit_block_merge() {
    let mut rev = PrelimEditBlock::new();
    rev.add(EditOp::Sub, 2);
    rev.add(EditOp::Sub, 1);
    rev.add(EditOp::Del, 1);
    rev.add(EditOp::Sub, 2);
    let mut fwd = PrelimEditBlock::new();
    fwd.add(EditOp::Sub, 4);
    fwd.add(EditOp::Ins, 2);
    let e = prelim_edit_block_to_gap_edit_script(&rev, &fwd).unwrap();
    assert_eq!(e.ops, vec![(EditOp::Sub, 3), (EditOp::Del, 1), (EditOp::Sub, 2), (EditOp::Ins, 2), (EditOp::Sub, 4)]);
    let mut fwd = PrelimEditBlock::new();
    fwd.add(EditOp::Ins, 1);
    fwd.add(EditOp::Sub, 4);
    let e = prelim_edit_block_to_gap_edit_script(&rev, &fwd).unwrap();
    assert_eq!(e.ops, vec![(EditOp::Sub, 3), (EditOp::Del, 1), (EditOp::Sub, 6), (EditOp::Ins, 1)]);
    assert!(prelim_edit_block_to_gap_edit_script(&PrelimEditBlock::new(), &PrelimEditBlock::new()).is_none());
}

#[test]
fn interval_tree_containment() {
    let mut t = IntervalTree::new(0, 101, 0, 201);
    t.add_hsp(&hsp(100, (10, 50), (20, 60)), 0, IndexMethod::QueryAndSubject);
    assert!(t.contains_hsp(&hsp(50, (15, 40), (25, 50)), 0, 0));
    assert!(t.contains_hsp(&hsp(100, (10, 50), (20, 60)), 0, 0));
    assert!(!t.contains_hsp(&hsp(101, (15, 40), (25, 50)), 0, 0));
    assert!(!t.contains_hsp(&hsp(50, (5, 40), (25, 50)), 0, 0));
    assert!(!t.contains_hsp(&hsp(50, (15, 40), (25, 70)), 0, 0));
    t.reset();
    assert!(!t.contains_hsp(&hsp(50, (15, 40), (25, 50)), 0, 0));
}

#[test]
fn purge_common_endpoints_keeps_best() {
    let mut l = HspList {
        hsps: vec![hsp(30, (0, 10), (0, 10)), hsp(40, (0, 12), (0, 12)), hsp(35, (5, 12), (5, 12)), hsp(20, (50, 60), (50, 60))],
        ..Default::default()
    };
    let n = hsp_list_purge_hsps_with_common_endpoints(&mut l);
    assert_eq!(n, 2);
    let scores: Vec<i32> = l.hsps.iter().map(|h| h.score).collect();
    assert_eq!(scores, vec![40, 20]);
}

#[test]
fn evalue_comparison_epsilon() {
    assert_eq!(evalue_comp(1e-200, 0.0), Ordering::Equal);
    assert_eq!(evalue_comp(1e-179, 1e-200), Ordering::Greater);
    assert_eq!(evalue_comp(0.1, 0.2), Ordering::Less);
}

#[test]
fn hit_list_evicts_worst() {
    let mut hl = HitList::new(2);
    for (oid, ev, sc) in [(1u32, 1e-5, 50), (2, 1e-3, 40), (3, 1e-10, 60), (4, 1.0, 30)] {
        let mut h = hsp(sc, (0, 10), (0, 10));
        h.evalue = ev;
        hl.update(HspList { oid, hsps: vec![h], ..HspList::default() });
    }
    hl.sort_by_evalue();
    let oids: Vec<u32> = hl.hsp_lists.iter().map(|l| l.oid).collect();
    assert_eq!(oids, vec![3, 1]);
    assert_eq!(hl.low_score, 50);
}

#[test]
fn length_gaps_identities() {
    let q = encode(b"ACDEFGH");
    let s = encode(b"ACWEFKKGH");
    let mut h = hsp(0, (0, 7), (0, 9));
    h.gap_info = Some(EditScript { ops: vec![(EditOp::Sub, 5), (EditOp::Del, 2), (EditOp::Sub, 2)] });
    assert_eq!(hsp_calc_length_and_gaps(&h), (9, 2, 1));
    let len = hsp_get_num_identities_and_positives(&q, &s, &mut h, Some(&simple_matrix())).unwrap();
    assert_eq!((len, h.num_ident, h.num_positives), (9, 6, 6));
}
