//! Port of the blastp-relevant parts of blast_hits.c (HSP / HSP-list / hit-list management)
//! and s_Blast_HSPListReapByPrelimEvalue (blast_engine.c).
//!
//! All NCBI `qsort` calls are reproduced with Rust's stable sort: glibc's `qsort` is a stable
//! merge sort for these array sizes, and every comparator here is a total preorder, so the
//! resulting order is identical.

use std::cmp::Ordering;

use crate::gapalign::ScoreMatrix;
use crate::stat::{karlin_s_to_e_simple, spouge_s_to_e, GumbelBlk, KarlinBlk};
use crate::types::{EditOp, Hsp, HspList};

/// NCBIMATH_LN2 (ncbi_math.h).
pub const NCBIMATH_LN2: f64 = std::f64::consts::LN_2;

#[inline]
fn blast_cmp<T: PartialOrd>(a: T, b: T) -> Ordering {
    if a > b {
        Ordering::Greater
    } else if a < b {
        Ordering::Less
    } else {
        Ordering::Equal
    }
}

/// Port of ScoreCompareHSPs (blast_hits.c): decreasing score, increasing subject offset,
/// decreasing subject end, increasing query offset, decreasing query end.
pub fn score_compare_hsps(h1: &Hsp, h2: &Hsp) -> Ordering {
    blast_cmp(h2.score, h1.score)
        .then_with(|| blast_cmp(h1.subject.offset, h2.subject.offset))
        .then_with(|| blast_cmp(h2.subject.end, h1.subject.end))
        .then_with(|| blast_cmp(h1.query.offset, h2.query.offset))
        .then_with(|| blast_cmp(h2.query.end, h1.query.end))
}

/// Port of s_EvalueComp (blast_hits.c): e-values below 1e-180 compare equal.
pub fn evalue_comp(evalue1: f64, evalue2: f64) -> Ordering {
    const EPSILON: f64 = 1.0e-180;
    if evalue1 < EPSILON && evalue2 < EPSILON {
        return Ordering::Equal;
    }
    if evalue1 < evalue2 {
        Ordering::Less
    } else if evalue1 > evalue2 {
        Ordering::Greater
    } else {
        Ordering::Equal
    }
}

/// Port of s_EvalueCompareHSPs (blast_hits.c).
pub fn evalue_compare_hsps(h1: &Hsp, h2: &Hsp) -> Ordering {
    evalue_comp(h1.evalue, h2.evalue).then_with(|| score_compare_hsps(h1, h2))
}

/// Port of s_QueryOffsetCompareHSPs (blast_hits.c).
pub fn query_offset_compare_hsps(h1: &Hsp, h2: &Hsp) -> Ordering {
    h1.context
        .cmp(&h2.context)
        .then(h1.query.offset.cmp(&h2.query.offset))
        .then(h1.subject.offset.cmp(&h2.subject.offset))
        .then(h2.score.cmp(&h1.score))
        .then(h2.query.end.cmp(&h1.query.end))
        .then(h2.subject.end.cmp(&h1.subject.end))
}

/// Port of s_QueryEndCompareHSPs (blast_hits.c).
pub fn query_end_compare_hsps(h1: &Hsp, h2: &Hsp) -> Ordering {
    h1.context
        .cmp(&h2.context)
        .then(h1.query.end.cmp(&h2.query.end))
        .then(h1.subject.end.cmp(&h2.subject.end))
        .then(h2.score.cmp(&h1.score))
        .then(h2.query.offset.cmp(&h1.query.offset))
        .then(h2.subject.offset.cmp(&h1.subject.offset))
}

/// Port of s_EvalueCompareHSPLists (blast_hits.c): empty lists last, then best e-value,
/// then best score (first HSP), then decreasing oid.
pub fn evalue_compare_hsp_lists(h1: &HspList, h2: &HspList) -> Ordering {
    match (h1.hsps.is_empty(), h2.hsps.is_empty()) {
        (true, true) => return Ordering::Equal,
        (true, false) => return Ordering::Greater,
        (false, true) => return Ordering::Less,
        _ => {}
    }
    let r = evalue_comp(h1.best_evalue, h2.best_evalue);
    if r != Ordering::Equal {
        return r;
    }
    let (s1, s2) = (h1.hsps[0].score, h2.hsps[0].score);
    if s1 > s2 {
        return Ordering::Less;
    }
    if s1 < s2 {
        return Ordering::Greater;
    }
    blast_cmp(h2.oid, h1.oid)
}

/// Port of s_EvalueCompareHSPListsRev (blast_hits.c).
pub fn evalue_compare_hsp_lists_rev(h1: &HspList, h2: &HspList) -> Ordering {
    evalue_compare_hsp_lists(h2, h1)
}

/// Port of Blast_HSPListIsSortedByScore (blast_hits.c).
pub fn hsp_list_is_sorted_by_score(hsp_list: &HspList) -> bool {
    hsp_list.hsps.windows(2).all(|w| score_compare_hsps(&w[0], &w[1]) != Ordering::Greater)
}

/// Port of Blast_HSPListSortByScore (blast_hits.c).
pub fn hsp_list_sort_by_score(hsp_list: &mut HspList) {
    if hsp_list.hsps.len() <= 1 {
        return;
    }
    if !hsp_list_is_sorted_by_score(hsp_list) {
        hsp_list.hsps.sort_by(score_compare_hsps);
    }
}

/// Port of Blast_HSPListSortByEvalue (blast_hits.c).
pub fn hsp_list_sort_by_evalue(hsp_list: &mut HspList) {
    if hsp_list.hsps.len() > 1 {
        let sorted = hsp_list.hsps.windows(2).all(|w| evalue_compare_hsps(&w[0], &w[1]) != Ordering::Greater);
        if !sorted {
            hsp_list.hsps.sort_by(evalue_compare_hsps);
        }
    }
}

/// Port of Blast_HSPListSaveHSP (blast_hits.c) for `hsp_max` = INT4_MAX (BlastHspNumMax with
/// the blastp default `hsp_num_max` = 0): the HSP is appended.
pub fn hsp_list_save_hsp(hsp_list: &mut HspList, hsp: Hsp) {
    hsp_list.hsps.push(hsp);
}

/// Port of s_BlastGetBestEvalue (blast_hits.c).
pub fn get_best_evalue(hsp_list: &HspList) -> f64 {
    let mut best = i32::MAX as f64;
    for h in &hsp_list.hsps {
        best = if h.evalue < best { h.evalue } else { best };
    }
    best
}

/// Port of Blast_HSPListGetEvalues (blast_hits.c) for blastp (no RPS, gap_decay_rate 0,
/// scaling_factor 1). `score_to_evalue(score, context)` is BLAST_SpougeStoE (when the gapped
/// Gumbel block is set) or BLAST_KarlinStoE_simple for the HSP's context; `round_down` is
/// `sbp->round_down`.
pub fn hsp_list_get_evalues<F: FnMut(i32, i32) -> f64>(hsp_list: &mut HspList, gapped_calculation: bool, round_down: bool, mut score_to_evalue: F) {
    if hsp_list.hsps.is_empty() {
        return;
    }
    for h in hsp_list.hsps.iter_mut() {
        let mut score = h.score;
        if gapped_calculation && round_down {
            score &= !1;
        }
        h.evalue = score_to_evalue(score, h.context);
    }
    hsp_list.best_evalue = get_best_evalue(hsp_list);
}

/// Port of Blast_HSPListGetBitScores (blast_hits.c). `lambda_log_k(context)` returns
/// (`kbp[context]->Lambda`, `kbp[context]->logK`).
pub fn hsp_list_get_bit_scores<F: Fn(i32) -> (f64, f64)>(hsp_list: &mut HspList, lambda_log_k: F) {
    for h in hsp_list.hsps.iter_mut() {
        let (lambda, log_k) = lambda_log_k(h.context);
        h.bit_score = (h.score as f64 * lambda - log_k) / NCBIMATH_LN2;
    }
}

/// Blast_HSPListGetEvalues for one blastp query context: BLAST_SpougeStoE with
/// (`query_length`, `subject_length`) when `gbp` (`sbp->gbp`) is set, otherwise
/// BLAST_KarlinStoE_simple with `eff_searchsp`.
pub fn hsp_list_get_evalues_kbp(
    hsp_list: &mut HspList,
    kbp: &KarlinBlk,
    gbp: Option<&GumbelBlk>,
    query_length: i32,
    subject_length: i32,
    eff_searchsp: i64,
    round_down: bool,
) {
    hsp_list_get_evalues(hsp_list, true, round_down, |score, _| match gbp {
        Some(g) => spouge_s_to_e(score, kbp, g, query_length, subject_length),
        None => karlin_s_to_e_simple(score, kbp, eff_searchsp),
    });
}

/// Blast_HSPListGetBitScores with one Karlin block for every context.
pub fn hsp_list_get_bit_scores_kbp(hsp_list: &mut HspList, kbp: &KarlinBlk) {
    hsp_list_get_bit_scores(hsp_list, |_| (kbp.lambda, kbp.log_k));
}

/// Port of Blast_HSPListReapByEvalue (blast_hits.c); `cutoff` = `hit_options->expect_value`.
pub fn hsp_list_reap_by_evalue(hsp_list: &mut HspList, cutoff: f64) {
    hsp_list.hsps.retain(|h| h.evalue <= cutoff || h.evalue.is_nan());
}

/// Port of s_Blast_HSPListReapByPrelimEvalue (blast_engine.c); `prelim_evalue` =
/// `hit_params->prelim_evalue`.
pub fn hsp_list_reap_by_prelim_evalue(hsp_list: &mut HspList, prelim_evalue: f64) {
    hsp_list.hsps.retain(|h| h.evalue <= prelim_evalue || h.evalue.is_nan());
}

/// Port of Blast_HSPListReapByRawScore (blast_hits.c).
pub fn hsp_list_reap_by_raw_score(hsp_list: &mut HspList, cutoff_score: i32) {
    hsp_list.hsps.retain(|h| h.score >= cutoff_score);
}

/// Port of Blast_TrimHSPListByMaxHsps (blast_hits.c); `max_hsps_per_subject` 0 = unlimited.
pub fn trim_hsp_list_by_max_hsps(hsp_list: &mut HspList, max_hsps_per_subject: usize) {
    if max_hsps_per_subject == 0 || hsp_list.hsps.len() <= max_hsps_per_subject {
        return;
    }
    hsp_list.hsps.truncate(max_hsps_per_subject);
}

/// Port of Blast_HSPListPurgeHSPsWithCommonEndpoints (blast_hits.c) for protein programs
/// (`purge` is forced TRUE): keeps the first HSP of each group sharing a start, then of each
/// group sharing an end. Leaves the list in s_QueryEndCompareHSPs order and returns the count.
pub fn hsp_list_purge_hsps_with_common_endpoints(hsp_list: &mut HspList) -> usize {
    if hsp_list.hsps.is_empty() {
        return 0;
    }
    let v = &mut hsp_list.hsps;
    v.sort_by(query_offset_compare_hsps);
    v.dedup_by(|b, a| a.context == b.context && a.query.offset == b.query.offset && a.subject.offset == b.subject.offset);
    v.sort_by(query_end_compare_hsps);
    v.dedup_by(|b, a| a.context == b.context && a.query.end == b.query.end && a.subject.end == b.subject.end);
    v.len()
}

/// Port of Blast_HSPCalcLengthAndGaps (blast_hits.c). Returns (length, gaps, gap_opens).
pub fn hsp_calc_length_and_gaps(hsp: &Hsp) -> (i32, i32, i32) {
    let mut length = hsp.query.end - hsp.query.offset;
    let s_length = hsp.subject.end - hsp.subject.offset;
    let mut gap_opens = 0;
    let mut gaps = 0;
    if let Some(esp) = &hsp.gap_info {
        for &(op, num) in &esp.ops {
            if op == EditOp::Del {
                length += num;
                gaps += num;
                gap_opens += 1;
            } else if op == EditOp::Ins {
                gap_opens += 1;
                gaps += num;
            }
        }
    } else if s_length > length {
        length = s_length;
    }
    (length, gaps, gap_opens)
}

/// Port of s_Blast_HSPGetNumIdentitiesAndPositives (blast_hits.c), in-frame. Sets
/// `hsp.num_ident`, and `hsp.num_positives` when `matrix` is given
/// (Blast_HSPGetNumIdentitiesAndPositives) or leaves it untouched otherwise
/// (Blast_HSPGetNumIdentities). Returns the alignment length including gaps.
pub fn hsp_get_num_identities_and_positives(query: &[u8], subject: &[u8], hsp: &mut Hsp, matrix: Option<&ScoreMatrix>) -> Result<i32, String> {
    let q_length = hsp.query.end - hsp.query.offset;
    let s_length = hsp.subject.end - hsp.subject.offset;
    let mut q = hsp.query.offset as usize;
    let mut s = hsp.subject.offset as usize;
    let mut num_ident = 0;
    let mut num_pos = 0;
    let mut align_length = 0;
    let count = |q: usize, s: usize, num_ident: &mut i32, num_pos: &mut i32| {
        if query[q] == subject[s] {
            *num_ident += 1;
        } else if let Some(m) = matrix {
            if m[query[q] as usize][subject[s] as usize] > 0 {
                *num_pos += 1;
            }
        }
    };
    match &hsp.gap_info {
        None => {
            if q_length != s_length {
                return Err(format!("ungapped HSP with query length {} != subject length {}", q_length, s_length));
            }
            align_length = q_length;
            for _ in 0..align_length {
                count(q, s, &mut num_ident, &mut num_pos);
                q += 1;
                s += 1;
            }
        }
        Some(esp) => {
            for &(op, num) in &esp.ops {
                align_length += num;
                match op {
                    EditOp::Sub => {
                        for _ in 0..num {
                            count(q, s, &mut num_ident, &mut num_pos);
                            q += 1;
                            s += 1;
                        }
                    }
                    EditOp::Del => s += num as usize,
                    EditOp::Ins => q += num as usize,
                }
            }
        }
    }
    hsp.num_ident = num_ident;
    if matrix.is_some() {
        hsp.num_positives = num_pos + num_ident;
    }
    Ok(align_length)
}

/// Port of Blast_HSPTestIdentityAndLength (blast_hits.c): computes `num_ident` and returns
/// TRUE if the HSP fails `percent_identity` / `min_hit_length` and should be deleted.
pub fn hsp_test_identity_and_length(query: &[u8], subject: &[u8], hsp: &mut Hsp, percent_identity: f64, min_hit_length: i32) -> bool {
    let align_length = hsp_get_num_identities_and_positives(query, subject, hsp, None).expect("Blast_HSPGetNumIdentities failed");
    hsp_test(hsp, percent_identity, min_hit_length, align_length)
}

/// Port of s_HSPTest / Blast_HSPTest (blast_hits.c).
pub fn hsp_test(hsp: &Hsp, percent_identity: f64, min_hit_length: i32, align_length: i32) -> bool {
    (hsp.num_ident as f64 * 100.0) < (align_length as f64 * percent_identity) || align_length < min_hit_length
}

/// Port of s_Heapify (blast_hits.c) on a slice; `base`, `lim`, `last` are element indices.
fn heapify<T, F: Fn(&T, &T) -> Ordering>(arr: &mut [T], mut base: usize, lim: usize, last: usize, compar: &F) {
    let mut left_son = 2 * base + 1;
    while base <= lim {
        let large_son = if left_son == last || compar(&arr[left_son], &arr[left_son + 1]) != Ordering::Less {
            left_son
        } else {
            left_son + 1
        };
        if compar(&arr[base], &arr[large_son]) == Ordering::Less {
            arr.swap(base, large_son);
            base = large_son;
            left_son = 2 * base + 1;
        } else {
            break;
        }
    }
}

/// Port of s_CreateHeap (blast_hits.c).
fn create_heap<T, F: Fn(&T, &T) -> Ordering>(arr: &mut [T], compar: &F) {
    let nel = arr.len();
    if nel < 2 {
        return;
    }
    let lim = (nel - 2) / 2;
    let last = nel - 1;
    let mut i = nel / 2;
    while i > 0 {
        heapify(arr, i - 1, lim, last, compar);
        i -= 1;
    }
}

/// BlastHitList: the HSP lists of one query, capped at `hsplist_max` subjects.
#[derive(Clone, Debug)]
pub struct HitList {
    /// `hsplist_max` (prelim_hitlist_size or hitlist_size).
    pub hsplist_max: usize,
    /// `hsplist_array[0..hsplist_count]`.
    pub hsp_lists: Vec<HspList>,
    pub worst_evalue: f64,
    pub low_score: i32,
    pub heapified: bool,
}

impl HitList {
    /// Port of Blast_HitListNew (blast_hits.c).
    pub fn new(hitlist_size: usize) -> HitList {
        HitList { hsplist_max: hitlist_size, hsp_lists: Vec::new(), worst_evalue: 0.0, low_score: i32::MAX, heapified: false }
    }

    /// Port of Blast_HitListUpdate (blast_hits.c). `hsp_list` must be non-empty.
    pub fn update(&mut self, mut hsp_list: HspList) {
        assert!(!hsp_list.hsps.is_empty(), "Blast_HitListUpdate with an empty HSP list");
        hsp_list.best_evalue = get_best_evalue(&hsp_list);
        if self.hsp_lists.len() < self.hsplist_max {
            self.worst_evalue = if hsp_list.best_evalue > self.worst_evalue { hsp_list.best_evalue } else { self.worst_evalue };
            self.low_score = hsp_list.hsps[0].score.min(self.low_score);
            self.hsp_lists.push(hsp_list);
        } else {
            if !self.heapified {
                for l in self.hsp_lists.iter_mut() {
                    hsp_list_sort_by_evalue(l);
                    l.best_evalue = get_best_evalue(l);
                }
                create_heap(&mut self.hsp_lists, &evalue_compare_hsp_lists);
                self.heapified = true;
            }
            hsp_list_sort_by_evalue(&mut hsp_list);
            hsp_list.best_evalue = get_best_evalue(&hsp_list);
            assert!(!self.hsp_lists.is_empty(), "Blast_HitListUpdate on a hit list with hsplist_max = 0");
            if evalue_compare_hsp_lists(&self.hsp_lists[0], &hsp_list) == Ordering::Less {
                return;
            }
            self.insert_in_heap(hsp_list);
        }
    }

    /// Port of s_BlastHitListInsertHSPListInHeap (blast_hits.c).
    fn insert_in_heap(&mut self, hsp_list: HspList) {
        self.hsp_lists[0] = hsp_list;
        let count = self.hsp_lists.len();
        if count >= 2 {
            heapify(&mut self.hsp_lists, 0, count / 2 - 1, count - 1, &evalue_compare_hsp_lists);
        }
        self.worst_evalue = self.hsp_lists[0].best_evalue;
        self.low_score = self.hsp_lists[0].hsps[0].score;
    }

    /// Port of s_BlastHitListPurge (blast_hits.c): truncate at the first empty HSP list.
    pub fn purge(&mut self) {
        let n = self.hsp_lists.iter().position(|l| l.hsps.is_empty()).unwrap_or(self.hsp_lists.len());
        self.hsp_lists.truncate(n);
    }

    /// Port of Blast_HitListPurgeNullHSPLists (blast_hits.c); `None` entries model NULLs.
    pub fn purge_null_hsp_lists(lists: Vec<Option<HspList>>) -> Vec<HspList> {
        lists.into_iter().flatten().collect()
    }

    /// Port of Blast_HitListSortByEvalue (blast_hits.c), also the per-query body of
    /// Blast_HSPResultsSortByEvalue.
    pub fn sort_by_evalue(&mut self) {
        if self.hsp_lists.len() > 1 {
            self.hsp_lists.sort_by(evalue_compare_hsp_lists);
        }
        self.purge();
    }

    /// Per-query body of Blast_HSPResultsReverseSort (blast_hits.c).
    pub fn reverse_sort(&mut self) {
        if self.hsp_lists.len() > 1 {
            self.hsp_lists.sort_by(evalue_compare_hsp_lists_rev);
        }
        self.purge();
    }

    /// Per-query body of Blast_HSPResultsReverseOrder (blast_hits.c).
    pub fn reverse_order(&mut self) {
        if self.hsp_lists.len() > 1 {
            self.hsp_lists.reverse();
        }
    }
}

/// Port of Blast_HSPResultsSortByEvalue (blast_hits.c) over per-query hit lists.
pub fn hsp_results_sort_by_evalue(results: &mut [Option<HitList>]) {
    for h in results.iter_mut().flatten() {
        h.sort_by_evalue();
    }
}

/// Port of Blast_HSPResultsReverseSort (blast_hits.c).
pub fn hsp_results_reverse_sort(results: &mut [Option<HitList>]) {
    for h in results.iter_mut().flatten() {
        h.reverse_sort();
    }
}

/// Port of Blast_HSPResultsReverseOrder (blast_hits.c).
pub fn hsp_results_reverse_order(results: &mut [Option<HitList>]) {
    for h in results.iter_mut().flatten() {
        h.reverse_order();
    }
}
