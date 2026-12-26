//! Adapter over the alignment / HSP primitives the traceback stage uses (blast_hits.c,
//! blast_gapalign.c, blast_itree.c, owned by `crate::hits`, `crate::gapalign`,
//! `crate::itree`). The traceback code calls other modules through this file only.

use crate::gapalign::{GapAligner, GapCosts, PrelimEditBlock};
use crate::itree::IndexMethod;
use crate::stat::{GumbelBlk, KarlinBlk};
use crate::types::{EditScript, Hsp, HspList};

pub use crate::gapalign::ScoreMatrix;
pub use crate::hits::{evalue_compare_hsp_lists, hsp_test, score_compare_hsps, HitList};

/// Port of Blast_HSPListIsSortedByScore.
pub fn hsps_sorted_by_score(hsps: &[Hsp]) -> bool {
    hsps.windows(2).all(|w| score_compare_hsps(&w[0], &w[1]) != std::cmp::Ordering::Greater)
}

/// Port of Blast_HSPListSortByScore.
pub fn hsp_list_sort_by_score(l: &mut HspList) {
    crate::hits::hsp_list_sort_by_score(l)
}

/// Port of Blast_HSPListPurgeHSPsWithCommonEndpoints (protein, purge = TRUE).
pub fn purge_hsps_with_common_endpoints(l: &mut HspList) -> usize {
    crate::hits::hsp_list_purge_hsps_with_common_endpoints(l)
}

/// Blast_HSPGetNumIdentitiesAndPositives: sets num_ident / num_positives, returns the
/// alignment length.
pub fn num_identities_and_positives(query: &[u8], subject: &[u8], hsp: &mut Hsp, matrix: &ScoreMatrix) -> i32 {
    crate::hits::hsp_get_num_identities_and_positives(query, subject, hsp, Some(matrix))
        .expect("Blast_HSPGetNumIdentitiesAndPositives failed")
}

/// Port of Blast_HSPAdjustSubjectOffset.
pub fn hsp_adjust_subject_offset(hsp: &mut Hsp, start_shift: i32) {
    if start_shift > 0 {
        hsp.subject.offset += start_shift;
        hsp.subject.end += start_shift;
        hsp.subject.gapped_start += start_shift;
    }
}

/// Blast_HSPListGetEvalues for a gapped protein search without sum statistics. `kbp` is
/// `sbp->kbp_gap[context]` as it is at the call (possibly scaled); Spouge's method is used
/// when `gbp` is present, else BLAST_KarlinStoE_simple with `eff_searchsp`.
pub fn hsp_list_get_evalues(
    l: &mut HspList,
    query_length: i32,
    subject_length: i32,
    kbp: &KarlinBlk,
    gbp: Option<&GumbelBlk>,
    eff_searchsp: i64,
) {
    crate::hits::hsp_list_get_evalues(l, true, false, |score, _ctx| match gbp {
        Some(g) => crate::stat::spouge_s_to_e(score, kbp, g, query_length, subject_length),
        None => crate::stat::karlin_s_to_e_simple(score, kbp, eff_searchsp),
    });
}

/// Blast_HSPListGetBitScores (gapped, one context).
pub fn hsp_list_get_bit_scores(l: &mut HspList, kbp: &KarlinBlk) {
    crate::hits::hsp_list_get_bit_scores(l, |_| (kbp.lambda, kbp.log_k));
}

/// Blast_HSPListReapByEvalue.
pub fn hsp_list_reap_by_evalue(l: &mut HspList, expect: f64) {
    crate::hits::hsp_list_reap_by_evalue(l, expect)
}

/// Blast_TrimHSPListByMaxHsps.
pub fn trim_hsp_list_by_max_hsps(l: &mut HspList, max_hsps: usize) {
    crate::hits::trim_hsp_list_by_max_hsps(l, max_hsps)
}

/// Result of BLAST_GappedAlignmentWithTraceback (the BlastGapAlignStruct fields it sets).
#[derive(Clone, Debug, Default)]
pub struct GapAlignResult {
    pub score: i32,
    pub query_start: i32,
    pub query_stop: i32,
    pub subject_start: i32,
    pub subject_stop: i32,
    pub edit_script: Option<EditScript>,
}

/// BlastGapAlignStruct / BlastScoringParameters values used by a traceback alignment.
#[derive(Clone, Copy)]
pub struct GapParams<'a> {
    pub matrix: &'a ScoreMatrix,
    pub gap_open: i32,
    pub gap_extend: i32,
    pub x_dropoff: i32,
}

impl GapParams<'_> {
    fn costs(&self) -> GapCosts {
        GapCosts { gap_open: self.gap_open, gap_extend: self.gap_extend, x_dropoff: self.x_dropoff }
    }
}

/// BLAST_GappedAlignmentWithTraceback (blast_gapalign.c), protein, in-frame.
pub fn gapped_alignment_with_traceback(
    aligner: &mut GapAligner,
    p: &GapParams,
    query: &[u8],
    subject: &[u8],
    q_start: i32,
    s_start: i32,
) -> GapAlignResult {
    let g = crate::gapalign::gapped_alignment_with_traceback(aligner, query, subject, q_start, s_start, p.matrix, &p.costs());
    GapAlignResult {
        score: g.score,
        query_start: g.query_start,
        query_stop: g.query_stop,
        subject_start: g.subject_start,
        subject_stop: g.subject_stop,
        edit_script: g.edit_script,
    }
}

/// ALIGN_EX forward as s_SWFindFinalEndsUsingXdrop calls it (reversed = FALSE,
/// reverse_sequence = FALSE): `query`/`subject` hold the letters to align (NCBI `A+1..A+M`).
/// Ops are appended to `fwd`. Returns (score, query extent, subject extent).
pub fn align_ex_forward(
    aligner: &mut GapAligner,
    p: &GapParams,
    query: &[u8],
    subject: &[u8],
    fwd: &mut PrelimEditBlock,
) -> (i32, i32, i32) {
    let e = aligner.align_ex(query, subject, false, p.matrix, &p.costs(), fwd);
    (e.score, e.a_offset, e.b_offset)
}

/// Blast_PrelimEditBlockToGapEditScript.
pub fn prelim_edit_block_to_gap_edit_script(rev: &PrelimEditBlock, fwd: &PrelimEditBlock) -> Option<EditScript> {
    crate::gapalign::prelim_edit_block_to_gap_edit_script(rev, fwd)
}

/// BlastGetOffsetsForGappedAlignment (non position-based).
pub fn get_offsets_for_gapped_alignment(query: &[u8], subject: &[u8], matrix: &ScoreMatrix, hsp: &Hsp) -> Option<(i32, i32)> {
    crate::gapalign::get_offsets_for_gapped_alignment(query, subject, matrix, hsp)
}

/// AdjustSubjectRange: returns (subject_offset, subject_length, start_shift).
pub fn adjust_subject_range(subject_offset: i32, subject_length: i32, query_offset: i32, query_length: i32) -> (i32, i32, i32) {
    crate::gapalign::adjust_subject_range(subject_offset, subject_length, query_offset, query_length)
}

/// BlastIntervalTree for one protein context (query_start 0, eQueryAndSubject).
pub struct IntervalTree(crate::itree::IntervalTree);

impl IntervalTree {
    /// Blast_IntervalTreeInit(0, q_end, 0, s_end).
    pub fn new(q_end: i32, s_end: i32) -> IntervalTree {
        IntervalTree(crate::itree::IntervalTree::new(0, q_end, 0, s_end))
    }

    /// Blast_IntervalTreeReset.
    pub fn reset(&mut self) {
        self.0.reset()
    }

    /// BlastIntervalTreeContainsHSP.
    pub fn contains_hsp(&self, hsp: &Hsp, min_diag_separation: i32) -> bool {
        self.0.contains_hsp(hsp, 0, min_diag_separation)
    }

    /// BlastIntervalTreeAddHSP(..., eQueryAndSubject).
    pub fn add_hsp(&mut self, hsp: &Hsp) {
        self.0.add_hsp(hsp, 0, IndexMethod::QueryAndSubject)
    }
}
