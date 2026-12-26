//! Port of redo_alignment.c: the generic framework that recomputes all alignments of one
//! query/subject pair with a compositionally adjusted matrix (x-drop or Smith-Waterman).
//!
//! C singly linked lists of `BlastCompo_Alignment` become `Vec`s in list order (element 0
//! is the list head). The callback table `Blast_RedoAlignCallbacks` becomes the
//! [`RedoAlignCallbacks`] trait; `void *context` fields become the trait's associated types.

use super::compo_heap::BlastCompoHeap;
use super::composition_adjustment::{
    blast_adjust_scores, blast_get_composition_range, blast_read_aa_composition,
    BlastAminoAcidComposition, BlastCompositionWorkspace, BlastMatrixInfo,
};
use super::smith_waterman::{
    blast_smith_waterman_find_start, blast_smith_waterman_score_only, BlastForbiddenRanges,
};
use super::{ECompoAdjustModes, EMatrixAdjustRule, ScoreRow};

/// LOCAL_LN2
const LOCAL_LN2: f64 = std::f64::consts::LN_2;
const EVALUE_STRETCH: i32 = 5;
const KAPPA_BIT_TOL: f64 = 2.0;
const K_WINDOW_BORDER: i32 = 200;
/// kReMatrixAdjustmentPseudocounts
pub const K_RE_MATRIX_ADJUSTMENT_PSEUDOCOUNTS: i32 = 20;
const MINIMUM_LENGTH_NEAR_IDENTICAL: i32 = 50;

#[inline]
fn cmp(a: i32, b: i32) -> i32 {
    if a > b {
        1
    } else if a < b {
        -1
    } else {
        0
    }
}

/// KAPPA_CONTAINED_IN_HSP(a,b,c,d,e,f)
#[inline]
fn kappa_contained_in_hsp(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> bool {
    (a <= c && b >= c) && (d <= f && e >= f)
}

#[inline]
fn kappa_sign(a: i32) -> i32 {
    if a > 0 {
        1
    } else if a < 0 {
        -1
    } else {
        0
    }
}

/// BlastCompo_Alignment: one alignment of the query to the current subject.
#[derive(Clone, Debug)]
pub struct BlastCompoAlignment<C> {
    pub score: i32,
    pub matrix_adjust_rule: EMatrixAdjustRule,
    /// queryIndex: index of the query (context) in a concatenated query.
    pub query_index: i32,
    pub query_start: i32,
    /// queryEnd: one past the end.
    pub query_end: i32,
    pub match_start: i32,
    /// matchEnd: one past the end.
    pub match_end: i32,
    pub frame: i32,
    /// context: traceback / originating HSP (caller-defined).
    pub context: C,
}

/// BlastCompo_GappingParams (the `void *context` lives in the callbacks object).
#[derive(Clone, Copy, Debug, Default)]
pub struct BlastCompoGappingParams {
    pub gap_open: i32,
    pub gap_extend: i32,
    pub decline_align: i32,
    pub x_dropoff: i32,
}

/// BlastCompo_SequenceRange.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlastCompoSequenceRange {
    pub begin: i32,
    pub end: i32,
    pub context: i32,
}

/// BlastCompo_MatchingSequence (the `local_data` lives in the callbacks object).
#[derive(Clone, Copy, Debug, Default)]
pub struct BlastCompoMatchingSequence {
    pub length: i32,
    /// index of the sequence in the database (-1 for bl2seq subjects).
    pub index: i32,
}

/// BlastCompo_QueryInfo.
#[derive(Clone, Debug, Default)]
pub struct BlastCompoQueryInfo {
    /// origin of the query in a concatenated query.
    pub origin: i32,
    /// seq: the query residues (length = query length).
    pub seq: Vec<u8>,
    pub composition: BlastAminoAcidComposition,
    pub eff_search_space: f64,
    /// words: 8-mer hashes of the query (s_CreateWordArray in blast_kappa.c).
    pub words: Vec<u64>,
}

/// Blast_RedoAlignCallbacks.
pub trait RedoAlignCallbacks {
    /// Context of incoming alignments (blast_kappa.c: the preliminary BlastHSP).
    type InCtx;
    /// Context of redone alignments (blast_kappa.c: the GapEditScript).
    type OutCtx;
    /// Sequence data handed out by `get_range` (BlastCompo_SequenceData). `as_ref()` must
    /// return exactly the `length` residues of the range.
    type Seq: AsRef<[u8]>;

    /// calc_lambda_type: Lambda from score probabilities (`probs[0]` is for `min_score`).
    fn calc_lambda(&self, probs: &[f64], min_score: i32, max_score: i32, lambda0: f64) -> f64;

    /// get_range_type: obtain `(subject_data, query_data)` for a window. `align` is the first
    /// alignment of the window. Err(status) aborts the redo.
    #[allow(clippy::too_many_arguments)]
    fn get_range(
        &mut self,
        sequence: &BlastCompoMatchingSequence,
        s_range: &BlastCompoSequenceRange,
        orig_query: &[u8],
        q_range: &BlastCompoSequenceRange,
        query_words: &[u64],
        align: &BlastCompoAlignment<Self::InCtx>,
        should_test_identical: bool,
        compo_adjust_mode: ECompoAdjustModes,
        is_smith_waterman: bool,
        subject_maybe_biased: Option<&mut bool>,
    ) -> Result<(Self::Seq, Self::Seq), i32>;

    /// redo_one_alignment_type: x-drop traceback in both directions from the start point of
    /// `in_align`, scored with `matrix` (the adjusted matrix).
    #[allow(clippy::too_many_arguments)]
    fn redo_one_alignment(
        &mut self,
        in_align: &BlastCompoAlignment<Self::InCtx>,
        matrix_adjust_rule: EMatrixAdjustRule,
        query_data: &Self::Seq,
        query_range: &BlastCompoSequenceRange,
        ccat_query_length: i32,
        subject_data: &Self::Seq,
        subject_range: &BlastCompoSequenceRange,
        full_subject_length: i32,
        gapping_params: &BlastCompoGappingParams,
        matrix: &[ScoreRow],
    ) -> Option<BlastCompoAlignment<Self::OutCtx>>;

    /// new_xdrop_align_type: forward x-drop traceback from a Smith-Waterman start point;
    /// updates `*query_end` / `*match_end` to the x-drop end points.
    #[allow(clippy::too_many_arguments)]
    fn new_xdrop_align(
        &mut self,
        query_end: &mut i32,
        match_end: &mut i32,
        query_start: i32,
        match_start: i32,
        score: i32,
        query: &Self::Seq,
        query_range: &BlastCompoSequenceRange,
        ccat_query_length: i32,
        subject: &Self::Seq,
        subject_range: &BlastCompoSequenceRange,
        full_subject_length: i32,
        gapping_params: &BlastCompoGappingParams,
        matrix_adjust_rule: EMatrixAdjustRule,
        matrix: &[ScoreRow],
    ) -> Result<BlastCompoAlignment<Self::OutCtx>, i32>;
}

/// Blast_RedoAlignParams.
#[derive(Clone, Debug)]
pub struct BlastRedoAlignParams {
    pub matrix_info: BlastMatrixInfo,
    pub gapping_params: BlastCompoGappingParams,
    pub compo_adjust_mode: ECompoAdjustModes,
    pub position_based: bool,
    /// RE_pseudocounts
    pub re_pseudocounts: i32,
    pub subject_is_translated: bool,
    pub query_is_translated: bool,
    pub ccat_query_length: i32,
    pub cutoff_s: i32,
    pub cutoff_e: f64,
    pub do_link_hsps: bool,
    pub near_identical_cutoff: f64,
}

impl BlastRedoAlignParams {
    /// Port of Blast_RedoAlignParamsNew (redo_alignment.c).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        matrix_info: BlastMatrixInfo,
        gapping_params: BlastCompoGappingParams,
        compo_adjust_mode: ECompoAdjustModes,
        position_based: bool,
        query_is_translated: bool,
        subject_is_translated: bool,
        ccat_query_length: i32,
        cutoff_s: i32,
        cutoff_e: f64,
        do_link_hsps: bool,
        near_identical_cutoff: f64,
    ) -> BlastRedoAlignParams {
        BlastRedoAlignParams {
            matrix_info,
            gapping_params,
            compo_adjust_mode,
            position_based,
            re_pseudocounts: K_RE_MATRIX_ADJUSTMENT_PSEUDOCOUNTS,
            subject_is_translated,
            query_is_translated,
            ccat_query_length,
            cutoff_s,
            cutoff_e,
            do_link_hsps,
            near_identical_cutoff,
        }
    }
}

/// Port of s_AlignmentCmp (redo_alignment.c).
fn s_alignment_cmp<A, B>(a: &BlastCompoAlignment<A>, b: &BlastCompoAlignment<B>) -> i32 {
    let mut result = cmp(b.score, a.score);
    if result == 0 {
        result = cmp(a.match_start, b.match_start);
    }
    if result == 0 {
        result = cmp(b.match_end, a.match_end);
    }
    if result == 0 {
        result = cmp(a.query_start, b.query_start);
    }
    if result == 0 {
        result = cmp(b.query_end, a.query_end);
    }
    result
}

/// Port of s_DistinctAlignmentsSort (redo_alignment.c): the same top-down merge sort
/// (ties take the right-hand element first), on indices into `aligns`.
fn s_distinct_alignments_sort<C>(list: &mut Vec<usize>, aligns: &[BlastCompoAlignment<C>]) {
    let hspcnt = list.len();
    if hspcnt > 1 {
        let leftcnt = hspcnt / 2;
        let mut rightlist = list.split_off(leftcnt);
        let mut leftlist = std::mem::take(list);
        if leftlist.len() > 1 {
            s_distinct_alignments_sort(&mut leftlist, aligns);
        }
        if rightlist.len() > 1 {
            s_distinct_alignments_sort(&mut rightlist, aligns);
        }
        let (mut l, mut r) = (0usize, 0usize);
        let mut out = Vec::with_capacity(hspcnt);
        while l < leftlist.len() || r < rightlist.len() {
            if l == leftlist.len() {
                out.extend_from_slice(&rightlist[r..]);
                r = rightlist.len();
            } else if r == rightlist.len() {
                out.extend_from_slice(&leftlist[l..]);
                l = leftlist.len();
            } else if s_alignment_cmp(&aligns[leftlist[l]], &aligns[rightlist[r]]) < 0 {
                out.push(leftlist[l]);
                l += 1;
            } else {
                out.push(rightlist[r]);
                r += 1;
            }
        }
        *list = out;
    }
}

/// Port of s_IsSameEndPoint (redo_alignment.c).
fn s_is_same_end_point<C>(
    new_align: &BlastCompoAlignment<C>,
    align: &BlastCompoAlignment<C>,
) -> bool {
    (align.query_start == new_align.query_start && align.match_start == new_align.match_start)
        || (align.query_end == new_align.query_end && align.match_end == new_align.match_end)
}

/// Port of s_IsSimilarEndPoint (redo_alignment.c).
fn s_is_similar_end_point<C>(
    new_align: &BlastCompoAlignment<C>,
    align: &BlastCompoAlignment<C>,
) -> bool {
    let start_contained = kappa_contained_in_hsp(
        align.query_start,
        align.query_end,
        new_align.query_start,
        align.match_start,
        align.match_end,
        new_align.match_start,
    );
    let end_contained = kappa_contained_in_hsp(
        align.query_start,
        align.query_end,
        new_align.query_end,
        align.match_start,
        align.match_end,
        new_align.match_end,
    );
    (start_contained
        && (new_align.query_start - new_align.match_start == align.query_start - align.match_start))
        || (end_contained
            && (new_align.query_end - new_align.match_end == align.query_end - align.match_end))
}

/// Spatial + endpoint index accelerating `s_is_contained` and `s_with_distinct_ends` from
/// O(N^2) to O(N) on dense low-complexity matches while keeping exact NCBI semantics.
struct AlignAccel {
    alive: Vec<bool>,
    q_bins: Vec<Vec<usize>>,
    start_map: std::collections::HashMap<(i32, i32, i32), usize>,
    end_map: std::collections::HashMap<(i32, i32, i32), usize>,
    active: bool,
}

impl AlignAccel {
    fn new() -> Self {
        AlignAccel {
            alive: Vec::new(),
            q_bins: Vec::new(),
            start_map: std::collections::HashMap::new(),
            end_map: std::collections::HashMap::new(),
            active: false,
        }
    }

    fn ensure_bin(&mut self, bin: usize) {
        if bin >= self.q_bins.len() {
            self.q_bins.resize(bin + 1, Vec::new());
        }
    }

    fn register<C>(&mut self, idx: usize, a: &BlastCompoAlignment<C>) {
        self.start_map.insert((a.frame, a.query_start, a.match_start), idx);
        self.end_map.insert((a.frame, a.query_end, a.match_end), idx);
        let b0 = (a.query_start.max(0) as usize) >> 7;
        let b1 = (a.query_end.max(0) as usize) >> 7;
        self.ensure_bin(b1);
        for b in b0..=b1 {
            self.q_bins[b].push(idx);
        }
    }

    fn activate<C>(&mut self, aligns: &[BlastCompoAlignment<C>]) {
        self.active = true;
        self.alive.clear();
        self.alive.resize(aligns.len(), true);
        self.q_bins.clear();
        self.start_map.clear();
        self.end_map.clear();
        self.start_map.reserve(aligns.len() * 2);
        self.end_map.reserve(aligns.len() * 2);
        for (idx, a) in aligns.iter().enumerate() {
            self.register(idx, a);
        }
    }

    fn kill<C>(&mut self, idx: usize, a: &BlastCompoAlignment<C>) {
        if self.alive[idx] {
            self.alive[idx] = false;
            let sk = (a.frame, a.query_start, a.match_start);
            if self.start_map.get(&sk) == Some(&idx) {
                self.start_map.remove(&sk);
            }
            let ek = (a.frame, a.query_end, a.match_end);
            if self.end_map.get(&ek) == Some(&idx) {
                self.end_map.remove(&ek);
            }
        }
    }

    fn is_contained<A, B>(
        &self,
        in_align: &BlastCompoAlignment<A>,
        alignments: &[BlastCompoAlignment<B>],
        lambda: f64,
    ) -> bool {
        if !self.active {
            return s_is_contained(in_align, alignments, lambda);
        }
        let b = (in_align.query_start.max(0) as usize) >> 7;
        let Some(bucket) = self.q_bins.get(b) else {
            return false;
        };
        let score = in_align.score as f64;
        let score_thresh = score + KAPPA_BIT_TOL * LOCAL_LN2 / lambda;
        let in_sign = kappa_sign(in_align.frame);
        for &idx in bucket {
            if !self.alive[idx] {
                continue;
            }
            let align = &alignments[idx];
            if in_sign == kappa_sign(align.frame)
                && kappa_contained_in_hsp(
                    align.query_start,
                    align.query_end,
                    in_align.query_start,
                    align.match_start,
                    align.match_end,
                    in_align.match_start,
                )
                && kappa_contained_in_hsp(
                    align.query_start,
                    align.query_end,
                    in_align.query_end,
                    align.match_start,
                    align.match_end,
                    in_align.match_end,
                )
                && score_thresh <= align.score as f64
            {
                return true;
            }
        }
        false
    }

    fn with_distinct_ends<C>(
        &mut self,
        new_align: BlastCompoAlignment<C>,
        old_alignments: &mut Vec<BlastCompoAlignment<C>>,
        is_same_adjustment: bool,
    ) {
        if !self.active {
            if old_alignments.len() < 64 {
                s_with_distinct_ends(new_align, old_alignments, is_same_adjustment);
                return;
            }
            self.activate(old_alignments);
        }
        let sk = (new_align.frame, new_align.query_start, new_align.match_start);
        let ek = (new_align.frame, new_align.query_end, new_align.match_end);
        if is_same_adjustment {
            if let Some(&idx) = self.start_map.get(&sk) {
                if self.alive[idx] && new_align.score <= old_alignments[idx].score {
                    return;
                }
            }
            if let Some(&idx) = self.end_map.get(&ek) {
                if self.alive[idx] && new_align.score <= old_alignments[idx].score {
                    return;
                }
            }
        } else {
            let bs = (new_align.query_start.max(0) as usize) >> 7;
            if let Some(bucket) = self.q_bins.get(bs) {
                for &idx in bucket {
                    if !self.alive[idx] {
                        continue;
                    }
                    let align = &old_alignments[idx];
                    if align.frame == new_align.frame
                        && s_is_similar_end_point(&new_align, align)
                        && new_align.score <= align.score
                    {
                        return;
                    }
                }
            }
            let be = (new_align.query_end.max(0) as usize) >> 7;
            if be != bs {
                if let Some(bucket) = self.q_bins.get(be) {
                    for &idx in bucket {
                        if !self.alive[idx] {
                            continue;
                        }
                        let align = &old_alignments[idx];
                        if align.frame == new_align.frame
                            && s_is_similar_end_point(&new_align, align)
                            && new_align.score <= align.score
                        {
                            return;
                        }
                    }
                }
            }
        }
        if let Some(&idx) = self.start_map.get(&sk) {
            self.kill(idx, &old_alignments[idx]);
        }
        if let Some(&idx) = self.end_map.get(&ek) {
            self.kill(idx, &old_alignments[idx]);
        }
        let new_idx = old_alignments.len();
        self.register(new_idx, &new_align);
        self.alive.push(true);
        old_alignments.push(new_align);
    }

    fn compact<C>(&self, aligns: &mut Vec<BlastCompoAlignment<C>>) {
        if !self.active {
            return;
        }
        let mut i = 0usize;
        aligns.retain(|_| {
            let keep = self.alive[i];
            i += 1;
            keep
        });
    }
}

/// Port of s_WithDistinctEnds (redo_alignment.c): conditionally add `new_align`
/// to `old_alignments`, dropping old alignments that share an end point with it.
fn s_with_distinct_ends<C>(
    new_align: BlastCompoAlignment<C>,
    old_alignments: &mut Vec<BlastCompoAlignment<C>>,
    is_same_adjustment: bool,
) {
    let mut include_new_align = true;
    for align in old_alignments.iter() {
        if align.frame == new_align.frame
            && ((is_same_adjustment && s_is_same_end_point(&new_align, align))
                || (!is_same_adjustment && s_is_similar_end_point(&new_align, align)))
            && new_align.score <= align.score
        {
            include_new_align = false;
            break;
        }
    }
    if include_new_align {
        let frame = new_align.frame;
        let (qs, ms, qe, me) = (
            new_align.query_start,
            new_align.match_start,
            new_align.query_end,
            new_align.match_end,
        );
        old_alignments.retain(|align| {
            !(align.frame == frame
                && ((align.query_start == qs && align.match_start == ms)
                    || (align.query_end == qe && align.match_end == me)))
        });
        old_alignments.push(new_align);
    }
}

/// s_WindowInfo: a window of the subject (and query) holding alignments (indices into the
/// incoming alignment list, in window-list order).
#[derive(Clone, Debug)]
struct WindowInfo {
    query_range: BlastCompoSequenceRange,
    subject_range: BlastCompoSequenceRange,
    align: Vec<usize>,
    hspcnt: i32,
}

/// Port of s_WindowInfoNew (redo_alignment.c).
fn s_window_info_new(
    begin: i32,
    end: i32,
    context: i32,
    query_origin: i32,
    query_length: i32,
    query_index: i32,
    align: Vec<usize>,
) -> WindowInfo {
    let hspcnt = align.len() as i32;
    WindowInfo {
        subject_range: BlastCompoSequenceRange {
            begin,
            end,
            context,
        },
        query_range: BlastCompoSequenceRange {
            begin: query_origin,
            end: query_origin + query_length,
            context: query_index,
        },
        align,
        hspcnt,
    }
}

/// Port of s_LocationCompareWindows (redo_alignment.c).
fn s_location_compare_windows(w1: &WindowInfo, w2: &WindowInfo) -> std::cmp::Ordering {
    let (sr1, sr2, qr1, qr2) = (
        &w1.subject_range,
        &w2.subject_range,
        &w1.query_range,
        &w2.query_range,
    );
    let mut result = cmp(qr1.context, qr2.context);
    if result == 0 {
        result = cmp(sr1.context, sr2.context);
    }
    if result == 0 {
        result = cmp(sr1.begin, sr2.begin);
    }
    if result == 0 {
        result = cmp(sr1.end, sr2.end);
    }
    if result == 0 {
        result = cmp(qr1.begin, qr2.begin);
    }
    if result == 0 {
        result = cmp(qr1.end, qr2.end);
    }
    result.cmp(&0)
}

/// Port of s_SubjectCompareWindows (redo_alignment.c).
fn s_subject_compare_windows(w1: &WindowInfo, w2: &WindowInfo) -> std::cmp::Ordering {
    let (sr1, sr2, qr1, qr2) = (
        &w1.subject_range,
        &w2.subject_range,
        &w1.query_range,
        &w2.query_range,
    );
    let mut result = cmp(sr1.begin, sr2.begin);
    if result == 0 {
        result = cmp(sr1.end, sr2.end);
    }
    if result == 0 {
        result = cmp(sr1.context, sr2.context);
    }
    if result == 0 {
        result = cmp(qr1.begin, qr2.begin);
    }
    if result == 0 {
        result = cmp(qr1.end, qr2.end);
    }
    if result == 0 {
        result = cmp(qr1.context, qr2.context);
    }
    result.cmp(&0)
}

/// Port of s_GetTranslatedLength (redo_alignment.c).
fn s_get_translated_length(length: i32, frame: i32, is_pos_based: bool) -> i32 {
    if is_pos_based {
        let f = if frame < 0 {
            frame.abs() + 2
        } else {
            frame - 1
        };
        let nucl_length = (length - 5) / 2 + 2;
        return (nucl_length - f % 3) / 3;
    }
    (length - frame.abs() + 1) / 3
}

/// Port of s_WindowsFromTranslatedAligns (redo_alignment.c).
#[allow(clippy::too_many_arguments)]
fn s_windows_from_translated_aligns<C>(
    alignments: &[BlastCompoAlignment<C>],
    query_info: &[BlastCompoQueryInfo],
    border: i32,
    sequence_length: i32,
    subject_is_translated: bool,
    is_pos_based: bool,
) -> Vec<WindowInfo> {
    let hspcnt = alignments.len();
    let mut windows: Vec<WindowInfo> = Vec::with_capacity(hspcnt);
    for (k, align) in alignments.iter().enumerate() {
        let frame = align.frame;
        let query_index = align.query_index;
        let query_length = query_info[query_index as usize].seq.len() as i32;
        let translated_length = s_get_translated_length(sequence_length, frame, is_pos_based);
        if subject_is_translated {
            let begin = 0.max(align.match_start - border);
            let end = translated_length.min(align.match_end + border);
            windows.push(s_window_info_new(
                begin,
                end,
                frame,
                0,
                query_length,
                query_index,
                vec![k],
            ));
        } else {
            let begin = 0.max(align.query_start - border);
            let end = query_length.min(align.query_end + border);
            windows.push(s_window_info_new(
                begin,
                end,
                query_index,
                0,
                sequence_length,
                0,
                vec![k],
            ));
        }
    }
    windows.sort_by(s_location_compare_windows);
    let mut slots: Vec<Option<WindowInfo>> = windows.into_iter().map(Some).collect();
    let mut joined: Vec<WindowInfo> = Vec::with_capacity(hspcnt);
    for k in 0..hspcnt {
        let window = slots[k].take().expect("window present");
        let join = match slots.get(k + 1) {
            Some(Some(next)) => {
                window.subject_range.context == next.subject_range.context
                    && window.query_range.context == next.query_range.context
                    && window.subject_range.end >= next.subject_range.begin
            }
            _ => false,
        };
        if join {
            let next = slots[k + 1].as_mut().expect("next window");
            assert!(next.subject_range.context == window.subject_range.context);
            next.subject_range.begin = next.subject_range.begin.min(window.subject_range.begin);
            next.subject_range.end = next.subject_range.end.max(window.subject_range.end);
            next.hspcnt += window.hspcnt;
            next.align.extend_from_slice(&window.align);
        } else {
            joined.push(window);
        }
    }
    if !subject_is_translated {
        for w in joined.iter_mut() {
            std::mem::swap(&mut w.subject_range, &mut w.query_range);
        }
    }
    for w in joined.iter_mut() {
        s_distinct_alignments_sort(&mut w.align, alignments);
    }
    joined
}

/// Port of s_WindowsFromProteinAligns (redo_alignment.c).
fn s_windows_from_protein_aligns<C>(
    alignments: &[BlastCompoAlignment<C>],
    query_info: &[BlastCompoQueryInfo],
    num_queries: usize,
    sequence_length: i32,
) -> Vec<WindowInfo> {
    let mut windows: Vec<Option<WindowInfo>> = vec![None; num_queries];
    for (k, align) in alignments.iter().enumerate() {
        let query_index = align.query_index as usize;
        let query_length = query_info[query_index].seq.len() as i32;
        let w = windows[query_index].get_or_insert_with(|| {
            s_window_info_new(
                0,
                sequence_length,
                0,
                0,
                query_length,
                query_index as i32,
                Vec::new(),
            )
        });
        w.align.push(k);
        w.hspcnt += 1;
    }
    let mut out: Vec<WindowInfo> = windows.into_iter().flatten().collect();
    out.sort_by(s_subject_compare_windows);
    out
}

/// Port of s_WindowsFromAligns (redo_alignment.c).
#[allow(clippy::too_many_arguments)]
fn s_windows_from_aligns<C>(
    alignments: &[BlastCompoAlignment<C>],
    query_info: &[BlastCompoQueryInfo],
    num_queries: usize,
    border: i32,
    sequence_length: i32,
    query_is_translated: bool,
    subject_is_translated: bool,
    is_pos_based: bool,
) -> Vec<WindowInfo> {
    if subject_is_translated || query_is_translated {
        s_windows_from_translated_aligns(
            alignments,
            query_info,
            border,
            sequence_length,
            subject_is_translated,
            is_pos_based,
        )
    } else {
        s_windows_from_protein_aligns(alignments, query_info, num_queries, sequence_length)
    }
}

/// Port of s_GetComposition (redo_alignment.c).
fn s_get_composition<C>(
    alphsize: usize,
    seq: &[u8],
    range: &BlastCompoSequenceRange,
    align: &BlastCompoAlignment<C>,
    query_is_translated: bool,
    subject_is_translated: bool,
) -> BlastAminoAcidComposition {
    let length = range.end - range.begin;
    let (left, right) = if query_is_translated || subject_is_translated {
        let start = (if query_is_translated {
            align.query_start
        } else {
            align.match_start
        }) - range.begin;
        let end = (if query_is_translated {
            align.query_end
        } else {
            align.match_end
        }) - range.begin;
        blast_get_composition_range(seq, length, start, end)
    } else {
        (0, length)
    };
    blast_read_aa_composition(alphsize, &seq[left as usize..right as usize])
}

/// Port of s_EvalueFromScore (redo_alignment.c).
fn s_evalue_from_score(score: i32, lambda: f64, log_k: f64, searchsp: f64) -> f64 {
    searchsp * (-(lambda * score as f64) + log_k).exp()
}

/// Port of s_IsContained (redo_alignment.c).
fn s_is_contained<A, B>(
    in_align: &BlastCompoAlignment<A>,
    alignments: &[BlastCompoAlignment<B>],
    lambda: f64,
) -> bool {
    let score = in_align.score as f64;
    let score_thresh = score + KAPPA_BIT_TOL * LOCAL_LN2 / lambda;
    for align in alignments {
        if kappa_sign(in_align.frame) == kappa_sign(align.frame)
            && kappa_contained_in_hsp(
                align.query_start,
                align.query_end,
                in_align.query_start,
                align.match_start,
                align.match_end,
                in_align.match_start,
            )
            && kappa_contained_in_hsp(
                align.query_start,
                align.query_end,
                in_align.query_end,
                align.match_start,
                align.match_end,
                in_align.match_end,
            )
            && score_thresh <= align.score as f64
        {
            return true;
        }
    }
    false
}

/// Port of s_preliminaryTestNearIdentical (redo_alignment.c).
fn s_preliminary_test_near_identical<C>(
    query_info: &[BlastCompoQueryInfo],
    window_hspcnt: i32,
    align: &BlastCompoAlignment<C>,
    cutoff: f64,
) -> bool {
    let query_length = query_info[align.query_index as usize].seq.len() as i32;
    if cutoff > 0.0 {
        if (align.match_end - align.match_start + 1)
            < query_length.min(MINIMUM_LENGTH_NEAR_IDENTICAL)
        {
            return false;
        }
        let align_len =
            (align.query_end - align.query_start).min(align.match_end - align.match_start);
        !((align.score as f64 / align_len as f64) < cutoff)
    } else {
        if window_hspcnt != 1 {
            return false;
        }
        if (align.query_end - align.query_start) != (align.match_end - align.match_start) {
            return false;
        }
        if (align.match_end - align.match_start + 1)
            < query_length.min(MINIMUM_LENGTH_NEAR_IDENTICAL)
        {
            return false;
        }
        true
    }
}

/// Port of Blast_RedoOneMatch (redo_alignment.c).
///
/// `alignments` has one (output) list per query; `incoming` is the list of existing
/// alignments for this subject in list order. On error every output list is cleared and
/// the status is returned.
#[allow(clippy::too_many_arguments)]
pub fn blast_redo_one_match<CB: RedoAlignCallbacks>(
    alignments: &mut [Vec<BlastCompoAlignment<CB::OutCtx>>],
    params: &BlastRedoAlignParams,
    incoming: &[BlastCompoAlignment<CB::InCtx>],
    lambda: f64,
    matching_seq: &BlastCompoMatchingSequence,
    ccat_query_length: i32,
    query_info: &mut [BlastCompoQueryInfo],
    matrix: &mut [ScoreRow],
    alphsize: usize,
    nr_record: &mut BlastCompositionWorkspace,
    pvalue_for_this_pair: &mut f64,
    composition_test_index: i32,
    lambda_ratio: &mut f64,
    callbacks: &mut CB,
) -> Result<(), i32> {
    let compo_adjust_mode = params.compo_adjust_mode;
    assert!((compo_adjust_mode as i32) < 2 || !params.position_based);
    let num_queries = alignments.len();
    for a in alignments.iter_mut() {
        a.clear();
    }
    let mut matrix_adjust_rule = EMatrixAdjustRule::DontAdjustMatrix;
    let windows = s_windows_from_aligns(
        incoming,
        query_info,
        num_queries,
        K_WINDOW_BORDER,
        matching_seq.length,
        params.query_is_translated,
        params.subject_is_translated,
        params.position_based,
    );
    let mut accels: Vec<AlignAccel> = (0..num_queries).map(|_| AlignAccel::new()).collect();
    let result = (|| -> Result<(), i32> {
        for window in windows.iter() {
            let head = &incoming[window.align[0]];
            let query_index = head.query_index as usize;
            let mut seqs: Option<(CB::Seq, CB::Seq)> = None;
            let mut near_identical_status = true;
            let mut old_near_identical_status = false;
            let mut subject_maybe_biased = true;
            let mut num_adjustments = 0;
            for (hsp_index, &ai) in window.align.iter().enumerate() {
                let in_align = &incoming[ai];
                if hsp_index == 0 || subject_maybe_biased {
                    near_identical_status = s_preliminary_test_near_identical(
                        query_info,
                        window.hspcnt,
                        in_align,
                        params.near_identical_cutoff,
                    );
                }
                if hsp_index == 0
                    || (subject_maybe_biased && near_identical_status != old_near_identical_status)
                {
                    drop(seqs.take());
                    let qi = &query_info[query_index];
                    seqs = Some(callbacks.get_range(
                        matching_seq,
                        &window.subject_range,
                        &qi.seq,
                        &window.query_range,
                        &qi.words,
                        head,
                        near_identical_status,
                        compo_adjust_mode,
                        false,
                        Some(&mut subject_maybe_biased),
                    )?);
                }
                let (subject, query) = seqs.as_ref().expect("sequence data");
                if params.query_is_translated {
                    query_info[query_index].composition = s_get_composition(
                        alphsize,
                        query.as_ref(),
                        &window.query_range,
                        in_align,
                        true,
                        false,
                    );
                }
                if !accels[query_index].is_contained(in_align, &alignments[query_index], lambda) {
                    let mut adjust_search_failed = 0;
                    if compo_adjust_mode != ECompoAdjustModes::NoCompositionBasedStats
                        && (params.subject_is_translated
                            || hsp_index == 0
                            || near_identical_status != old_near_identical_status)
                    {
                        let subject_composition = s_get_composition(
                            alphsize,
                            subject.as_ref(),
                            &window.subject_range,
                            in_align,
                            false,
                            params.subject_is_translated,
                        );
                        let cb: &CB = callbacks;
                        adjust_search_failed = blast_adjust_scores(
                            matrix,
                            &query_info[query_index].composition,
                            query.as_ref().len() as i32,
                            &subject_composition,
                            subject.as_ref().len() as i32,
                            &params.matrix_info,
                            compo_adjust_mode,
                            params.re_pseudocounts,
                            nr_record,
                            &mut matrix_adjust_rule,
                            &|p: &[f64], lo: i32, hi: i32, l0: f64| cb.calc_lambda(p, lo, hi, l0),
                            pvalue_for_this_pair,
                            composition_test_index,
                            lambda_ratio,
                        );
                        if adjust_search_failed < 0 {
                            return Err(adjust_search_failed);
                        }
                        num_adjustments += 1;
                    }
                    if adjust_search_failed == 0 {
                        let new_align = callbacks.redo_one_alignment(
                            in_align,
                            matrix_adjust_rule,
                            query,
                            &window.query_range,
                            ccat_query_length,
                            subject,
                            &window.subject_range,
                            matching_seq.length,
                            &params.gapping_params,
                            matrix,
                        );
                        if let Some(na) = new_align {
                            if na.score >= params.cutoff_s {
                                accels[query_index].with_distinct_ends(
                                    na,
                                    &mut alignments[query_index],
                                    num_adjustments == 1,
                                );
                            }
                        }
                    }
                }
                old_near_identical_status = near_identical_status;
            }
        }
        for (qi, a) in alignments.iter_mut().enumerate() {
            accels[qi].compact(a);
        }
        Ok(())
    })();
    if result.is_err() {
        for a in alignments.iter_mut() {
            a.clear();
        }
    }
    result
}

/// Port of Blast_RedoOneMatchSmithWaterman (redo_alignment.c).
#[allow(clippy::too_many_arguments)]
pub fn blast_redo_one_match_smith_waterman<CB: RedoAlignCallbacks, H>(
    alignments: &mut [Vec<BlastCompoAlignment<CB::OutCtx>>],
    params: &BlastRedoAlignParams,
    incoming: &[BlastCompoAlignment<CB::InCtx>],
    lambda: f64,
    log_k: f64,
    matching_seq: &BlastCompoMatchingSequence,
    query_info: &mut [BlastCompoQueryInfo],
    matrix: &mut [ScoreRow],
    alphsize: usize,
    nr_record: &mut BlastCompositionWorkspace,
    forbidden: &mut BlastForbiddenRanges,
    significant_matches: &mut [BlastCompoHeap<H>],
    pvalue_for_this_pair: &mut f64,
    composition_test_index: i32,
    lambda_ratio: &mut f64,
    callbacks: &mut CB,
) -> Result<(), i32> {
    let compo_adjust_mode = params.compo_adjust_mode;
    let position_based = params.position_based;
    let gap_open = params.gapping_params.gap_open;
    let gap_extend = params.gapping_params.gap_extend;
    assert!((compo_adjust_mode as i32) < 2 || !position_based);
    let num_queries = alignments.len();
    for a in alignments.iter_mut() {
        a.clear();
    }
    let mut matrix_adjust_rule = EMatrixAdjustRule::DontAdjustMatrix;
    let windows = s_windows_from_aligns(
        incoming,
        query_info,
        num_queries,
        K_WINDOW_BORDER,
        matching_seq.length,
        params.query_is_translated,
        params.subject_is_translated,
        params.position_based,
    );
    let result = (|| -> Result<(), i32> {
        for window in windows.iter() {
            let head = &incoming[window.align[0]];
            let query_index = window.query_range.context as usize;
            let near_identical_status = s_preliminary_test_near_identical(
                query_info,
                window.hspcnt,
                head,
                params.near_identical_cutoff,
            );
            let (subject, query) = {
                let qi = &query_info[query_index];
                callbacks.get_range(
                    matching_seq,
                    &window.subject_range,
                    &qi.seq,
                    &window.query_range,
                    &qi.words,
                    head,
                    near_identical_status,
                    compo_adjust_mode,
                    true,
                    None,
                )?
            };
            if params.query_is_translated {
                query_info[query_index].composition = s_get_composition(
                    alphsize,
                    query.as_ref(),
                    &window.query_range,
                    head,
                    true,
                    false,
                );
            }
            let searchsp = query_info[query_index].eff_search_space;
            let mut adjust_search_failed = 0;
            if compo_adjust_mode != ECompoAdjustModes::NoCompositionBasedStats {
                let subject_composition = s_get_composition(
                    alphsize,
                    subject.as_ref(),
                    &window.subject_range,
                    head,
                    false,
                    params.subject_is_translated,
                );
                let cb: &CB = callbacks;
                adjust_search_failed = blast_adjust_scores(
                    matrix,
                    &query_info[query_index].composition,
                    query.as_ref().len() as i32,
                    &subject_composition,
                    subject.as_ref().len() as i32,
                    &params.matrix_info,
                    compo_adjust_mode,
                    params.re_pseudocounts,
                    nr_record,
                    &mut matrix_adjust_rule,
                    &|p: &[f64], lo: i32, hi: i32, l0: f64| cb.calc_lambda(p, lo, hi, l0),
                    pvalue_for_this_pair,
                    composition_test_index,
                    lambda_ratio,
                );
                if adjust_search_failed < 0 {
                    return Err(adjust_search_failed);
                }
            }
            if adjust_search_failed == 0 {
                forbidden.clear();
                loop {
                    let (a_sw_score, mut match_end, mut query_end) =
                        blast_smith_waterman_score_only(
                            subject.as_ref(),
                            query.as_ref(),
                            matrix,
                            gap_open,
                            gap_extend,
                            position_based,
                            forbidden,
                        );
                    let alignment_is_significant = if params.do_link_hsps {
                        a_sw_score >= params.cutoff_s
                    } else {
                        let new_sw_evalue =
                            s_evalue_from_score(a_sw_score, lambda, log_k, searchsp);
                        let mut sig = new_sw_evalue < params.cutoff_e;
                        if alignments[query_index].is_empty() {
                            sig = sig
                                && significant_matches[query_index].would_insert(
                                    new_sw_evalue,
                                    a_sw_score,
                                    matching_seq.index,
                                );
                        }
                        sig
                    };
                    if alignment_is_significant {
                        let (_updated_score, match_start, query_start) =
                            blast_smith_waterman_find_start(
                                subject.as_ref(),
                                query.as_ref(),
                                matrix,
                                gap_open,
                                gap_extend,
                                match_end,
                                query_end,
                                a_sw_score,
                                position_based,
                                forbidden,
                            );
                        let new_align = callbacks.new_xdrop_align(
                            &mut query_end,
                            &mut match_end,
                            query_start,
                            match_start,
                            a_sw_score,
                            &query,
                            &window.query_range,
                            params.ccat_query_length,
                            &subject,
                            &window.subject_range,
                            matching_seq.length,
                            &params.gapping_params,
                            matrix_adjust_rule,
                            matrix,
                        )?;
                        alignments[query_index].insert(0, new_align);
                        if window.hspcnt > 1 {
                            forbidden.push(query_start, query_end, match_start, match_end);
                        }
                    }
                    if !(alignment_is_significant && window.hspcnt > 1) {
                        break;
                    }
                }
            }
        }
        Ok(())
    })();
    if result.is_err() {
        for a in alignments.iter_mut() {
            a.clear();
        }
    }
    result
}

/// Port of BlastCompo_EarlyTermination (redo_alignment.c).
pub fn blast_compo_early_termination<H>(
    evalue: f64,
    significant_matches: &[BlastCompoHeap<H>],
) -> bool {
    for heap in significant_matches {
        if heap.filled_to_cutoff() {
            let ecutoff = heap.ecutoff;
            if evalue <= EVALUE_STRETCH as f64 * ecutoff {
                return false;
            }
        } else {
            return false;
        }
    }
    true
}
