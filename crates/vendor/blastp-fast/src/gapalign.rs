//! Port of the protein (blastp) paths of blast_gapalign.c and gapinfo.c: score-only and
//! traceback dynamic-programming gapped extensions, start-point selection, and
//! BLAST_GetGappedScore.
//!
//! Sequence slices hold residues only. Where NCBI reads the sentinel byte (NULLB = 0) beyond
//! either end of a sequence, the residue code 0 is substituted.

use std::ffi::c_void;

use crate::itree::{IndexMethod, IntervalTree, TreeHsp};
use crate::simd::{bp_align_ex_dispatch, bp_restricted_gapped_dispatch, bp_semi_gapped_dispatch, pack_score_matrix};
use crate::types::{EditOp, EditScript, Hsp, HspList, InitHsp, Seg};

/// Score matrix indexed by NCBIstdaa residue codes (`sbp->matrix->data`).
pub type ScoreMatrix = [[i32; 28]; 28];

/// HSP_MAX_WINDOW (blast_gapalign_priv.h).
pub const HSP_MAX_WINDOW: i32 = 11;
/// MAX_SUBJECT_OFFSET (blast_gapalign.c).
const MAX_SUBJECT_OFFSET: i32 = 90000;
/// MAX_TOTAL_GAPS (blast_gapalign.c).
const MAX_TOTAL_GAPS: i32 = 3000;

const SCRIPT_SUB: u8 = EditOp::Sub as u8;
const SCRIPT_GAP_IN_A: u8 = EditOp::Del as u8;
const SCRIPT_GAP_IN_B: u8 = EditOp::Ins as u8;
const SCRIPT_OP_MASK: u8 = 0x07;
const SCRIPT_EXTEND_GAP_A: u8 = 0x10;
const SCRIPT_EXTEND_GAP_B: u8 = 0x40;

/// Gap costs and X-dropoff for one extension (`score_params->gap_open`, `gap_extend`,
/// `gap_align->gap_x_dropoff`), all in raw (possibly scaled) score units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GapCosts {
    pub gap_open: i32,
    pub gap_extend: i32,
    pub x_dropoff: i32,
}

/// Result of a one-directional extension: best score and the number of letters of A and B
/// consumed to reach it (`*a_offset`, `*b_offset`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Extension {
    pub score: i32,
    pub a_offset: i32,
    pub b_offset: i32,
}

/// GapPrelimEditBlock (gapinfo.c).
#[derive(Clone, Debug, Default)]
pub struct PrelimEditBlock {
    pub ops: Vec<(EditOp, i32)>,
    last_op: Option<EditOp>,
}

impl PrelimEditBlock {
    pub fn new() -> PrelimEditBlock {
        PrelimEditBlock { ops: Vec::with_capacity(100), last_op: None }
    }

    /// Port of GapPrelimEditBlockReset (gapinfo.c).
    pub fn reset(&mut self) {
        self.ops.clear();
        self.last_op = None;
    }

    /// Port of GapPrelimEditBlockAdd (gapinfo.c).
    pub fn add(&mut self, op: EditOp, num: i32) {
        if num == 0 {
            return;
        }
        if self.last_op == Some(op) {
            self.ops.last_mut().expect("last_op set on empty edit block").1 += num;
        } else {
            self.last_op = Some(op);
            self.ops.push((op, num));
        }
    }
}

/// Pre-packed score matrix for SIMD C kernels (avoids re-packing or comparing 3 KB per extension).
#[derive(Clone, Debug)]
pub struct PackedMatrix {
    pub mat32: [[i32; 32]; 32],
    pub mat8: Option<[[i8; 32]; 32]>,
}

impl PackedMatrix {
    pub fn from_score_matrix(matrix: &ScoreMatrix) -> PackedMatrix {
        let (mat32, mat8) = pack_score_matrix(matrix);
        PackedMatrix { mat32, mat8 }
    }
}

/// Reusable working memory for gapped alignment (the dynamic parts of BlastGapAlignStruct:
/// `dp_mem`, `state_struct`, `fwd_prelim_tback`, `rev_prelim_tback`).
#[derive(Clone, Debug)]
pub struct GapAligner {
    dp_best: Vec<i32>,
    dp_gap: Vec<i32>,
    tb_cells: Vec<u8>,
    tb_row_starts: Vec<usize>,
    tb_row_first_b: Vec<i32>,
    mat_valid: bool,
    mat_src: ScoreMatrix,
    mat32: [[i32; 32]; 32],
    mat8: Option<[[i8; 32]; 32]>,
    pub fwd_prelim_tback: PrelimEditBlock,
    pub rev_prelim_tback: PrelimEditBlock,
}

impl Default for GapAligner {
    fn default() -> Self {
        Self::new()
    }
}

unsafe extern "C" fn grow_tb_cb(ctx: *mut c_void, need_cap: usize) -> *mut u8 {
    let pair = &mut *(ctx as *mut (&mut Vec<u8>, *mut usize));
    if pair.0.capacity() < need_cap {
        let new_cap = (need_cap + 4096).max(pair.0.capacity().saturating_mul(2));
        pair.0.reserve(new_cap - pair.0.len());
    }
    *pair.1 = pair.0.capacity();
    pair.0.as_mut_ptr()
}

impl GapAligner {
    pub fn new() -> GapAligner {
        GapAligner {
            dp_best: Vec::new(),
            dp_gap: Vec::new(),
            tb_cells: Vec::new(),
            tb_row_starts: Vec::new(),
            tb_row_first_b: Vec::new(),
            mat_valid: false,
            mat_src: [[0; 28]; 28],
            mat32: [[0; 32]; 32],
            mat8: None,
            fwd_prelim_tback: PrelimEditBlock::new(),
            rev_prelim_tback: PrelimEditBlock::new(),
        }
    }

    #[inline]
    fn ensure_dp(&mut self, n: usize) {
        let need = n + 32;
        if self.dp_best.len() < need {
            let cap = need.max(self.dp_best.len().saturating_mul(2));
            self.dp_best.resize(cap, 0);
            self.dp_gap.resize(cap, 0);
        }
    }

    #[inline]
    fn ensure_matrix(&mut self, matrix: &ScoreMatrix) {
        if !self.mat_valid || self.mat_src != *matrix {
            self.mat_src = *matrix;
            let (m32, m8) = pack_score_matrix(matrix);
            self.mat32 = m32;
            self.mat8 = m8;
            self.mat_valid = true;
        }
    }

    /// Score-only semi-gapped extension using a pre-packed score matrix (zero memcmp overhead).
    pub fn semi_gapped_align_packed(&mut self, a: &[u8], b: &[u8], reverse_sequence: bool, packed: &PackedMatrix, costs: &GapCosts) -> Extension {
        if a.is_empty() || b.is_empty() {
            return Extension::default();
        }
        self.ensure_dp(b.len());
        let m8_ptr = packed.mat8.as_ref().map_or(std::ptr::null(), |m| m.as_ptr() as *const i8);
        let m32_ptr = packed.mat32.as_ptr() as *const i32;
        let r = unsafe {
            bp_semi_gapped_dispatch(
                a.as_ptr(),
                a.len() as i32,
                b.as_ptr(),
                b.len() as i32,
                reverse_sequence as i32,
                m8_ptr,
                m32_ptr,
                costs.gap_open,
                costs.gap_extend,
                costs.x_dropoff,
                self.dp_best.as_mut_ptr(),
                self.dp_gap.as_mut_ptr(),
            )
        };
        Extension { score: r.score, a_offset: r.a_offset, b_offset: r.b_offset }
    }

    /// Score-only restricted gapped extension using a pre-packed score matrix (zero memcmp overhead).
    pub fn restricted_gapped_align_packed(&mut self, a: &[u8], b: &[u8], reverse_sequence: bool, packed: &PackedMatrix, costs: &GapCosts) -> Extension {
        if a.is_empty() || b.is_empty() {
            return Extension::default();
        }
        self.ensure_dp(b.len());
        let m8_ptr = packed.mat8.as_ref().map_or(std::ptr::null(), |m| m.as_ptr() as *const i8);
        let m32_ptr = packed.mat32.as_ptr() as *const i32;
        let r = unsafe {
            bp_restricted_gapped_dispatch(
                a.as_ptr(),
                a.len() as i32,
                b.as_ptr(),
                b.len() as i32,
                reverse_sequence as i32,
                m8_ptr,
                m32_ptr,
                costs.gap_open,
                costs.gap_extend,
                costs.x_dropoff,
                self.dp_best.as_mut_ptr(),
                self.dp_gap.as_mut_ptr(),
            )
        };
        Extension { score: r.score, a_offset: r.a_offset, b_offset: r.b_offset }
    }

    /// Port of Blast_SemiGappedAlign with score_only = TRUE (blast_gapalign.c), non
    /// position-based. Forward (`reverse_sequence` false): `a` and `b` are the letters after
    /// the start point (NCBI `A+1..A+M`, `B+1..B+N`). Reverse: `a` and `b` are the letters up
    /// to and including the start point, consumed from the end.
    pub fn semi_gapped_align(&mut self, a: &[u8], b: &[u8], reverse_sequence: bool, matrix: &ScoreMatrix, costs: &GapCosts) -> Extension {
        if a.is_empty() || b.is_empty() {
            return Extension::default();
        }
        self.ensure_dp(b.len());
        self.ensure_matrix(matrix);
        let m8_ptr = self.mat8.as_ref().map_or(std::ptr::null(), |m| m.as_ptr() as *const i8);
        let m32_ptr = self.mat32.as_ptr() as *const i32;
        let r = unsafe {
            bp_semi_gapped_dispatch(
                a.as_ptr(),
                a.len() as i32,
                b.as_ptr(),
                b.len() as i32,
                reverse_sequence as i32,
                m8_ptr,
                m32_ptr,
                costs.gap_open,
                costs.gap_extend,
                costs.x_dropoff,
                self.dp_best.as_mut_ptr(),
                self.dp_gap.as_mut_ptr(),
            )
        };
        Extension { score: r.score, a_offset: r.a_offset, b_offset: r.b_offset }
    }

    /// Port of s_RestrictedGappedAlign (blast_gapalign.c), non position-based. Sequence
    /// conventions as in [`GapAligner::semi_gapped_align`].
    pub fn restricted_gapped_align(&mut self, a: &[u8], b: &[u8], reverse_sequence: bool, matrix: &ScoreMatrix, costs: &GapCosts) -> Extension {
        if a.is_empty() || b.is_empty() {
            return Extension::default();
        }
        self.ensure_dp(b.len());
        self.ensure_matrix(matrix);
        let m8_ptr = self.mat8.as_ref().map_or(std::ptr::null(), |m| m.as_ptr() as *const i8);
        let m32_ptr = self.mat32.as_ptr() as *const i32;
        let r = unsafe {
            bp_restricted_gapped_dispatch(
                a.as_ptr(),
                a.len() as i32,
                b.as_ptr(),
                b.len() as i32,
                reverse_sequence as i32,
                m8_ptr,
                m32_ptr,
                costs.gap_open,
                costs.gap_extend,
                costs.x_dropoff,
                self.dp_best.as_mut_ptr(),
                self.dp_gap.as_mut_ptr(),
            )
        };
        Extension { score: r.score, a_offset: r.a_offset, b_offset: r.b_offset }
    }

    /// Port of ALIGN_EX (blast_gapalign.c), non position-based, no fence. Sequence
    /// conventions as in [`GapAligner::semi_gapped_align`]. Traceback operations are appended
    /// to `edit_block` from the best cell back to the start point.
    pub fn align_ex(&mut self, a: &[u8], b: &[u8], reverse_sequence: bool, matrix: &ScoreMatrix, costs: &GapCosts, edit_block: &mut PrelimEditBlock) -> Extension {
        if a.is_empty() || b.is_empty() {
            return Extension::default();
        }
        self.ensure_dp(b.len());
        self.ensure_matrix(matrix);
        let row_need = a.len() + 2;
        if self.tb_row_starts.len() < row_need {
            self.tb_row_starts.resize(row_need, 0);
            self.tb_row_first_b.resize(row_need, 0);
        }
        self.tb_cells.clear();
        if self.tb_cells.capacity() < b.len() + 64 {
            self.tb_cells.reserve(b.len() + 64);
        }
        let mut tb_ptr = self.tb_cells.as_mut_ptr();
        let mut tb_len: usize = 0;
        let mut tb_cap: usize = self.tb_cells.capacity();
        let mut nrows: usize = 0;
        let m8_ptr = self.mat8.as_ref().map_or(std::ptr::null(), |m| m.as_ptr() as *const i8);
        let m32_ptr = self.mat32.as_ptr() as *const i32;
        let mut grow_pair: (&mut Vec<u8>, *mut usize) = (&mut self.tb_cells, &mut tb_cap as *mut usize);
        let r = unsafe {
            bp_align_ex_dispatch(
                a.as_ptr(),
                a.len() as i32,
                b.as_ptr(),
                b.len() as i32,
                reverse_sequence as i32,
                m8_ptr,
                m32_ptr,
                costs.gap_open,
                costs.gap_extend,
                costs.x_dropoff,
                self.dp_best.as_mut_ptr(),
                self.dp_gap.as_mut_ptr(),
                &mut tb_ptr,
                &mut tb_len,
                &mut tb_cap,
                self.tb_row_starts.as_mut_ptr(),
                self.tb_row_first_b.as_mut_ptr(),
                &mut nrows,
                grow_tb_cb,
                &mut grow_pair as *mut (&mut Vec<u8>, *mut usize) as *mut c_void,
            )
        };
        unsafe {
            self.tb_cells.set_len(tb_len);
        }

        let mut a_index = r.a_offset;
        let mut b_index = r.b_offset;
        let mut script = SCRIPT_SUB;
        while a_index > 0 || b_index > 0 {
            let row_start = self.tb_row_starts[a_index as usize];
            let row_first_b = self.tb_row_first_b[a_index as usize];
            let row_end = if (a_index as usize + 1) < nrows {
                self.tb_row_starts[a_index as usize + 1]
            } else {
                self.tb_cells.len()
            };
            let pos = row_start + (b_index - row_first_b) as usize;
            assert!(b_index >= row_first_b && pos < row_end, "ALIGN_EX traceback left the computed band");
            let next_script = self.tb_cells[pos];
            script = match script {
                SCRIPT_GAP_IN_A if next_script & SCRIPT_EXTEND_GAP_A != 0 => SCRIPT_GAP_IN_A,
                SCRIPT_GAP_IN_B if next_script & SCRIPT_EXTEND_GAP_B != 0 => SCRIPT_GAP_IN_B,
                _ => next_script & SCRIPT_OP_MASK,
            };
            let op = if script == SCRIPT_GAP_IN_A {
                b_index -= 1;
                EditOp::Del
            } else if script == SCRIPT_GAP_IN_B {
                a_index -= 1;
                EditOp::Ins
            } else {
                a_index -= 1;
                b_index -= 1;
                EditOp::Sub
            };
            edit_block.add(op, 1);
        }

        Extension { score: r.score, a_offset: r.a_offset, b_offset: r.b_offset }
    }
}

/// Port of Blast_PrelimEditBlockToGapEditScript (blast_gapalign.c).
pub fn prelim_edit_block_to_gap_edit_script(rev: &PrelimEditBlock, fwd: &PrelimEditBlock) -> Option<EditScript> {
    let merge_ops = !fwd.ops.is_empty() && !rev.ops.is_empty() && fwd.ops.last().unwrap().0 == rev.ops.last().unwrap().0;
    let mut size = fwd.ops.len() + rev.ops.len();
    if merge_ops {
        size -= 1;
    }
    if size == 0 {
        return None;
    }
    let mut ops = Vec::with_capacity(size);
    ops.extend_from_slice(&rev.ops);
    if fwd.ops.is_empty() {
        return Some(EditScript { ops });
    }
    let mut i = fwd.ops.len() as isize - 1;
    if merge_ops {
        ops.last_mut().unwrap().1 += fwd.ops[i as usize].1;
        i -= 1;
    }
    while i >= 0 {
        ops.push(fwd.ops[i as usize]);
        i -= 1;
    }
    Some(EditScript { ops })
}

/// Output of a gapped alignment (the result fields of BlastGapAlignStruct). Stops are one
/// past the last aligned residue.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GappedAlignment {
    pub score: i32,
    pub query_start: i32,
    pub query_stop: i32,
    pub subject_start: i32,
    pub subject_stop: i32,
    pub edit_script: Option<EditScript>,
}

/// Port of BLAST_GappedAlignmentWithTraceback (blast_gapalign.c), protein in-frame path.
/// `query` and `subject` are the full sequences; (`q_start`, `s_start`) is the start point,
/// which belongs to the left extension.
pub fn gapped_alignment_with_traceback(
    aligner: &mut GapAligner,
    query: &[u8],
    subject: &[u8],
    q_start: i32,
    s_start: i32,
    matrix: &ScoreMatrix,
    costs: &GapCosts,
) -> GappedAlignment {
    let q_length = query.len() as i32;
    let s_length = subject.len() as i32;
    assert!(q_start >= 0 && q_start < q_length && s_start >= 0 && s_start < s_length, "gapped start point out of range");
    let mut rev = std::mem::take(&mut aligner.rev_prelim_tback);
    let mut fwd = std::mem::take(&mut aligner.fwd_prelim_tback);
    rev.reset();
    fwd.reset();

    let mut g = GappedAlignment::default();
    let left = aligner.align_ex(&query[..(q_start + 1) as usize], &subject[..(s_start + 1) as usize], true, matrix, costs, &mut rev);
    let mut score_left = left.score;
    g.query_start = q_start - left.a_offset + 1;
    g.subject_start = s_start - left.b_offset + 1;

    let mut score_right = 0;
    if q_start < q_length && s_start < s_length {
        let right = aligner.align_ex(&query[(q_start + 1) as usize..], &subject[(s_start + 1) as usize..], false, matrix, costs, &mut fwd);
        score_right = right.score;
        g.query_stop = q_start + right.a_offset + 1;
        g.subject_stop = s_start + right.b_offset + 1;
    } else {
        g.query_stop = q_start - 1;
        g.subject_stop = s_start - 1;
    }

    let mut esp = prelim_edit_block_to_gap_edit_script(&rev, &fwd);
    if let Some(e) = esp.as_mut() {
        while let Some(&(op, num)) = e.ops.first() {
            if op == EditOp::Sub {
                break;
            }
            score_left += costs.gap_open + num * costs.gap_extend;
            if op == EditOp::Del {
                g.subject_start += num;
            } else {
                g.query_start += num;
            }
            e.ops.remove(0);
        }
        while let Some(&(op, num)) = e.ops.last() {
            if op == EditOp::Sub {
                break;
            }
            score_right += costs.gap_open + num * costs.gap_extend;
            if op == EditOp::Del {
                g.subject_stop -= num;
            } else {
                g.query_stop -= num;
            }
            e.ops.pop();
        }
    }
    g.edit_script = esp;
    g.score = score_right + score_left;
    aligner.rev_prelim_tback = rev;
    aligner.fwd_prelim_tback = fwd;
    g
}

/// Port of BlastGetStartForGappedAlignment (blast_gapalign.c), non position-based.
pub fn get_start_for_gapped_alignment(query: &[u8], subject: &[u8], matrix: &ScoreMatrix, q_start: i32, q_length: i32, s_start: i32, s_length: i32) -> i32 {
    if q_length <= HSP_MAX_WINDOW {
        return q_start + q_length / 2;
    }
    let qo = q_start as isize - s_start as isize;
    let sc = |s: i32| matrix[query[(s as isize + qo) as usize] as usize][subject[s as usize] as usize];
    let mut hsp_end = q_start + HSP_MAX_WINDOW;
    let mut score = 0;
    let mut sv = s_start;
    for _ in q_start..hsp_end {
        score += sc(sv);
        sv += 1;
    }
    let mut max_score = score;
    let mut max_offset = hsp_end - 1;
    hsp_end = q_start + q_length.min(s_length);
    for index1 in q_start + HSP_MAX_WINDOW..hsp_end {
        score -= sc(sv - HSP_MAX_WINDOW);
        score += sc(sv);
        if score > max_score {
            max_score = score;
            max_offset = index1;
        }
        sv += 1;
    }
    if max_score > 0 {
        max_offset - HSP_MAX_WINDOW / 2
    } else {
        q_start
    }
}

/// Port of BlastGetOffsetsForGappedAlignment (blast_gapalign.c), non position-based.
/// Returns the (query, subject) start point, or None when no window scores above zero.
pub fn get_offsets_for_gapped_alignment(query: &[u8], subject: &[u8], matrix: &ScoreMatrix, hsp: &Hsp) -> Option<(i32, i32)> {
    let q_length = hsp.query.end - hsp.query.offset;
    let s_length = hsp.subject.end - hsp.subject.offset;
    let q_start = hsp.query.offset;
    let s_start = hsp.subject.offset;
    if q_length <= HSP_MAX_WINDOW {
        return Some((q_start + q_length / 2, s_start + q_length / 2));
    }
    let pair = |q: i32, s: i32| matrix[query[q as usize] as usize][subject[s as usize] as usize];
    let mut hsp_end = q_start + HSP_MAX_WINDOW;
    let mut qv = q_start;
    let mut sv = s_start;
    let mut score = 0;
    for _ in q_start..hsp_end {
        score += pair(qv, sv);
        qv += 1;
        sv += 1;
    }
    let mut max_score = score;
    let mut max_offset = hsp_end - 1;
    hsp_end = q_start + q_length.min(s_length);
    for index1 in q_start + HSP_MAX_WINDOW..hsp_end {
        score -= pair(qv - HSP_MAX_WINDOW, sv - HSP_MAX_WINDOW);
        score += pair(qv, sv);
        if score > max_score {
            max_score = score;
            max_offset = index1;
        }
        qv += 1;
        sv += 1;
    }
    if max_score > 0 {
        return Some((max_offset, max_offset - q_start + s_start));
    }
    score = 0;
    let mut qv = q_start + q_length - HSP_MAX_WINDOW;
    let mut sv = s_start + s_length - HSP_MAX_WINDOW;
    for _ in hsp.query.end - HSP_MAX_WINDOW..hsp.query.end {
        score += pair(qv, sv);
        qv += 1;
        sv += 1;
    }
    if score > 0 {
        return Some((hsp.query.end - HSP_MAX_WINDOW / 2, hsp.subject.end - HSP_MAX_WINDOW / 2));
    }
    None
}

/// Port of AdjustSubjectRange (blast_gapalign.c). Returns (subject_offset, subject_length,
/// start_shift) after adjustment.
pub fn adjust_subject_range(subject_offset: i32, subject_length: i32, query_offset: i32, query_length: i32) -> (i32, i32, i32) {
    if subject_length < MAX_SUBJECT_OFFSET {
        return (subject_offset, subject_length, 0);
    }
    let s_offset = subject_offset;
    let max_extension_left = query_offset + MAX_TOTAL_GAPS;
    let max_extension_right = query_length - query_offset + MAX_TOTAL_GAPS;
    let (new_offset, start_shift) = if s_offset <= max_extension_left {
        (s_offset, 0)
    } else {
        (max_extension_left, s_offset - max_extension_left)
    };
    let new_length = subject_length.min(s_offset + max_extension_right) - start_shift;
    (new_offset, new_length, start_shift)
}

/// Port of s_BlastProtGappedAlignment (blast_gapalign.c), in-frame score-only path. `q_off`,
/// `s_off` is the start point (`init_hsp->offsets.qs_offsets`).
#[allow(clippy::too_many_arguments)]
pub fn prot_gapped_alignment(
    aligner: &mut GapAligner,
    query: &[u8],
    subject: &[u8],
    q_off: i32,
    s_off: i32,
    matrix: &ScoreMatrix,
    costs: &GapCosts,
    restricted_alignment: bool,
) -> GappedAlignment {
    let query_length = query.len() as i32;
    let q_length = q_off + 1;
    let (s_length, subject_length, subject_shift) = adjust_subject_range(s_off + 1, subject.len() as i32, q_length, query_length);
    let mut g = GappedAlignment::default();

    let mut score_left = 0;
    let found_start = q_length != 0 && s_length != 0;
    if found_start {
        let a = &query[..q_length as usize];
        let b = &subject[subject_shift as usize..(subject_shift + s_length) as usize];
        let e = if restricted_alignment {
            aligner.restricted_gapped_align(a, b, true, matrix, costs)
        } else {
            aligner.semi_gapped_align(a, b, true, matrix, costs)
        };
        score_left = e.score;
        g.query_start = q_length - e.a_offset;
        g.subject_start = s_length - e.b_offset + subject_shift;
    }

    let mut score_right = 0;
    let found_end = q_length < query_length && s_length < subject_length;
    if found_end {
        let m = query_length - q_length;
        let n = subject_length - s_length;
        let a = &query[(q_off + 1) as usize..(q_off + 1 + m) as usize];
        let b = &subject[(s_off + 1) as usize..(s_off + 1 + n) as usize];
        let e = if restricted_alignment {
            aligner.restricted_gapped_align(a, b, false, matrix, costs)
        } else {
            aligner.semi_gapped_align(a, b, false, matrix, costs)
        };
        score_right = e.score;
        g.query_stop = e.a_offset + q_off + 1;
        g.subject_stop = e.b_offset + s_off + 1;
    }

    if !found_start {
        g.query_start = q_off;
        g.subject_start = s_off;
    }
    if !found_end {
        g.query_stop = q_off;
        g.subject_stop = s_off;
    }
    g.score = score_right + score_left;
    g
}

/// Parameters of BLAST_GetGappedScore for one query context.
#[derive(Clone, Copy, Debug)]
pub struct GappedScoreParams {
    /// `score_params->gap_open`, `gap_extend`; `ext_params->gap_x_dropoff`.
    pub costs: GapCosts,
    /// `hit_params->cutoffs[context].cutoff_score`.
    pub cutoff_score: i32,
    /// `hit_params->restricted_align` (blastp with expect <= 10).
    pub restricted_align: bool,
    /// `hit_params->low_score[query_index]` (None when `low_score_perc` is 0, the default).
    pub low_score: Option<i32>,
    /// `hit_options->min_diag_separation` (0 for blastp).
    pub min_diag_separation: i32,
    /// `query_info->contexts[context]` index stored in each HSP.
    pub context: i32,
}

/// `kRestrictedMult` in BLAST_GetGappedScore.
const RESTRICTED_MULT: f64 = 0.68;

/// `prot_gapped_alignment` using a pre-packed score matrix (avoids 3 KB memcmp per extension).
#[allow(clippy::too_many_arguments)]
pub fn prot_gapped_alignment_packed(
    aligner: &mut GapAligner,
    query: &[u8],
    subject: &[u8],
    q_off: i32,
    s_off: i32,
    packed: &PackedMatrix,
    costs: &GapCosts,
    restricted_alignment: bool,
) -> GappedAlignment {
    let query_length = query.len() as i32;
    let q_length = q_off + 1;
    let (s_length, subject_length, subject_shift) = adjust_subject_range(s_off + 1, subject.len() as i32, q_length, query_length);
    let mut g = GappedAlignment::default();

    let mut score_left = 0;
    let found_start = q_length != 0 && s_length != 0;
    if found_start {
        let a = &query[..q_length as usize];
        let b = &subject[subject_shift as usize..(subject_shift + s_length) as usize];
        let e = if restricted_alignment {
            aligner.restricted_gapped_align_packed(a, b, true, packed, costs)
        } else {
            aligner.semi_gapped_align_packed(a, b, true, packed, costs)
        };
        score_left = e.score;
        g.query_start = q_length - e.a_offset;
        g.subject_start = s_length - e.b_offset + subject_shift;
    }

    let mut score_right = 0;
    let found_end = q_length < query_length && s_length < subject_length;
    if found_end {
        let m = query_length - q_length;
        let n = subject_length - s_length;
        let a = &query[(q_off + 1) as usize..(q_off + 1 + m) as usize];
        let b = &subject[(s_off + 1) as usize..(s_off + 1 + n) as usize];
        let e = if restricted_alignment {
            aligner.restricted_gapped_align_packed(a, b, false, packed, costs)
        } else {
            aligner.semi_gapped_align_packed(a, b, false, packed, costs)
        };
        score_right = e.score;
        g.query_stop = e.a_offset + q_off + 1;
        g.subject_stop = e.b_offset + s_off + 1;
    }

    if !found_start {
        g.query_start = q_off;
        g.subject_start = s_off;
    }
    if !found_end {
        g.query_stop = q_off;
        g.subject_stop = s_off;
    }
    g.score = score_right + score_left;
    g
}

/// Port of BLAST_GetGappedScore (blast_gapalign.c), protein path, one query against one
/// subject. `init_hsps` must be sorted by Blast_InitHitListSortByScore and carry ungapped
/// data. New HSPs (score-only, no edit script) are appended to `hsp_list` in NCBI order.
/// Returns the number of gapped extensions performed (`gapped_stats->extensions`).
#[allow(clippy::too_many_arguments)]
pub fn get_gapped_score(
    aligner: &mut GapAligner,
    tree: &mut IntervalTree,
    query: &[u8],
    subject: &[u8],
    matrix: &ScoreMatrix,
    params: &GappedScoreParams,
    init_hsps: &[InitHsp],
    hsp_list: &mut HspList,
) -> u64 {
    get_gapped_score_with(aligner, tree, query, subject, matrix, params, init_hsps, hsp_list, &mut |al, q_off, s_off, restricted| {
        prot_gapped_alignment(al, query, subject, q_off, s_off, matrix, &params.costs, restricted)
    })
}

/// `restricted_align_array[0]` of BLAST_GetGappedScore for one query and one subject: whether
/// the first (highest scoring) initial HSP scores below the reduced cutoff.
pub fn initial_restricted(params: &GappedScoreParams, init_hsps: &[InitHsp]) -> bool {
    params.restricted_align
        && matches!(init_hsps.first().and_then(|h| h.ungapped), Some(u) if u.score < (RESTRICTED_MULT * params.cutoff_score as f64) as i32)
}

/// `get_gapped_score` with the score-only s_BlastProtGappedAlignment supplied by the caller
/// (`ext(aligner, q_off, s_off, restricted)`), e.g. from results precomputed on a GPU. The
/// supplied results must equal `prot_gapped_alignment` for the same arguments.
#[allow(clippy::too_many_arguments)]
pub fn get_gapped_score_with(
    aligner: &mut GapAligner,
    tree: &mut IntervalTree,
    query: &[u8],
    subject: &[u8],
    matrix: &ScoreMatrix,
    params: &GappedScoreParams,
    init_hsps: &[InitHsp],
    hsp_list: &mut HspList,
    ext: &mut dyn FnMut(&mut GapAligner, i32, i32, bool) -> GappedAlignment,
) -> u64 {
    let mut extensions = 0u64;
    if init_hsps.is_empty() {
        return 0;
    }
    let cutoff = params.cutoff_score;

    let mut restricted = false;
    if params.restricted_align {
        let first = &init_hsps[0];
        restricted = matches!(first.ungapped, Some(u) if u.score < (RESTRICTED_MULT * cutoff as f64) as i32);
    }

    let single_hit = init_hsps.len() == 1;
    if !single_hit {
        tree.reinit(0, query.len() as i32 + 1, 0, subject.len() as i32 + 1);
    }

    if let Some(low) = params.low_score {
        let found_high_score = init_hsps.iter().any(|h| h.ungapped.expect("init HSP without ungapped data").score > low);
        if !found_high_score {
            return 0;
        }
    }

    assert!(hsp_list.hsps.iter().all(|h| h.context == params.context), "get_gapped_score handles one query context per HSP list");
    let mut index = 0usize;
    while index < init_hsps.len() {
        let init = init_hsps[index];
        index += 1;
        let u = init.ungapped.expect("blastp init HSP without ungapped data");
        if !single_hit {
            let tmp = TreeHsp { q_off: u.q_start, q_end: u.q_start + u.length, s_off: u.s_start, s_end: u.s_start + u.length, score: u.score };
            if tree.contains(&tmp, 0, params.min_diag_separation) {
                continue;
            }
        }
        let restricted_cutoff = if restricted { (RESTRICTED_MULT * cutoff as f64) as i32 } else { 0 };
        extensions += 1;

        let max_offset = get_start_for_gapped_alignment(query, subject, matrix, u.q_start, u.length, u.s_start, u.length);
        let s_off = init.s_off + (max_offset - init.q_off);
        let q_off = max_offset;

        let g = ext(aligner, q_off, s_off, restricted);

        if restricted && g.score < cutoff && g.score >= restricted_cutoff {
            restricted = false;
            if !single_hit {
                tree.reset();
            }
            hsp_list.hsps.clear();
            index = 0;
            continue;
        }

        if g.score >= cutoff {
            let hsp = Hsp {
                score: g.score,
                query: Seg { offset: g.query_start, end: g.query_stop, gapped_start: q_off },
                subject: Seg { offset: g.subject_start, end: g.subject_stop, gapped_start: s_off },
                context: params.context,
                ..Hsp::default()
            };
            if !single_hit {
                tree.add_hsp(&hsp, 0, IndexMethod::QueryAndSubject);
            }
            hsp_list.hsps.push(hsp);
        }
    }
    extensions
}
