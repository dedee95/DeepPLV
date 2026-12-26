//! Port of smith_waterman.c: score-only Smith-Waterman with optional forbidden ranges.

use super::{ScoreRow, COMPO_SCORE_MIN};

/// Blast_ForbiddenRanges: subject ranges that may not be aligned, per query position.
#[derive(Clone, Debug, Default)]
pub struct BlastForbiddenRanges {
    /// isEmpty
    pub is_empty: bool,
    /// numForbidden[q]: number of ranges stored for query position q.
    pub num_forbidden: Vec<i32>,
    /// ranges[q]: `[start0, end0, start1, end1, ...]` (inclusive subject positions).
    pub ranges: Vec<Vec<i32>>,
    /// capacity: at least the query length.
    pub capacity: i32,
}

impl BlastForbiddenRanges {
    /// Port of Blast_ForbiddenRangesInitialize (smith_waterman.c).
    pub fn new(capacity: i32) -> BlastForbiddenRanges {
        let c = capacity as usize;
        BlastForbiddenRanges {
            is_empty: true,
            num_forbidden: vec![0; c],
            ranges: vec![Vec::with_capacity(2); c],
            capacity,
        }
    }

    /// Port of Blast_ForbiddenRangesClear (smith_waterman.c).
    pub fn clear(&mut self) {
        for (n, r) in self.num_forbidden.iter_mut().zip(self.ranges.iter_mut()) {
            *n = 0;
            r.clear();
        }
        self.is_empty = true;
    }

    /// Port of Blast_ForbiddenRangesPush (smith_waterman.c).
    pub fn push(&mut self, query_start: i32, query_end: i32, match_start: i32, match_end: i32) {
        for f in query_start..query_end {
            let f = f as usize;
            let last = 2 * self.num_forbidden[f] as usize;
            self.ranges[f].truncate(last);
            self.ranges[f].push(match_start);
            self.ranges[f].push(match_end);
            self.num_forbidden[f] += 1;
        }
        self.is_empty = false;
    }
}

#[derive(Clone, Copy)]
struct SwGapInfo {
    no_gap: i32,
    gap_exists: i32,
}

#[inline]
fn matrix_row<'a>(
    matrix: &'a [ScoreRow],
    query: &[u8],
    query_pos: usize,
    position_specific: bool,
) -> &'a ScoreRow {
    if position_specific {
        &matrix[query_pos]
    } else {
        &matrix[query[query_pos] as usize]
    }
}

/// The forbidden subject ranges at one query position, as `[start, end]` pairs.
#[inline]
fn ranges_at(forbidden: Option<&BlastForbiddenRanges>, query_pos: usize) -> &[i32] {
    match forbidden {
        Some(fr) => &fr.ranges[query_pos][..2 * fr.num_forbidden[query_pos] as usize],
        None => &[],
    }
}

#[inline]
fn in_ranges(ranges: &[i32], pos: i32) -> bool {
    ranges.chunks_exact(2).any(|r| pos >= r[0] && pos <= r[1])
}

/// Shared body of BLbasicSmithWatermanScoreOnly (`FORBID = false`) and
/// BLspecialSmithWatermanScoreOnly (`FORBID = true`) (smith_waterman.c).
/// Returns `(score, match_seq_end, query_end)`.
#[allow(clippy::too_many_arguments)]
fn sw_score_only<const FORBID: bool>(
    match_seq: &[u8],
    query: &[u8],
    matrix: &[ScoreRow],
    gap_open: i32,
    gap_extend: i32,
    position_specific: bool,
    forbidden: Option<&BlastForbiddenRanges>,
) -> (i32, i32, i32) {
    let mut score_vector = vec![
        SwGapInfo {
            no_gap: 0,
            gap_exists: -gap_open
        };
        match_seq.len()
    ];
    let mut best_match_seq_pos = 0i32;
    let mut best_query_pos = 0i32;
    let mut best_score = 0i32;
    let new_gap_cost = gap_open + gap_extend;
    for query_pos in 0..query.len() {
        let row = matrix_row(matrix, query, query_pos, position_specific);
        let ranges = if FORBID {
            ranges_at(forbidden, query_pos)
        } else {
            &[]
        };
        let mut new_score: i32 = 0;
        let mut prev_score_no_gap_match_seq = 0i32;
        let mut prev_score_gap_match_seq = -gap_open;
        for (match_seq_pos, (sv, &mc)) in score_vector.iter_mut().zip(match_seq).enumerate() {
            prev_score_gap_match_seq =
                (prev_score_gap_match_seq - gap_extend).max(new_score - new_gap_cost);
            let continue_gap_score = (sv.gap_exists - gap_extend).max(sv.no_gap - new_gap_cost);
            new_score = if FORBID && in_ranges(ranges, match_seq_pos as i32) {
                COMPO_SCORE_MIN
            } else {
                prev_score_no_gap_match_seq + row[mc as usize]
            };
            new_score = new_score
                .max(0)
                .max(prev_score_gap_match_seq)
                .max(continue_gap_score);
            prev_score_no_gap_match_seq = sv.no_gap;
            sv.no_gap = new_score;
            sv.gap_exists = continue_gap_score;
            if new_score > best_score {
                best_score = new_score;
                best_query_pos = query_pos as i32;
                best_match_seq_pos = match_seq_pos as i32;
            }
        }
    }
    if best_score < 0 {
        best_score = 0;
    }
    (best_score, best_match_seq_pos, best_query_pos)
}

/// Shared body of BLSmithWatermanFindStart / BLspecialSmithWatermanFindStart
/// (smith_waterman.c). Returns `(score_out, match_seq_start, query_start)`.
#[allow(clippy::too_many_arguments)]
fn sw_find_start<const FORBID: bool>(
    match_seq: &[u8],
    query: &[u8],
    matrix: &[ScoreRow],
    gap_open: i32,
    gap_extend: i32,
    match_seq_end: i32,
    query_end: i32,
    score_in: i32,
    position_specific: bool,
    forbidden: Option<&BlastForbiddenRanges>,
) -> (i32, i32, i32) {
    let match_seq_length = match_seq.len();
    let mut score_vector = vec![
        SwGapInfo {
            no_gap: 0,
            gap_exists: -gap_open
        };
        match_seq_length
    ];
    let mut best_match_seq_pos = 0i32;
    let mut best_query_pos = 0i32;
    let mut best_score = 0i32;
    let new_gap_cost = gap_open + gap_extend;
    let mut query_pos = query_end;
    'outer: while query_pos >= 0 {
        let qp = query_pos as usize;
        let row = matrix_row(matrix, query, qp, position_specific);
        let ranges = if FORBID {
            ranges_at(forbidden, qp)
        } else {
            &[]
        };
        let mut new_score: i32 = 0;
        let mut prev_score_no_gap_match_seq = 0i32;
        let mut prev_score_gap_match_seq = -gap_open;
        let mut match_seq_pos = match_seq_end;
        while match_seq_pos >= 0 {
            let mp = match_seq_pos as usize;
            new_score -= new_gap_cost;
            prev_score_gap_match_seq -= gap_extend;
            if new_score > prev_score_gap_match_seq {
                prev_score_gap_match_seq = new_score;
            }
            let sv = score_vector[mp];
            new_score = sv.no_gap - new_gap_cost;
            let mut continue_gap_score = sv.gap_exists - gap_extend;
            if new_score > continue_gap_score {
                continue_gap_score = new_score;
            }
            new_score = if FORBID && in_ranges(ranges, match_seq_pos) {
                COMPO_SCORE_MIN
            } else {
                prev_score_no_gap_match_seq + row[match_seq[mp] as usize]
            };
            if new_score < 0 {
                new_score = 0;
            }
            if new_score < prev_score_gap_match_seq {
                new_score = prev_score_gap_match_seq;
            }
            if new_score < continue_gap_score {
                new_score = continue_gap_score;
            }
            prev_score_no_gap_match_seq = sv.no_gap;
            score_vector[mp] = SwGapInfo {
                no_gap: new_score,
                gap_exists: continue_gap_score,
            };
            if new_score > best_score {
                best_score = new_score;
                best_query_pos = query_pos;
                best_match_seq_pos = match_seq_pos;
            }
            if best_score >= score_in {
                break 'outer;
            }
            match_seq_pos -= 1;
        }
        query_pos -= 1;
    }
    if best_score < 0 {
        best_score = 0;
    }
    (best_score, best_match_seq_pos, best_query_pos)
}

/// Port of Blast_SmithWatermanScoreOnly (smith_waterman.c).
/// Returns `(score, match_seq_end, query_end)` (ends are inclusive positions).
pub fn blast_smith_waterman_score_only(
    subject_data: &[u8],
    query_data: &[u8],
    matrix: &[ScoreRow],
    gap_open: i32,
    gap_extend: i32,
    position_specific: bool,
    forbidden_ranges: &BlastForbiddenRanges,
) -> (i32, i32, i32) {
    if forbidden_ranges.is_empty {
        sw_score_only::<false>(
            subject_data,
            query_data,
            matrix,
            gap_open,
            gap_extend,
            position_specific,
            None,
        )
    } else {
        sw_score_only::<true>(
            subject_data,
            query_data,
            matrix,
            gap_open,
            gap_extend,
            position_specific,
            Some(forbidden_ranges),
        )
    }
}

/// Port of Blast_SmithWatermanFindStart (smith_waterman.c).
/// Returns `(score_out, match_seq_start, query_start)`.
#[allow(clippy::too_many_arguments)]
pub fn blast_smith_waterman_find_start(
    subject_data: &[u8],
    query_data: &[u8],
    matrix: &[ScoreRow],
    gap_open: i32,
    gap_extend: i32,
    match_seq_end: i32,
    query_end: i32,
    score_in: i32,
    position_specific: bool,
    forbidden_ranges: &BlastForbiddenRanges,
) -> (i32, i32, i32) {
    if forbidden_ranges.is_empty {
        sw_find_start::<false>(
            subject_data,
            query_data,
            matrix,
            gap_open,
            gap_extend,
            match_seq_end,
            query_end,
            score_in,
            position_specific,
            None,
        )
    } else {
        sw_find_start::<true>(
            subject_data,
            query_data,
            matrix,
            gap_open,
            gap_extend,
            match_seq_end,
            query_end,
            score_in,
            position_specific,
            Some(forbidden_ranges),
        )
    }
}
