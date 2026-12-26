//! Protein word finder and ungapped extension: port of aa_ungapped.c (`BlastAaWordFinder`,
//! `s_BlastAaWordFinder_TwoHit`, `s_BlastAaWordFinder_OneHit`, `s_BlastAaExtend*`) and the
//! diagonal table / initial hit list parts of blast_extend.c.

use crate::lookup::{AaLookup, Matrix32};
use crate::scan::{aa_scan_subject, OffsetPair};
use crate::types::{InitHsp, UngappedData};

const INT4_MAX: i32 = i32::MAX;

/// `DiagStruct` (`last_hit` is a 31-bit field in NCBI; values here never leave that range).
#[derive(Clone, Copy, Debug, Default)]
pub struct DiagStruct {
    pub last_hit: i32,
    pub flag: bool,
}

/// `BLAST_DiagTable` (eDiagArray container).
#[derive(Clone, Debug)]
pub struct DiagTable {
    /// `hit_level_array`.
    pub hit_level: Vec<DiagStruct>,
    /// `diag_mask`.
    pub diag_mask: i32,
    /// `offset`.
    pub offset: i32,
    /// `window`.
    pub window: i32,
    /// `multiple_hits`.
    pub multiple_hits: bool,
}

impl DiagTable {
    /// Port of `s_BlastDiagTableNew` + the allocation in `BlastExtendWordNew`.
    pub fn new(query_length: i32, window_size: i32) -> DiagTable {
        let mut len: i32 = 1;
        while len < query_length + window_size {
            len <<= 1;
        }
        DiagTable {
            hit_level: vec![DiagStruct::default(); len as usize],
            diag_mask: len - 1,
            offset: window_size,
            window: window_size,
            multiple_hits: window_size > 0,
        }
    }

    /// Port of `s_BlastDiagClear`.
    fn clear(&mut self) {
        self.offset = self.window;
        for d in &mut self.hit_level {
            d.flag = false;
            d.last_hit = -self.window;
        }
    }

    /// Port of `Blast_ExtendWordExit` (diag table branch).
    pub fn exit(&mut self, subject_length: i32) {
        if self.offset >= INT4_MAX / 4 {
            self.offset = self.window;
            self.clear();
        } else {
            self.offset += subject_length + self.window;
        }
    }
}

/// `BlastUngappedCutoffs` for the (single) query context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UngappedCutoffs {
    /// `x_dropoff`.
    pub x_dropoff: i32,
    /// `cutoff_score`.
    pub cutoff_score: i32,
}

/// Per-thread mutable state of the word finder (`Blast_ExtendWord`, offset pair buffer,
/// `BlastInitHitList`).
#[derive(Clone, Debug)]
pub struct WordFinderScratch {
    pub diag: DiagTable,
    pub offset_pairs: Vec<OffsetPair>,
    pub init_hits: Vec<InitHsp>,
    pad: Vec<u8>,
}

impl WordFinderScratch {
    pub fn new(lookup: &AaLookup, query_length: i32, window_size: i32) -> WordFinderScratch {
        WordFinderScratch {
            diag: DiagTable::new(query_length, window_size),
            offset_pairs: vec![OffsetPair::default(); lookup.offset_array_size()],
            init_hits: Vec::new(),
            pad: Vec::new(),
        }
    }
}

/// Port of `BlastAaWordFinder` for one subject (one chunk, `seq_ranges = [(0, len)]`):
/// runs the one- or two-hit word finder and sorts the initial hits with
/// `Blast_InitHitListSortByScore`. Results are left in `scratch.init_hits`.
pub fn aa_word_finder(
    lookup: &AaLookup,
    query: &[u8],
    subject: &[u8],
    cutoffs: UngappedCutoffs,
    scratch: &mut WordFinderScratch,
) {
    scratch.init_hits.clear();
    let matrix: &Matrix32 = &lookup.matrix;
    let wordsize = lookup.word_length;
    if subject.len() < wordsize {
        // NCBI scans one word that runs into the sentinel byte and the following database
        // sequence. A single word position cannot give two hits on one diagonal, so the
        // two-hit finder produces nothing; the one-hit finder sees the sentinel (0) and,
        // for subjects shorter than wordsize - 1, zero padding instead of the next sequence.
        if scratch.diag.multiple_hits {
            scratch.diag.exit(subject.len() as i32);
            return;
        }
        let mut pad = std::mem::take(&mut scratch.pad);
        pad.clear();
        pad.extend_from_slice(subject);
        pad.resize(wordsize, 0);
        s_one_hit(lookup, matrix, query, &pad, subject.len() as i32, cutoffs, scratch);
        scratch.pad = pad;
    } else if scratch.diag.multiple_hits {
        s_two_hit(lookup, matrix, query, subject, cutoffs, scratch);
    } else {
        let len = subject.len() as i32;
        s_one_hit(lookup, matrix, query, subject, len, cutoffs, scratch);
    }
    init_hitlist_sort_by_score(&mut scratch.init_hits);
}

/// Port of `score_compare_match` (blast_extend.c).
#[inline]
pub fn score_compare_match(h1: &InitHsp, h2: &InitHsp) -> std::cmp::Ordering {
    let (a, b) = match (&h1.ungapped, &h2.ungapped) {
        (None, None) => return std::cmp::Ordering::Equal,
        (None, _) => return std::cmp::Ordering::Greater,
        (_, None) => return std::cmp::Ordering::Less,
        (Some(a), Some(b)) => (a, b),
    };
    b.score
        .cmp(&a.score)
        .then(a.s_start.cmp(&b.s_start))
        .then(b.length.cmp(&a.length))
        .then(a.q_start.cmp(&b.q_start))
}

/// Port of `Blast_InitHitListSortByScore`. glibc's qsort is a stable merge sort for these
/// sizes, so ties keep insertion order.
pub fn init_hitlist_sort_by_score(hits: &mut [InitHsp]) {
    hits.sort_by(score_compare_match);
}

/// Port of `BlastSaveInitHsp`.
#[inline]
fn save_init_hsp(
    hits: &mut Vec<InitHsp>,
    q_start: i32,
    s_start: i32,
    q_off: i32,
    s_off: i32,
    len: i32,
    score: i32,
) {
    hits.push(InitHsp {
        q_off,
        s_off,
        ungapped: Some(UngappedData {
            q_start,
            s_start,
            length: len,
            score,
        }),
    });
}

/// Port of `s_BlastAaWordFinder_TwoHit` (single query context at offset 0), with the
/// subject scan (`s_BlastAaScanSubject`) fused in: NCBI scans word hits into a batch and then
/// processes the batch in order, which is the same sequence of operations as processing each
/// hit as it is found. Requires `subject.len() >= word_length`.
fn s_two_hit(
    lookup: &AaLookup,
    matrix: &Matrix32,
    query: &[u8],
    subject: &[u8],
    cutoffs: UngappedCutoffs,
    scratch: &mut WordFinderScratch,
) {
    let wordsize = lookup.word_length as i32;
    let w = lookup.word_length;
    let WordFinderScratch {
        diag, init_hits, ..
    } = scratch;
    let diag_offset = diag.offset;
    let diag_mask = diag.diag_mask;
    let window = diag.window;
    let diag_array = &mut diag.hit_level[..];
    let charsize = lookup.charsize;
    let mask = lookup.mask;

    let mut index = 0u32;
    for &c in &subject[..w - 1] {
        index = (index << charsize) | c as u32;
    }
    for (s_pos, &c) in subject[w - 1..].iter().enumerate() {
        index = ((index << charsize) | c as u32) & mask;
        if !lookup.pv_test(index) {
            continue;
        }
        let subject_offset = s_pos as i32;
        for &q in lookup.cell(index) {
            let query_offset = q as i32;
            let diag_coord = (query_offset.wrapping_sub(subject_offset) & diag_mask) as usize;
            let d = &mut diag_array[diag_coord];

            if d.flag {
                if subject_offset + diag_offset < d.last_hit {
                    continue;
                }
                d.last_hit = subject_offset + diag_offset;
                d.flag = false;
            } else {
                let last_hit = d.last_hit - diag_offset;
                let diff = subject_offset.wrapping_sub(last_hit);

                if diff >= window {
                    d.last_hit = subject_offset + diag_offset;
                    continue;
                }
                if diff < wordsize {
                    continue;
                }
                // The "last hit belongs to a previous concatenated query" test compares
                // unsigned values against context offset 0 and can never fire here.

                let ext = s_extend_two_hit(
                    matrix,
                    subject,
                    query,
                    last_hit + wordsize,
                    subject_offset,
                    query_offset,
                    cutoffs.x_dropoff,
                    wordsize,
                );

                if ext.score >= cutoffs.cutoff_score {
                    save_init_hsp(
                        init_hits,
                        ext.hsp_q,
                        ext.hsp_s,
                        query_offset,
                        subject_offset,
                        ext.hsp_len,
                        ext.score,
                    );
                }

                if ext.right_extend {
                    d.flag = true;
                    d.last_hit = ext.s_last_off - (wordsize - 1) + diag_offset;
                } else {
                    d.last_hit = subject_offset + diag_offset;
                }
            }
        }
    }

    diag.exit(subject.len() as i32);
}

/// Port of `s_BlastAaWordFinder_OneHit` (single query context at offset 0). `subject` may
/// be padded past `subject_length` for the scan.
fn s_one_hit(
    lookup: &AaLookup,
    matrix: &Matrix32,
    query: &[u8],
    subject: &[u8],
    subject_length: i32,
    cutoffs: UngappedCutoffs,
    scratch: &mut WordFinderScratch,
) {
    let wordsize = lookup.word_length as i32;
    let seq_ranges = [(0i32, subject_length)];
    let WordFinderScratch {
        diag,
        offset_pairs,
        init_hits,
        ..
    } = scratch;
    let diag_offset = diag.offset;
    let diag_mask = diag.diag_mask;
    let diag_array = &mut diag.hit_level[..];

    let mut scan_range = [0i32, seq_ranges[0].0, seq_ranges[0].1 - wordsize];

    while scan_range[1] <= scan_range[2] {
        let hits = aa_scan_subject(lookup, subject, &seq_ranges, offset_pairs, &mut scan_range);
        for pair in &offset_pairs[..hits] {
            let query_offset = pair.q_off as i32;
            let subject_offset = pair.s_off as i32;
            let diag_coord = (subject_offset.wrapping_sub(query_offset) & diag_mask) as usize;
            let d = &mut diag_array[diag_coord];
            let diff = subject_offset - (d.last_hit - diag_offset);

            if diff >= 0 {
                let ext = s_extend_one_hit(
                    matrix,
                    &subject[..subject_length.max(0) as usize],
                    subject,
                    query,
                    subject_offset,
                    query_offset,
                    cutoffs.x_dropoff,
                    wordsize,
                );
                if ext.score >= cutoffs.cutoff_score {
                    save_init_hsp(
                        init_hits,
                        ext.hsp_q,
                        ext.hsp_s,
                        query_offset,
                        subject_offset,
                        ext.hsp_len,
                        ext.score,
                    );
                }
                d.last_hit = ext.s_last_off - (wordsize - 1) + diag_offset;
            }
        }
    }

    diag.exit(subject_length);
}

/// Result of an ungapped extension.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Extension {
    pub score: i32,
    pub hsp_q: i32,
    pub hsp_s: i32,
    pub hsp_len: i32,
    pub right_extend: bool,
    pub s_last_off: i32,
}

/// Port of `s_BlastAaExtendRight`. Returns `(maxscore, length, s_last_off)`.
#[inline]
fn s_extend_right(
    matrix: &Matrix32,
    subject: &[u8],
    query: &[u8],
    s_off: i32,
    q_off: i32,
    dropoff: i32,
    mut maxscore: i32,
) -> (i32, i32, i32) {
    let n = (subject.len() as i32 - s_off).min(query.len() as i32 - q_off);
    let mut best_i = -1;
    let mut score = maxscore;
    let mut i = 0;
    if n > 0 {
        let qs = &query[q_off as usize..(q_off + n) as usize];
        let ss = &subject[s_off as usize..(s_off + n) as usize];
        for (&q, &s) in qs.iter().zip(ss) {
            score += matrix[(q & 31) as usize][(s & 31) as usize];
            if score > maxscore {
                maxscore = score;
                best_i = i;
            }
            if score <= 0 || (maxscore - score) >= dropoff {
                break;
            }
            i += 1;
        }
    }
    (maxscore, best_i + 1, s_off + i)
}

/// Port of `s_BlastAaExtendLeft`. Returns `(maxscore, length)`.
#[inline]
fn s_extend_left(
    matrix: &Matrix32,
    subject: &[u8],
    query: &[u8],
    s_off: i32,
    q_off: i32,
    dropoff: i32,
    mut maxscore: i32,
) -> (i32, i32) {
    let n = s_off.min(q_off);
    let mut best_i = n + 1;
    if n >= 0 {
        let qs = &query[(q_off - n) as usize..=q_off as usize];
        let ss = &subject[(s_off - n) as usize..=s_off as usize];
        let mut score = maxscore;
        let mut i = n;
        for (&q, &s) in qs.iter().rev().zip(ss.iter().rev()) {
            score += matrix[(q & 31) as usize][(s & 31) as usize];
            if score > maxscore {
                maxscore = score;
                best_i = i;
            }
            if (maxscore - score) >= dropoff {
                break;
            }
            i -= 1;
        }
    }
    (maxscore, n - best_i + 1)
}

/// Port of `s_BlastAaExtendTwoHit` (non-PSSM).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn s_extend_two_hit(
    matrix: &Matrix32,
    subject: &[u8],
    query: &[u8],
    s_left_off: i32,
    mut s_right_off: i32,
    mut q_right_off: i32,
    dropoff: i32,
    word_size: i32,
) -> Extension {
    let mut left_score = 0;
    let mut right_d = 0;
    let mut score = 0;
    for i in 0..word_size {
        let q = query[(q_right_off + i) as usize] as usize;
        let s = subject[(s_right_off + i) as usize] as usize;
        score += matrix[q & 31][s & 31];
        if score > left_score {
            left_score = score;
            right_d = i + 1;
        }
    }
    q_right_off += right_d;
    s_right_off += right_d;

    let mut right_d = 0;
    let mut right_score = 0;
    let mut right_extend = false;
    let mut s_last_off = s_right_off;

    let (left_score, left_d) = s_extend_left(
        matrix,
        subject,
        query,
        s_right_off - 1,
        q_right_off - 1,
        dropoff,
        0,
    );

    if left_d >= (s_right_off - s_left_off) {
        right_extend = true;
        let (rs, rd, sl) = s_extend_right(
            matrix,
            subject,
            query,
            s_right_off,
            q_right_off,
            dropoff,
            left_score,
        );
        right_score = rs;
        right_d = rd;
        s_last_off = sl;
    }

    Extension {
        score: left_score.max(right_score),
        hsp_q: q_right_off - left_d,
        hsp_s: s_right_off - left_d,
        hsp_len: left_d + right_d,
        right_extend,
        s_last_off,
    }
}

/// Port of `s_BlastAaExtendOneHit` (non-PSSM). `subject` is the real sequence (its length
/// bounds the extensions); `scan_subject` may carry padding for the initial word.
#[allow(clippy::too_many_arguments)]
fn s_extend_one_hit(
    matrix: &Matrix32,
    subject: &[u8],
    scan_subject: &[u8],
    query: &[u8],
    s_off: i32,
    q_off: i32,
    dropoff: i32,
    word_size: i32,
) -> Extension {
    let mut score = 0;
    let mut sum = 0;
    let mut q_left_off = q_off;
    let mut q_right_off = q_off + word_size;
    let mut q_best_left_off = q_off;

    for i in 0..word_size {
        let q = query[(q_off + i) as usize] as usize;
        let s = scan_subject[(s_off + i) as usize] as usize;
        sum += matrix[q & 31][s & 31];
        if sum > score {
            score = sum;
            q_best_left_off = q_left_off;
            q_right_off = q_off + i;
        } else if sum <= 0 {
            sum = 0;
            q_left_off = q_off + i + 1;
        }
    }

    let init_hit_width = q_right_off - q_left_off + 1;
    q_left_off = q_best_left_off;
    let s_left_off = q_left_off + (s_off - q_off);
    let s_right_off = q_right_off + (s_off - q_off);

    let (left_score, left_disp) = s_extend_left(
        matrix,
        scan_subject,
        query,
        s_left_off - 1,
        q_left_off - 1,
        dropoff,
        score,
    );
    let (total_score, right_disp, s_last_off) = s_extend_right(
        matrix,
        subject,
        query,
        s_right_off + 1,
        q_right_off + 1,
        dropoff,
        left_score,
    );

    Extension {
        score: total_score,
        hsp_q: q_left_off - left_disp,
        hsp_s: s_left_off - left_disp,
        hsp_len: left_disp + right_disp + init_hit_width,
        right_extend: false,
        s_last_off,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::AA_SIZE;
    use crate::lookup::ScoreMatrix;

    fn toy_matrix() -> ScoreMatrix {
        let mut m = [[-2i32; AA_SIZE]; AA_SIZE];
        for (i, row) in m.iter_mut().enumerate().take(AA_SIZE).skip(1) {
            row[i] = 5;
        }
        m
    }

    #[test]
    fn diag_table_size_is_power_of_two() {
        let d = DiagTable::new(100, 40);
        assert_eq!(d.hit_level.len(), 256);
        assert_eq!(d.diag_mask, 255);
        assert_eq!(d.offset, 40);
    }

    #[test]
    fn two_hit_identical_sequences() {
        let m = toy_matrix();
        let q: Vec<u8> = (0..20).map(|i| (i + 1) as u8).collect();
        let lut = AaLookup::new(&m, &q, &[(0, q.len() as i32 - 1)], 3, 11).unwrap();
        let mut ws = WordFinderScratch::new(&lut, q.len() as i32, 40);
        let cut = UngappedCutoffs {
            x_dropoff: 16,
            cutoff_score: 20,
        };
        aa_word_finder(&lut, &q, &q, cut, &mut ws);
        assert_eq!(ws.init_hits.len(), 1);
        let u = ws.init_hits[0].ungapped.unwrap();
        assert_eq!(
            (u.q_start, u.s_start, u.length, u.score),
            (0, 0, 20, 100)
        );
        assert_eq!((ws.init_hits[0].q_off, ws.init_hits[0].s_off), (3, 3));
        aa_word_finder(&lut, &q, &q, cut, &mut ws);
        assert_eq!(ws.init_hits.len(), 1);
    }

    #[test]
    fn short_subject_gives_nothing() {
        let m = toy_matrix();
        let q = [1u8, 2, 3, 4];
        let lut = AaLookup::new(&m, &q, &[(0, 3)], 3, 11).unwrap();
        let mut ws = WordFinderScratch::new(&lut, 4, 40);
        let cut = UngappedCutoffs {
            x_dropoff: 16,
            cutoff_score: 1,
        };
        aa_word_finder(&lut, &q, &[1, 2], cut, &mut ws);
        assert!(ws.init_hits.is_empty());
    }
}
