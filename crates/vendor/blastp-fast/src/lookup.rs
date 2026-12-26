//! Standard protein lookup table: port of blast_aalookup.c / blast_lookup.c
//! (`BlastAaLookupTableNew`, `BlastAaLookupIndexQuery`, `BlastAaLookupFinalize`).
//!
//! blastp 2.9.0 only switches to the compressed-alphabet table for word sizes > 5
//! (`BLAST_FillLookupTableOptions`), so the compressed table is not ported; word sizes > 5
//! are rejected.
//!
//! The thick backbone / overflow split of NCBI only changes the storage, not the order in
//! which hits come out of a cell, so cells are stored as one CSR array (`start`, `hits`).

use crate::alphabet::AA_SIZE;

/// `AA_HITS_PER_CELL`.
pub const AA_HITS_PER_CELL: usize = 3;
/// `OFFSET_ARRAY_SIZE` (lookup_wrap.h).
pub const OFFSET_ARRAY_SIZE: usize = 4096;
/// `PV_ARRAY_BTS`.
pub const PV_ARRAY_BTS: u32 = 5;
const PV_ARRAY_MASK: u32 = 31;

/// Substitution matrix as the lookup / word finder see it (`sbp->matrix->data`).
pub type ScoreMatrix = [[i32; AA_SIZE]; AA_SIZE];

/// `ScoreMatrix` padded to 32x32 so that residue codes masked with 31 index it without
/// bounds checks; the padding (never reached by valid NCBIstdaa codes) is BLAST_SCORE_MIN.
pub type Matrix32 = [[i32; 32]; 32];

/// Builds the padded copy of `m`.
pub fn pad_matrix(m: &ScoreMatrix) -> Matrix32 {
    let mut p = [[i16::MIN as i32; 32]; 32];
    for i in 0..AA_SIZE {
        p[i][..AA_SIZE].copy_from_slice(&m[i]);
    }
    p
}

/// `BlastAaLookupTable` after `BlastAaLookupFinalize`.
#[derive(Clone, Debug)]
pub struct AaLookup {
    /// `word_length`.
    pub word_length: usize,
    /// `charsize` (bits per residue).
    pub charsize: u32,
    /// `mask`.
    pub mask: u32,
    /// `backbone_size`.
    pub backbone_size: usize,
    /// `threshold`.
    pub threshold: i32,
    /// `longest_chain`.
    pub longest_chain: usize,
    /// `pv` bit array.
    pub pv: Vec<u32>,
    /// Cell `i` holds `hits[start[i]..start[i + 1]]`.
    pub start: Vec<u32>,
    /// Query offsets in NCBI chain order.
    pub hits: Vec<u32>,
    /// The matrix the table was built with, padded (used by the word finder).
    pub matrix: Box<Matrix32>,
}

/// Port of `ComputeTableIndex` (blast_lookup.h).
#[inline]
pub fn compute_table_index(wordsize: usize, charsize: u32, word: &[u8]) -> u32 {
    let mut index = 0u32;
    for &c in &word[..wordsize] {
        index = (index << charsize) | c as u32;
    }
    index
}

/// `ilog2(BLASTAA_SIZE) + 1`.
const fn aa_charsize() -> u32 {
    let mut n = AA_SIZE as u32;
    let mut lg = 0;
    while n > 1 {
        n >>= 1;
        lg += 1;
    }
    lg + 1
}

impl AaLookup {
    /// Port of `LookupTableWrapInit` for `eAaLookupTable`: `BlastAaLookupTableNew`,
    /// `BlastAaLookupIndexQuery` (non-PSSM, query_bias 0) and `BlastAaLookupFinalize`.
    /// `locations` are the inclusive query ranges to index (`lookup_segments`).
    pub fn new(
        matrix: &ScoreMatrix,
        query: &[u8],
        locations: &[(i32, i32)],
        word_size: usize,
        threshold: i32,
    ) -> Result<AaLookup, String> {
        if !(1..=5).contains(&word_size) {
            return Err(format!(
                "word size {word_size} not supported by the standard protein lookup table"
            ));
        }
        let charsize = aa_charsize();
        let mut backbone_size = 0usize;
        for i in 0..word_size {
            backbone_size |= (AA_SIZE - 1) << (i as u32 * charsize);
        }
        backbone_size += 1;
        let mask = ((1u64 << (word_size as u32 * charsize)) - 1) as u32;

        let mut adds: Vec<(u32, u32)> = Vec::new();
        s_add_neighboring_words(
            matrix, query, locations, word_size, charsize, threshold, &mut adds,
        );

        let mut counts = vec![0u32; backbone_size + 1];
        for &(idx, _) in &adds {
            counts[idx as usize + 1] += 1;
        }
        let longest_chain = counts.iter().copied().max().unwrap_or(0) as usize;
        for i in 0..backbone_size {
            counts[i + 1] += counts[i];
        }
        let start = counts;
        let mut fill: Vec<u32> = start[..backbone_size].to_vec();
        let mut hits = vec![0u32; adds.len()];
        for &(idx, off) in &adds {
            let f = &mut fill[idx as usize];
            hits[*f as usize] = off;
            *f += 1;
        }
        let mut pv = vec![0u32; (backbone_size >> PV_ARRAY_BTS) + 1];
        for i in 0..backbone_size {
            if start[i + 1] > start[i] {
                pv[i >> PV_ARRAY_BTS] |= 1u32 << (i as u32 & PV_ARRAY_MASK);
            }
        }
        Ok(AaLookup {
            word_length: word_size,
            charsize,
            mask,
            backbone_size,
            threshold,
            longest_chain,
            pv,
            start,
            hits,
            matrix: Box::new(pad_matrix(matrix)),
        })
    }

    /// `PV_TEST`.
    #[inline(always)]
    pub fn pv_test(&self, index: u32) -> bool {
        self.pv[(index >> PV_ARRAY_BTS) as usize] & (1u32 << (index & PV_ARRAY_MASK)) != 0
    }

    /// Query offsets stored in backbone cell `index`, in NCBI order.
    #[inline(always)]
    pub fn cell(&self, index: u32) -> &[u32] {
        let i = index as usize;
        &self.hits[self.start[i] as usize..self.start[i + 1] as usize]
    }

    /// Port of `GetOffsetArraySize` for `eAaLookupTable`.
    pub fn offset_array_size(&self) -> usize {
        OFFSET_ARRAY_SIZE + self.longest_chain
    }
}

/// Port of `BlastLookupIndexQueryExactMatches` (blast_lookup.c): for every exact word
/// index, the query offsets in insertion order.
fn s_index_exact_matches(
    query: &[u8],
    locations: &[(i32, i32)],
    word_length: usize,
    charsize: u32,
) -> Vec<(u32, u32)> {
    let invalid_mask: u8 = (0xffu32 << charsize) as u8;
    let w = word_length as i32;
    let mut out = Vec::new();
    for &(from, to) in locations {
        if w > to - from + 1 {
            continue;
        }
        let mut word_target = from + w;
        let mut offset = from;
        while offset <= to {
            if offset >= word_target {
                let p = (offset - w) as usize;
                out.push((
                    compute_table_index(word_length, charsize, &query[p..]),
                    (offset - w) as u32,
                ));
            }
            if query[offset as usize] & invalid_mask != 0 {
                word_target = offset + w + 1;
            }
            offset += 1;
        }
        if offset >= word_target {
            let p = (offset - w) as usize;
            out.push((
                compute_table_index(word_length, charsize, &query[p..]),
                (offset - w) as u32,
            ));
        }
    }
    out
}

/// Port of `s_AddNeighboringWords` (blast_aalookup.c). Appends `(cell index, query offset)`
/// in exactly the order `BlastLookupAddWordHit` would append to the thin backbone chains.
fn s_add_neighboring_words(
    matrix: &ScoreMatrix,
    query: &[u8],
    locations: &[(i32, i32)],
    word_length: usize,
    charsize: u32,
    threshold: i32,
    adds: &mut Vec<(u32, u32)>,
) {
    let mut row_max = [0i32; AA_SIZE];
    for (i, row) in matrix.iter().enumerate().take(AA_SIZE) {
        row_max[i] = row[0];
        for &val in row.iter().take(AA_SIZE).skip(1) {
            row_max[i] = row_max[i].max(val);
        }
    }

    let mut exact = s_index_exact_matches(query, locations, word_length, charsize);
    exact.sort_by_key(|&(idx, _)| idx);

    let mut i = 0;
    while i < exact.len() {
        let idx = exact[i].0;
        let mut j = i;
        while j < exact.len() && exact[j].0 == idx {
            j += 1;
        }
        let offsets: Vec<u32> = exact[i..j].iter().map(|&(_, o)| o).collect();
        s_add_word_hits(
            matrix, query, &offsets, &row_max, word_length, charsize, threshold, adds,
        );
        i = j;
    }
}

/// Port of `s_AddWordHits`.
#[allow(clippy::too_many_arguments)]
fn s_add_word_hits(
    matrix: &ScoreMatrix,
    query: &[u8],
    offset_list: &[u32],
    row_max: &[i32; AA_SIZE],
    word_length: usize,
    charsize: u32,
    threshold: i32,
    adds: &mut Vec<(u32, u32)>,
) {
    let p = offset_list[0] as usize;
    let w = &query[p..p + word_length];

    let mut score = matrix[w[0] as usize][w[0] as usize];
    for i in 1..word_length {
        score += matrix[w[i] as usize][w[i] as usize];
    }

    if threshold == 0 || score < threshold {
        let index = compute_table_index(word_length, charsize, w);
        for &o in offset_list {
            adds.push((index, o));
        }
    }

    if threshold == 0 {
        return;
    }

    let mut score = row_max[w[0] as usize];
    for i in 1..word_length {
        score += row_max[w[i] as usize];
    }

    let mut subject_word = [0u8; 8];
    s_add_word_hits_core(
        matrix,
        row_max,
        w,
        &mut subject_word,
        offset_list,
        word_length,
        charsize,
        threshold,
        score,
        0,
        adds,
    );
}

/// Port of `s_AddWordHitsCore`.
#[allow(clippy::too_many_arguments)]
fn s_add_word_hits_core(
    matrix: &ScoreMatrix,
    row_max: &[i32; AA_SIZE],
    query_word: &[u8],
    subject_word: &mut [u8; 8],
    offset_list: &[u32],
    wordsize: usize,
    charsize: u32,
    threshold: i32,
    score: i32,
    current_pos: usize,
    adds: &mut Vec<(u32, u32)>,
) {
    let qc = query_word[current_pos] as usize;
    let score = score - row_max[qc];
    let row = &matrix[qc];

    if current_pos == wordsize - 1 {
        for (i, &val) in row.iter().enumerate().take(AA_SIZE) {
            if score + val >= threshold {
                subject_word[current_pos] = i as u8;
                let index = compute_table_index(wordsize, charsize, &subject_word[..]);
                for &o in offset_list {
                    adds.push((index, o));
                }
            }
        }
        return;
    }

    for (i, &val) in row.iter().enumerate().take(AA_SIZE) {
        if score + val >= threshold {
            subject_word[current_pos] = i as u8;
            s_add_word_hits_core(
                matrix,
                row_max,
                query_word,
                subject_word,
                offset_list,
                wordsize,
                charsize,
                threshold,
                score + val,
                current_pos + 1,
                adds,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy_matrix() -> ScoreMatrix {
        let mut m = [[-1i32; AA_SIZE]; AA_SIZE];
        for (i, row) in m.iter_mut().enumerate().take(AA_SIZE) {
            row[i] = 5;
            row[0] = -32768;
        }
        m[0].fill(-32768);
        m
    }

    #[test]
    fn geometry_matches_ncbi() {
        let m = toy_matrix();
        let lut = AaLookup::new(&m, &[1, 2, 3], &[(0, 2)], 3, 11).unwrap();
        assert_eq!(lut.charsize, 5);
        assert_eq!(lut.backbone_size, (27 << 10 | 27 << 5 | 27) + 1);
        assert_eq!(lut.mask, (1 << 15) - 1);
    }

    #[test]
    fn exact_word_order_and_neighbours() {
        let m = toy_matrix();
        let q = [1u8, 2, 3, 1, 2, 3, 4];
        let lut = AaLookup::new(&m, &q, &[(0, 6)], 3, 13).unwrap();
        let abc = compute_table_index(3, 5, &[1, 2, 3]);
        assert_eq!(lut.cell(abc), &[0, 3]);
        // one mismatch: 5 + 5 - 1 = 9 < 13, so only exact words (self score 15 >= 13)
        let abd = compute_table_index(3, 5, &[1, 2, 4]);
        assert!(lut.cell(abd).is_empty());
        let lut = AaLookup::new(&m, &q, &[(0, 6)], 3, 9).unwrap();
        assert_eq!(lut.cell(abd), &[0, 3]);
        let bcd = compute_table_index(3, 5, &[2, 3, 4]);
        assert_eq!(lut.cell(bcd), &[1, 4]);
    }

    #[test]
    fn below_threshold_self_score_still_indexed() {
        let m = toy_matrix();
        let q = [1u8, 2, 3];
        let lut = AaLookup::new(&m, &q, &[(0, 2)], 3, 16).unwrap();
        let abc = compute_table_index(3, 5, &q);
        assert_eq!(lut.cell(abc), &[0]);
        assert_eq!(lut.longest_chain, 1);
    }
}
