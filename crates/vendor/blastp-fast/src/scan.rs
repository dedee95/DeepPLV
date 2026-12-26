//! Subject scanning against the protein lookup table: port of blast_aascan.c
//! (`s_BlastAaScanSubject` / `s_BlastSmallAaScanSubject`, identical semantics; the small-bone
//! variant only stores offsets as Uint2) and `s_DetermineScanningOffsets` (masksubj.inl).

use crate::lookup::AaLookup;

/// `BlastOffsetPair` (qs_offsets view).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OffsetPair {
    pub q_off: u32,
    pub s_off: u32,
}

/// Port of `s_DetermineScanningOffsets` (masksubj.inl). `range` is
/// `[seq range index, first word start, last word start]`; `seq_ranges` are half-open
/// `[left, right)` subject ranges (`subject->seq_ranges`).
#[inline]
pub fn determine_scanning_offsets(
    seq_ranges: &[(i32, i32)],
    word_length: i32,
    lut_word_length: i32,
    range: &mut [i32; 3],
) -> bool {
    while range[1] > range[2] {
        range[0] += 1;
        if range[0] >= seq_ranges.len() as i32 {
            return false;
        }
        let r = seq_ranges[range[0] as usize];
        range[1] = r.0 + word_length - lut_word_length;
        range[2] = r.1 - lut_word_length;
    }
    true
}

/// Port of `s_BlastAaScanSubject` / `s_BlastSmallAaScanSubject`: fills `offset_pairs` with
/// up to `offset_pairs.len()` word hits starting at `range[1]`, returning how many were
/// written; `range` is updated so the next call resumes where this one stopped.
///
/// `subject` must be readable up to `range[2] + word_length - 1` for every range scanned.
pub fn aa_scan_subject(
    lookup: &AaLookup,
    subject: &[u8],
    seq_ranges: &[(i32, i32)],
    offset_pairs: &mut [OffsetPair],
    range: &mut [i32; 3],
) -> usize {
    let word_length = lookup.word_length;
    let charsize = lookup.charsize;
    let mask = lookup.mask;
    let array_size = offset_pairs.len();
    let mut totalhits = 0usize;

    while determine_scanning_offsets(seq_ranges, word_length as i32, word_length as i32, range) {
        let s_first = range[1] as usize;
        let s_last = range[2] as usize;

        let mut index = 0u32;
        for &c in &subject[s_first..s_first + word_length - 1] {
            index = (index << charsize) | c as u32;
        }

        let mut s = s_first;
        while s <= s_last {
            index = ((index << charsize) | subject[s + word_length - 1] as u32) & mask;

            if lookup.pv_test(index) {
                let src = lookup.cell(index);
                let numhits = src.len();
                debug_assert!(numhits != 0);
                if numhits <= array_size - totalhits {
                    let s_off = s as u32;
                    for (dst, &q) in offset_pairs[totalhits..totalhits + numhits]
                        .iter_mut()
                        .zip(src)
                    {
                        *dst = OffsetPair { q_off: q, s_off };
                    }
                    totalhits += numhits;
                } else {
                    range[1] = s as i32;
                    return totalhits;
                }
            }
            s += 1;
        }
        range[1] = s as i32;
    }
    totalhits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::AA_SIZE;

    fn toy() -> AaLookup {
        let mut m = [[-1i32; AA_SIZE]; AA_SIZE];
        for (i, row) in m.iter_mut().enumerate().take(AA_SIZE).skip(1) {
            row[i] = 5;
        }
        AaLookup::new(&m, &[1, 2, 3, 4], &[(0, 3)], 3, 15).unwrap()
    }

    #[test]
    fn scan_finds_words_in_subject_order() {
        let lut = toy();
        let subj = [9u8, 1, 2, 3, 4, 1, 2, 3];
        let mut out = vec![OffsetPair::default(); 16];
        let mut range = [0, 0, subj.len() as i32 - 3];
        let n = aa_scan_subject(&lut, &subj, &[(0, subj.len() as i32)], &mut out, &mut range);
        assert_eq!(
            &out[..n],
            &[
                OffsetPair { q_off: 0, s_off: 1 },
                OffsetPair { q_off: 1, s_off: 2 },
                OffsetPair { q_off: 0, s_off: 5 }
            ]
        );
        assert!(range[1] > range[2]);
    }

    #[test]
    fn scan_resumes_when_array_full() {
        let lut = toy();
        let subj = [1u8, 2, 3, 4, 1, 2, 3];
        let mut out = vec![OffsetPair::default(); 1];
        let mut range = [0, 0, subj.len() as i32 - 3];
        let ranges = [(0, subj.len() as i32)];
        let mut all = Vec::new();
        while range[1] <= range[2] {
            let n = aa_scan_subject(&lut, &subj, &ranges, &mut out, &mut range);
            all.extend_from_slice(&out[..n]);
        }
        assert_eq!(all.len(), 3);
        assert_eq!(all[2], OffsetPair { q_off: 0, s_off: 4 });
    }
}
