//! Nucleotide alphabet encoding (`A=0, C=1, G=2, T=3, N=4`), reverse complement,
//! and 2-bit + 1-bit ambiguity packing helpers matching NCBI `.nsq` MSB-first layout.

pub const NT_A: u8 = 0;
pub const NT_C: u8 = 1;
pub const NT_G: u8 = 2;
pub const NT_T: u8 = 3;
pub const NT_N: u8 = 4;

/// 256-byte lookup table mapping ASCII byte to compact nucleotide (`A=0, C=1, G=2, T/U=3, other=4`).
pub const ASCII_TO_NT_LUT: [u8; 256] = {
    let mut t = [NT_N; 256];
    t[b'A' as usize] = NT_A;
    t[b'a' as usize] = NT_A;
    t[b'C' as usize] = NT_C;
    t[b'c' as usize] = NT_C;
    t[b'G' as usize] = NT_G;
    t[b'g' as usize] = NT_G;
    t[b'T' as usize] = NT_T;
    t[b't' as usize] = NT_T;
    t[b'U' as usize] = NT_T;
    t[b'u' as usize] = NT_T;
    t
};

/// Map ASCII nucleotide byte (upper/lower, U->T, IUPAC ambiguities -> N=4).
#[inline(always)]
pub fn ascii_to_nt(b: u8) -> u8 {
    ASCII_TO_NT_LUT[b as usize]
}

/// Map compact nucleotide `0..=4` back to uppercase ASCII.
#[inline]
pub fn nt_to_ascii(nt: u8) -> u8 {
    match nt {
        NT_A => b'A',
        NT_C => b'C',
        NT_G => b'G',
        NT_T => b'T',
        _ => b'N',
    }
}

/// Complement a compact nucleotide (`A<->T`, `C<->G`, `N->N`).
#[inline]
pub fn complement_nt(nt: u8) -> u8 {
    if nt < 4 {
        3 - nt
    } else {
        NT_N
    }
}

/// Reverse-complement a compact nucleotide slice.
pub fn revcomp(seq: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(seq.len());
    for &b in seq.iter().rev() {
        out.push(complement_nt(b));
    }
    out
}

/// Pack a compact nucleotide slice (`0..=4`) into MSB-first 2-bit bytes (`seq_2bit`)
/// and MSB-first 1-bit ambiguity bytes (`amb_bits`) at a 64-byte-aligned offset.
/// Appends 64 bytes of zero padding to `seq_2bit` and 32 bytes to `amb_bits` so SIMD/u64
/// over-reads never cross sequence boundaries.
pub fn pack_sequence_aligned(
    seq: &[u8],
    seq_2bit: &mut Vec<u8>,
    amb_bits: &mut Vec<u8>,
) -> (usize, usize) {
    // Ensure seq_2bit is 64-byte aligned (256-base aligned), so amb_bits is 32-byte aligned.
    let rem64 = seq_2bit.len() & 63;
    if rem64 != 0 {
        seq_2bit.resize(seq_2bit.len() + (64 - rem64), 0);
    }
    let off_2bit = seq_2bit.len();
    let off_amb = off_2bit / 2;
    debug_assert_eq!(amb_bits.len(), off_amb);

    let len = seq.len();
    let n_2bit = len.div_ceil(4);
    let n_2bit_padded = (n_2bit + 64).div_ceil(64) * 64;
    let n_amb_padded = n_2bit_padded / 2;

    seq_2bit.resize(off_2bit + n_2bit_padded, 0);
    amb_bits.resize(off_amb + n_amb_padded, 0);

    let dst_2bit = &mut seq_2bit[off_2bit..];
    let dst_amb = &mut amb_bits[off_amb..];

    let full_quads = len / 4;
    for (q, out_byte) in dst_2bit.iter_mut().enumerate().take(full_quads) {
        let i = q * 4;
        let b0 = seq[i];
        let b1 = seq[i + 1];
        let b2 = seq[i + 2];
        let b3 = seq[i + 3];
        *out_byte = ((b0 & 3) << 6) | ((b1 & 3) << 4) | ((b2 & 3) << 2) | (b3 & 3);
        let amb_nibble = (((b0 >= 4) as u8) << 3)
            | (((b1 >= 4) as u8) << 2)
            | (((b2 >= 4) as u8) << 1)
            | ((b3 >= 4) as u8);
        if amb_nibble != 0 {
            let ab = q >> 1;
            if (q & 1) == 0 {
                dst_amb[ab] |= amb_nibble << 4;
            } else {
                dst_amb[ab] |= amb_nibble;
            }
        }
    }

    let tail_start = full_quads * 4;
    if tail_start < len {
        let mut byte = 0u8;
        let mut amb_nibble = 0u8;
        for k in 0..(len - tail_start) {
            let b = seq[tail_start + k];
            byte |= (b & 3) << (6 - 2 * k);
            if b >= 4 {
                amb_nibble |= 1u8 << (3 - k);
            }
        }
        dst_2bit[full_quads] = byte;
        if amb_nibble != 0 {
            let ab = full_quads >> 1;
            if (full_quads & 1) == 0 {
                dst_amb[ab] |= amb_nibble << 4;
            } else {
                dst_amb[ab] |= amb_nibble;
            }
        }
    }

    (off_2bit, off_amb)
}

/// Read single compact base (`0..=4`) from MSB-first packed `(seq_2bit, amb_bits)` at `pos`.
#[inline]
pub fn get_packed_base(seq_2bit: &[u8], amb_bits: &[u8], off_2bit: usize, pos: usize) -> u8 {
    let off_amb = off_2bit >> 1;
    let amb = (amb_bits[off_amb + (pos >> 3)] >> (7 - (pos & 7))) & 1;
    if amb != 0 {
        return NT_N;
    }
    (seq_2bit[off_2bit + (pos >> 2)] >> (6 - 2 * (pos & 3))) & 3
}

/// Unpack a range `[start..end)` from packed `(seq_2bit, amb_bits)` into compact `0..=4` bytes.
pub fn unpack_slice(
    seq_2bit: &[u8],
    amb_bits: &[u8],
    off_2bit: usize,
    start: usize,
    end: usize,
    out: &mut Vec<u8>,
) {
    out.clear();
    if end <= start {
        return;
    }
    let len = end - start;
    out.reserve(len);
    for pos in start..end {
        out.push(get_packed_base(seq_2bit, amb_bits, off_2bit, pos));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_and_unpack_roundtrip() {
        let raw = b"ACGTNacgtRYMKWSNAAATTTCCCGGG";
        let seq: Vec<u8> = raw.iter().map(|&b| ascii_to_nt(b)).collect();
        let mut s2 = Vec::new();
        let mut ab = Vec::new();
        let (o2, _) = pack_sequence_aligned(&seq, &mut s2, &mut ab);
        assert_eq!(o2 % 64, 0);
        let mut back = Vec::new();
        unpack_slice(&s2, &ab, o2, 0, seq.len(), &mut back);
        assert_eq!(back, seq);

        let rc = revcomp(&[NT_A, NT_C, NT_G, NT_T, NT_N]);
        assert_eq!(rc, vec![NT_N, NT_A, NT_C, NT_G, NT_T]);
    }
}
