//! NCBIstdaa protein alphabet (the 28-letter encoding used by BLAST databases and the core).

pub const AA_SIZE: usize = 28;

/// Letters in NCBIstdaa order: index 0 is the gap / sentinel byte.
pub const NCBISTDAA: &[u8; AA_SIZE] = b"-ABCDEFGHIKLMNPQRSTVWXYZU*OJ";

pub const GAP: u8 = 0;
pub const X: u8 = 21;
pub const STOP: u8 = 25;

const fn build_table() -> [u8; 256] {
    let mut t = [255u8; 256];
    let mut i = 0;
    while i < AA_SIZE {
        let c = NCBISTDAA[i];
        t[c as usize] = i as u8;
        if c >= b'A' && c <= b'Z' {
            t[(c + 32) as usize] = i as u8;
        }
        i += 1;
    }
    t
}

/// ASCII -> NCBIstdaa; 255 marks a byte that is not a residue letter.
pub static ASCII_TO_STDAA: [u8; 256] = build_table();

/// Encode one ASCII residue. Unknown letters map to X.
#[inline]
pub fn encode_residue(c: u8) -> u8 {
    let v = ASCII_TO_STDAA[c as usize];
    if v == 255 {
        X
    } else {
        v
    }
}

pub fn encode(seq: &[u8]) -> Vec<u8> {
    seq.iter().map(|&c| encode_residue(c)).collect()
}

#[inline]
pub fn decode_residue(code: u8) -> u8 {
    NCBISTDAA.get(code as usize).copied().unwrap_or(b'X')
}

pub fn decode(seq: &[u8]) -> Vec<u8> {
    seq.iter().map(|&c| decode_residue(c)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let s = b"ACDEFGHIKLMNPQRSTVWYBZXUOJ*";
        assert_eq!(decode(&encode(s)), s.to_vec());
        assert_eq!(encode(b"a"), vec![1]);
        assert_eq!(encode_residue(b'-'), 0);
    }
}
