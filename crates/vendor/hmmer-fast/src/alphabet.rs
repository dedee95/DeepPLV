//! Amino-acid digital alphabet, identical in code assignment to Easel's eslAMINO.
//!
//! Codes: 0..19 canonical residues `ACDEFGHIKLMNPQRSTVWY`, 20 gap `-`,
//! 21 `B`, 22 `J`, 23 `Z`, 24 `O`, 25 `U`, 26 `X` (any), 27 `*` (nonresidue),
//! 28 `~` (missing data).

pub const K: usize = 20;
pub const KP: usize = 29;
pub const SYM: &[u8; KP] = b"ACDEFGHIKLMNPQRSTVWY-BJZOUX*~";
pub const GAP: u8 = 20;
pub const XCODE: u8 = 26;
pub const NONRES: u8 = 27;
pub const MISSING: u8 = 28;
/// Sentinel used in digitized sequences at position 0 and L+1.
pub const SENTINEL: u8 = 255;

pub const ILLEGAL: u8 = 253;
pub const IGNORED: u8 = 252;

/// Degeneracy table: `DEGEN[x][y]` is true if code x includes canonical residue y.
pub struct Degen {
    pub degen: [[bool; K]; KP],
    pub ndegen: [u8; KP],
}

pub const fn build_degen() -> Degen {
    let mut degen = [[false; K]; KP];
    let mut ndegen = [0u8; KP];
    let mut x = 0;
    while x < K {
        degen[x][x] = true;
        ndegen[x] = 1;
        x += 1;
    }
    // X: all
    let mut y = 0;
    while y < K {
        degen[26][y] = true;
        y += 1;
    }
    ndegen[26] = K as u8;
    // B = N|D, J = I|L, Z = Q|E, O = K, U = C
    degen[21][11] = true;
    degen[21][2] = true;
    ndegen[21] = 2;
    degen[22][7] = true;
    degen[22][9] = true;
    ndegen[22] = 2;
    degen[23][13] = true;
    degen[23][3] = true;
    ndegen[23] = 2;
    degen[24][8] = true;
    ndegen[24] = 1;
    degen[25][1] = true;
    ndegen[25] = 1;
    Degen { degen, ndegen }
}

pub static DEGEN: Degen = build_degen();

/// Input map for FASTA: letters map case-insensitively, `*` nonresidue, `~` missing,
/// `_`/`.` gap (Easel quirk), whitespace ignored, `-` and everything else illegal.
pub const fn build_seq_inmap() -> [u8; 256] {
    let mut m = [ILLEGAL; 256];
    let mut x = 0;
    while x < KP {
        let c = SYM[x];
        m[c as usize] = x as u8;
        if c >= b'A' && c <= b'Z' {
            m[(c + 32) as usize] = x as u8;
        }
        x += 1;
    }
    // Easel's amino inmap: '_' and '.' are gap synonyms; FASTA forbids '-' only.
    m[b'_' as usize] = GAP;
    m[b'.' as usize] = GAP;
    m[b'-' as usize] = ILLEGAL;
    m[b'*' as usize] = NONRES;
    m[b' ' as usize] = IGNORED;
    m[b'\t' as usize] = IGNORED;
    m[b'\n' as usize] = IGNORED;
    m[b'\r' as usize] = IGNORED;
    m
}

pub static SEQ_INMAP: [u8; 256] = build_seq_inmap();

#[inline]
pub fn is_residue(x: u8) -> bool {
    (x as usize) < K || (x as usize > K && (x as usize) <= KP - 3)
}

#[inline]
pub fn is_canonical(x: u8) -> bool {
    (x as usize) < K
}

/// Easel esl_abc_FExpectScore: expected score of a degenerate symbol.
pub fn fexpect_score(x: usize, sc: &[f32], p: &[f32]) -> f32 {
    if !is_residue(x as u8) {
        return 0.0;
    }
    let mut result = 0.0f32;
    let mut denom = 0.0f32;
    for i in 0..K {
        if DEGEN.degen[x][i] {
            result += sc[i] * p[i];
            denom += p[i];
        }
    }
    result / denom
}

/// Easel esl_abc_FExpectScVec: fill degenerate-symbol scores in place.
pub fn fexpect_sc_vec(sc: &mut [f32], p: &[f32]) {
    for x in (K + 1)..=(KP - 3) {
        sc[x] = fexpect_score(x, sc, p);
    }
}

/// Map a digital code back to its uppercase display character.
#[inline]
pub fn sym(x: u8) -> u8 {
    SYM[x as usize]
}
