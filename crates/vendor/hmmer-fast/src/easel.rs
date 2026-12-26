//! Bit-exact ports of the Easel numeric primitives HMMER's pipeline depends on.

use std::sync::OnceLock;

pub const CONST_LOG2: f64 = std::f64::consts::LN_2;
pub const CONST_LOG2_F: f32 = 0.693_147_18_f32;
pub const CONST_LOG2R: f32 = 1.442_695_04_f32;
pub const SMALLX1: f64 = 5e-9;

// ---------------------------------------------------------------- random

/// Easel's "fast" (Knuth LCG) ESL_RANDOMNESS.
#[derive(Clone, Debug)]
pub struct Randomness {
    x: u32,
    seed: u32,
}

pub fn esl_mix3(mut a: u32, mut b: u32, mut c: u32) -> u32 {
    a = a.wrapping_sub(b); a = a.wrapping_sub(c); a ^= c >> 13;
    b = b.wrapping_sub(c); b = b.wrapping_sub(a); b ^= a << 8;
    c = c.wrapping_sub(a); c = c.wrapping_sub(b); c ^= b >> 13;
    a = a.wrapping_sub(b); a = a.wrapping_sub(c); a ^= c >> 12;
    b = b.wrapping_sub(c); b = b.wrapping_sub(a); b ^= a << 16;
    c = c.wrapping_sub(a); c = c.wrapping_sub(b); c ^= b >> 5;
    a = a.wrapping_sub(b); a = a.wrapping_sub(c); a ^= c >> 3;
    b = b.wrapping_sub(c); b = b.wrapping_sub(a); b ^= a << 10;
    c = c.wrapping_sub(a); c = c.wrapping_sub(b); c ^= b >> 15;
    let _ = (a, b);
    c
}

impl Randomness {
    pub fn new_fast(seed: u32) -> Self {
        assert!(seed != 0, "seed 0 (arbitrary seed) is not supported: output must be reproducible");
        let mut r = Randomness { x: 0, seed: 0 };
        r.init(seed);
        r
    }
    pub fn init(&mut self, seed: u32) {
        self.seed = seed;
        self.x = esl_mix3(seed, 87654321, 12345678);
        if self.x == 0 {
            self.x = 42;
        }
    }
    /// Generator state (the next random() advances it).
    pub fn state(&self) -> u32 {
        self.x
    }
    pub fn reseed(&mut self) {
        let s = self.seed;
        self.init(s);
    }
    #[inline]
    pub fn random(&mut self) -> f64 {
        self.x = self.x.wrapping_mul(69069).wrapping_add(1);
        self.x as f64 / 4294967296.0
    }
    /// esl_rnd_FChoose(): sample an index from a float probability vector (double accumulation).
    pub fn fchoose(&mut self, p: &[f32]) -> usize {
        let roll = self.random();
        Self::fchoose_roll(p, roll)
    }
    /// esl_rnd_FChoose() with the roll already drawn.
    pub fn fchoose_roll(p: &[f32], roll: f64) -> usize {
        let mut norm = 0.0f64;
        let mut sum = 0.0f64;
        for &pi in p {
            norm += pi as f64;
        }
        for (i, &pi) in p.iter().enumerate() {
            sum += pi as f64;
            if roll < sum / norm {
                return i;
            }
        }
        panic!("esl_rnd_FChoose: unreached (all-zero or NaN probabilities)")
    }
}

// ---------------------------------------------------------------- stats

pub fn gumbel_surv(x: f64, mu: f64, lambda: f64) -> f64 {
    let y = lambda * (x - mu);
    let ey = -(-y).exp();
    if ey.abs() < SMALLX1 {
        -ey
    } else {
        1.0 - ey.exp()
    }
}

pub fn exp_surv(x: f64, mu: f64, lambda: f64) -> f64 {
    if x < mu {
        return 1.0;
    }
    (-lambda * (x - mu)).exp()
}

pub fn exp_logsurv(x: f64, mu: f64, lambda: f64) -> f64 {
    if x < mu {
        return 0.0;
    }
    -lambda * (x - mu)
}

// ---------------------------------------------------------------- logsum

const LOGSUM_SCALE: f32 = 1000.0;
const LOGSUM_TBL: usize = 16000;

fn logsum_table() -> &'static [f32] {
    static T: OnceLock<Vec<f32>> = OnceLock::new();
    T.get_or_init(|| {
        (0..LOGSUM_TBL)
            .map(|i| (1.0f64 + (-(i as f64) / LOGSUM_SCALE as f64).exp()).ln() as f32)
            .collect()
    })
}

/// p7_FLogsum(): table-driven log(e^a + e^b).
#[inline]
pub fn flogsum(a: f32, b: f32) -> f32 {
    let max = if a > b { a } else { b };
    let min = if a < b { a } else { b };
    if min == f32::NEG_INFINITY || (max - min) >= 15.7f32 {
        max
    } else {
        max + logsum_table()[((max - min) * LOGSUM_SCALE) as i32 as usize]
    }
}

// ---------------------------------------------------------------- vector-math emulation

/// Scalar, bit-identical emulation of Easel's esl_sse_expf() for one lane.
#[inline]
pub fn sse_expf(x0: f32) -> f32 {
    const P: [f32; 6] = [
        1.987_569_150_0e-4, 1.398_199_950_7e-3, 8.333_451_907_3e-3,
        4.166_579_589_4e-2, 1.666_666_545_9e-1, 5.000_000_120_1e-1,
    ];
    const C0: f32 = 0.693_359_375;
    const C1: f32 = -2.121_944_40e-4;
    const MAXLOGF: f32 = 88.376_262_664_794_9;
    const MINLOGF: f32 = -88.376_262_664_794_9;
    let maxmask = x0 > MAXLOGF;
    let minmask = x0 <= MINLOGF;
    let mut fx = x0 * CONST_LOG2R;
    fx = fx + 0.5f32;
    let k = cvtt(fx);
    let tmp = k as f32;
    let m = if tmp > fx { 1.0f32 } else { 0.0f32 };
    fx = tmp - m;
    let k = cvtt(fx);
    let tmp = fx * C0;
    let z = fx * C1;
    let mut x = x0 - tmp;
    x = x - z;
    let z = x * x;
    let mut y = P[0];
    y = y * x;
    y = y + P[1]; y = y * x;
    y = y + P[2]; y = y * x;
    y = y + P[3]; y = y * x;
    y = y + P[4]; y = y * x;
    y = y + P[5]; y = y * z;
    y = y + x;
    y = y + 1.0f32;
    let kk = (k.wrapping_add(127) as u32) << 23;
    let p2 = f32::from_bits(kk);
    y = y * p2;
    if maxmask {
        y = f32::INFINITY;
    }
    if minmask {
        y = 0.0;
    }
    y
}

/// _mm_cvttps_epi32 semantics: truncate; out of range/NaN -> 0x80000000.
#[inline]
fn cvtt(f: f32) -> i32 {
    if f.is_nan() || f >= 2147483648.0f32 || f < -2147483648.0f32 {
        i32::MIN
    } else {
        f as i32
    }
}

/// Scalar, bit-identical emulation of Easel's esl_sse_logf() for one lane.
#[inline]
pub fn sse_logf(x0: f32) -> f32 {
    const P: [f32; 9] = [
        7.037_683_629_2e-2, -1.151_461_031_0e-1, 1.167_699_874_0e-1,
        -1.242_014_084_6e-1, 1.424_932_278_7e-1, -1.666_805_766_5e-1,
        2.000_071_476_5e-1, -2.499_999_399_3e-1, 3.333_333_117_4e-1,
    ];
    let bits = x0.to_bits();
    let mut ei = (bits >> 23) as i32; // logical shift: includes sign bit
    let invalid = (bits & 0x8000_0000) == 0x8000_0000;
    let zero = ei == 0;
    let inf = (bits & 0x7f80_0000) == 0x7f80_0000;
    let mut x = f32::from_bits(bits & !0x7f80_0000u32);
    x = f32::from_bits(x.to_bits() | 0.5f32.to_bits());
    ei = ei.wrapping_sub(126);
    let mut e = ei as f32;
    let mask = x < 0.707_106_781_186_547_524f32;
    let tmp = if mask { x } else { 0.0 };
    x = x - 1.0f32;
    e = e - if mask { 1.0f32 } else { 0.0f32 };
    x = x + tmp;
    let z = x * x;
    let mut y = P[0];
    y = y * x;
    for &p in &P[1..9] {
        y = y + p;
        y = y * x;
    }
    y = y * z;
    let tmp = e * -2.121_944_40e-4f32;
    y = y + tmp;
    let tmp = z * 0.5f32;
    y = y - tmp;
    let tmp = e * 0.693_359_375f32;
    x = x + y;
    x = x + tmp;
    if inf {
        x = x0;
    }
    if invalid {
        x = f32::from_bits(x.to_bits() | 0xffff_ffff);
    }
    if zero {
        x = f32::NEG_INFINITY;
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn expf_logf_close_to_libm() {
        for i in -2000..2000 {
            let x = i as f32 * 0.0371;
            let a = sse_expf(x);
            let b = x.exp();
            assert!(((a - b) / b).abs() < 1e-6, "{x} {a} {b}");
        }
        for i in 1..5000 {
            let x = i as f32 * 0.0137;
            let a = sse_logf(x);
            let b = x.ln();
            assert!((a - b).abs() < 1e-6 * (1.0 + b.abs()), "{x} {a} {b}");
        }
        assert_eq!(sse_expf(f32::NEG_INFINITY), 0.0);
        assert_eq!(sse_logf(0.0), f32::NEG_INFINITY);
    }
    #[test]
    fn knuth_rng_deterministic() {
        let mut r = Randomness::new_fast(42);
        let a = r.random();
        r.reseed();
        assert_eq!(a, r.random());
    }
}
