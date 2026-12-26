//! Null model (P7_BG) and the two-state biased-composition filter HMM (esl_hmm).

use crate::alphabet::{DEGEN, K, KP};

pub const AMINO_F: [f32; K] = [
    0.0787945, 0.0151600, 0.0535222, 0.0668298, 0.0397062, 0.0695071, 0.0229198, 0.0590092,
    0.0594422, 0.0963728, 0.0237718, 0.0414386, 0.0482904, 0.0395639, 0.0540978, 0.0683364,
    0.0540687, 0.0673417, 0.0114135, 0.0304133,
];

/// Background model with its 2-state filter HMM. Cheap to clone: one per thread/model.
#[derive(Clone, Debug)]
pub struct Bg {
    pub f: [f32; K],
    pub p1: f32,
    pub omega: f32,
    /// filter HMM transitions t[from][to], to in {0,1,E}
    pub ft: [[f32; 3]; 2],
    pub fpi: [f32; 2],
    /// emission odds eo[x][state]
    pub eo: [[f32; 2]; KP],
    pub filter_m: i32,
}

impl Default for Bg {
    fn default() -> Self {
        Self::new()
    }
}

impl Bg {
    pub fn new() -> Self {
        Bg {
            f: AMINO_F,
            p1: (350.0f64 / 351.0f64) as f32,
            omega: (1.0f64 / 256.0f64) as f32,
            ft: [[0.0; 3]; 2],
            fpi: [0.0; 2],
            eo: [[0.0; 2]; KP],
            filter_m: -1,
        }
    }

    /// p7_bg_SetLength()
    #[inline]
    pub fn set_length(&mut self, l: usize) {
        self.p1 = l as f32 / (l as f32 + 1.0);
        self.ft[0][0] = self.p1;
        self.ft[0][1] = 1.0f32 - self.p1;
    }

    /// p7_bg_NullOne(): float L * log(p1) + log(1-p1), evaluated in double like C.
    #[inline]
    pub fn null_one(&self, l: usize) -> f32 {
        let p1 = self.p1 as f64;
        ((l as f32) as f64 * p1.ln() + (1.0f64 - p1).ln()) as f32
    }

    /// p7_bg_SetFilter() + esl_hmm_Configure().
    pub fn set_filter(&mut self, m: usize, compo: &[f32; K]) {
        let l0: f32 = 400.0;
        let l1: f32 = m as f32 / 8.0f32;
        self.ft[0][0] = l0 / (l0 + 1.0f32);
        self.ft[0][1] = 1.0f32 / (l0 + 1.0f32);
        self.ft[0][2] = 1.0;
        self.ft[1][0] = 1.0f32 / (l1 + 1.0f32);
        self.ft[1][1] = l1 / (l1 + 1.0f32);
        self.ft[1][2] = 1.0;
        let e: [[f32; K]; 2] = [self.f, *compo];
        self.fpi = [0.999f64 as f32, 0.001f64 as f32];
        // esl_hmm_Configure(fhmm, bg->f)
        for x in 0..K {
            for k in 0..2 {
                self.eo[x][k] = e[k][x] / self.f[x];
            }
        }
        for k in 0..2 {
            self.eo[K][k] = 1.0;
            self.eo[KP - 2][k] = 1.0;
            self.eo[KP - 1][k] = 1.0;
        }
        for x in (K + 1)..=(KP - 3) {
            for k in 0..2 {
                let mut v = 0.0f32;
                let mut denom = 0.0f32;
                for y in 0..K {
                    if DEGEN.degen[x][y] {
                        v += e[k][y];
                        denom += self.f[y];
                    }
                }
                self.eo[x][k] = if denom > 0.0 { v / denom } else { 0.0 };
            }
        }
        self.filter_m = m as i32;
    }

    /// p7_bg_FilterScore(): esl_hmm_Forward on the 2-state filter HMM (dsq is 1-indexed).
    pub fn filter_score(&self, dsq: &[u8], l: usize) -> f32 {
        let nullsc = self.hmm_forward(dsq, l);
        nullsc + (l as f32) * self.p1.ln() + ((1.0f64 - self.p1 as f64) as f32).ln()
    }

    /// Fast f64 delayed-rescaling approximation of `filter_score()` (~16x fewer `ln()` calls).
    /// Callers must fall back to exact `filter_score()` whenever the resulting bitscore is within
    /// a safe margin of any P-value threshold or when the sequence survives to Forward.
    pub fn filter_score_fast(&self, dsq: &[u8], l: usize) -> f32 {
        assert!(l > 0, "filter_score_fast on empty sequence");
        let t00 = self.ft[0][0] as f64;
        let t01 = self.ft[0][1] as f64;
        let t02 = self.ft[0][2] as f64;
        let t10 = self.ft[1][0] as f64;
        let t11 = self.ft[1][1] as f64;
        let t12 = self.ft[1][2] as f64;
        let x1 = unsafe { *dsq.get_unchecked(1) as usize };
        let mut dp0 = self.eo[x1][0] as f64 * self.fpi[0] as f64;
        let mut dp1 = self.eo[x1][1] as f64 * self.fpi[1] as f64;
        let mut logsc = 0.0f64;
        let mut cnt = 1u32;
        for i in 2..=l {
            let x = unsafe { *dsq.get_unchecked(i) as usize };
            let e = unsafe { self.eo.get_unchecked(x) };
            let n0 = (dp0 * t00 + dp1 * t10) * (e[0] as f64);
            let n1 = (dp0 * t01 + dp1 * t11) * (e[1] as f64);
            dp0 = n0;
            dp1 = n1;
            cnt += 1;
            if cnt == 16 || dp0 > 1e100 || dp1 > 1e100 || (dp0 < 1e-100 && dp1 < 1e-100) {
                let mx = if dp0 > dp1 { dp0 } else { dp1 };
                if !(mx > 0.0 && mx.is_finite()) {
                    return f32::NAN;
                }
                let inv = 1.0 / mx;
                dp0 *= inv;
                dp1 *= inv;
                logsc += mx.ln();
                cnt = 0;
            }
        }
        let s = dp0 * t02 + dp1 * t12;
        if !(s > 0.0 && s.is_finite()) {
            return f32::NAN;
        }
        logsc += s.ln();
        (logsc as f32) + (l as f32) * self.p1.ln() + ((1.0f64 - self.p1 as f64) as f32).ln()
    }

    fn hmm_forward(&self, dsq: &[u8], l: usize) -> f32 {
        assert!(l > 0, "filter_score on empty sequence");
        let t = &self.ft;
        let mut logsc_parts: f32;
        let mut dp = [0.0f32; 2];
        let mut max = 0.0f32;
        for k in 0..2 {
            dp[k] = self.eo[dsq[1] as usize][k] * self.fpi[k];
            max = if dp[k] > max { dp[k] } else { max };
        }
        for k in 0..2 {
            dp[k] /= max;
        }
        // logsc accumulates sc[1..L+1] in order: sc[i] stored as float(log(max))
        logsc_parts = 0.0f32 + ((max as f64).ln() as f32);
        // C sums logsc after the fact: logsc = 0; for i: logsc += sc[i]. Same order as accumulating.
        for i in 2..=l {
            let x = dsq[i] as usize;
            let mut nd = [0.0f32; 2];
            let mut mx = 0.0f32;
            for k in 0..2 {
                let mut v = 0.0f32;
                for m in 0..2 {
                    v += dp[m] * t[m][k];
                }
                v *= self.eo[x][k];
                nd[k] = v;
                mx = if v > mx { v } else { mx };
            }
            for k in 0..2 {
                nd[k] /= mx;
            }
            dp = nd;
            logsc_parts += (mx as f64).ln() as f32;
        }
        let mut s = 0.0f32;
        for m in 0..2 {
            s += dp[m] * t[m][2];
        }
        logsc_parts += (s as f64).ln() as f32;
        logsc_parts
    }
}
