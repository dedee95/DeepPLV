//! Stochastic traceback of a full Forward matrix (port of impl_sse/stotrace.c).

use crate::easel::Randomness;
use crate::fwdback::{fdiv, fmul, fsub, FbProfile, Omx, F4, NXCELLS, OC, OE, OJ, OLOOP, OMOVE, ON, SD, SI, SM, XB_, XC_, XE_, XJ_, XN_, XSCALE};
use crate::trace::*;

/// esl_vec_FSum(): Kahan-compensated float sum.
pub fn fsum(v: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    let mut c = 0.0f32;
    for &x in v {
        let y = fsub(x, c);
        let t = sum + y;
        c = fsub(fsub(t, sum), y);
        sum = t;
    }
    sum
}

/// esl_vec_FNorm()
pub fn fnorm(v: &mut [f32]) {
    let sum = fsum(v);
    if sum != 0.0 {
        for x in v.iter_mut() {
            *x = fdiv(*x, sum);
        }
    } else {
        let u = (1.0f64 / (v.len() as f32) as f64) as f32;
        for x in v.iter_mut() {
            *x = u;
        }
    }
}

/// Fast exact esl_vec_FNorm() + esl_rnd_FChoose() for 2 alternatives (p0, p1 >= 0).
#[inline(always)]
fn choose2(rng: &mut Randomness, p0: f32, p1: f32) -> usize {
    let roll = rng.random();
    let c0 = p0 as f64;
    let acc = c0 + p1 as f64;
    let rs = roll * acc;
    let tol = 1e-5 * acc;
    if rs < c0 - tol {
        return 0;
    }
    if rs > c0 + tol {
        return 1;
    }
    let mut path = [p0, p1];
    fnorm(&mut path);
    Randomness::fchoose_roll(&path, roll)
}

/// Fast exact esl_vec_FNorm() + esl_rnd_FChoose() for 4 alternatives (p0..p3 >= 0).
#[inline(always)]
fn choose4(rng: &mut Randomness, p0: f32, p1: f32, p2: f32, p3: f32) -> usize {
    let roll = rng.random();
    let c0 = p0 as f64;
    let c1 = c0 + p1 as f64;
    let c2 = c1 + p2 as f64;
    let acc = c2 + p3 as f64;
    let rs = roll * acc;
    let tol = 1e-5 * acc;
    // Fast path for the dominant M->M transition (~85-90% of select_m calls).
    if rs > c0 + tol && rs < c1 - tol {
        return 1;
    }
    if acc > 0.0 && acc.is_finite() {
        if (rs - c0).abs() > tol && (rs - c1).abs() > tol && (rs - c2).abs() > tol {
            return (rs >= c0) as usize + (rs >= c1) as usize + (rs >= c2) as usize;
        }
    }
    let mut path = [p0, p1, p2, p3];
    fnorm(&mut path);
    Randomness::fchoose_roll(&path, roll)
}

/// (q, r): striped position of k (k = r * Q + q + 1), tracked by the caller.
#[inline(always)]
fn select_m(rng: &mut Randomness, nt_all: &[[f32; 8]], qn: usize, ox: &Omx, i: usize, k: usize, q: usize, r: usize) -> u8 {
    let p = (i - 1) * 3 * qn;
    let nt = unsafe { nt_all.get_unchecked(k) };
    let xb = unsafe { *ox.xmx.get_unchecked((i - 1) * NXCELLS + XB_) };
    let (mp, dp, ip) = if q > 0 {
        let o = p + (q - 1) * 3;
        unsafe {
            (
                ox.dpf.get_unchecked(o + SM).0[r],
                ox.dpf.get_unchecked(o + SD).0[r],
                ox.dpf.get_unchecked(o + SI).0[r],
            )
        }
    } else if r > 0 {
        let o = p + (qn - 1) * 3;
        unsafe {
            (
                ox.dpf.get_unchecked(o + SM).0[r - 1],
                ox.dpf.get_unchecked(o + SD).0[r - 1],
                ox.dpf.get_unchecked(o + SI).0[r - 1],
            )
        }
    } else {
        (0.0, 0.0, 0.0)
    };
    const ST: [u8; 4] = [T_B, T_M, T_I, T_D];
    ST[choose4(rng, fmul(xb, nt[0]), fmul(mp, nt[1]), fmul(ip, nt[2]), fmul(dp, nt[3]))]
}

/// (q, r): striped position of k (k = r * Q + q + 1), tracked by the caller.
#[inline(always)]
fn select_d(rng: &mut Randomness, nt_all: &[[f32; 8]], qn: usize, ox: &Omx, i: usize, k: usize, q: usize, r: usize) -> u8 {
    let p = i * 3 * qn;
    let nt = unsafe { nt_all.get_unchecked(k) };
    let (mp, dp) = if q > 0 {
        let o = p + (q - 1) * 3;
        unsafe { (ox.dpf.get_unchecked(o + SM).0[r], ox.dpf.get_unchecked(o + SD).0[r]) }
    } else if r > 0 {
        let o = p + (qn - 1) * 3;
        unsafe { (ox.dpf.get_unchecked(o + SM).0[r - 1], ox.dpf.get_unchecked(o + SD).0[r - 1]) }
    } else {
        (0.0, 0.0)
    };
    if choose2(rng, fmul(mp, nt[4]), fmul(dp, nt[5])) == 0 { T_M } else { T_D }
}

/// (q, r): striped position of k (k = r * Q + q + 1), tracked by the caller.
#[inline(always)]
fn select_i(rng: &mut Randomness, nt_all: &[[f32; 8]], qn: usize, ox: &Omx, i: usize, k: usize, q: usize, r: usize) -> u8 {
    let o = (i - 1) * 3 * qn + q * 3;
    let nt = unsafe { nt_all.get_unchecked(k) };
    let (mp, ip) = unsafe { (ox.dpf.get_unchecked(o + SM).0[r], ox.dpf.get_unchecked(o + SI).0[r]) };
    if choose2(rng, fmul(mp, nt[6]), fmul(ip, nt[7])) == 0 { T_M } else { T_I }
}

#[inline(always)]
fn select_c(rng: &mut Randomness, om: &FbProfile, ox: &Omx, i: usize) -> u8 {
    let x = &ox.xmx;
    let p0 = fmul(unsafe { *x.get_unchecked((i - 1) * NXCELLS + XC_) }, om.xf[OC][OLOOP]);
    let p1 = fmul(
        fmul(unsafe { *x.get_unchecked(i * NXCELLS + XE_) }, om.xf[OE][OMOVE]),
        unsafe { *x.get_unchecked(i * NXCELLS + XSCALE) },
    );
    if choose2(rng, p0, p1) == 0 { T_C } else { T_E }
}

#[inline(always)]
fn select_j(rng: &mut Randomness, om: &FbProfile, ox: &Omx, i: usize) -> u8 {
    let x = &ox.xmx;
    let p0 = fmul(unsafe { *x.get_unchecked((i - 1) * NXCELLS + XJ_) }, om.xf[OJ][OLOOP]);
    let p1 = fmul(
        fmul(unsafe { *x.get_unchecked(i * NXCELLS + XE_) }, om.xf[OE][OLOOP]),
        unsafe { *x.get_unchecked(i * NXCELLS + XSCALE) },
    );
    if choose2(rng, p0, p1) == 0 { T_J } else { T_E }
}

/// Per-region cache of select_e()'s running sums: every stochastic trace of a region samples
/// from the same Forward matrix, so the exact double prefix sums of row i (M then D lanes of
/// each q, in C's order) are computed once; the first index with roll < sum is then found by
/// binary search (the sums never decrease, so this is the same index the linear scan finds).
#[derive(Default, Debug)]
pub struct ECache {
    slot: Vec<u32>,
    data: Vec<f64>,
}

impl ECache {
    /// Forget all rows (call whenever the Forward matrix changes).
    pub fn reset(&mut self, l: usize) {
        self.slot.clear();
        self.slot.resize(l + 1, u32::MAX);
        self.data.clear();
    }
}

fn select_e(rng: &mut Randomness, om: &FbProfile, ox: &Omx, i: usize, ret_k: &mut usize, cache: &mut ECache) -> u8 {
    let qn = om.q;
    let roll = rng.random();
    let n = 8 * qn;
    if cache.slot[i] == u32::MAX {
        cache.slot[i] = (cache.data.len() / n) as u32;
        let norm = 1.0f64 / ox.xmx[i * NXCELLS + XE_] as f64;
        let xev = F4::splat(norm as f32);
        let p = ox.row(i);
        let mut sum = 0.0f64;
        cache.data.reserve(n);
        for q in 0..qn {
            let o = p + q * 3;
            let um = unsafe { ox.dpf.get_unchecked(o + SM) }.mul(xev);
            for r in 0..4 {
                sum += um.0[r] as f64;
                cache.data.push(sum);
            }
            let ud = unsafe { ox.dpf.get_unchecked(o + SD) }.mul(xev);
            for r in 0..4 {
                sum += ud.0[r] as f64;
                cache.data.push(sum);
            }
        }
    }
    let base = cache.slot[i] as usize * n;
    let pre = &cache.data[base..base + n];
    let idx = pre.partition_point(|&s| !(roll < s));
    if idx < n {
        let (q, j) = (idx >> 3, idx & 7);
        *ret_k = (j & 3) * qn + q + 1;
        return if j < 4 { T_M } else { T_D };
    }
    // roll beyond the row total (rounding): C keeps scanning the row, accumulating further.
    let mut sum = pre[n - 1];
    assert!(sum > 0.0, "stochastic traceback: E(i={i}) has zero mass");
    let norm = 1.0f64 / ox.xmx[i * NXCELLS + XE_] as f64;
    let xev = F4::splat(norm as f32);
    let p = ox.row(i);
    loop {
        for q in 0..qn {
            let u = ox.dpf[p + q * 3 + SM].mul(xev);
            for r in 0..4 {
                sum += u.0[r] as f64;
                if roll < sum {
                    *ret_k = r * qn + q + 1;
                    return T_M;
                }
            }
            let u = ox.dpf[p + q * 3 + SD].mul(xev);
            for r in 0..4 {
                sum += u.0[r] as f64;
                if roll < sum {
                    *ret_k = r * qn + q + 1;
                    return T_D;
                }
            }
        }
    }
}

#[inline(always)]
fn select_b(rng: &mut Randomness, om: &FbProfile, ox: &Omx, i: usize) -> u8 {
    let x = &ox.xmx;
    let p0 = fmul(unsafe { *x.get_unchecked(i * NXCELLS + XN_) }, om.xf[ON][OMOVE]);
    let p1 = fmul(unsafe { *x.get_unchecked(i * NXCELLS + XJ_) }, om.xf[OJ][OMOVE]);
    if choose2(rng, p0, p1) == 0 { T_N } else { T_J }
}

/// Sampled domain bounds (region-relative 1-based sequence coords).
#[derive(Clone, Copy, Debug)]
pub struct SampledDom {
    pub sqfrom: i32,
    pub sqto: i32,
    pub hmmfrom: i32,
    pub hmmto: i32,
}

/// Zero-trace stochastic traceback for `region_trace_ensemble()`: walks backward directly
/// without allocating/reversing/indexing a `Trace`, collecting domains into `doms` (backward
/// order) and invoking `on_domain(dom, pairs, ld, hash)` as each domain finishes at `T_B`.
/// `pairs` holds `(k, count)` per match node visited in that domain (plus any immediately
/// following insert states at the same `k`), strictly matching `null2_by_trace`.
pub fn stochastic_trace_onthefly(
    rng: &mut Randomness,
    l: usize,
    om: &FbProfile,
    ox: &Omx,
    cache: &mut ECache,
    doms: &mut Vec<SampledDom>,
    pairs: &mut Vec<(u16, u16)>,
    mut on_domain: impl FnMut(SampledDom, &[(u16, u16)], usize, u64),
) {
    let qn = om.q;
    let nt_all = &om.post().nt;
    assert!(ox.dpf.len() >= (l + 1) * 3 * qn && ox.xmx.len() >= (l + 1) * NXCELLS && nt_all.len() > om.m);
    doms.clear();
    let mut i = l;
    let mut k = 0usize;
    let mut s0 = T_C;
    let (mut q, mut r) = (0usize, 0usize);
    let mut first_m = false;
    let mut ld = 0usize;
    let mut pend = 0u16;
    let mut hash = 0xcbf29ce484222325u64;
    let mut cur = SampledDom { sqfrom: 0, sqto: 0, hmmfrom: 0, hmmto: 0 };

    while s0 != T_S {
        let s1 = match s0 {
            T_M => {
                let s = select_m(rng, nt_all, qn, ox, i, k, q, r);
                k -= 1;
                if q == 0 {
                    q = qn - 1;
                    r = r.wrapping_sub(1);
                } else {
                    q -= 1;
                }
                i -= 1;
                s
            }
            T_D => {
                let s = select_d(rng, nt_all, qn, ox, i, k, q, r);
                k -= 1;
                if q == 0 {
                    q = qn - 1;
                    r = r.wrapping_sub(1);
                } else {
                    q -= 1;
                }
                s
            }
            T_I => {
                let s = select_i(rng, nt_all, qn, ox, i, k, q, r);
                i -= 1;
                s
            }
            T_N => {
                if i == 0 {
                    T_S
                } else {
                    T_N
                }
            }
            T_C => select_c(rng, om, ox, i),
            T_J => select_j(rng, om, ox, i),
            T_E => {
                let s = select_e(rng, om, ox, i, &mut k, cache);
                q = (k - 1) % qn;
                r = (k - 1) / qn;
                s
            }
            T_B => select_b(rng, om, ox, i),
            _ => panic!("bogus state in traceback"),
        };

        match s1 {
            T_M => {
                let cnt = 1 + pend;
                ld += 1;
                pairs.push((k as u16, cnt));
                let word = ((k as u64) << 16) | (cnt as u64);
                hash = hash.wrapping_mul(0x9e3779b97f4a7c15) ^ word;
                pend = 0;
                if first_m {
                    cur.sqto = i as i32;
                    cur.hmmto = k as i32;
                    first_m = false;
                }
                cur.sqfrom = i as i32;
                cur.hmmfrom = k as i32;
            }
            T_I => {
                ld += 1;
                pend += 1;
            }
            T_E => {
                first_m = true;
                ld = 0;
                pend = 0;
                pairs.clear();
                hash = 0xcbf29ce484222325u64;
                cur = SampledDom { sqfrom: 0, sqto: 0, hmmfrom: 0, hmmto: 0 };
            }
            T_B => {
                doms.push(cur);
                on_domain(cur, pairs, ld, hash);
            }
            _ => {}
        }

        if (s1 == T_N || s1 == T_J || s1 == T_C) && s1 == s0 {
            i -= 1;
        }
        s0 = s1;
    }
}

/// p7_StochasticTrace(): sample a path from a full Forward matrix `ox` of length L.
pub fn stochastic_trace(rng: &mut Randomness, l: usize, om: &FbProfile, ox: &Omx, tr: &mut Trace, cache: &mut ECache) {
    assert!(tr.n() == 0, "trace not empty; needs to be Reuse()'d?");
    let qn = om.q;
    let nt_all = &om.post().nt;
    assert!(ox.dpf.len() >= (l + 1) * 3 * qn && ox.xmx.len() >= (l + 1) * NXCELLS && nt_all.len() > om.m);
    let mut i = l;
    let mut k = 0usize;
    tr.append(T_T, 0, i as i32, 0.0);
    tr.append(T_C, 0, i as i32, 0.0);
    let mut s0 = T_C;
    let (mut q, mut r) = (0usize, 0usize);
    while s0 != T_S {
        let s1 = match s0 {
            T_M => {
                let s = select_m(rng, nt_all, qn, ox, i, k, q, r);
                k -= 1;
                if q == 0 {
                    q = qn - 1;
                    r = r.wrapping_sub(1);
                } else {
                    q -= 1;
                }
                i -= 1;
                s
            }
            T_D => {
                let s = select_d(rng, nt_all, qn, ox, i, k, q, r);
                k -= 1;
                if q == 0 {
                    q = qn - 1;
                    r = r.wrapping_sub(1);
                } else {
                    q -= 1;
                }
                s
            }
            T_I => {
                let s = select_i(rng, nt_all, qn, ox, i, k, q, r);
                i -= 1;
                s
            }
            T_N => {
                if i == 0 {
                    T_S
                } else {
                    T_N
                }
            }
            T_C => select_c(rng, om, ox, i),
            T_J => select_j(rng, om, ox, i),
            T_E => {
                let s = select_e(rng, om, ox, i, &mut k, cache);
                (q, r) = ((k - 1) % qn, (k - 1) / qn);
                s
            }
            T_B => select_b(rng, om, ox, i),
            _ => panic!("bogus state in traceback"),
        };
        tr.append(s1, k as i32, i as i32, 0.0);
        if (s1 == T_N || s1 == T_J || s1 == T_C) && s1 == s0 {
            i -= 1;
        }
        s0 = s1;
    }
    tr.m = om.m;
    tr.l = l;
    tr.reverse();
}
