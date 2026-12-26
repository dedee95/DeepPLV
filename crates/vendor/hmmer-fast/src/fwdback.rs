//! Striped probability-space Forward/Backward (port of impl_sse/fwdback.c), the float part of
//! P7_OPROFILE (fb_conversion, ReconfigRestLength/Unihit/Multihit) and the P7_OMX matrix.
//!
//! Bit exactness: every 4-lane SSE operation is emulated lane-by-lane with IEEE f32 ops in the
//! same order as the C code (Rust never contracts mul+add). C HMMER runs with MXCSR FTZ|DAZ set
//! (impl_Init), so products/quotients that land in the subnormal range are flushed to zero here
//! too (`ftz`). Sums of non-negative normal numbers can never be subnormal, so adds need no flush.
//! On x86_64 the F4 ops use SSE2 intrinsics; elsewhere (or with RUSTFLAGS="--cfg
//! hmmer_fast_portable", used to test it) a scalar per-lane implementation with identical bits.
#![allow(unexpected_cfgs)]

use crate::alphabet::KP;
use crate::easel::sse_expf;
use crate::profile::{Profile, LOOP as P_LOOP, MOVE as P_MOVE, P_BM, P_DD, P_DM, P_IM, P_II, P_MD, P_MI, P_MM, XC, XE, XJ, XN};
use std::sync::{Arc, OnceLock};

// ---------------------------------------------------------------- FTZ scalar helpers

/// Flush-to-zero: subnormal results become a signed zero (SSE MXCSR.FTZ).
#[inline(always)]
pub fn ftz(x: f32) -> f32 {
    let b = x.to_bits();
    if b & 0x7f80_0000 == 0 {
        f32::from_bits(b & 0x8000_0000)
    } else {
        x
    }
}
#[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
#[inline(always)]
pub fn fmul(a: f32, b: f32) -> f32 {
    debug_assert!(crate::simd::fp_flush_on());
    a * b
}
#[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
#[inline(always)]
pub fn fmul(a: f32, b: f32) -> f32 {
    ftz(a * b)
}
#[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
#[inline(always)]
pub fn fdiv(a: f32, b: f32) -> f32 {
    debug_assert!(crate::simd::fp_flush_on());
    a / b
}
#[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
#[inline(always)]
pub fn fdiv(a: f32, b: f32) -> f32 {
    ftz(a / b)
}
#[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
#[inline(always)]
pub fn fsub(a: f32, b: f32) -> f32 {
    debug_assert!(crate::simd::fp_flush_on());
    a - b
}
#[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
#[inline(always)]
pub fn fsub(a: f32, b: f32) -> f32 {
    ftz(a - b)
}
/// double -> float narrowing under FTZ (cvtsd2ss)
#[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
#[inline(always)]
pub fn narrow(x: f64) -> f32 {
    debug_assert!(crate::simd::fp_flush_on());
    x as f32
}
#[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
#[inline(always)]
pub fn narrow(x: f64) -> f32 {
    ftz(x as f32)
}

// ---------------------------------------------------------------- 4-lane vector

/// One `__m128` of four floats; lane z of striped vector q holds model node k = z*Q + q + 1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C, align(16))]
pub struct F4(pub [f32; 4]);

impl F4 {
    pub const ZERO: F4 = F4([0.0; 4]);
    pub const NEG_INF: F4 = F4([f32::NEG_INFINITY; 4]);

    #[inline(always)]
    pub fn splat(x: f32) -> F4 {
        F4([x; 4])
    }
    /// _mm_add_ps
    #[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
    #[inline(always)]
    pub fn add(self, b: F4) -> F4 {
        let a = self.0;
        let b = b.0;
        F4([a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]])
    }
    /// _mm_mul_ps (with FTZ)
    #[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
    #[inline(always)]
    pub fn mul(self, b: F4) -> F4 {
        let a = self.0;
        let b = b.0;
        F4([ftz(a[0] * b[0]), ftz(a[1] * b[1]), ftz(a[2] * b[2]), ftz(a[3] * b[3])])
    }
    /// _mm_max_ps(self, b): per lane `self > b ? self : b`
    #[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
    #[inline(always)]
    pub fn max(self, b: F4) -> F4 {
        let a = self.0;
        let b = b.0;
        F4([
            if a[0] > b[0] { a[0] } else { b[0] },
            if a[1] > b[1] { a[1] } else { b[1] },
            if a[2] > b[2] { a[2] } else { b[2] },
            if a[3] > b[3] { a[3] } else { b[3] },
        ])
    }
    /// _mm_and_ps(_mm_cmpgt_ps(t, 0), v): v where t > 0, else +0.0
    #[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
    #[inline(always)]
    pub fn gt0_and(t: F4, v: F4) -> F4 {
        let t = t.0;
        let v = v.0;
        F4([
            if t[0] > 0.0 { v[0] } else { 0.0 },
            if t[1] > 0.0 { v[1] } else { 0.0 },
            if t[2] > 0.0 { v[2] } else { 0.0 },
            if t[3] > 0.0 { v[3] } else { 0.0 },
        ])
    }

    // x86_64: the same operations with SSE2 (baseline). Identical bits to the portable code.
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    #[inline(always)]
    fn v(self) -> std::arch::x86_64::__m128 {
        unsafe { std::arch::x86_64::_mm_load_ps(self.0.as_ptr()) }
    }
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    #[inline(always)]
    fn from_v(v: std::arch::x86_64::__m128) -> F4 {
        let mut o = F4::ZERO;
        unsafe { std::arch::x86_64::_mm_store_ps(o.0.as_mut_ptr(), v) };
        o
    }
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    #[inline(always)]
    pub fn add(self, b: F4) -> F4 {
        use std::arch::x86_64::*;
        unsafe { F4::from_v(_mm_add_ps(self.v(), b.v())) }
    }
    /// _mm_mul_ps. Flush-to-zero comes from MXCSR FTZ|DAZ, exactly as in C HMMER: every thread
    /// that runs the float stages calls `simd::hmmer_fp_init()` first (checked in debug builds).
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    #[inline(always)]
    pub fn mul(self, b: F4) -> F4 {
        use std::arch::x86_64::*;
        unsafe { F4::from_v(_mm_mul_ps(self.v(), b.v())) }
    }
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    #[inline(always)]
    pub fn max(self, b: F4) -> F4 {
        use std::arch::x86_64::*;
        unsafe { F4::from_v(_mm_max_ps(self.v(), b.v())) }
    }
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    #[inline(always)]
    pub fn gt0_and(t: F4, v: F4) -> F4 {
        use std::arch::x86_64::*;
        unsafe { F4::from_v(_mm_and_ps(_mm_cmpgt_ps(t.v(), _mm_setzero_ps()), v.v())) }
    }
    /// esl_sse_rightshiftz_float: [a0 a1 a2 a3] -> [0 a0 a1 a2]
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    #[inline(always)]
    pub fn rshiftz(self) -> F4 {
        use std::arch::x86_64::*;
        unsafe { F4::from_v(_mm_castsi128_ps(_mm_slli_si128(_mm_castps_si128(self.v()), 4))) }
    }
    #[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
    #[inline(always)]
    pub fn rshiftz(self) -> F4 {
        let a = self.0;
        F4([0.0, a[0], a[1], a[2]])
    }
    /// esl_sse_rightshift_ps(a, splat(b)): [b a0 a1 a2]
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    #[inline(always)]
    pub fn rshift_fill(self, b: f32) -> F4 {
        use std::arch::x86_64::*;
        unsafe {
            let s = _mm_castsi128_ps(_mm_slli_si128(_mm_castps_si128(self.v()), 4));
            F4::from_v(_mm_move_ss(s, _mm_set_ss(b)))
        }
    }
    #[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
    #[inline(always)]
    pub fn rshift_fill(self, b: f32) -> F4 {
        let a = self.0;
        F4([b, a[0], a[1], a[2]])
    }
    /// move_ss(a, 0) + shuffle(0,3,2,1): [a1 a2 a3 0]
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    #[inline(always)]
    pub fn lshiftz(self) -> F4 {
        use std::arch::x86_64::*;
        unsafe { F4::from_v(_mm_castsi128_ps(_mm_srli_si128(_mm_castps_si128(self.v()), 4))) }
    }
    #[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
    #[inline(always)]
    pub fn lshiftz(self) -> F4 {
        let a = self.0;
        F4([a[1], a[2], a[3], 0.0])
    }
    /// esl_sse_hsum_ps: lane 0 of the two shuffle-adds = (a0+a1)+(a2+a3)
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    #[inline(always)]
    pub fn hsum(self) -> f32 {
        use std::arch::x86_64::*;
        unsafe {
            let a = self.v();
            let s = _mm_add_ps(a, _mm_shuffle_ps(a, a, 0b10_11_00_01));
            _mm_cvtss_f32(_mm_add_ss(s, _mm_movehl_ps(s, s)))
        }
    }
    #[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
    #[inline(always)]
    pub fn hsum(self) -> f32 {
        let a = self.0;
        (a[0] + a[1]) + (a[2] + a[3])
    }
    /// esl_sse_hmax_ps
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    #[inline(always)]
    pub fn hmax(self) -> f32 {
        use std::arch::x86_64::*;
        unsafe {
            let a = self.v();
            let m = _mm_max_ps(a, _mm_shuffle_ps(a, a, 0b10_11_00_01));
            _mm_cvtss_f32(_mm_max_ss(m, _mm_movehl_ps(m, m)))
        }
    }
    #[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
    #[inline(always)]
    pub fn hmax(self) -> f32 {
        let a = self.0;
        let m0 = if a[0] > a[1] { a[0] } else { a[1] };
        let m2 = if a[2] > a[3] { a[2] } else { a[3] };
        if m0 > m2 {
            m0
        } else {
            m2
        }
    }
    /// any lane of a > b (cmpgt + movemask)
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    #[inline(always)]
    pub fn any_gt(a: F4, b: F4) -> bool {
        use std::arch::x86_64::*;
        unsafe { _mm_movemask_ps(_mm_cmpgt_ps(a.v(), b.v())) != 0 }
    }
    #[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
    #[inline(always)]
    pub fn any_gt(a: F4, b: F4) -> bool {
        (a.0[0] > b.0[0]) | (a.0[1] > b.0[1]) | (a.0[2] > b.0[2]) | (a.0[3] > b.0[3])
    }
}

#[inline(always)]
pub fn nqf(m: usize) -> usize {
    std::cmp::max(2, (m - 1) / 4 + 1)
}

// ---------------------------------------------------------------- optimized profile (float part)

// p7O transition order inside each q block of tfv
pub const O_BM: usize = 0;
pub const O_MM: usize = 1;
pub const O_IM: usize = 2;
pub const O_DM: usize = 3;
pub const O_MD: usize = 4;
pub const O_MI: usize = 5;
pub const O_II: usize = 6;
// special states / transitions (p7O order)
pub const OE: usize = 0;
pub const ON: usize = 1;
pub const OJ: usize = 2;
pub const OC: usize = 3;
pub const OMOVE: usize = 0;
pub const OLOOP: usize = 1;

/// N/J/C move and loop probabilities for target length l (p7_oprofile_ReconfigLength()).
pub fn length_moves(nj: f32, l: usize) -> (f32, f32) {
    let pmove = (2.0f32 + nj) / (l as f32 + 2.0f32 + nj);
    (pmove, 1.0f32 - pmove)
}

/// Lazily-built post-filter tables for `FbProfile` (only constructed when a model actually
/// reaches domain definition / optacc / null2 / stochastic traceback — skipped by ~90% of
/// models during hmmscan).
#[derive(Debug)]
pub struct PostTables {
    /// Transposed canonical emission odds: rfv_t[q*20 + x] for x in 0..20 (contiguous per q)
    pub rfv_t: Box<[F4]>,
    /// Precomputed bitmasks of `tfv > 0.0` (0xffff_ffff / 0x0000_0000 per lane) for optimal_accuracy
    pub tfv_mask: Box<[F4]>,
    /// Flat per-node transitions for traceback (k = 1..=M):
    /// [bm(k), mm(k), im(k), dm(k), md(k-1), dd(k-1), mi(k), ii(k)]
    pub nt: Box<[[f32; 8]]>,
}

/// The Forward/Backward part of P7_OPROFILE: striped odds ratios.
#[derive(Clone, Debug)]
pub struct FbProfile {
    pub m: usize,
    pub q: usize,
    /// rfv[x*Q + q]: match emission odds for residue code x
    pub rfv: Arc<[F4]>,
    /// tfv[7*q + O_*] for the 7 core transitions, tfv[7*Q + q] for DD
    pub tfv: Arc<[F4]>,
    post_tables: Arc<OnceLock<PostTables>>,
    /// xf[OE|ON|OJ|OC][OMOVE|OLOOP]
    pub xf: [[f32; 2]; 4],
    pub nj: f32,
    pub l: usize,
    pub multihit: bool,
}

impl FbProfile {
    /// p7_oprofile_Convert(), float part (fb_conversion).
    pub fn new(gm: &Profile) -> Self {
        let m = gm.m;
        assert!(m >= 1, "profile with M=0");
        let nq = nqf(m);
        let mut rfv = vec![F4::ZERO; KP * nq];
        for x in 0..KP {
            for q in 0..nq {
                let k = q + 1;
                let mut v = [0.0f32; 4];
                for z in 0..4 {
                    v[z] = if k + z * nq <= m { sse_expf(gm.msc[k + z * nq][x]) } else { sse_expf(f32::NEG_INFINITY) };
                    v[z] = ftz(v[z]);
                }
                rfv[x * nq + q] = F4(v);
            }
        }
        let mut tfv = vec![F4::ZERO; 8 * nq];
        let mut j = 0;
        for q in 0..nq {
            let k = q + 1;
            for t in O_BM..=O_II {
                let (tg, kb) = match t {
                    O_BM => (P_BM, k - 1),
                    O_MM => (P_MM, k - 1),
                    O_IM => (P_IM, k - 1),
                    O_DM => (P_DM, k - 1),
                    O_MD => (P_MD, k),
                    O_MI => (P_MI, k),
                    O_II => (P_II, k),
                    _ => unreachable!(),
                };
                let mut v = [0.0f32; 4];
                for z in 0..4 {
                    let s = if kb + z * nq < m { gm.tsc[kb + z * nq][tg] } else { f32::NEG_INFINITY };
                    v[z] = ftz(sse_expf(s));
                }
                tfv[j] = F4(v);
                j += 1;
            }
        }
        for q in 0..nq {
            let k = q + 1;
            let mut v = [0.0f32; 4];
            for z in 0..4 {
                let s = if k + z * nq < m { gm.tsc[k + z * nq][P_DD] } else { f32::NEG_INFINITY };
                v[z] = ftz(sse_expf(s));
            }
            tfv[j] = F4(v);
            j += 1;
        }
        let mut xf = [[0.0f32; 2]; 4];
        for (os, ps) in [(OE, XE), (ON, XN), (OC, XC), (OJ, XJ)] {
            xf[os][OLOOP] = gm.xsc[ps][P_LOOP].exp();
            xf[os][OMOVE] = gm.xsc[ps][P_MOVE].exp();
        }
        // l = 0: unconfigured. As in C, the caller must reconfig_length(L) for each target
        // (the expf(log(p)) N/C/J values set here differ from the exact ploop/pmove).
        FbProfile {
            m,
            q: nq,
            rfv: rfv.into(),
            tfv: tfv.into(),
            post_tables: Arc::new(OnceLock::new()),
            xf,
            nj: gm.nj,
            l: 0,
            multihit: true,
        }
    }

    /// Lazily build and return post-filter tables (`rfv_t`, `tfv_mask`, `nt`).
    #[inline]
    pub fn post(&self) -> &PostTables {
        self.post_tables.get_or_init(|| {
            let m = self.m;
            let nq = self.q;
            let rfv = &self.rfv;
            let tfv = &self.tfv;
            let mut rfv_t = vec![F4::ZERO; nq * crate::alphabet::K];
            for q in 0..nq {
                for x in 0..crate::alphabet::K {
                    rfv_t[q * crate::alphabet::K + x] = rfv[x * nq + q];
                }
            }
            let mut nt = vec![[0.0f32; 8]; m + 1];
            for k in 1..=m {
                let q = (k - 1) % nq;
                let r = (k - 1) / nq;
                let (md_prev, dd_prev) = if q > 0 {
                    (tfv[7 * (q - 1) + O_MD].0[r], tfv[7 * nq + (q - 1)].0[r])
                } else if r > 0 {
                    (tfv[7 * (nq - 1) + O_MD].0[r - 1], tfv[8 * nq - 1].0[r - 1])
                } else {
                    (0.0, 0.0)
                };
                nt[k] = [
                    tfv[7 * q + O_BM].0[r],
                    tfv[7 * q + O_MM].0[r],
                    tfv[7 * q + O_IM].0[r],
                    tfv[7 * q + O_DM].0[r],
                    md_prev,
                    dd_prev,
                    tfv[7 * q + O_MI].0[r],
                    tfv[7 * q + O_II].0[r],
                ];
            }
            let tfv_mask: Vec<F4> = tfv
                .iter()
                .map(|v| {
                    let mut mask = [0.0f32; 4];
                    for z in 0..4 {
                        mask[z] = f32::from_bits(if v.0[z] > 0.0 { 0xffff_ffffu32 } else { 0u32 });
                    }
                    F4(mask)
                })
                .collect();
            PostTables {
                rfv_t: rfv_t.into_boxed_slice(),
                tfv_mask: tfv_mask.into_boxed_slice(),
                nt: nt.into_boxed_slice(),
            }
        })
    }

    /// p7_oprofile_ReconfigRestLength(): float N/C/J transitions for target length L.
    pub fn reconfig_length(&mut self, l: usize) {
        let (pmove, ploop) = length_moves(self.nj, l);
        for s in [ON, OC, OJ] {
            self.xf[s][OLOOP] = ploop;
            self.xf[s][OMOVE] = pmove;
        }
        self.l = l;
    }

    /// p7_oprofile_ReconfigUnihit()
    pub fn reconfig_unihit(&mut self, l: usize) {
        self.xf[OE][OMOVE] = 1.0;
        self.xf[OE][OLOOP] = 0.0;
        self.nj = 0.0;
        self.multihit = false;
        self.reconfig_length(l);
    }

    /// p7_oprofile_ReconfigMultihit()
    pub fn reconfig_multihit(&mut self, l: usize) {
        self.xf[OE][OMOVE] = 0.5;
        self.xf[OE][OLOOP] = 0.5;
        self.nj = 1.0;
        self.multihit = true;
        self.reconfig_length(l);
    }

    /// p7_oprofile_FGetEmission(): match odds ratio e(M_k, x)
    #[inline]
    pub fn emission(&self, k: usize, x: usize) -> f32 {
        let q = (k - 1) % self.q;
        let r = (k - 1) / self.q;
        self.rfv[x * self.q + q].0[r]
    }
}

// ---------------------------------------------------------------- DP matrix

pub const XE_: usize = 0;
pub const XN_: usize = 1;
pub const XJ_: usize = 2;
pub const XB_: usize = 3;
pub const XC_: usize = 4;
pub const XSCALE: usize = 5;
pub const NXCELLS: usize = 6;
pub const SM: usize = 0;
pub const SD: usize = 1;
pub const SI: usize = 2;

/// P7_OMX float matrix. `dpf` holds `rows` rows of 3*Q vectors ([M D I] per q);
/// a parser matrix has one row, a full matrix L+1 rows. `xmx` always holds rows 0..=L.
#[derive(Clone, Debug, Default)]
pub struct Omx {
    pub m: usize,
    pub l: usize,
    pub q: usize,
    pub dpf: Vec<F4>,
    pub xmx: Vec<f32>,
    pub totscale: f32,
    pub has_own_scales: bool,
}

impl Omx {
    /// p7_omx_GrowTo(ox, M, nrows-1, L): make room for `nrows` DP rows and L+1 special rows.
    pub fn grow_to(&mut self, m: usize, nrows: usize, l: usize) {
        let q = nqf(m);
        self.q = q;
        let need = nrows * 3 * q;
        if self.dpf.len() < need {
            self.dpf.resize(need, F4::ZERO);
        }
        let needx = (l + 1) * NXCELLS;
        if self.xmx.len() < needx {
            self.xmx.resize(needx, 0.0);
        }
    }
    #[inline(always)]
    pub fn x(&self, i: usize, s: usize) -> f32 {
        self.xmx[i * NXCELLS + s]
    }
    /// offset of row i's first vector, for a matrix that stores all rows
    #[inline(always)]
    pub fn row(&self, i: usize) -> usize {
        i * 3 * self.q
    }
}

/// Slice view whose indexing is bounds-checked only with debug assertions. Used in the
/// Forward/Backward inner loops after the matrix/profile sizes were asserted up front.
struct U<'a, T>(&'a mut [T]);
impl<T> std::ops::Index<usize> for U<'_, T> {
    type Output = T;
    #[inline(always)]
    fn index(&self, i: usize) -> &T {
        debug_assert!(i < self.0.len());
        unsafe { self.0.get_unchecked(i) }
    }
}
impl<T> std::ops::IndexMut<usize> for U<'_, T> {
    #[inline(always)]
    fn index_mut(&mut self, i: usize) -> &mut T {
        debug_assert!(i < self.0.len());
        unsafe { self.0.get_unchecked_mut(i) }
    }
}
struct R<'a, T>(&'a [T]);
impl<T> std::ops::Index<usize> for R<'_, T> {
    type Output = T;
    #[inline(always)]
    fn index(&self, i: usize) -> &T {
        debug_assert!(i < self.0.len());
        unsafe { self.0.get_unchecked(i) }
    }
}

/// Forward score overflow/underflow: C throws eslERANGE through ESL_EXCEPTION, which aborts.
fn range_fail(what: &str) -> ! {
    panic!("{}", what)
}

/// forward_engine(): sparse-rescaled probability-space Forward. `dsq` is 1-indexed (dsq[1..=L]).
/// Returns the Forward score in nats.
pub fn forward(do_full: bool, dsq: &[u8], l: usize, om: &FbProfile, ox: &mut Omx) -> f32 {
    debug_assert!(crate::simd::fp_flush_on(), "MXCSR FTZ|DAZ not set: call simd::hmmer_fp_init()");
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    if crate::simd::detect() >= crate::simd::Isa::Avx2 {
        return unsafe {
            if do_full {
                forward_avx2::<true>(dsq, l, om, ox)
            } else {
                forward_avx2::<false>(dsq, l, om, ox)
            }
        };
    }
    forward_generic(do_full, dsq, l, om, ox)
}

fn forward_generic(do_full: bool, dsq: &[u8], l: usize, om: &FbProfile, ox: &mut Omx) -> f32 {
    let qn = om.q;
    ox.grow_to(om.m, if do_full { l + 1 } else { 1 }, l);
    ox.m = om.m;
    ox.l = l;
    ox.has_own_scales = true;
    let stride = 3 * qn;
    let nrows = if do_full { l + 1 } else { 1 };
    assert!(om.tfv.len() == 8 * qn && om.rfv.len() == KP * qn && dsq.len() > l);
    let tfv = R(&om.tfv[..]);
    let xf = &om.xf;
    let mut dpf = U(&mut ox.dpf[..nrows * stride]);
    let xmx = &mut ox.xmx[..(l + 1) * NXCELLS];

    for q in 0..qn {
        dpf[q * 3 + SM] = F4::ZERO;
        dpf[q * 3 + SI] = F4::ZERO;
        dpf[q * 3 + SD] = F4::ZERO;
    }
    let mut xe = 0.0f32;
    let mut xn = 1.0f32;
    let mut xj = 0.0f32;
    let mut xb = xf[ON][OMOVE];
    let mut xc = 0.0f32;
    xmx[XE_] = xe;
    xmx[XN_] = xn;
    xmx[XJ_] = xj;
    xmx[XB_] = xb;
    xmx[XC_] = xc;
    xmx[XSCALE] = 1.0;
    let mut totscale = 0.0f32;

    let mut dpc = 0usize;
    for i in 1..=l {
        let dpp = dpc;
        dpc = if do_full { i * stride } else { 0 };
        let rp = R(&om.rfv[dsq[i] as usize * qn..dsq[i] as usize * qn + qn]);
        let mut tp = 0usize;
        let mut dcv = F4::ZERO;
        let mut xev = F4::ZERO;
        let xbv = F4::splat(xb);

        let mut mpv = dpf[dpp + (qn - 1) * 3 + SM].rshiftz();
        let mut dpv = dpf[dpp + (qn - 1) * 3 + SD].rshiftz();
        let mut ipv = dpf[dpp + (qn - 1) * 3 + SI].rshiftz();

        for q in 0..qn {
            let mut sv = xbv.mul(tfv[tp]);
            tp += 1;
            sv = sv.add(mpv.mul(tfv[tp]));
            tp += 1;
            sv = sv.add(ipv.mul(tfv[tp]));
            tp += 1;
            sv = sv.add(dpv.mul(tfv[tp]));
            tp += 1;
            sv = sv.mul(rp[q]);
            xev = xev.add(sv);

            mpv = dpf[dpp + q * 3 + SM];
            dpv = dpf[dpp + q * 3 + SD];
            ipv = dpf[dpp + q * 3 + SI];

            dpf[dpc + q * 3 + SM] = sv;
            dpf[dpc + q * 3 + SD] = dcv;

            dcv = sv.mul(tfv[tp]);
            tp += 1;

            let sv2 = mpv.mul(tfv[tp]);
            tp += 1;
            dpf[dpc + q * 3 + SI] = sv2.add(ipv.mul(tfv[tp]));
            tp += 1;
        }

        dcv = dcv.rshiftz();
        dpf[dpc + SD] = F4::ZERO;
        let dd = R(&om.tfv[7 * qn..8 * qn]);
        for q in 0..qn {
            let v = dcv.add(dpf[dpc + q * 3 + SD]);
            dpf[dpc + q * 3 + SD] = v;
            dcv = v.mul(dd[q]);
        }

        if om.m < 100 {
            for _j in 1..4 {
                dcv = dcv.rshiftz();
                for q in 0..qn {
                    dpf[dpc + q * 3 + SD] = dcv.add(dpf[dpc + q * 3 + SD]);
                    dcv = dcv.mul(dd[q]);
                }
            }
        } else {
            for _j in 1..4 {
                dcv = dcv.rshiftz();
                let mut cv = false;
                for q in 0..qn {
                    let old = dpf[dpc + q * 3 + SD];
                    let sv = dcv.add(old);
                    cv |= F4::any_gt(sv, old);
                    dpf[dpc + q * 3 + SD] = sv;
                    dcv = dcv.mul(dd[q]);
                }
                if !cv {
                    break;
                }
            }
        }

        for q in 0..qn {
            xev = dpf[dpc + q * 3 + SD].add(xev);
        }
        xe = xev.hsum();

        xn = fmul(xn, xf[ON][OLOOP]);
        xc = fmul(xc, xf[OC][OLOOP]) + fmul(xe, xf[OE][OMOVE]);
        xj = fmul(xj, xf[OJ][OLOOP]) + fmul(xe, xf[OE][OLOOP]);
        xb = fmul(xj, xf[OJ][OMOVE]) + fmul(xn, xf[ON][OMOVE]);

        let xr = i * NXCELLS;
        if (xe as f64) > 1.0e4 {
            xn = fdiv(xn, xe);
            xc = fdiv(xc, xe);
            xj = fdiv(xj, xe);
            xb = fdiv(xb, xe);
            let sc = F4::splat(narrow(1.0f64 / xe as f64));
            for q in 0..qn {
                let o = dpc + q * 3;
                dpf[o + SM] = dpf[o + SM].mul(sc);
                dpf[o + SD] = dpf[o + SD].mul(sc);
                dpf[o + SI] = dpf[o + SI].mul(sc);
            }
            xmx[xr + XSCALE] = xe;
            totscale = (totscale as f64 + (xe as f64).ln()) as f32;
            xe = 1.0;
        } else {
            xmx[xr + XSCALE] = 1.0;
        }
        xmx[xr + XE_] = xe;
        xmx[xr + XN_] = xn;
        xmx[xr + XJ_] = xj;
        xmx[xr + XB_] = xb;
        xmx[xr + XC_] = xc;
    }
    ox.totscale = totscale;

    if xc.is_nan() {
        range_fail("forward score is NaN");
    } else if l > 0 && xc == 0.0 {
        range_fail("forward score underflow (is 0.0)");
    } else if xc == f32::INFINITY {
        range_fail("forward score overflow (is infinity)");
    }
    (totscale as f64 + (fmul(xc, xf[OC][OMOVE]) as f64).ln()) as f32
}

/// backward_engine(): uses the forward matrix's scale factors. Returns the Backward score (nats).
pub fn backward(do_full: bool, dsq: &[u8], l: usize, om: &FbProfile, fwd: &Omx, bck: &mut Omx) -> f32 {
    debug_assert!(crate::simd::fp_flush_on(), "MXCSR FTZ|DAZ not set: call simd::hmmer_fp_init()");
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    if crate::simd::detect() >= crate::simd::Isa::Avx2 {
        return unsafe {
            if do_full {
                backward_avx2::<true>(dsq, l, om, fwd, bck)
            } else {
                backward_avx2::<false>(dsq, l, om, fwd, bck)
            }
        };
    }
    backward_generic(do_full, dsq, l, om, fwd, bck)
}

fn backward_generic(do_full: bool, dsq: &[u8], l: usize, om: &FbProfile, fwd: &Omx, bck: &mut Omx) -> f32 {
    let qn = om.q;
    assert_eq!(fwd.l, l, "fwd matrix size doesn't agree with length L");
    bck.grow_to(om.m, if do_full { l + 1 } else { 1 }, l);
    bck.m = om.m;
    bck.l = l;
    bck.has_own_scales = false;
    let stride = 3 * qn;
    let nrows = if do_full { l + 1 } else { 1 };
    assert!(om.tfv.len() == 8 * qn && om.rfv.len() == KP * qn && dsq.len() > l);
    let tfv = R(&om.tfv[..]);
    let xf = &om.xf;
    let fx = &fwd.xmx[..(l + 1) * NXCELLS];
    let mut dpf = U(&mut bck.dpf[..nrows * stride]);
    let xmx = &mut bck.xmx[..(l + 1) * NXCELLS];
    let row = |i: usize| if do_full { i * stride } else { 0 };
    let dd = R(&om.tfv[7 * qn..8 * qn]);

    // row L
    let mut dpc = row(l);
    let mut xj = 0.0f32;
    let mut xb = 0.0f32;
    let mut xn = 0.0f32;
    let mut xc = xf[OC][OMOVE];
    let mut xe = fmul(xc, xf[OE][OMOVE]);
    let xev = F4::splat(xe);
    for q in 0..qn {
        dpf[dpc + q * 3 + SM] = xev;
        dpf[dpc + q * 3 + SD] = xev;
    }
    for q in 0..qn {
        dpf[dpc + q * 3 + SI] = F4::ZERO;
    }
    let mut dpv = dpf[dpc + (qn - 1) * 3 + SD].lshiftz();
    let mut dcv = F4::ZERO;
    for q in (0..qn).rev() {
        dcv = dpv.mul(dd[q]);
        let v = dpf[dpc + q * 3 + SD].add(dcv);
        dpf[dpc + q * 3 + SD] = v;
        dpv = v;
    }
    for _j in 1..4 {
        dcv = dcv.lshiftz();
        for q in (0..qn).rev() {
            dcv = dcv.mul(dd[q]);
            dpf[dpc + q * 3 + SD] = dpf[dpc + q * 3 + SD].add(dcv);
        }
    }
    dcv = dpf[dpc + SD].lshiftz();
    for q in (0..qn).rev() {
        dpf[dpc + q * 3 + SM] = dpf[dpc + q * 3 + SM].add(dcv.mul(tfv[7 * q + O_MD]));
        dcv = dpf[dpc + q * 3 + SD];
    }

    let scl = fx[l * NXCELLS + XSCALE];
    if (scl as f64) > 1.0 {
        xe = fdiv(xe, scl);
        xn = fdiv(xn, scl);
        xc = fdiv(xc, scl);
        xj = fdiv(xj, scl);
        xb = fdiv(xb, scl);
        let sv = F4::splat(narrow(1.0f64 / scl as f64));
        for q in 0..qn {
            let o = dpc + q * 3;
            dpf[o + SM] = dpf[o + SM].mul(sv);
            dpf[o + SD] = dpf[o + SD].mul(sv);
            dpf[o + SI] = dpf[o + SI].mul(sv);
        }
    }
    xmx[l * NXCELLS + XSCALE] = scl;
    let mut totscale = (scl as f64).ln() as f32;
    let mut has_own = false;
    {
        let r = l * NXCELLS;
        xmx[r + XE_] = xe;
        xmx[r + XN_] = xn;
        xmx[r + XJ_] = xj;
        xmx[r + XB_] = xb;
        xmx[r + XC_] = xc;
    }

    let tmm0 = tfv[O_MM].lshiftz();
    let tim0 = tfv[O_IM].lshiftz();
    let tdm0 = tfv[O_DM].lshiftz();
    for i in (1..l).rev() {
        dpc = row(i);
        let dpp = row(i + 1);
        let rb = dsq[i + 1] as usize * qn;
        let rp = R(&om.rfv[rb..rb + qn]);

        let mut tmmv = tmm0;
        let mut timv = tim0;
        let mut tdmv = tdm0;
        let mut mpv = dpf[dpp + SM].mul(rp[0]).lshiftz();
        let mut xbv = F4::ZERO;
        for q in (0..qn).rev() {
            let t = R(&om.tfv[7 * q..7 * q + 7]);
            let ipv = dpf[dpp + q * 3 + SI];
            dpf[dpc + q * 3 + SI] = ipv.mul(t[O_II]).add(mpv.mul(timv));
            dpf[dpc + q * 3 + SD] = mpv.mul(tdmv);
            let mcv = ipv.mul(t[O_MI]).add(mpv.mul(tmmv));
            mpv = dpf[dpp + q * 3 + SM].mul(rp[q]);
            dpf[dpc + q * 3 + SM] = mcv;
            tdmv = t[O_DM];
            timv = t[O_IM];
            tmmv = t[O_MM];
            xbv = xbv.add(mpv.mul(t[O_BM]));
        }
        xb = xbv.hsum();
        xc = fmul(xc, xf[OC][OLOOP]);
        xj = fmul(xb, xf[OJ][OMOVE]) + fmul(xj, xf[OJ][OLOOP]);
        xn = fmul(xb, xf[ON][OMOVE]) + fmul(xn, xf[ON][OLOOP]);
        xe = fmul(xc, xf[OE][OMOVE]) + fmul(xj, xf[OE][OLOOP]);
        let xev = F4::splat(xe);

        let mut dpv = dpf[dpc + SD].add(xev).lshiftz();
        let mut dcv = F4::ZERO;
        for q in (0..qn).rev() {
            dcv = dpv.mul(dd[q]);
            let v = dpf[dpc + q * 3 + SD].add(dcv.add(xev));
            dpf[dpc + q * 3 + SD] = v;
            dpv = v;
            dpf[dpc + q * 3 + SM] = dpf[dpc + q * 3 + SM].add(xev);
        }
        for _j in 1..4 {
            dcv = dcv.lshiftz();
            for q in (0..qn).rev() {
                dcv = dcv.mul(dd[q]);
                dpf[dpc + q * 3 + SD] = dpf[dpc + q * 3 + SD].add(dcv);
            }
        }
        let mut dcv = dpf[dpc + SD].lshiftz();
        for q in (0..qn).rev() {
            dpf[dpc + q * 3 + SM] = dpf[dpc + q * 3 + SM].add(dcv.mul(tfv[7 * q + O_MD]));
            dcv = dpf[dpc + q * 3 + SD];
        }

        if (xb as f64) > 1.0e16 {
            has_own = true;
        }
        let r = i * NXCELLS;
        let s = if has_own {
            if (xb as f64) > 1.0e4 {
                xb
            } else {
                1.0
            }
        } else {
            fx[r + XSCALE]
        };
        xmx[r + XSCALE] = s;
        if (s as f64) > 1.0 {
            xe = fdiv(xe, s);
            xn = fdiv(xn, s);
            xj = fdiv(xj, s);
            xb = fdiv(xb, s);
            xc = fdiv(xc, s);
            let sv = F4::splat(narrow(1.0f64 / s as f64));
            for q in 0..qn {
                let o = dpc + q * 3;
                dpf[o + SM] = dpf[o + SM].mul(sv);
                dpf[o + SD] = dpf[o + SD].mul(sv);
                dpf[o + SI] = dpf[o + SI].mul(sv);
            }
            totscale = (totscale as f64 + (s as f64).ln()) as f32;
        }
        xmx[r + XE_] = xe;
        xmx[r + XN_] = xn;
        xmx[r + XJ_] = xj;
        xmx[r + XB_] = xb;
        xmx[r + XC_] = xc;
    }

    // termination at i=0
    let dpp = row(1);
    let rb = dsq[1] as usize * qn;
    let mut xbv = F4::ZERO;
    for q in 0..qn {
        let mpv = dpf[dpp + q * 3 + SM].mul(om.rfv[rb + q]);
        let mpv = mpv.mul(tfv[7 * q + O_BM]);
        xbv = xbv.add(mpv);
    }
    xb = xbv.hsum();
    xn = fmul(xb, xf[ON][OMOVE]) + fmul(xn, xf[ON][OLOOP]);
    xmx[XB_] = xb;
    xmx[XC_] = 0.0;
    xmx[XJ_] = 0.0;
    xmx[XN_] = xn;
    xmx[XE_] = 0.0;
    xmx[XSCALE] = 1.0;
    bck.totscale = totscale;
    bck.has_own_scales = has_own;

    if xn.is_nan() {
        range_fail("backward score is NaN");
    } else if l > 0 && xn == 0.0 {
        range_fail("backward score underflow (is 0.0)");
    } else if xn == f32::INFINITY {
        range_fail("backward score overflow (is infinity)");
    }
    (totscale as f64 + (xn as f64).ln()) as f32
}

// ---------------------------------------------------------------- AVX2 native VEX & 2-way batched kernels

#[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
#[inline(always)]
unsafe fn rshiftz_128(a: std::arch::x86_64::__m128) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    _mm_castsi128_ps(_mm_slli_si128(_mm_castps_si128(a), 4))
}

#[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
#[inline(always)]
unsafe fn lshiftz_128(a: std::arch::x86_64::__m128) -> std::arch::x86_64::__m128 {
    use std::arch::x86_64::*;
    _mm_castsi128_ps(_mm_srli_si128(_mm_castps_si128(a), 4))
}

#[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
#[inline(always)]
unsafe fn hsum_128(a: std::arch::x86_64::__m128) -> f32 {
    use std::arch::x86_64::*;
    let s = _mm_add_ps(a, _mm_shuffle_ps(a, a, 0b10_11_00_01));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehl_ps(s, s)))
}

#[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
#[target_feature(enable = "avx2")]
unsafe fn forward_avx2<const FULL: bool>(dsq: &[u8], l: usize, om: &FbProfile, ox: &mut Omx) -> f32 {
    use std::arch::x86_64::*;
    let qn = om.q;
    let nrows = if FULL { l + 1 } else { 1 };
    ox.grow_to(om.m, nrows, l);
    ox.m = om.m;
    ox.l = l;
    ox.has_own_scales = true;
    let stride = 3 * qn;
    assert!(om.tfv.len() == 8 * qn && om.rfv.len() == KP * qn && dsq.len() > l);
    let tfv = om.tfv.as_ptr() as *const f32;
    let rfv = om.rfv.as_ptr() as *const f32;
    let dd = tfv.add(7 * qn * 4);
    let dpf = ox.dpf.as_mut_ptr() as *mut f32;
    let xmx = ox.xmx.as_mut_ptr();
    let xf = &om.xf;

    let zero = _mm_setzero_ps();
    for q in 0..qn {
        let o = q * 12;
        _mm_store_ps(dpf.add(o), zero);
        _mm_store_ps(dpf.add(o + 4), zero);
        _mm_store_ps(dpf.add(o + 8), zero);
    }
    let mut xe = 0.0f32;
    let mut xn = 1.0f32;
    let mut xj = 0.0f32;
    let mut xb = xf[ON][OMOVE];
    let mut xc = 0.0f32;
    *xmx.add(XE_) = xe;
    *xmx.add(XN_) = xn;
    *xmx.add(XJ_) = xj;
    *xmx.add(XB_) = xb;
    *xmx.add(XC_) = xc;
    *xmx.add(XSCALE) = 1.0;
    let mut totscale = 0.0f32;

    let mut dpc = 0usize;
    let m_lt_100 = om.m < 100;
    for i in 1..=l {
        let dpp = dpc;
        dpc = if FULL { i * stride * 4 } else { 0 };
        let rp = rfv.add((*dsq.get_unchecked(i) as usize) * qn * 4);
        let mut tp = tfv;
        let mut dcv = zero;
        let mut xev = zero;
        let xbv = _mm_set1_ps(xb);

        let last = dpp + (qn - 1) * 12;
        let mut mpv = rshiftz_128(_mm_load_ps(dpf.add(last)));
        let mut dpv = rshiftz_128(_mm_load_ps(dpf.add(last + 4)));
        let mut ipv = rshiftz_128(_mm_load_ps(dpf.add(last + 8)));

        for q in 0..qn {
            let mut sv = _mm_mul_ps(xbv, _mm_load_ps(tp));
            sv = _mm_add_ps(sv, _mm_mul_ps(mpv, _mm_load_ps(tp.add(4))));
            sv = _mm_add_ps(sv, _mm_mul_ps(ipv, _mm_load_ps(tp.add(8))));
            sv = _mm_add_ps(sv, _mm_mul_ps(dpv, _mm_load_ps(tp.add(12))));
            sv = _mm_mul_ps(sv, _mm_load_ps(rp.add(q * 4)));
            xev = _mm_add_ps(xev, sv);

            let op = dpp + q * 12;
            mpv = _mm_load_ps(dpf.add(op));
            dpv = _mm_load_ps(dpf.add(op + 4));
            ipv = _mm_load_ps(dpf.add(op + 8));

            let oc = dpc + q * 12;
            _mm_store_ps(dpf.add(oc), sv);
            _mm_store_ps(dpf.add(oc + 4), dcv);

            dcv = _mm_mul_ps(sv, _mm_load_ps(tp.add(16)));
            let sv2 = _mm_mul_ps(mpv, _mm_load_ps(tp.add(20)));
            _mm_store_ps(dpf.add(oc + 8), _mm_add_ps(sv2, _mm_mul_ps(ipv, _mm_load_ps(tp.add(24)))));
            tp = tp.add(28);
        }

        dcv = rshiftz_128(dcv);
        _mm_store_ps(dpf.add(dpc + 4), zero);
        for q in 0..qn {
            let p = dpf.add(dpc + q * 12 + 4);
            let v = _mm_add_ps(dcv, _mm_load_ps(p));
            _mm_store_ps(p, v);
            dcv = _mm_mul_ps(v, _mm_load_ps(dd.add(q * 4)));
        }

        if m_lt_100 {
            for _j in 1..4 {
                dcv = rshiftz_128(dcv);
                for q in 0..qn {
                    let p = dpf.add(dpc + q * 12 + 4);
                    _mm_store_ps(p, _mm_add_ps(dcv, _mm_load_ps(p)));
                    dcv = _mm_mul_ps(dcv, _mm_load_ps(dd.add(q * 4)));
                }
            }
        } else {
            for _j in 1..4 {
                dcv = rshiftz_128(dcv);
                let mut cv = 0i32;
                for q in 0..qn {
                    let p = dpf.add(dpc + q * 12 + 4);
                    let old = _mm_load_ps(p);
                    let sv = _mm_add_ps(dcv, old);
                    cv |= _mm_movemask_ps(_mm_cmpgt_ps(sv, old));
                    _mm_store_ps(p, sv);
                    dcv = _mm_mul_ps(dcv, _mm_load_ps(dd.add(q * 4)));
                }
                if cv == 0 {
                    break;
                }
            }
        }

        for q in 0..qn {
            xev = _mm_add_ps(_mm_load_ps(dpf.add(dpc + q * 12 + 4)), xev);
        }
        xe = hsum_128(xev);

        xn *= xf[ON][OLOOP];
        xc = xc * xf[OC][OLOOP] + xe * xf[OE][OMOVE];
        xj = xj * xf[OJ][OLOOP] + xe * xf[OE][OLOOP];
        xb = xj * xf[OJ][OMOVE] + xn * xf[ON][OMOVE];

        let xr = xmx.add(i * NXCELLS);
        if (xe as f64) > 1.0e4 {
            xn /= xe;
            xc /= xe;
            xj /= xe;
            xb /= xe;
            let sc = _mm_set1_ps((1.0f64 / xe as f64) as f32);
            for q in 0..qn {
                let o = dpc + q * 12;
                _mm_store_ps(dpf.add(o), _mm_mul_ps(_mm_load_ps(dpf.add(o)), sc));
                _mm_store_ps(dpf.add(o + 4), _mm_mul_ps(_mm_load_ps(dpf.add(o + 4)), sc));
                _mm_store_ps(dpf.add(o + 8), _mm_mul_ps(_mm_load_ps(dpf.add(o + 8)), sc));
            }
            *xr.add(XSCALE) = xe;
            totscale = (totscale as f64 + (xe as f64).ln()) as f32;
            xe = 1.0;
        } else {
            *xr.add(XSCALE) = 1.0;
        }
        *xr.add(XE_) = xe;
        *xr.add(XN_) = xn;
        *xr.add(XJ_) = xj;
        *xr.add(XB_) = xb;
        *xr.add(XC_) = xc;
    }
    ox.totscale = totscale;

    if xc.is_nan() {
        range_fail("forward score is NaN");
    } else if l > 0 && xc == 0.0 {
        range_fail("forward score underflow (is 0.0)");
    } else if xc == f32::INFINITY {
        range_fail("forward score overflow (is infinity)");
    }
    (totscale as f64 + ((xc * xf[OC][OMOVE]) as f64).ln()) as f32
}

#[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
#[target_feature(enable = "avx2")]
unsafe fn backward_avx2<const FULL: bool>(dsq: &[u8], l: usize, om: &FbProfile, fwd: &Omx, bck: &mut Omx) -> f32 {
    use std::arch::x86_64::*;
    let qn = om.q;
    assert_eq!(fwd.l, l, "fwd matrix size doesn't agree with length L");
    let nrows = if FULL { l + 1 } else { 1 };
    bck.grow_to(om.m, nrows, l);
    bck.m = om.m;
    bck.l = l;
    bck.has_own_scales = false;
    let stride4 = 3 * qn * 4;
    assert!(om.tfv.len() == 8 * qn && om.rfv.len() == KP * qn && dsq.len() > l);
    let tfv = om.tfv.as_ptr() as *const f32;
    let rfv = om.rfv.as_ptr() as *const f32;
    let dd = tfv.add(7 * qn * 4);
    let fx = fwd.xmx.as_ptr();
    let dpf = bck.dpf.as_mut_ptr() as *mut f32;
    let xmx = bck.xmx.as_mut_ptr();
    let xf = &om.xf;
    let zero = _mm_setzero_ps();

    let mut dpc = if FULL { l * stride4 } else { 0 };
    let mut xj = 0.0f32;
    let mut xb = 0.0f32;
    let mut xn = 0.0f32;
    let mut xc = xf[OC][OMOVE];
    let mut xe = xc * xf[OE][OMOVE];
    let xev = _mm_set1_ps(xe);
    for q in 0..qn {
        let o = dpc + q * 12;
        _mm_store_ps(dpf.add(o), xev);
        _mm_store_ps(dpf.add(o + 4), xev);
        _mm_store_ps(dpf.add(o + 8), zero);
    }
    let mut dpv = lshiftz_128(_mm_load_ps(dpf.add(dpc + (qn - 1) * 12 + 4)));
    let mut dcv = zero;
    for q in (0..qn).rev() {
        let p = dpf.add(dpc + q * 12 + 4);
        dcv = _mm_mul_ps(dpv, _mm_load_ps(dd.add(q * 4)));
        let v = _mm_add_ps(_mm_load_ps(p), dcv);
        _mm_store_ps(p, v);
        dpv = v;
    }
    for _j in 1..4 {
        dcv = lshiftz_128(dcv);
        for q in (0..qn).rev() {
            let p = dpf.add(dpc + q * 12 + 4);
            dcv = _mm_mul_ps(dcv, _mm_load_ps(dd.add(q * 4)));
            _mm_store_ps(p, _mm_add_ps(_mm_load_ps(p), dcv));
        }
    }
    dcv = lshiftz_128(_mm_load_ps(dpf.add(dpc + 4)));
    for q in (0..qn).rev() {
        let o = dpc + q * 12;
        let m = _mm_add_ps(_mm_load_ps(dpf.add(o)), _mm_mul_ps(dcv, _mm_load_ps(tfv.add(q * 28 + O_MD * 4))));
        _mm_store_ps(dpf.add(o), m);
        dcv = _mm_load_ps(dpf.add(o + 4));
    }

    let scl = *fx.add(l * NXCELLS + XSCALE);
    if (scl as f64) > 1.0 {
        xe /= scl;
        xn /= scl;
        xc /= scl;
        xj /= scl;
        xb /= scl;
        let sv = _mm_set1_ps((1.0f64 / scl as f64) as f32);
        for q in 0..qn {
            let o = dpc + q * 12;
            _mm_store_ps(dpf.add(o), _mm_mul_ps(_mm_load_ps(dpf.add(o)), sv));
            _mm_store_ps(dpf.add(o + 4), _mm_mul_ps(_mm_load_ps(dpf.add(o + 4)), sv));
            _mm_store_ps(dpf.add(o + 8), _mm_mul_ps(_mm_load_ps(dpf.add(o + 8)), sv));
        }
    }
    let rl = xmx.add(l * NXCELLS);
    *rl.add(XSCALE) = scl;
    *rl.add(XE_) = xe;
    *rl.add(XN_) = xn;
    *rl.add(XJ_) = xj;
    *rl.add(XB_) = xb;
    *rl.add(XC_) = xc;
    let mut totscale = (scl as f64).ln() as f32;
    let mut has_own = false;

    let tmm0 = lshiftz_128(_mm_load_ps(tfv.add(O_MM * 4)));
    let tim0 = lshiftz_128(_mm_load_ps(tfv.add(O_IM * 4)));
    let tdm0 = lshiftz_128(_mm_load_ps(tfv.add(O_DM * 4)));
    for i in (1..l).rev() {
        dpc = if FULL { i * stride4 } else { 0 };
        let dpp = if FULL { (i + 1) * stride4 } else { 0 };
        let rp = rfv.add((*dsq.get_unchecked(i + 1) as usize) * qn * 4);

        let mut tmmv = tmm0;
        let mut timv = tim0;
        let mut tdmv = tdm0;
        let mut mpv = lshiftz_128(_mm_mul_ps(_mm_load_ps(dpf.add(dpp)), _mm_load_ps(rp)));
        let mut xbv = zero;
        for q in (0..qn).rev() {
            let t = tfv.add(q * 28);
            let op = dpp + q * 12;
            let oc = dpc + q * 12;
            let ipv = _mm_load_ps(dpf.add(op + 8));
            _mm_store_ps(dpf.add(oc + 8), _mm_add_ps(_mm_mul_ps(ipv, _mm_load_ps(t.add(O_II * 4))), _mm_mul_ps(mpv, timv)));
            _mm_store_ps(dpf.add(oc + 4), _mm_mul_ps(mpv, tdmv));
            let mcv = _mm_add_ps(_mm_mul_ps(ipv, _mm_load_ps(t.add(O_MI * 4))), _mm_mul_ps(mpv, tmmv));
            mpv = _mm_mul_ps(_mm_load_ps(dpf.add(op)), _mm_load_ps(rp.add(q * 4)));
            _mm_store_ps(dpf.add(oc), mcv);
            tdmv = _mm_load_ps(t.add(O_DM * 4));
            timv = _mm_load_ps(t.add(O_IM * 4));
            tmmv = _mm_load_ps(t.add(O_MM * 4));
            xbv = _mm_add_ps(xbv, _mm_mul_ps(mpv, _mm_load_ps(t.add(O_BM * 4))));
        }
        xb = hsum_128(xbv);
        xc *= xf[OC][OLOOP];
        xj = xb * xf[OJ][OMOVE] + xj * xf[OJ][OLOOP];
        xn = xb * xf[ON][OMOVE] + xn * xf[ON][OLOOP];
        xe = xc * xf[OE][OMOVE] + xj * xf[OE][OLOOP];
        let xev = _mm_set1_ps(xe);

        let mut dpv = lshiftz_128(_mm_add_ps(_mm_load_ps(dpf.add(dpc + 4)), xev));
        let mut dcv = zero;
        for q in (0..qn).rev() {
            let o = dpc + q * 12;
            dcv = _mm_mul_ps(dpv, _mm_load_ps(dd.add(q * 4)));
            let v = _mm_add_ps(_mm_load_ps(dpf.add(o + 4)), _mm_add_ps(dcv, xev));
            _mm_store_ps(dpf.add(o + 4), v);
            dpv = v;
            _mm_store_ps(dpf.add(o), _mm_add_ps(_mm_load_ps(dpf.add(o)), xev));
        }
        for _j in 1..4 {
            dcv = lshiftz_128(dcv);
            for q in (0..qn).rev() {
                let p = dpf.add(dpc + q * 12 + 4);
                dcv = _mm_mul_ps(dcv, _mm_load_ps(dd.add(q * 4)));
                _mm_store_ps(p, _mm_add_ps(_mm_load_ps(p), dcv));
            }
        }
        let mut dcv = lshiftz_128(_mm_load_ps(dpf.add(dpc + 4)));
        for q in (0..qn).rev() {
            let o = dpc + q * 12;
            let m = _mm_add_ps(_mm_load_ps(dpf.add(o)), _mm_mul_ps(dcv, _mm_load_ps(tfv.add(q * 28 + O_MD * 4))));
            _mm_store_ps(dpf.add(o), m);
            dcv = _mm_load_ps(dpf.add(o + 4));
        }

        if (xb as f64) > 1.0e16 {
            has_own = true;
        }
        let r = i * NXCELLS;
        let s = if has_own {
            if (xb as f64) > 1.0e4 { xb } else { 1.0 }
        } else {
            *fx.add(r + XSCALE)
        };
        let xr = xmx.add(r);
        *xr.add(XSCALE) = s;
        if (s as f64) > 1.0 {
            xe /= s;
            xn /= s;
            xj /= s;
            xb /= s;
            xc /= s;
            let sv = _mm_set1_ps((1.0f64 / s as f64) as f32);
            for q in 0..qn {
                let o = dpc + q * 12;
                _mm_store_ps(dpf.add(o), _mm_mul_ps(_mm_load_ps(dpf.add(o)), sv));
                _mm_store_ps(dpf.add(o + 4), _mm_mul_ps(_mm_load_ps(dpf.add(o + 4)), sv));
                _mm_store_ps(dpf.add(o + 8), _mm_mul_ps(_mm_load_ps(dpf.add(o + 8)), sv));
            }
            totscale = (totscale as f64 + (s as f64).ln()) as f32;
        }
        *xr.add(XE_) = xe;
        *xr.add(XN_) = xn;
        *xr.add(XJ_) = xj;
        *xr.add(XB_) = xb;
        *xr.add(XC_) = xc;
    }

    let dpp = if FULL { stride4 } else { 0 };
    let rp = rfv.add((*dsq.get_unchecked(1) as usize) * qn * 4);
    let mut xbv = zero;
    for q in 0..qn {
        let mpv = _mm_mul_ps(_mm_load_ps(dpf.add(dpp + q * 12)), _mm_load_ps(rp.add(q * 4)));
        xbv = _mm_add_ps(xbv, _mm_mul_ps(mpv, _mm_load_ps(tfv.add(q * 28 + O_BM * 4))));
    }
    xb = hsum_128(xbv);
    xn = xb * xf[ON][OMOVE] + xn * xf[ON][OLOOP];
    *xmx.add(XB_) = xb;
    *xmx.add(XC_) = 0.0;
    *xmx.add(XJ_) = 0.0;
    *xmx.add(XN_) = xn;
    *xmx.add(XE_) = 0.0;
    *xmx.add(XSCALE) = 1.0;
    bck.totscale = totscale;
    bck.has_own_scales = has_own;

    if xn.is_nan() {
        range_fail("backward score is NaN");
    } else if l > 0 && xn == 0.0 {
        range_fail("backward score underflow (is 0.0)");
    } else if xn == f32::INFINITY {
        range_fail("backward score overflow (is infinity)");
    }
    (totscale as f64 + (xn as f64).ln()) as f32
}

/// 2-way AVX2 batched Forward parser (`do_full = false`): runs two sequences simultaneously
/// (lane 0..3 = seq0, lane 4..7 = seq1) against the same model `om`, producing bit-identical
/// Forward scores and `xmx` special-state rows in `ox0` and `ox1`. Requires `l0 >= l1 >= 1`.
#[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
#[target_feature(enable = "avx2")]
unsafe fn forward_parser_2x_avx2(
    dsq0: &[u8],
    l0: usize,
    dsq1: &[u8],
    l1: usize,
    om: &FbProfile,
    ox0: &mut Omx,
    ox1: &mut Omx,
    dpf2: &mut Vec<[f32; 8]>,
) -> (f32, f32) {
    use std::arch::x86_64::*;
    debug_assert!(l0 >= l1 && l1 > 0);
    let qn = om.q;
    ox0.grow_to(om.m, 1, l0);
    ox0.m = om.m;
    ox0.l = l0;
    ox0.has_own_scales = true;
    ox1.grow_to(om.m, 1, l1);
    ox1.m = om.m;
    ox1.l = l1;
    ox1.has_own_scales = true;
    assert!(om.tfv.len() == 8 * qn && om.rfv.len() == KP * qn && dsq0.len() > l0 && dsq1.len() > l1);

    let need2 = 3 * qn;
    if dpf2.len() < need2 {
        dpf2.resize(need2, [0.0; 8]);
    }
    let dp = dpf2.as_mut_ptr() as *mut f32;
    let tfv = om.tfv.as_ptr() as *const f32;
    let rfv = om.rfv.as_ptr() as *const f32;
    let dd = tfv.add(7 * qn * 4);
    let xmx0 = ox0.xmx.as_mut_ptr();
    let xmx1 = ox1.xmx.as_mut_ptr();

    let (pmove0, ploop0) = length_moves(om.nj, l0);
    let (pmove1, ploop1) = length_moves(om.nj, l1);
    let emove = om.xf[OE][OMOVE];
    let eloop = om.xf[OE][OLOOP];

    let zero = _mm256_setzero_ps();
    for q in 0..qn {
        let o = q * 24;
        _mm256_storeu_ps(dp.add(o), zero);
        _mm256_storeu_ps(dp.add(o + 8), zero);
        _mm256_storeu_ps(dp.add(o + 16), zero);
    }

    let (mut xe0, mut xn0, mut xj0, mut xb0, mut xc0, mut totscale0) = (0.0f32, 1.0f32, 0.0f32, pmove0, 0.0f32, 0.0f32);
    let (mut xe1, mut xn1, mut xj1, mut xb1, mut xc1, mut totscale1) = (0.0f32, 1.0f32, 0.0f32, pmove1, 0.0f32, 0.0f32);
    *xmx0.add(XE_) = xe0; *xmx0.add(XN_) = xn0; *xmx0.add(XJ_) = xj0; *xmx0.add(XB_) = xb0; *xmx0.add(XC_) = xc0; *xmx0.add(XSCALE) = 1.0;
    *xmx1.add(XE_) = xe1; *xmx1.add(XN_) = xn1; *xmx1.add(XJ_) = xj1; *xmx1.add(XB_) = xb1; *xmx1.add(XC_) = xc1; *xmx1.add(XSCALE) = 1.0;

    let mask_lo = _mm256_castsi256_ps(_mm256_set_epi32(0, 0, 0, 0, -1, -1, -1, -1));
    let mask_hi = _mm256_castsi256_ps(_mm256_set_epi32(-1, -1, -1, -1, 0, 0, 0, 0));
    let m_lt_100 = om.m < 100;

    for i in 1..=l1 {
        let rp0 = rfv.add((*dsq0.get_unchecked(i) as usize) * qn * 4);
        let rp1 = rfv.add((*dsq1.get_unchecked(i) as usize) * qn * 4);
        let mut tp = tfv;
        let mut dcv = zero;
        let mut xev = zero;
        let xbv = _mm256_set_m128(_mm_set1_ps(xb1), _mm_set1_ps(xb0));

        let last = (qn - 1) * 24;
        let mut mpv = _mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(_mm256_loadu_ps(dp.add(last))), 4));
        let mut dpv = _mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(_mm256_loadu_ps(dp.add(last + 8))), 4));
        let mut ipv = _mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(_mm256_loadu_ps(dp.add(last + 16))), 4));

        for q in 0..qn {
            let t0 = _mm256_broadcast_ps(&*(tp as *const __m128));
            let t1 = _mm256_broadcast_ps(&*(tp.add(4) as *const __m128));
            let t2 = _mm256_broadcast_ps(&*(tp.add(8) as *const __m128));
            let t3 = _mm256_broadcast_ps(&*(tp.add(12) as *const __m128));
            let mut sv = _mm256_mul_ps(xbv, t0);
            sv = _mm256_add_ps(sv, _mm256_mul_ps(mpv, t1));
            sv = _mm256_add_ps(sv, _mm256_mul_ps(ipv, t2));
            sv = _mm256_add_ps(sv, _mm256_mul_ps(dpv, t3));
            let rq = _mm256_set_m128(_mm_load_ps(rp1.add(q * 4)), _mm_load_ps(rp0.add(q * 4)));
            sv = _mm256_mul_ps(sv, rq);
            xev = _mm256_add_ps(xev, sv);

            let o = q * 24;
            mpv = _mm256_loadu_ps(dp.add(o));
            dpv = _mm256_loadu_ps(dp.add(o + 8));
            ipv = _mm256_loadu_ps(dp.add(o + 16));

            _mm256_storeu_ps(dp.add(o), sv);
            _mm256_storeu_ps(dp.add(o + 8), dcv);

            let t4 = _mm256_broadcast_ps(&*(tp.add(16) as *const __m128));
            let t5 = _mm256_broadcast_ps(&*(tp.add(20) as *const __m128));
            let t6 = _mm256_broadcast_ps(&*(tp.add(24) as *const __m128));
            dcv = _mm256_mul_ps(sv, t4);
            let sv2 = _mm256_mul_ps(mpv, t5);
            _mm256_storeu_ps(dp.add(o + 16), _mm256_add_ps(sv2, _mm256_mul_ps(ipv, t6)));
            tp = tp.add(28);
        }

        dcv = _mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(dcv), 4));
        _mm256_storeu_ps(dp.add(8), zero);
        for q in 0..qn {
            let p = dp.add(q * 24 + 8);
            let v = _mm256_add_ps(dcv, _mm256_loadu_ps(p));
            _mm256_storeu_ps(p, v);
            let ddq = _mm256_broadcast_ps(&*(dd.add(q * 4) as *const __m128));
            dcv = _mm256_mul_ps(v, ddq);
        }

        if m_lt_100 {
            for _j in 1..4 {
                dcv = _mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(dcv), 4));
                for q in 0..qn {
                    let p = dp.add(q * 24 + 8);
                    _mm256_storeu_ps(p, _mm256_add_ps(dcv, _mm256_loadu_ps(p)));
                    let ddq = _mm256_broadcast_ps(&*(dd.add(q * 4) as *const __m128));
                    dcv = _mm256_mul_ps(dcv, ddq);
                }
            }
        } else {
            let mut a0 = true;
            let mut a1 = true;
            for _j in 1..4 {
                dcv = _mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(dcv), 4));
                if !a0 {
                    dcv = _mm256_and_ps(dcv, mask_hi);
                } else if !a1 {
                    dcv = _mm256_and_ps(dcv, mask_lo);
                }
                let mut cv = 0i32;
                for q in 0..qn {
                    let p = dp.add(q * 24 + 8);
                    let old = _mm256_loadu_ps(p);
                    let sv = _mm256_add_ps(dcv, old);
                    cv |= _mm256_movemask_ps(_mm256_cmp_ps(sv, old, _CMP_GT_OQ));
                    _mm256_storeu_ps(p, sv);
                    let ddq = _mm256_broadcast_ps(&*(dd.add(q * 4) as *const __m128));
                    dcv = _mm256_mul_ps(dcv, ddq);
                }
                a0 &= (cv & 0x0f) != 0;
                a1 &= (cv & 0xf0) != 0;
                if !a0 && !a1 {
                    break;
                }
            }
        }

        for q in 0..qn {
            xev = _mm256_add_ps(_mm256_loadu_ps(dp.add(q * 24 + 8)), xev);
        }
        xe0 = hsum_128(_mm256_castps256_ps128(xev));
        xe1 = hsum_128(_mm256_extractf128_ps(xev, 1));

        xn0 *= ploop0;
        xc0 = xc0 * ploop0 + xe0 * emove;
        xj0 = xj0 * ploop0 + xe0 * eloop;
        xb0 = xj0 * pmove0 + xn0 * pmove0;

        xn1 *= ploop1;
        xc1 = xc1 * ploop1 + xe1 * emove;
        xj1 = xj1 * ploop1 + xe1 * eloop;
        xb1 = xj1 * pmove1 + xn1 * pmove1;

        let xr0 = xmx0.add(i * NXCELLS);
        let xr1 = xmx1.add(i * NXCELLS);
        let r0 = (xe0 as f64) > 1.0e4;
        let r1 = (xe1 as f64) > 1.0e4;
        if r0 || r1 {
            let sc0 = if r0 {
                xn0 /= xe0;
                xc0 /= xe0;
                xj0 /= xe0;
                xb0 /= xe0;
                *xr0.add(XSCALE) = xe0;
                totscale0 = (totscale0 as f64 + (xe0 as f64).ln()) as f32;
                let s = (1.0f64 / xe0 as f64) as f32;
                xe0 = 1.0;
                s
            } else {
                *xr0.add(XSCALE) = 1.0;
                1.0
            };
            let sc1 = if r1 {
                xn1 /= xe1;
                xc1 /= xe1;
                xj1 /= xe1;
                xb1 /= xe1;
                *xr1.add(XSCALE) = xe1;
                totscale1 = (totscale1 as f64 + (xe1 as f64).ln()) as f32;
                let s = (1.0f64 / xe1 as f64) as f32;
                xe1 = 1.0;
                s
            } else {
                *xr1.add(XSCALE) = 1.0;
                1.0
            };
            let sc = _mm256_set_m128(_mm_set1_ps(sc1), _mm_set1_ps(sc0));
            for q in 0..qn {
                let o = q * 24;
                _mm256_storeu_ps(dp.add(o), _mm256_mul_ps(_mm256_loadu_ps(dp.add(o)), sc));
                _mm256_storeu_ps(dp.add(o + 8), _mm256_mul_ps(_mm256_loadu_ps(dp.add(o + 8)), sc));
                _mm256_storeu_ps(dp.add(o + 16), _mm256_mul_ps(_mm256_loadu_ps(dp.add(o + 16)), sc));
            }
        } else {
            *xr0.add(XSCALE) = 1.0;
            *xr1.add(XSCALE) = 1.0;
        }
        *xr0.add(XE_) = xe0; *xr0.add(XN_) = xn0; *xr0.add(XJ_) = xj0; *xr0.add(XB_) = xb0; *xr0.add(XC_) = xc0;
        *xr1.add(XE_) = xe1; *xr1.add(XN_) = xn1; *xr1.add(XJ_) = xj1; *xr1.add(XB_) = xb1; *xr1.add(XC_) = xc1;
    }

    ox1.totscale = totscale1;
    if xc1.is_nan() {
        range_fail("forward score is NaN");
    } else if xc1 == 0.0 {
        range_fail("forward score underflow (is 0.0)");
    } else if xc1 == f32::INFINITY {
        range_fail("forward score overflow (is infinity)");
    }
    let sc1 = (totscale1 as f64 + ((xc1 * pmove1) as f64).ln()) as f32;

    if l0 > l1 {
        // Finish remaining rows of seq0 in 1-way AVX2 from lane 0's live row.
        let dpf0 = ox0.dpf.as_mut_ptr() as *mut f32;
        for q in 0..qn {
            let o2 = q * 24;
            let o1 = q * 12;
            _mm_store_ps(dpf0.add(o1), _mm_loadu_ps(dp.add(o2)));
            _mm_store_ps(dpf0.add(o1 + 4), _mm_loadu_ps(dp.add(o2 + 8)));
            _mm_store_ps(dpf0.add(o1 + 8), _mm_loadu_ps(dp.add(o2 + 16)));
        }
        let z128 = _mm_setzero_ps();
        for i in (l1 + 1)..=l0 {
            let rp = rfv.add((*dsq0.get_unchecked(i) as usize) * qn * 4);
            let mut tp = tfv;
            let mut dcv = z128;
            let mut xev = z128;
            let xbv = _mm_set1_ps(xb0);
            let last = (qn - 1) * 12;
            let mut mpv = rshiftz_128(_mm_load_ps(dpf0.add(last)));
            let mut dpv = rshiftz_128(_mm_load_ps(dpf0.add(last + 4)));
            let mut ipv = rshiftz_128(_mm_load_ps(dpf0.add(last + 8)));
            for q in 0..qn {
                let mut sv = _mm_mul_ps(xbv, _mm_load_ps(tp));
                sv = _mm_add_ps(sv, _mm_mul_ps(mpv, _mm_load_ps(tp.add(4))));
                sv = _mm_add_ps(sv, _mm_mul_ps(ipv, _mm_load_ps(tp.add(8))));
                sv = _mm_add_ps(sv, _mm_mul_ps(dpv, _mm_load_ps(tp.add(12))));
                sv = _mm_mul_ps(sv, _mm_load_ps(rp.add(q * 4)));
                xev = _mm_add_ps(xev, sv);

                let o = q * 12;
                mpv = _mm_load_ps(dpf0.add(o));
                dpv = _mm_load_ps(dpf0.add(o + 4));
                ipv = _mm_load_ps(dpf0.add(o + 8));

                _mm_store_ps(dpf0.add(o), sv);
                _mm_store_ps(dpf0.add(o + 4), dcv);

                dcv = _mm_mul_ps(sv, _mm_load_ps(tp.add(16)));
                let sv2 = _mm_mul_ps(mpv, _mm_load_ps(tp.add(20)));
                _mm_store_ps(dpf0.add(o + 8), _mm_add_ps(sv2, _mm_mul_ps(ipv, _mm_load_ps(tp.add(24)))));
                tp = tp.add(28);
            }
            dcv = rshiftz_128(dcv);
            _mm_store_ps(dpf0.add(4), z128);
            for q in 0..qn {
                let p = dpf0.add(q * 12 + 4);
                let v = _mm_add_ps(dcv, _mm_load_ps(p));
                _mm_store_ps(p, v);
                dcv = _mm_mul_ps(v, _mm_load_ps(dd.add(q * 4)));
            }
            if m_lt_100 {
                for _j in 1..4 {
                    dcv = rshiftz_128(dcv);
                    for q in 0..qn {
                        let p = dpf0.add(q * 12 + 4);
                        _mm_store_ps(p, _mm_add_ps(dcv, _mm_load_ps(p)));
                        dcv = _mm_mul_ps(dcv, _mm_load_ps(dd.add(q * 4)));
                    }
                }
            } else {
                for _j in 1..4 {
                    dcv = rshiftz_128(dcv);
                    let mut cv = 0i32;
                    for q in 0..qn {
                        let p = dpf0.add(q * 12 + 4);
                        let old = _mm_load_ps(p);
                        let sv = _mm_add_ps(dcv, old);
                        cv |= _mm_movemask_ps(_mm_cmpgt_ps(sv, old));
                        _mm_store_ps(p, sv);
                        dcv = _mm_mul_ps(dcv, _mm_load_ps(dd.add(q * 4)));
                    }
                    if cv == 0 {
                        break;
                    }
                }
            }
            for q in 0..qn {
                xev = _mm_add_ps(_mm_load_ps(dpf0.add(q * 12 + 4)), xev);
            }
            xe0 = hsum_128(xev);
            xn0 *= ploop0;
            xc0 = xc0 * ploop0 + xe0 * emove;
            xj0 = xj0 * ploop0 + xe0 * eloop;
            xb0 = xj0 * pmove0 + xn0 * pmove0;
            let xr0 = xmx0.add(i * NXCELLS);
            if (xe0 as f64) > 1.0e4 {
                xn0 /= xe0;
                xc0 /= xe0;
                xj0 /= xe0;
                xb0 /= xe0;
                let sc = _mm_set1_ps((1.0f64 / xe0 as f64) as f32);
                for q in 0..qn {
                    let o = q * 12;
                    _mm_store_ps(dpf0.add(o), _mm_mul_ps(_mm_load_ps(dpf0.add(o)), sc));
                    _mm_store_ps(dpf0.add(o + 4), _mm_mul_ps(_mm_load_ps(dpf0.add(o + 4)), sc));
                    _mm_store_ps(dpf0.add(o + 8), _mm_mul_ps(_mm_load_ps(dpf0.add(o + 8)), sc));
                }
                *xr0.add(XSCALE) = xe0;
                totscale0 = (totscale0 as f64 + (xe0 as f64).ln()) as f32;
                xe0 = 1.0;
            } else {
                *xr0.add(XSCALE) = 1.0;
            }
            *xr0.add(XE_) = xe0; *xr0.add(XN_) = xn0; *xr0.add(XJ_) = xj0; *xr0.add(XB_) = xb0; *xr0.add(XC_) = xc0;
        }
    }

    ox0.totscale = totscale0;
    if xc0.is_nan() {
        range_fail("forward score is NaN");
    } else if xc0 == 0.0 {
        range_fail("forward score underflow (is 0.0)");
    } else if xc0 == f32::INFINITY {
        range_fail("forward score overflow (is infinity)");
    }
    let sc0 = (totscale0 as f64 + ((xc0 * pmove0) as f64).ln()) as f32;
    (sc0, sc1)
}

/// Score two target sequences (`l0 >= l1 >= 1`) with the Forward parser against `om`, filling
/// `ox0` and `ox1`'s special-state matrices `xmx[0..=L]`. Uses 2-way AVX2 when available.
pub fn forward_parser_pair(
    dsq0: &[u8],
    l0: usize,
    dsq1: &[u8],
    l1: usize,
    om: &mut FbProfile,
    ox0: &mut Omx,
    ox1: &mut Omx,
    dpf2: &mut Vec<[f32; 8]>,
) -> (f32, f32) {
    debug_assert!(crate::simd::fp_flush_on(), "MXCSR FTZ|DAZ not set: call simd::hmmer_fp_init()");
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    if crate::simd::detect() >= crate::simd::Isa::Avx2 && l0 >= l1 && l1 > 0 {
        return unsafe { forward_parser_2x_avx2(dsq0, l0, dsq1, l1, om, ox0, ox1, dpf2) };
    }
    let _ = dpf2;
    om.reconfig_length(l0);
    let sc0 = forward(false, dsq0, l0, om, ox0);
    om.reconfig_length(l1);
    let sc1 = forward(false, dsq1, l1, om, ox1);
    (sc0, sc1)
}

/// 2-way AVX2 batched Backward parser (`do_full = false`): runs two sequences simultaneously
/// (lane 0..3 = seq0, lane 4..7 = seq1) against the same model `om`, producing bit-identical
/// Backward `xmx` special-state rows in `bck0` and `bck1`. Requires `l0 >= l1 >= 1`.
#[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
#[target_feature(enable = "avx2")]
unsafe fn backward_parser_2x_avx2(
    dsq0: &[u8],
    l0: usize,
    dsq1: &[u8],
    l1: usize,
    om: &FbProfile,
    fwd0: &Omx,
    fwd1: &Omx,
    bck0: &mut Omx,
    bck1: &mut Omx,
    dpf2: &mut Vec<[f32; 8]>,
) -> (f32, f32) {
    use std::arch::x86_64::*;
    debug_assert!(l0 >= l1 && l1 > 0);
    let qn = om.q;
    assert_eq!(fwd0.l, l0, "fwd0 matrix size doesn't agree with length L0");
    assert_eq!(fwd1.l, l1, "fwd1 matrix size doesn't agree with length L1");
    bck0.grow_to(om.m, 1, l0);
    bck0.m = om.m;
    bck0.l = l0;
    bck0.has_own_scales = false;
    bck1.grow_to(om.m, 1, l1);
    bck1.m = om.m;
    bck1.l = l1;
    bck1.has_own_scales = false;
    assert!(om.tfv.len() == 8 * qn && om.rfv.len() == KP * qn && dsq0.len() > l0 && dsq1.len() > l1);

    let need2 = 3 * qn;
    if dpf2.len() < need2 {
        dpf2.resize(need2, [0.0; 8]);
    }
    let dp = dpf2.as_mut_ptr() as *mut f32;
    let tfv = om.tfv.as_ptr() as *const f32;
    let rfv = om.rfv.as_ptr() as *const f32;
    let dd = tfv.add(7 * qn * 4);
    let fx0 = fwd0.xmx.as_ptr();
    let fx1 = fwd1.xmx.as_ptr();
    let dpf0 = bck0.dpf.as_mut_ptr() as *mut f32;
    let dpf1 = bck1.dpf.as_mut_ptr() as *mut f32;
    let xmx0 = bck0.xmx.as_mut_ptr();
    let xmx1 = bck1.xmx.as_mut_ptr();

    let (pmove0, ploop0) = length_moves(om.nj, l0);
    let (pmove1, ploop1) = length_moves(om.nj, l1);
    let emove = om.xf[OE][OMOVE];
    let eloop = om.xf[OE][OLOOP];
    let z128 = _mm_setzero_ps();

    // Helper closure for row-L initialization into a 1-way 128-bit DP row.
    let init_last_row = |l: usize, pmove: f32, fx: *const f32, dpf: *mut f32, xmx: *mut f32| -> (f32, f32, f32, f32) {
        let mut xj = 0.0f32;
        let mut xb = 0.0f32;
        let mut xn = 0.0f32;
        let mut xc = pmove;
        let mut xe = xc * emove;
        let xev = _mm_set1_ps(xe);
        for q in 0..qn {
            let o = q * 12;
            _mm_store_ps(dpf.add(o), xev);
            _mm_store_ps(dpf.add(o + 4), xev);
            _mm_store_ps(dpf.add(o + 8), z128);
        }
        let mut dpv = lshiftz_128(_mm_load_ps(dpf.add((qn - 1) * 12 + 4)));
        let mut dcv = z128;
        for q in (0..qn).rev() {
            let p = dpf.add(q * 12 + 4);
            dcv = _mm_mul_ps(dpv, _mm_load_ps(dd.add(q * 4)));
            let v = _mm_add_ps(_mm_load_ps(p), dcv);
            _mm_store_ps(p, v);
            dpv = v;
        }
        for _j in 1..4 {
            dcv = lshiftz_128(dcv);
            for q in (0..qn).rev() {
                let p = dpf.add(q * 12 + 4);
                dcv = _mm_mul_ps(dcv, _mm_load_ps(dd.add(q * 4)));
                _mm_store_ps(p, _mm_add_ps(_mm_load_ps(p), dcv));
            }
        }
        dcv = lshiftz_128(_mm_load_ps(dpf.add(4)));
        for q in (0..qn).rev() {
            let o = q * 12;
            let m = _mm_add_ps(_mm_load_ps(dpf.add(o)), _mm_mul_ps(dcv, _mm_load_ps(tfv.add(q * 28 + O_MD * 4))));
            _mm_store_ps(dpf.add(o), m);
            dcv = _mm_load_ps(dpf.add(o + 4));
        }
        let scl = *fx.add(l * NXCELLS + XSCALE);
        if (scl as f64) > 1.0 {
            xe /= scl;
            xn /= scl;
            xc /= scl;
            xj /= scl;
            xb /= scl;
            let sv = _mm_set1_ps((1.0f64 / scl as f64) as f32);
            for q in 0..qn {
                let o = q * 12;
                _mm_store_ps(dpf.add(o), _mm_mul_ps(_mm_load_ps(dpf.add(o)), sv));
                _mm_store_ps(dpf.add(o + 4), _mm_mul_ps(_mm_load_ps(dpf.add(o + 4)), sv));
                _mm_store_ps(dpf.add(o + 8), _mm_mul_ps(_mm_load_ps(dpf.add(o + 8)), sv));
            }
        }
        let rl = xmx.add(l * NXCELLS);
        *rl.add(XSCALE) = scl;
        *rl.add(XE_) = xe;
        *rl.add(XN_) = xn;
        *rl.add(XJ_) = xj;
        *rl.add(XB_) = xb;
        *rl.add(XC_) = xc;
        let totscale = (scl as f64).ln() as f32;
        (xn, xj, xc, totscale)
    };

    let (mut xn0, mut xj0, mut xc0, mut totscale0) = init_last_row(l0, pmove0, fx0, dpf0, xmx0);
    let mut has_own0 = false;

    // Step 1: advance seq0 1-way from l0-1 down to l1 (inclusive) so both seq0 and seq1 sit at row l1.
    if l0 > l1 {
        let tmm0 = lshiftz_128(_mm_load_ps(tfv.add(O_MM * 4)));
        let tim0 = lshiftz_128(_mm_load_ps(tfv.add(O_IM * 4)));
        let tdm0 = lshiftz_128(_mm_load_ps(tfv.add(O_DM * 4)));
        for i in (l1..l0).rev() {
            let rp = rfv.add((*dsq0.get_unchecked(i + 1) as usize) * qn * 4);
            let mut tmmv = tmm0;
            let mut timv = tim0;
            let mut tdmv = tdm0;
            let mut mpv = lshiftz_128(_mm_mul_ps(_mm_load_ps(dpf0), _mm_load_ps(rp)));
            let mut xbv = z128;
            for q in (0..qn).rev() {
                let t = tfv.add(q * 28);
                let o = q * 12;
                let ipv = _mm_load_ps(dpf0.add(o + 8));
                _mm_store_ps(dpf0.add(o + 8), _mm_add_ps(_mm_mul_ps(ipv, _mm_load_ps(t.add(O_II * 4))), _mm_mul_ps(mpv, timv)));
                _mm_store_ps(dpf0.add(o + 4), _mm_mul_ps(mpv, tdmv));
                let mcv = _mm_add_ps(_mm_mul_ps(ipv, _mm_load_ps(t.add(O_MI * 4))), _mm_mul_ps(mpv, tmmv));
                mpv = _mm_mul_ps(_mm_load_ps(dpf0.add(o)), _mm_load_ps(rp.add(q * 4)));
                _mm_store_ps(dpf0.add(o), mcv);
                tdmv = _mm_load_ps(t.add(O_DM * 4));
                timv = _mm_load_ps(t.add(O_IM * 4));
                tmmv = _mm_load_ps(t.add(O_MM * 4));
                xbv = _mm_add_ps(xbv, _mm_mul_ps(mpv, _mm_load_ps(t.add(O_BM * 4))));
            }
            let mut xb0 = hsum_128(xbv);
            xc0 *= ploop0;
            xj0 = xb0 * pmove0 + xj0 * ploop0;
            xn0 = xb0 * pmove0 + xn0 * ploop0;
            let mut xe0 = xc0 * emove + xj0 * eloop;
            let xev = _mm_set1_ps(xe0);
            let mut dpv = lshiftz_128(_mm_add_ps(_mm_load_ps(dpf0.add(4)), xev));
            let mut dcv = z128;
            for q in (0..qn).rev() {
                let o = q * 12;
                dcv = _mm_mul_ps(dpv, _mm_load_ps(dd.add(q * 4)));
                let v = _mm_add_ps(_mm_load_ps(dpf0.add(o + 4)), _mm_add_ps(dcv, xev));
                _mm_store_ps(dpf0.add(o + 4), v);
                dpv = v;
                _mm_store_ps(dpf0.add(o), _mm_add_ps(_mm_load_ps(dpf0.add(o)), xev));
            }
            for _j in 1..4 {
                dcv = lshiftz_128(dcv);
                for q in (0..qn).rev() {
                    let p = dpf0.add(q * 12 + 4);
                    dcv = _mm_mul_ps(dcv, _mm_load_ps(dd.add(q * 4)));
                    _mm_store_ps(p, _mm_add_ps(_mm_load_ps(p), dcv));
                }
            }
            let mut dcv = lshiftz_128(_mm_load_ps(dpf0.add(4)));
            for q in (0..qn).rev() {
                let o = q * 12;
                let m = _mm_add_ps(_mm_load_ps(dpf0.add(o)), _mm_mul_ps(dcv, _mm_load_ps(tfv.add(q * 28 + O_MD * 4))));
                _mm_store_ps(dpf0.add(o), m);
                dcv = _mm_load_ps(dpf0.add(o + 4));
            }
            if (xb0 as f64) > 1.0e16 {
                has_own0 = true;
            }
            let r = i * NXCELLS;
            let s = if has_own0 {
                if (xb0 as f64) > 1.0e4 { xb0 } else { 1.0 }
            } else {
                *fx0.add(r + XSCALE)
            };
            let xr = xmx0.add(r);
            *xr.add(XSCALE) = s;
            if (s as f64) > 1.0 {
                xe0 /= s;
                xn0 /= s;
                xj0 /= s;
                xb0 /= s;
                xc0 /= s;
                let sv = _mm_set1_ps((1.0f64 / s as f64) as f32);
                for q in 0..qn {
                    let o = q * 12;
                    _mm_store_ps(dpf0.add(o), _mm_mul_ps(_mm_load_ps(dpf0.add(o)), sv));
                    _mm_store_ps(dpf0.add(o + 4), _mm_mul_ps(_mm_load_ps(dpf0.add(o + 4)), sv));
                    _mm_store_ps(dpf0.add(o + 8), _mm_mul_ps(_mm_load_ps(dpf0.add(o + 8)), sv));
                }
                totscale0 = (totscale0 as f64 + (s as f64).ln()) as f32;
            }
            *xr.add(XE_) = xe0;
            *xr.add(XN_) = xn0;
            *xr.add(XJ_) = xj0;
            *xr.add(XB_) = xb0;
            *xr.add(XC_) = xc0;
        }
    }

    // Step 2: init row l1 for seq1, then pack both live rows into 2-way dpf2.
    let (mut xn1, mut xj1, mut xc1, mut totscale1) = init_last_row(l1, pmove1, fx1, dpf1, xmx1);
    let mut has_own1 = false;

    for q in 0..qn {
        let o1 = q * 12;
        let o2 = q * 24;
        _mm256_storeu_ps(dp.add(o2), _mm256_set_m128(_mm_load_ps(dpf1.add(o1)), _mm_load_ps(dpf0.add(o1))));
        _mm256_storeu_ps(dp.add(o2 + 8), _mm256_set_m128(_mm_load_ps(dpf1.add(o1 + 4)), _mm_load_ps(dpf0.add(o1 + 4))));
        _mm256_storeu_ps(dp.add(o2 + 16), _mm256_set_m128(_mm_load_ps(dpf1.add(o1 + 8)), _mm_load_ps(dpf0.add(o1 + 8))));
    }

    // Step 3: 2-way AVX2 lockstep for i = l1 - 1 down to 1.
    let zero = _mm256_setzero_ps();
    let lshiftz_256 = |a: __m256| -> __m256 { _mm256_castsi256_ps(_mm256_srli_si256(_mm256_castps_si256(a), 4)) };
    let tmm0 = lshiftz_256(_mm256_broadcast_ps(&*(tfv.add(O_MM * 4) as *const __m128)));
    let tim0 = lshiftz_256(_mm256_broadcast_ps(&*(tfv.add(O_IM * 4) as *const __m128)));
    let tdm0 = lshiftz_256(_mm256_broadcast_ps(&*(tfv.add(O_DM * 4) as *const __m128)));

    for i in (1..l1).rev() {
        let rp0 = rfv.add((*dsq0.get_unchecked(i + 1) as usize) * qn * 4);
        let rp1 = rfv.add((*dsq1.get_unchecked(i + 1) as usize) * qn * 4);
        let mut tmmv = tmm0;
        let mut timv = tim0;
        let mut tdmv = tdm0;
        let rq0 = _mm256_set_m128(_mm_load_ps(rp1), _mm_load_ps(rp0));
        let mut mpv = lshiftz_256(_mm256_mul_ps(_mm256_loadu_ps(dp), rq0));
        let mut xbv = zero;
        for q in (0..qn).rev() {
            let t = tfv.add(q * 28);
            let o = q * 24;
            let ipv = _mm256_loadu_ps(dp.add(o + 16));
            let tii = _mm256_broadcast_ps(&*(t.add(O_II * 4) as *const __m128));
            let tmi = _mm256_broadcast_ps(&*(t.add(O_MI * 4) as *const __m128));
            _mm256_storeu_ps(dp.add(o + 16), _mm256_add_ps(_mm256_mul_ps(ipv, tii), _mm256_mul_ps(mpv, timv)));
            _mm256_storeu_ps(dp.add(o + 8), _mm256_mul_ps(mpv, tdmv));
            let mcv = _mm256_add_ps(_mm256_mul_ps(ipv, tmi), _mm256_mul_ps(mpv, tmmv));
            let rq = _mm256_set_m128(_mm_load_ps(rp1.add(q * 4)), _mm_load_ps(rp0.add(q * 4)));
            mpv = _mm256_mul_ps(_mm256_loadu_ps(dp.add(o)), rq);
            _mm256_storeu_ps(dp.add(o), mcv);
            tdmv = _mm256_broadcast_ps(&*(t.add(O_DM * 4) as *const __m128));
            timv = _mm256_broadcast_ps(&*(t.add(O_IM * 4) as *const __m128));
            tmmv = _mm256_broadcast_ps(&*(t.add(O_MM * 4) as *const __m128));
            let tbm = _mm256_broadcast_ps(&*(t.add(O_BM * 4) as *const __m128));
            xbv = _mm256_add_ps(xbv, _mm256_mul_ps(mpv, tbm));
        }
        let mut xb0 = hsum_128(_mm256_castps256_ps128(xbv));
        let mut xb1 = hsum_128(_mm256_extractf128_ps(xbv, 1));

        xc0 *= ploop0;
        xj0 = xb0 * pmove0 + xj0 * ploop0;
        xn0 = xb0 * pmove0 + xn0 * ploop0;
        let mut xe0 = xc0 * emove + xj0 * eloop;

        xc1 *= ploop1;
        xj1 = xb1 * pmove1 + xj1 * ploop1;
        xn1 = xb1 * pmove1 + xn1 * ploop1;
        let mut xe1 = xc1 * emove + xj1 * eloop;

        let xev = _mm256_set_m128(_mm_set1_ps(xe1), _mm_set1_ps(xe0));
        let mut dpv = lshiftz_256(_mm256_add_ps(_mm256_loadu_ps(dp.add(8)), xev));
        let mut dcv = zero;
        for q in (0..qn).rev() {
            let o = q * 24;
            let ddq = _mm256_broadcast_ps(&*(dd.add(q * 4) as *const __m128));
            dcv = _mm256_mul_ps(dpv, ddq);
            let v = _mm256_add_ps(_mm256_loadu_ps(dp.add(o + 8)), _mm256_add_ps(dcv, xev));
            _mm256_storeu_ps(dp.add(o + 8), v);
            dpv = v;
            _mm256_storeu_ps(dp.add(o), _mm256_add_ps(_mm256_loadu_ps(dp.add(o)), xev));
        }
        for _j in 1..4 {
            dcv = lshiftz_256(dcv);
            for q in (0..qn).rev() {
                let p = dp.add(q * 24 + 8);
                let ddq = _mm256_broadcast_ps(&*(dd.add(q * 4) as *const __m128));
                dcv = _mm256_mul_ps(dcv, ddq);
                _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), dcv));
            }
        }
        let mut dcv = lshiftz_256(_mm256_loadu_ps(dp.add(8)));
        for q in (0..qn).rev() {
            let o = q * 24;
            let tmd = _mm256_broadcast_ps(&*(tfv.add(q * 28 + O_MD * 4) as *const __m128));
            let m = _mm256_add_ps(_mm256_loadu_ps(dp.add(o)), _mm256_mul_ps(dcv, tmd));
            _mm256_storeu_ps(dp.add(o), m);
            dcv = _mm256_loadu_ps(dp.add(o + 8));
        }

        if (xb0 as f64) > 1.0e16 {
            has_own0 = true;
        }
        if (xb1 as f64) > 1.0e16 {
            has_own1 = true;
        }
        let r = i * NXCELLS;
        let s0 = if has_own0 {
            if (xb0 as f64) > 1.0e4 { xb0 } else { 1.0 }
        } else {
            *fx0.add(r + XSCALE)
        };
        let s1 = if has_own1 {
            if (xb1 as f64) > 1.0e4 { xb1 } else { 1.0 }
        } else {
            *fx1.add(r + XSCALE)
        };
        let xr0 = xmx0.add(r);
        let xr1 = xmx1.add(r);
        *xr0.add(XSCALE) = s0;
        *xr1.add(XSCALE) = s1;
        let r0 = (s0 as f64) > 1.0;
        let r1 = (s1 as f64) > 1.0;
        if r0 || r1 {
            let sv0 = if r0 {
                xe0 /= s0; xn0 /= s0; xj0 /= s0; xb0 /= s0; xc0 /= s0;
                totscale0 = (totscale0 as f64 + (s0 as f64).ln()) as f32;
                (1.0f64 / s0 as f64) as f32
            } else {
                1.0
            };
            let sv1 = if r1 {
                xe1 /= s1; xn1 /= s1; xj1 /= s1; xb1 /= s1; xc1 /= s1;
                totscale1 = (totscale1 as f64 + (s1 as f64).ln()) as f32;
                (1.0f64 / s1 as f64) as f32
            } else {
                1.0
            };
            let sv = _mm256_set_m128(_mm_set1_ps(sv1), _mm_set1_ps(sv0));
            for q in 0..qn {
                let o = q * 24;
                _mm256_storeu_ps(dp.add(o), _mm256_mul_ps(_mm256_loadu_ps(dp.add(o)), sv));
                _mm256_storeu_ps(dp.add(o + 8), _mm256_mul_ps(_mm256_loadu_ps(dp.add(o + 8)), sv));
                _mm256_storeu_ps(dp.add(o + 16), _mm256_mul_ps(_mm256_loadu_ps(dp.add(o + 16)), sv));
            }
        }
        *xr0.add(XE_) = xe0; *xr0.add(XN_) = xn0; *xr0.add(XJ_) = xj0; *xr0.add(XB_) = xb0; *xr0.add(XC_) = xc0;
        *xr1.add(XE_) = xe1; *xr1.add(XN_) = xn1; *xr1.add(XJ_) = xj1; *xr1.add(XB_) = xb1; *xr1.add(XC_) = xc1;
    }

    // Step 4: row 0 for both sequences.
    let rp0 = rfv.add((*dsq0.get_unchecked(1) as usize) * qn * 4);
    let rp1 = rfv.add((*dsq1.get_unchecked(1) as usize) * qn * 4);
    let mut xbv = zero;
    for q in 0..qn {
        let rq = _mm256_set_m128(_mm_load_ps(rp1.add(q * 4)), _mm_load_ps(rp0.add(q * 4)));
        let mpv = _mm256_mul_ps(_mm256_loadu_ps(dp.add(q * 24)), rq);
        let tbm = _mm256_broadcast_ps(&*(tfv.add(q * 28 + O_BM * 4) as *const __m128));
        xbv = _mm256_add_ps(xbv, _mm256_mul_ps(mpv, tbm));
    }
    let xb0 = hsum_128(_mm256_castps256_ps128(xbv));
    let xb1 = hsum_128(_mm256_extractf128_ps(xbv, 1));
    xn0 = xb0 * pmove0 + xn0 * ploop0;
    xn1 = xb1 * pmove1 + xn1 * ploop1;
    *xmx0.add(XB_) = xb0; *xmx0.add(XC_) = 0.0; *xmx0.add(XJ_) = 0.0; *xmx0.add(XN_) = xn0; *xmx0.add(XE_) = 0.0; *xmx0.add(XSCALE) = 1.0;
    *xmx1.add(XB_) = xb1; *xmx1.add(XC_) = 0.0; *xmx1.add(XJ_) = 0.0; *xmx1.add(XN_) = xn1; *xmx1.add(XE_) = 0.0; *xmx1.add(XSCALE) = 1.0;
    bck0.totscale = totscale0;
    bck0.has_own_scales = has_own0;
    bck1.totscale = totscale1;
    bck1.has_own_scales = has_own1;

    for (xn, l) in [(xn0, l0), (xn1, l1)] {
        if xn.is_nan() {
            range_fail("backward score is NaN");
        } else if l > 0 && xn == 0.0 {
            range_fail("backward score underflow (is 0.0)");
        } else if xn == f32::INFINITY {
            range_fail("backward score overflow (is infinity)");
        }
    }
    (
        (totscale0 as f64 + (xn0 as f64).ln()) as f32,
        (totscale1 as f64 + (xn1 as f64).ln()) as f32,
    )
}

/// Score two target sequences (`l0 >= l1 >= 1`) with the Backward parser against `om`, filling
/// `bck0` and `bck1`'s special-state matrices `xmx[0..=L]`. Uses 2-way AVX2 when available.
#[allow(clippy::too_many_arguments)]
pub fn backward_parser_pair(
    dsq0: &[u8],
    l0: usize,
    dsq1: &[u8],
    l1: usize,
    om: &mut FbProfile,
    fwd0: &Omx,
    fwd1: &Omx,
    bck0: &mut Omx,
    bck1: &mut Omx,
    dpf2: &mut Vec<[f32; 8]>,
) -> (f32, f32) {
    debug_assert!(crate::simd::fp_flush_on(), "MXCSR FTZ|DAZ not set: call simd::hmmer_fp_init()");
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    if crate::simd::detect() >= crate::simd::Isa::Avx2 && l0 >= l1 && l1 > 0 {
        return unsafe { backward_parser_2x_avx2(dsq0, l0, dsq1, l1, om, fwd0, fwd1, bck0, bck1, dpf2) };
    }
    let _ = dpf2;
    om.reconfig_length(l0);
    let sc0 = backward(false, dsq0, l0, om, fwd0, bck0);
    om.reconfig_length(l1);
    let sc1 = backward(false, dsq1, l1, om, fwd1, bck1);
    (sc0, sc1)
}
