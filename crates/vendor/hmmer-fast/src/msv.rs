//! SSV/MSV filter (HMMER's p7_SSVFilter + p7_MSVFilter) with bit-identical results,
//! implemented with a clean-room "diagonal-lane circular table" layout:
//!
//! * every SIMD lane follows one DP diagonal of the (sequence x model) matrix;
//! * block b, lane l at row i is diagonal d = b*W + l, model position t = (i - d) mod P
//!   with P = W * nb >= M + 1 (position 0 and M+1..P-1 are reset pads);
//! * per residue x a reversed circular score table R_x[u] = s[x][(P-1-u) mod P] makes the
//!   scores for all W lanes of a block one contiguous unaligned load.
//!
//! Each cell is therefore one load + saturating subtract + max: no shifts, no lookups,
//! no striping and no lazy-F. Integer max-plus recurrences give the same cell values in any
//! evaluation order, so this reproduces HMMER's scores exactly.

use crate::alphabet::{K, KP};
use crate::profile::Profile;
use crate::simd::{Isa, VU8, P16};

pub const BASE_B: u8 = 190;

#[inline]
pub fn scale_b() -> f32 {
    (3.0f64 / std::f64::consts::LN_2) as f32
}

/// biased_byteify()
#[inline]
fn biased_byteify(scale: f32, bias: u8, sc: f32) -> u8 {
    let sc = -1.0f32 * (scale * sc).round();
    if sc > (255 - bias as i32) as f32 {
        255
    } else {
        // C: (uint8_t) sc + bias  (cvttss2si, low byte, then int add, stored as uint8)
        ((sc as i32 as u8 as i32) + bias as i32) as u8
    }
}

/// unbiased_byteify()
#[inline]
pub fn unbiased_byteify(scale: f32, sc: f32) -> u8 {
    let sc = -1.0f32 * (scale * sc).round();
    if sc > 255.0 {
        255
    } else {
        sc as i32 as u8
    }
}

#[inline]
pub fn tjb_b(l: usize) -> u8 {
    unbiased_byteify(scale_b(), (3.0f32 / (l as f32 + 3.0f32)).ln())
}

/// MSV/SSV part of an optimized profile.
#[derive(Clone, Debug)]
pub struct MsvProfile {
    pub m: usize,
    pub bias_b: u8,
    pub tbm_b: u8,
    pub tec_b: u8,
    pub scale_b: f32,
    /// rb[x][k] for k=0..=M (k=0 unused = 255)
    pub rb: Vec<[u8; KP]>,
    /// Gumbel params for MSV
    pub mmu: f32,
    pub mlambda: f32,
    tables: Vec<CircTables>,
}

/// Reversed circular tables for one vector width.
#[derive(Clone, Debug)]
pub struct CircTables {
    pub w: usize,
    pub nb: usize,
    pub p: usize,
    pub stride: usize,
    /// SSV signed scores (sbv semantics), KP rows of `stride` bytes
    pub sb: Vec<u8>,
    /// MSV unsigned costs (rbv semantics), KP rows of `stride` bytes
    pub rb: Vec<u8>,
}

impl MsvProfile {
    pub fn new(gm: &Profile) -> Self {
        let m = gm.m;
        let scale = scale_b();
        let mut max = 0.0f32;
        for x in 0..K {
            for k in 0..=m {
                // esl_vec_FMax over rsc[x][(M+1)*2]: includes MSC and ISC entries
                let a = gm.msc[k][x];
                let b = gm.isc[k][x];
                if a > max {
                    max = a;
                }
                if b > max {
                    max = b;
                }
            }
        }
        let bias_b = unbiased_byteify(scale, (-1.0f64 * max as f64) as f32);
        let mut rb = vec![[255u8; KP]; m + 1];
        for k in 1..=m {
            for x in 0..KP {
                rb[k][x] = biased_byteify(scale, bias_b, gm.msc[k][x]);
            }
        }
        let tbm_b = unbiased_byteify(scale, (2.0f32 / (m as f32 * (m as f32 + 1.0))).ln());
        let tec_b = unbiased_byteify(scale, 0.5f32.ln());
        MsvProfile {
            m,
            bias_b,
            tbm_b,
            tec_b,
            scale_b: scale,
            rb,
            mmu: gm.evparam[crate::hmm::MMU],
            mlambda: gm.evparam[crate::hmm::MLAMBDA],
            tables: Vec::new(),
        }
    }

    /// sbv value of a position (sf_conversion): ((127 + bias) -sat rb) ^ 127
    #[inline]
    pub fn sbv_of(&self, rb: u8) -> u8 {
        self.sbv(rb)
    }
    #[inline]
    fn sbv(&self, rb: u8) -> u8 {
        (((127u16 + self.bias_b as u16).min(255) as u8).saturating_sub(rb)) ^ 127
    }

    pub fn build_tables(&mut self, w: usize) {
        if self.tables.iter().any(|t| t.w == w) {
            return;
        }
        let m = self.m;
        let nb = (m + 1 + w - 1) / w;
        let p = nb * w;
        let stride = 2 * p + w;
        let mut sb = vec![0u8; KP * stride];
        let mut rbt = vec![0u8; KP * stride];
        for x in 0..KP {
            for u in 0..stride {
                let t = (p - 1 + p - (u % p)) % p; // (P-1-u) mod P
                let (s, r) = if t >= 1 && t <= m {
                    let r = self.rb[t][x];
                    (self.sbv(r), r)
                } else {
                    (127u8, 255u8)
                };
                sb[x * stride + u] = s;
                rbt[x * stride + u] = r;
            }
        }
        self.tables.push(CircTables { w, nb, p, stride, sb, rb: rbt });
    }

    pub fn tables(&self, w: usize) -> &CircTables {
        self.tables.iter().find(|t| t.w == w).expect("circular tables not built for this width")
    }

    /// Score one sequence (p7_MSVFilter semantics incl. the SSV fast path). dsq 1-indexed.
    /// Returns the MSV score in nats; +inf on overflow.
    pub fn score(&self, isa: Isa, dsq: &[u8], l: usize) -> f32 {
        let tjb = tjb_b(l);
        if self.ssv_applicable(tjb) {
            let xe = Xe::Value(ssv_xe(self, isa, dsq, l));
            self.score_from_xe(isa, xe, dsq, l)
        } else {
            msv_full(self, isa, dsq, l, tjb)
        }
    }

    #[inline]
    pub fn ssv_applicable(&self, tjb: u8) -> bool {
        (tjb as i32 + self.tbm_b as i32 + self.tec_b as i32 + self.bias_b as i32) < 127
    }

    /// Convert a GPU signed SSV maximum into HMMER's unsigned xE (or the overflow condition).
    #[inline]
    pub fn xe_from_signed(&self, s: i16) -> Xe {
        if (s as i32) >= -1 - self.bias_b as i32 {
            Xe::Overflow
        } else {
            Xe::Value((s as i32 + 256) as u8)
        }
    }

    /// p7_SSVFilter decision logic given the SSV maximum; falls back to the full MSV with
    /// the J state exactly where HMMER returns eslENORESULT.
    pub fn score_from_xe(&self, isa: Isa, xe: Xe, dsq: &[u8], l: usize) -> f32 {
        let tjb = tjb_b(l);
        if !self.ssv_applicable(tjb) {
            return msv_full(self, isa, dsq, l, tjb);
        }
        let bias = self.bias_b as i32;
        let base = BASE_B as i32;
        let xbn = base - tjb as i32 - self.tbm_b as i32;
        let xe = match xe {
            Xe::Overflow => 255,
            Xe::Value(v) => v as i32,
        };
        if xe >= 255 - bias {
            if xbn >= 128 {
                return f32::INFINITY;
            }
            return msv_full(self, isa, dsq, l, tjb);
        }
        // uint16 arithmetic in C: xE += base - tjb - tbm; xE -= 128
        let xe2 = ((xe + xbn) as u16).wrapping_sub(128) as i32;
        if xe2 >= 255 - bias {
            return f32::INFINITY;
        }
        let xj = (xe2 as u16).wrapping_sub(self.tec_b as u16) as i32;
        if xj > base {
            return msv_full(self, isa, dsq, l, tjb);
        }
        let mut sc = (xj - tjb as i32) as f32 - base as f32;
        sc /= self.scale_b;
        (sc as f64 - 3.0) as f32
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Xe {
    Value(u8),
    Overflow,
}

// ------------------------------------------------------------------ kernels

#[inline(always)]
unsafe fn ssv_kernel<V: VU8, const NB: usize>(t: &CircTables, dsq: &[u8], l: usize, b0: usize) -> u8 {
    let w = V::W;
    let p = t.p;
    let begin = V::splat(128);
    let mut v = [begin; NB];
    let mut xe0 = begin;
    let mut xe1 = begin;
    // table rows hold 2P+W bytes, so p0 + b*W (p0 < P, b*W < P) never wraps
    let base = t.sb.as_ptr().add(b0 * w);
    let stride = t.stride;
    let mut p0 = p - 1;
    let d = dsq.as_ptr();
    let mut i = 1usize;
    while i <= l {
        if p0 >= 4 && i + 3 <= l {
            // 4 residues without wrap check
            let r0 = base.add(*d.add(i) as usize * stride + (p0 - 1));
            let r1 = base.add(*d.add(i + 1) as usize * stride + (p0 - 2));
            let r2 = base.add(*d.add(i + 2) as usize * stride + (p0 - 3));
            let r3 = base.add(*d.add(i + 3) as usize * stride + (p0 - 4));
            p0 -= 4;
            i += 4;
            let mut b = 0;
            while b + 1 < NB {
                let off0 = b * w;
                let off1 = (b + 1) * w;
                let mut va = V::subs_i8(v[b], V::loadu(r0.add(off0)));
                let mut vb = V::subs_i8(v[b + 1], V::loadu(r0.add(off1)));
                xe0 = V::max_u8(xe0, va);
                xe1 = V::max_u8(xe1, vb);
                va = V::subs_i8(va, V::loadu(r1.add(off0)));
                vb = V::subs_i8(vb, V::loadu(r1.add(off1)));
                xe0 = V::max_u8(xe0, va);
                xe1 = V::max_u8(xe1, vb);
                va = V::subs_i8(va, V::loadu(r2.add(off0)));
                vb = V::subs_i8(vb, V::loadu(r2.add(off1)));
                xe0 = V::max_u8(xe0, va);
                xe1 = V::max_u8(xe1, vb);
                va = V::subs_i8(va, V::loadu(r3.add(off0)));
                vb = V::subs_i8(vb, V::loadu(r3.add(off1)));
                xe0 = V::max_u8(xe0, va);
                xe1 = V::max_u8(xe1, vb);
                v[b] = va;
                v[b + 1] = vb;
                b += 2;
            }
            if b < NB {
                let off0 = b * w;
                let mut va = V::subs_i8(v[b], V::loadu(r0.add(off0)));
                xe0 = V::max_u8(xe0, va);
                va = V::subs_i8(va, V::loadu(r1.add(off0)));
                xe0 = V::max_u8(xe0, va);
                va = V::subs_i8(va, V::loadu(r2.add(off0)));
                xe0 = V::max_u8(xe0, va);
                va = V::subs_i8(va, V::loadu(r3.add(off0)));
                xe0 = V::max_u8(xe0, va);
                v[b] = va;
            }
        } else {
            p0 = if p0 == 0 { p - 1 } else { p0 - 1 };
            let row = base.add(*d.add(i) as usize * stride + p0);
            i += 1;
            let mut b = 0;
            while b + 1 < NB {
                v[b] = V::subs_i8(v[b], V::loadu(row.add(b * w)));
                v[b + 1] = V::subs_i8(v[b + 1], V::loadu(row.add((b + 1) * w)));
                xe0 = V::max_u8(xe0, v[b]);
                xe1 = V::max_u8(xe1, v[b + 1]);
                b += 2;
            }
            if b < NB {
                v[b] = V::subs_i8(v[b], V::loadu(row.add(b * w)));
                xe0 = V::max_u8(xe0, v[b]);
            }
        }
    }
    V::hmax_u8(V::max_u8(xe0, xe1))
}

/// 2-sequence lockstep SSV for small models (NB <= 5 on AVX2, NB <= 8 on AVX-512): shares
/// `p0` and uses 4-way wrap-free unrolling for double ILP without spilling registers.
#[allow(dead_code)]
#[inline(always)]
unsafe fn ssv_pair_kernel<V: VU8, const NB: usize>(t: &CircTables, d0: &[u8], l0: usize, d1: &[u8], l1: usize) -> (u8, u8) {
    let w = V::W;
    let p = t.p;
    let begin = V::splat(128);
    let mut v0 = [begin; NB];
    let mut v1 = [begin; NB];
    let mut xe0 = begin;
    let mut xe1 = begin;
    let base = t.sb.as_ptr();
    let stride = t.stride;
    let mut p0 = p - 1;
    let p_d0 = d0.as_ptr();
    let p_d1 = d1.as_ptr();
    let lmin = l0.min(l1);
    let mut i = 1usize;
    while i <= lmin {
        if i + 3 <= lmin && p0 >= 4 {
            let r00 = base.add(*p_d0.add(i) as usize * stride + (p0 - 1));
            let r01 = base.add(*p_d0.add(i + 1) as usize * stride + (p0 - 2));
            let r02 = base.add(*p_d0.add(i + 2) as usize * stride + (p0 - 3));
            let r03 = base.add(*p_d0.add(i + 3) as usize * stride + (p0 - 4));
            let r10 = base.add(*p_d1.add(i) as usize * stride + (p0 - 1));
            let r11 = base.add(*p_d1.add(i + 1) as usize * stride + (p0 - 2));
            let r12 = base.add(*p_d1.add(i + 2) as usize * stride + (p0 - 3));
            let r13 = base.add(*p_d1.add(i + 3) as usize * stride + (p0 - 4));
            p0 -= 4;
            i += 4;
            for b in 0..NB {
                let off = b * w;
                let mut va = V::subs_i8(v0[b], V::loadu(r00.add(off)));
                let mut vb = V::subs_i8(v1[b], V::loadu(r10.add(off)));
                xe0 = V::max_u8(xe0, va);
                xe1 = V::max_u8(xe1, vb);
                va = V::subs_i8(va, V::loadu(r01.add(off)));
                vb = V::subs_i8(vb, V::loadu(r11.add(off)));
                xe0 = V::max_u8(xe0, va);
                xe1 = V::max_u8(xe1, vb);
                va = V::subs_i8(va, V::loadu(r02.add(off)));
                vb = V::subs_i8(vb, V::loadu(r12.add(off)));
                xe0 = V::max_u8(xe0, va);
                xe1 = V::max_u8(xe1, vb);
                va = V::subs_i8(va, V::loadu(r03.add(off)));
                vb = V::subs_i8(vb, V::loadu(r13.add(off)));
                xe0 = V::max_u8(xe0, va);
                xe1 = V::max_u8(xe1, vb);
                v0[b] = va;
                v1[b] = vb;
            }
        } else {
            p0 = if p0 == 0 { p - 1 } else { p0 - 1 };
            let row0 = base.add(*p_d0.add(i) as usize * stride + p0);
            let row1 = base.add(*p_d1.add(i) as usize * stride + p0);
            i += 1;
            for b in 0..NB {
                let off = b * w;
                v0[b] = V::subs_i8(v0[b], V::loadu(row0.add(off)));
                v1[b] = V::subs_i8(v1[b], V::loadu(row1.add(off)));
                xe0 = V::max_u8(xe0, v0[b]);
                xe1 = V::max_u8(xe1, v1[b]);
            }
        }
    }
    let mut p_tail = p0;
    let mut j = lmin + 1;
    while j <= l0 {
        if j + 3 <= l0 && p_tail >= 4 {
            let r0 = base.add(*p_d0.add(j) as usize * stride + (p_tail - 1));
            let r1 = base.add(*p_d0.add(j + 1) as usize * stride + (p_tail - 2));
            let r2 = base.add(*p_d0.add(j + 2) as usize * stride + (p_tail - 3));
            let r3 = base.add(*p_d0.add(j + 3) as usize * stride + (p_tail - 4));
            p_tail -= 4;
            j += 4;
            for b in 0..NB {
                let off = b * w;
                let mut va = V::subs_i8(v0[b], V::loadu(r0.add(off)));
                xe0 = V::max_u8(xe0, va);
                va = V::subs_i8(va, V::loadu(r1.add(off)));
                xe0 = V::max_u8(xe0, va);
                va = V::subs_i8(va, V::loadu(r2.add(off)));
                xe0 = V::max_u8(xe0, va);
                va = V::subs_i8(va, V::loadu(r3.add(off)));
                xe0 = V::max_u8(xe0, va);
                v0[b] = va;
            }
        } else {
            p_tail = if p_tail == 0 { p - 1 } else { p_tail - 1 };
            let row0 = base.add(*p_d0.add(j) as usize * stride + p_tail);
            j += 1;
            for b in 0..NB {
                v0[b] = V::subs_i8(v0[b], V::loadu(row0.add(b * w)));
                xe0 = V::max_u8(xe0, v0[b]);
            }
        }
    }
    p_tail = p0;
    let mut j = lmin + 1;
    while j <= l1 {
        if j + 3 <= l1 && p_tail >= 4 {
            let r0 = base.add(*p_d1.add(j) as usize * stride + (p_tail - 1));
            let r1 = base.add(*p_d1.add(j + 1) as usize * stride + (p_tail - 2));
            let r2 = base.add(*p_d1.add(j + 2) as usize * stride + (p_tail - 3));
            let r3 = base.add(*p_d1.add(j + 3) as usize * stride + (p_tail - 4));
            p_tail -= 4;
            j += 4;
            for b in 0..NB {
                let off = b * w;
                let mut vb = V::subs_i8(v1[b], V::loadu(r0.add(off)));
                xe1 = V::max_u8(xe1, vb);
                vb = V::subs_i8(vb, V::loadu(r1.add(off)));
                xe1 = V::max_u8(xe1, vb);
                vb = V::subs_i8(vb, V::loadu(r2.add(off)));
                xe1 = V::max_u8(xe1, vb);
                vb = V::subs_i8(vb, V::loadu(r3.add(off)));
                xe1 = V::max_u8(xe1, vb);
                v1[b] = vb;
            }
        } else {
            p_tail = if p_tail == 0 { p - 1 } else { p_tail - 1 };
            let row1 = base.add(*p_d1.add(j) as usize * stride + p_tail);
            j += 1;
            for b in 0..NB {
                v1[b] = V::subs_i8(v1[b], V::loadu(row1.add(b * w)));
                xe1 = V::max_u8(xe1, v1[b]);
            }
        }
    }
    (V::hmax_u8(xe0), V::hmax_u8(xe1))
}

macro_rules! dispatch_nb {
    ($V:ty, $max_nb:expr, $t:expr, $dsq:expr, $l:expr) => {{
        let t = $t;
        let mut best = 0u8;
        let mut b0 = 0;
        while b0 < t.nb {
            let n = (t.nb - b0).min($max_nb);
            let r = match n {
                1 => ssv_kernel::<$V, 1>(t, $dsq, $l, b0),
                2 => ssv_kernel::<$V, 2>(t, $dsq, $l, b0),
                3 => ssv_kernel::<$V, 3>(t, $dsq, $l, b0),
                4 => ssv_kernel::<$V, 4>(t, $dsq, $l, b0),
                5 => ssv_kernel::<$V, 5>(t, $dsq, $l, b0),
                6 => ssv_kernel::<$V, 6>(t, $dsq, $l, b0),
                7 => ssv_kernel::<$V, 7>(t, $dsq, $l, b0),
                8 => ssv_kernel::<$V, 8>(t, $dsq, $l, b0),
                9 => ssv_kernel::<$V, 9>(t, $dsq, $l, b0),
                10 => ssv_kernel::<$V, 10>(t, $dsq, $l, b0),
                11 => ssv_kernel::<$V, 11>(t, $dsq, $l, b0),
                12 => ssv_kernel::<$V, 12>(t, $dsq, $l, b0),
                13 => ssv_kernel::<$V, 13>(t, $dsq, $l, b0),
                14 => ssv_kernel::<$V, 14>(t, $dsq, $l, b0),
                15 => ssv_kernel::<$V, 15>(t, $dsq, $l, b0),
                _ => ssv_kernel::<$V, 16>(t, $dsq, $l, b0),
            };
            best = best.max(r);
            b0 += n;
        }
        best
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512f,avx2")]
unsafe fn ssv_avx512(t: &CircTables, dsq: &[u8], l: usize) -> u8 {
    dispatch_nb!(crate::simd::x86::A5, 16, t, dsq, l)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ssv_avx2(t: &CircTables, dsq: &[u8], l: usize) -> u8 {
    dispatch_nb!(crate::simd::x86::A2, 12, t, dsq, l)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512f,avx2")]
unsafe fn ssv_pair_avx512(t: &CircTables, d0: &[u8], l0: usize, d1: &[u8], l1: usize) -> (u8, u8) {
    match t.nb {
        1 => ssv_pair_kernel::<crate::simd::x86::A5, 1>(t, d0, l0, d1, l1),
        2 => ssv_pair_kernel::<crate::simd::x86::A5, 2>(t, d0, l0, d1, l1),
        3 => ssv_pair_kernel::<crate::simd::x86::A5, 3>(t, d0, l0, d1, l1),
        4 => ssv_pair_kernel::<crate::simd::x86::A5, 4>(t, d0, l0, d1, l1),
        5 => ssv_pair_kernel::<crate::simd::x86::A5, 5>(t, d0, l0, d1, l1),
        6 => ssv_pair_kernel::<crate::simd::x86::A5, 6>(t, d0, l0, d1, l1),
        7 => ssv_pair_kernel::<crate::simd::x86::A5, 7>(t, d0, l0, d1, l1),
        8 => ssv_pair_kernel::<crate::simd::x86::A5, 8>(t, d0, l0, d1, l1),
        _ => (ssv_avx512(t, d0, l0), ssv_avx512(t, d1, l1)),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ssv_pair_avx2(t: &CircTables, d0: &[u8], l0: usize, d1: &[u8], l1: usize) -> (u8, u8) {
    match t.nb {
        1 => ssv_pair_kernel::<crate::simd::x86::A2, 1>(t, d0, l0, d1, l1),
        2 => ssv_pair_kernel::<crate::simd::x86::A2, 2>(t, d0, l0, d1, l1),
        3 => ssv_pair_kernel::<crate::simd::x86::A2, 3>(t, d0, l0, d1, l1),
        4 => ssv_pair_kernel::<crate::simd::x86::A2, 4>(t, d0, l0, d1, l1),
        5 => ssv_pair_kernel::<crate::simd::x86::A2, 5>(t, d0, l0, d1, l1),
        _ => (ssv_avx2(t, d0, l0), ssv_avx2(t, d1, l1)),
    }
}

unsafe fn ssv_portable(t: &CircTables, dsq: &[u8], l: usize) -> u8 {
    dispatch_nb!(P16, 12, t, dsq, l)
}

pub fn isa_width(isa: Isa) -> usize {
    match isa {
        Isa::Avx512 => 64,
        Isa::Avx2 => 32,
        Isa::Portable => 16,
    }
}

/// True when 2-sequence lockstep SSV fits in registers without spilling.
pub fn ssv_pair_supported(om: &MsvProfile, isa: Isa) -> bool {
    let nb = om.tables(isa_width(isa)).nb;
    match isa {
        Isa::Avx512 => nb <= 8,
        Isa::Avx2 => nb <= 5,
        Isa::Portable => false,
    }
}

/// Max SSV cell values for two sequences simultaneously.
pub fn ssv_xe_pair(om: &MsvProfile, isa: Isa, d0: &[u8], l0: usize, d1: &[u8], l1: usize) -> (u8, u8) {
    let t = om.tables(isa_width(isa));
    unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => ssv_pair_avx512(t, d0, l0, d1, l1),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => ssv_pair_avx2(t, d0, l0, d1, l1),
            _ => (ssv_portable(t, d0, l0), ssv_portable(t, d1, l1)),
        }
    }
}

/// Max SSV cell value over the whole comparison (HMMER get_xE()).
pub fn ssv_xe(om: &MsvProfile, isa: Isa, dsq: &[u8], l: usize) -> u8 {
    let t = om.tables(isa_width(isa));
    debug_assert!(dsq.len() >= l + 2);
    unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => ssv_avx512(t, dsq, l),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => ssv_avx2(t, dsq, l),
            _ => ssv_portable(t, dsq, l),
        }
    }
}

/// Full p7_MSVFilter() with the J state (rare path: SSV inconclusive), diagonal-lane layout.
#[inline(always)]
unsafe fn msv_full_kernel<V: VU8>(om: &MsvProfile, t: &CircTables, dsq: &[u8], l: usize, tjb: u8) -> f32 {
    let w = V::W;
    let p = t.p;
    let nb = t.nb;
    let bias = om.bias_b;
    let base = BASE_B;
    let tjbm = (tjb as i32 + om.tbm_b as i32) as u8;
    let biasv = V::splat(bias);
    let zero = V::splat(0);
    let mut v: Vec<V> = vec![zero; nb];
    let mut xj: u8 = 0;
    let mut xb: u8 = base.saturating_sub(tjbm);
    let tb = t.rb.as_ptr();
    let mut p0 = p - 1;
    for i in 1..=l {
        p0 = if p0 == 0 { p - 1 } else { p0 - 1 };
        let row = tb.add(dsq[i] as usize * t.stride);
        let xbv = V::splat(xb);
        let mut xev = zero;
        let row = row.add(p0);
        for b in 0..nb {
            let mut sv = V::max_u8(v[b], xbv);
            sv = V::adds_u8(sv, biasv);
            sv = V::subs_u8(sv, V::loadu(row.add(b * w)));
            xev = V::max_u8(xev, sv);
            v[b] = sv;
        }
        let xe = V::hmax_u8(xev);
        if xe.saturating_add(bias) == 255 {
            return f32::INFINITY;
        }
        let xe2 = xe.saturating_sub(om.tec_b);
        xj = xj.max(xe2);
        xb = base.max(xj).saturating_sub(tjbm);
    }
    let mut sc = (xj as i32 - tjb as i32) as f32 - base as f32;
    sc /= om.scale_b;
    (sc as f64 - 3.0) as f32
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512f,avx2")]
unsafe fn msv_full_avx512(om: &MsvProfile, t: &CircTables, dsq: &[u8], l: usize, tjb: u8) -> f32 {
    msv_full_kernel::<crate::simd::x86::A5>(om, t, dsq, l, tjb)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn msv_full_avx2(om: &MsvProfile, t: &CircTables, dsq: &[u8], l: usize, tjb: u8) -> f32 {
    msv_full_kernel::<crate::simd::x86::A2>(om, t, dsq, l, tjb)
}

fn msv_full(om: &MsvProfile, isa: Isa, dsq: &[u8], l: usize, tjb: u8) -> f32 {
    let t = om.tables(isa_width(isa));
    unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => msv_full_avx512(om, t, dsq, l, tjb),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => msv_full_avx2(om, t, dsq, l, tjb),
            _ => msv_full_kernel::<P16>(om, t, dsq, l, tjb),
        }
    }
}

/// Exact scalar reference of HMMER's full MSV (for tests).
pub fn msv_full_reference(om: &MsvProfile, dsq: &[u8], l: usize) -> f32 {
    let tjb = tjb_b(l);
    let m = om.m;
    let bias = om.bias_b;
    let base = BASE_B;
    let tjbm = (tjb as i32 + om.tbm_b as i32) as u8;
    let mut dp = vec![0u8; m + 1];
    let mut xj: u8 = 0;
    let mut xb: u8 = base.saturating_sub(tjbm);
    for i in 1..=l {
        let x = dsq[i] as usize;
        let mut xe: u8 = 0;
        let mut prev = 0u8;
        for k in 1..=m {
            let mut sv = prev.max(xb);
            sv = sv.saturating_add(bias);
            sv = sv.saturating_sub(om.rb[k][x]);
            xe = xe.max(sv);
            prev = dp[k];
            dp[k] = sv;
        }
        if xe.saturating_add(bias) == 255 {
            return f32::INFINITY;
        }
        xj = xj.max(xe.saturating_sub(om.tec_b));
        xb = base.max(xj).saturating_sub(tjbm);
    }
    let mut sc = (xj as i32 - tjb as i32) as f32 - base as f32;
    sc /= om.scale_b;
    (sc as f64 - 3.0) as f32
}

/// Exact scalar reference of HMMER's SSV get_xE (for tests).
pub fn ssv_xe_reference(om: &MsvProfile, dsq: &[u8], l: usize) -> u8 {
    let m = om.m;
    let mut dp = vec![128u8; m + 2];
    let mut xe = 128u8;
    for i in 1..=l {
        let x = dsq[i] as usize;
        for k in (1..=m).rev() {
            let prev = if k == 1 { 128u8 } else { dp[k - 1] };
            let s = om.sbv(om.rb[k][x]);
            let v = (prev as i8).saturating_sub(s as i8) as u8;
            dp[k] = v;
            xe = xe.max(v);
        }
    }
    xe
}
