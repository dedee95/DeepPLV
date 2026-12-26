//! Viterbi filter (HMMER's p7_ViterbiFilter) with bit-identical scores, implemented
//! clean-room as a **lane-batched** kernel: each SIMD lane carries a different target
//! sequence through the same model (inter-sequence parallelism), rows advance in lock step,
//! and finished lanes are refilled with the next sequence.
//!
//! Because lanes are independent problems, the D->D chain is an ordinary sequential
//! vector recurrence along k: there is no striping and no "lazy-F" fix-up loop.
//! Saturating int16 max-plus arithmetic is evaluated per cell exactly as HMMER does,
//! and HMMER's lazy-F shortcut provably never changes an M value, so scores are identical.

use crate::alphabet::KP;
use crate::profile::*;
use crate::simd::Isa;

pub const BASE_W: i16 = 12000;
const NEG: i16 = -32768;

#[inline]
pub fn scale_w() -> f32 {
    (500.0f64 / std::f64::consts::LN_2) as f32
}

#[inline]
pub fn wordify(scale: f32, sc: f32) -> i16 {
    let sc = (scale * sc).round();
    if sc >= 32767.0 {
        32767
    } else if sc <= -32768.0 {
        -32768
    } else {
        sc as i16
    }
}

/// Per-node transition words, in the order the kernel consumes them.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct VitTrans {
    pub bm: i16, // B->M_k      = TSC(k-1,BM)
    pub mm: i16, // M_{k-1}->M_k = TSC(k-1,MM)
    pub im: i16, // I_{k-1}->M_k
    pub dm: i16, // D_{k-1}->M_k
    pub md: i16, // M_k->D_{k+1} = TSC(k,MD)
    pub mi: i16, // M_k->I_k
    pub ii: i16, // I_k->I_k (capped at -1)
    pub dd: i16, // D_k->D_{k+1}
}

/// Compact per-node AVX2 table: transitions (32 B) + 16-byte split emission halves (64 B) = 96 B.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(32))]
pub struct VitNode2 {
    pub trans2: [u32; 8],
    pub em16: [[u8; 16]; 4],
}

#[derive(Clone, Debug)]
pub struct VitProfile {
    pub m: usize,
    pub scale_w: f32,
    /// trans[k], k = 1..=M (index 0 unused)
    pub trans: Vec<VitTrans>,
    /// same transitions duplicated into 32-bit pairs (t,t): broadcast is a pure load
    pub trans2: Vec<[u32; 8]>,
    /// emissions em[k][x] (32 slots, x < KP used), k = 0..=M
    pub em: Vec<[i16; 32]>,
    /// Compact interleaved AVX2 node table (trans2 + 4x16-byte split emissions)
    pub node2: Vec<VitNode2>,
    pub e_loop: i16,
    pub e_move: i16,
    pub vmu: f32,
    pub vlambda: f32,
}

impl VitProfile {
    pub fn new(gm: &Profile) -> Self {
        let m = gm.m;
        let sw = scale_w();
        let tw = |kb: usize, s: usize, maxval: i16| -> i16 {
            let v = if kb < m { wordify(sw, gm.tsc[kb][s]) } else { NEG };
            if v <= maxval { v } else { maxval }
        };
        let mut trans = vec![VitTrans::default(); m + 1];
        for k in 1..=m {
            trans[k] = VitTrans {
                bm: tw(k - 1, P_BM, 0),
                mm: tw(k - 1, P_MM, 0),
                im: tw(k - 1, P_IM, 0),
                dm: tw(k - 1, P_DM, 0),
                md: tw(k, P_MD, 0),
                mi: tw(k, P_MI, 0),
                ii: tw(k, P_II, -1),
                dd: if k < m { wordify(sw, gm.tsc[k][P_DD]) } else { NEG },
            };
        }
        let dup = |v: i16| -> u32 { (v as u16 as u32) | ((v as u16 as u32) << 16) };
        let trans2: Vec<[u32; 8]> = trans.iter().map(|t| [dup(t.bm), dup(t.mm), dup(t.im), dup(t.dm), dup(t.md), dup(t.mi), dup(t.ii), dup(t.dd)]).collect();
        let mut em = vec![[NEG; 32]; m + 1];
        let mut node2 = vec![VitNode2::default(); m + 1];
        for k in 1..=m {
            node2[k].trans2 = trans2[k];
            for x in 0..KP {
                em[k][x] = wordify(sw, gm.msc[k][x]);
            }
            for j in 0..16 {
                let a = em[k][j] as u16;
                let b = em[k][16 + j] as u16;
                node2[k].em16[0][j] = (a & 0xff) as u8;
                node2[k].em16[1][j] = (b & 0xff) as u8;
                node2[k].em16[2][j] = (a >> 8) as u8;
                node2[k].em16[3][j] = (b >> 8) as u8;
            }
        }
        VitProfile {
            m,
            scale_w: sw,
            trans,
            trans2,
            em,
            node2,
            e_loop: wordify(sw, gm.xsc[XE][LOOP]),
            e_move: wordify(sw, gm.xsc[XE][MOVE]),
            vmu: gm.evparam[crate::hmm::VMU],
            vlambda: gm.evparam[crate::hmm::VLAMBDA],
        }
    }

    /// xw[N|C|J][MOVE] for target length L (p7_oprofile_ReconfigRestLength)
    #[inline]
    pub fn move_w(&self, l: usize) -> i16 {
        let pmove = (2.0f32 + 1.0f32) / (l as f32 + 2.0f32 + 1.0f32);
        wordify(self.scale_w, pmove.ln())
    }

    #[inline]
    pub fn finish(&self, xc: i16, cmove: i16) -> f32 {
        if xc > NEG {
            let mut sc = xc as f32 + cmove as f32 - BASE_W as f32;
            sc /= self.scale_w;
            (sc as f64 - 3.0) as f32
        } else {
            f32::NEG_INFINITY
        }
    }
}

/// Scalar exact reference of p7_ViterbiFilter (one sequence), used in tests.
pub fn vit_reference(vp: &VitProfile, dsq: &[u8], l: usize) -> f32 {
    let m = vp.m;
    let mv = vp.move_w(l);
    let sat = |v: i32| v.clamp(-32768, 32767) as i16;
    let mut mm = vec![NEG; m + 1];
    let mut im = vec![NEG; m + 1];
    let mut dm = vec![NEG; m + 1];
    let xn: i16 = BASE_W;
    let mut xb: i16 = (xn as i32 + mv as i32) as i16;
    let mut xj: i16 = NEG;
    let mut xc: i16 = NEG;
    for i in 1..=l {
        let x = dsq[i] as usize;
        let (mut mp, mut ip, mut dp) = (NEG, NEG, NEG);
        let mut dcur = NEG;
        let mut xe = NEG;
        for k in 1..=m {
            let t = &vp.trans[k];
            let mut sv = sat(xb as i32 + t.bm as i32);
            sv = sv.max(sat(mp as i32 + t.mm as i32));
            sv = sv.max(sat(ip as i32 + t.im as i32));
            sv = sv.max(sat(dp as i32 + t.dm as i32));
            sv = sat(sv as i32 + vp.em[k][x] as i32);
            xe = xe.max(sv);
            mp = mm[k];
            ip = im[k];
            dp = dm[k];
            im[k] = sat(mp as i32 + t.mi as i32).max(sat(ip as i32 + t.ii as i32));
            mm[k] = sv;
            dm[k] = dcur;
            dcur = sat(sv as i32 + t.md as i32).max(sat(dcur as i32 + t.dd as i32));
        }
        if xe >= 32767 {
            return f32::INFINITY;
        }
        xc = (xc as i32).max(xe as i32 + vp.e_move as i32) as i16;
        xj = (xj as i32).max(xe as i32 + vp.e_loop as i32) as i16;
        xb = (xj as i32 + mv as i32).max(xn as i32 + mv as i32) as i16;
    }
    vp.finish(xc, mv)
}

// ------------------------------------------------------------------ batched kernel

/// Vector of i16 lanes.
pub trait VI16: Copy {
    const W: usize;
    unsafe fn splat(v: i16) -> Self;
    /// broadcast a (t,t) 32-bit pair
    unsafe fn splat2(p: *const u32) -> Self;
    unsafe fn adds(a: Self, b: Self) -> Self;
    unsafe fn max(a: Self, b: Self) -> Self;
    unsafe fn to_arr(a: Self, out: &mut [i16]);
    unsafe fn from_arr(a: &[i16]) -> Self;
    /// Per-row lookup state built from lane residues.
    type Idx: Copy;
    unsafe fn make_idx(res: &[u8]) -> Self::Idx;
    unsafe fn lookup(vp: &VitProfile, k: usize, idx: Self::Idx) -> Self;
    type ResetMask: Copy;
    unsafe fn make_reset_mask(mask: u64) -> Self::ResetMask;
    /// Replace lanes set in `mask` (bit per lane) with -32768.
    unsafe fn reset_lanes(a: Self, mask: Self::ResetMask) -> Self;
}

#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct PI16([i16; 8]);

impl VI16 for PI16 {
    const W: usize = 8;
    type Idx = [u8; 8];
    #[inline(always)]
    unsafe fn splat(v: i16) -> Self {
        PI16([v; 8])
    }
    #[inline(always)]
    unsafe fn splat2(p: *const u32) -> Self {
        PI16([*p as u16 as i16; 8])
    }
    #[inline(always)]
    unsafe fn adds(a: Self, b: Self) -> Self {
        let mut r = [0i16; 8];
        for i in 0..8 {
            r[i] = a.0[i].saturating_add(b.0[i]);
        }
        PI16(r)
    }
    #[inline(always)]
    unsafe fn max(a: Self, b: Self) -> Self {
        let mut r = [0i16; 8];
        for i in 0..8 {
            r[i] = a.0[i].max(b.0[i]);
        }
        PI16(r)
    }
    #[inline(always)]
    unsafe fn to_arr(a: Self, out: &mut [i16]) {
        out[..8].copy_from_slice(&a.0);
    }
    #[inline(always)]
    unsafe fn from_arr(a: &[i16]) -> Self {
        let mut r = [0i16; 8];
        r.copy_from_slice(&a[..8]);
        PI16(r)
    }
    #[inline(always)]
    unsafe fn make_idx(res: &[u8]) -> [u8; 8] {
        let mut r = [0u8; 8];
        r.copy_from_slice(&res[..8]);
        r
    }
    #[inline(always)]
    unsafe fn lookup(vp: &VitProfile, k: usize, idx: [u8; 8]) -> Self {
        let e = &vp.em[k];
        let mut r = [0i16; 8];
        for i in 0..8 {
            r[i] = e[idx[i] as usize];
        }
        PI16(r)
    }
    type ResetMask = u64;
    #[inline(always)]
    unsafe fn make_reset_mask(mask: u64) -> u64 {
        mask
    }
    #[inline(always)]
    unsafe fn reset_lanes(a: Self, mask: u64) -> Self {
        let mut r = a.0;
        for i in 0..8 {
            if mask >> i & 1 == 1 {
                r[i] = NEG;
            }
        }
        PI16(r)
    }
}

#[cfg(target_arch = "x86_64")]
pub mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    #[derive(Clone, Copy)]
    pub struct W2(pub __m256i);
    #[derive(Clone, Copy)]
    pub struct W5(pub __m512i);

    impl VI16 for W2 {
        const W: usize = 16;
        type Idx = [__m256i; 4];
        #[inline(always)]
        unsafe fn splat(v: i16) -> Self {
            W2(_mm256_set1_epi16(v))
        }
        #[inline(always)]
        unsafe fn splat2(p: *const u32) -> Self {
            W2(_mm256_set1_epi32(*p as i32))
        }
        #[inline(always)]
        unsafe fn adds(a: Self, b: Self) -> Self {
            W2(_mm256_adds_epi16(a.0, b.0))
        }
        #[inline(always)]
        unsafe fn max(a: Self, b: Self) -> Self {
            W2(_mm256_max_epi16(a.0, b.0))
        }
        #[inline(always)]
        unsafe fn to_arr(a: Self, out: &mut [i16]) {
            _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, a.0)
        }
        #[inline(always)]
        unsafe fn from_arr(a: &[i16]) -> Self {
            W2(_mm256_loadu_si256(a.as_ptr() as *const __m256i))
        }
        #[inline(always)]
        unsafe fn make_idx(res: &[u8]) -> [__m256i; 4] {
            // byte indices for vpshufb: lane l occupies bytes 2l (lo) and 2l+1 (hi)
            let mut lo0 = [0x80u8; 32];
            let mut lo1 = [0x80u8; 32];
            let mut hi0 = [0x80u8; 32];
            let mut hi1 = [0x80u8; 32];
            for l in 0..16 {
                let r = res[l];
                if r < 16 {
                    lo0[2 * l] = r;
                    hi0[2 * l + 1] = r;
                } else {
                    lo1[2 * l] = r - 16;
                    hi1[2 * l + 1] = r - 16;
                }
            }
            [
                _mm256_loadu_si256(lo0.as_ptr() as *const __m256i),
                _mm256_loadu_si256(lo1.as_ptr() as *const __m256i),
                _mm256_loadu_si256(hi0.as_ptr() as *const __m256i),
                _mm256_loadu_si256(hi1.as_ptr() as *const __m256i),
            ]
        }
        #[inline(always)]
        unsafe fn lookup(vp: &VitProfile, k: usize, idx: [__m256i; 4]) -> Self {
            let t = &vp.node2.get_unchecked(k).em16;
            let a = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(t[0].as_ptr() as *const __m128i)), idx[0]);
            let b = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(t[1].as_ptr() as *const __m128i)), idx[1]);
            let c = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(t[2].as_ptr() as *const __m128i)), idx[2]);
            let d = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(t[3].as_ptr() as *const __m128i)), idx[3]);
            W2(_mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d)))
        }
        type ResetMask = __m256i;
        #[inline(always)]
        unsafe fn make_reset_mask(mask: u64) -> __m256i {
            let mut m = [0i16; 16];
            for i in 0..16 {
                if (mask >> i) & 1 == 1 {
                    m[i] = -1;
                }
            }
            _mm256_loadu_si256(m.as_ptr() as *const __m256i)
        }
        #[inline(always)]
        unsafe fn reset_lanes(a: Self, mask: __m256i) -> Self {
            W2(_mm256_blendv_epi8(a.0, _mm256_set1_epi16(NEG), mask))
        }
    }

    impl VI16 for W5 {
        const W: usize = 32;
        type Idx = __m512i;
        #[inline(always)]
        unsafe fn splat(v: i16) -> Self {
            W5(_mm512_set1_epi16(v))
        }
        #[inline(always)]
        unsafe fn splat2(p: *const u32) -> Self {
            W5(_mm512_set1_epi32(*p as i32))
        }
        #[inline(always)]
        unsafe fn adds(a: Self, b: Self) -> Self {
            W5(_mm512_adds_epi16(a.0, b.0))
        }
        #[inline(always)]
        unsafe fn max(a: Self, b: Self) -> Self {
            W5(_mm512_max_epi16(a.0, b.0))
        }
        #[inline(always)]
        unsafe fn to_arr(a: Self, out: &mut [i16]) {
            _mm512_storeu_si512(out.as_mut_ptr() as *mut _, a.0)
        }
        #[inline(always)]
        unsafe fn from_arr(a: &[i16]) -> Self {
            W5(_mm512_loadu_si512(a.as_ptr() as *const _))
        }
        #[inline(always)]
        unsafe fn make_idx(res: &[u8]) -> __m512i {
            let mut w = [0i16; 32];
            for l in 0..32 {
                w[l] = res[l] as i16;
            }
            _mm512_loadu_si512(w.as_ptr() as *const _)
        }
        #[inline(always)]
        unsafe fn lookup(vp: &VitProfile, k: usize, idx: __m512i) -> Self {
            let t = _mm512_loadu_si512(vp.em.get_unchecked(k).as_ptr() as *const _);
            W5(_mm512_permutexvar_epi16(idx, t))
        }
        type ResetMask = u32;
        #[inline(always)]
        unsafe fn make_reset_mask(mask: u64) -> u32 {
            mask as u32
        }
        #[inline(always)]
        unsafe fn reset_lanes(a: Self, mask: u32) -> Self {
            W5(_mm512_mask_mov_epi16(a.0, mask, _mm512_set1_epi16(NEG)))
        }
    }
}

/// One target for the batched filter.
#[derive(Clone, Copy)]
pub struct Target<'a> {
    pub dsq: &'a [u8],
    pub l: usize,
}

const MAXW: usize = 32;

#[inline(always)]
unsafe fn vit_batch_kernel<V: VI16>(vp: &VitProfile, targets: &[Target], out: &mut [f32], rows: &mut Vec<[V; 3]>, ord: &mut Vec<usize>) {
    let w = V::W;
    let m = vp.m;
    let n = targets.len();
    let neg = V::splat(NEG);
    // Interleaved [M, I, D] per k: 1 cache stream instead of 3.
    rows.clear();
    rows.resize(m + 1, [neg; 3]);

    // Sort targets by length descending so lanes in each wave finish together (fewer resets & bubbles).
    ord.clear();
    ord.extend(0..n);
    if n > w {
        ord.sort_unstable_by(|&a, &b| targets[b].l.cmp(&targets[a].l));
    }

    let mut lane_t = [usize::MAX; MAXW]; // original target index per lane
    let mut lane_i = [0usize; MAXW]; // next row (1-based) per lane
    let mut xb = [0i16; MAXW];
    let mut xj = [NEG; MAXW];
    let mut xc = [NEG; MAXW];
    let mut mv = [0i16; MAXW];
    let mut ovf = [false; MAXW];
    let mut next = 0usize;
    let mut active = 0usize;
    let mut reset_mask: u64 = 0;
    let all_mask: u64 = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
    for l in 0..w {
        if next < n {
            let ti = ord[next];
            let t = &targets[ti];
            lane_t[l] = ti;
            lane_i[l] = 1;
            mv[l] = vp.move_w(t.l);
            xb[l] = (BASE_W as i32 + mv[l] as i32) as i16;
            next += 1;
            active += 1;
            if t.l == 0 {
                panic!("vit_batch: zero-length target must be filtered by caller");
            }
        }
    }
    let mut res = [0u8; MAXW];
    let mut xe_arr = [0i16; MAXW];
    while active > 0 {
        if reset_mask != 0 {
            if reset_mask == all_mask {
                for r in rows.iter_mut() {
                    *r = [neg; 3];
                }
            } else {
                let rm = V::make_reset_mask(reset_mask);
                for k in 0..=m {
                    let r = rows.get_unchecked_mut(k);
                    r[0] = V::reset_lanes(r[0], rm);
                    r[1] = V::reset_lanes(r[1], rm);
                    r[2] = V::reset_lanes(r[2], rm);
                }
            }
            reset_mask = 0;
        }
        for l in 0..w {
            res[l] = if lane_t[l] != usize::MAX { *targets[lane_t[l]].dsq.get_unchecked(lane_i[l]) } else { 0 };
        }
        let idx = V::make_idx(&res[..w]);
        let xbv = V::from_arr(&xb[..w]);
        let mut xev = neg;
        let mut mp = neg;
        let mut ip = neg;
        let mut dp = neg;
        let mut dcur = neg;
        for k in 1..=m {
            let t = if V::W == 16 { vp.node2.get_unchecked(k).trans2.as_ptr() } else { vp.trans2.get_unchecked(k).as_ptr() };
            let mut sv = V::adds(xbv, V::splat2(t));
            sv = V::max(sv, V::adds(mp, V::splat2(t.add(1))));
            sv = V::max(sv, V::adds(ip, V::splat2(t.add(2))));
            sv = V::max(sv, V::adds(dp, V::splat2(t.add(3))));
            sv = V::adds(sv, V::lookup(vp, k, idx));
            xev = V::max(xev, sv);
            let cell = rows.get_unchecked_mut(k);
            mp = cell[0];
            ip = cell[1];
            dp = cell[2];
            cell[1] = V::max(V::adds(mp, V::splat2(t.add(5))), V::adds(ip, V::splat2(t.add(6))));
            cell[0] = sv;
            cell[2] = dcur;
            dcur = V::max(V::adds(sv, V::splat2(t.add(4))), V::adds(dcur, V::splat2(t.add(7))));
        }
        V::to_arr(xev, &mut xe_arr[..w]);
        for l in 0..w {
            let ti = lane_t[l];
            if ti == usize::MAX {
                continue;
            }
            let xe = xe_arr[l];
            if xe >= 32767 {
                ovf[l] = true;
            }
            xc[l] = (xc[l] as i32).max(xe as i32 + vp.e_move as i32) as i16;
            xj[l] = (xj[l] as i32).max(xe as i32 + vp.e_loop as i32) as i16;
            xb[l] = (xj[l] as i32 + mv[l] as i32).max(BASE_W as i32 + mv[l] as i32) as i16;
            if lane_i[l] == targets[ti].l {
                out[ti] = if ovf[l] { f32::INFINITY } else { vp.finish(xc[l], mv[l]) };
                active -= 1;
                lane_t[l] = usize::MAX;
                if next < n {
                    let nti = ord[next];
                    let t = &targets[nti];
                    if t.l == 0 {
                        panic!("vit_batch: zero-length target must be filtered by caller");
                    }
                    lane_t[l] = nti;
                    lane_i[l] = 1;
                    mv[l] = vp.move_w(t.l);
                    xb[l] = (BASE_W as i32 + mv[l] as i32) as i16;
                    xj[l] = NEG;
                    xc[l] = NEG;
                    ovf[l] = false;
                    reset_mask |= 1u64 << l;
                    next += 1;
                    active += 1;
                }
            } else {
                lane_i[l] += 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512f,avx2")]
unsafe fn vit_avx512(vp: &VitProfile, targets: &[Target], out: &mut [f32], ws: &mut VitWorkspace) {
    vit_batch_kernel::<x86::W5>(vp, targets, out, &mut ws.r5, &mut ws.ord)
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vit_avx2(vp: &VitProfile, targets: &[Target], out: &mut [f32], ws: &mut VitWorkspace) {
    vit_batch_kernel::<x86::W2>(vp, targets, out, &mut ws.r2, &mut ws.ord)
}

#[derive(Default)]
pub struct VitWorkspace {
    #[cfg(target_arch = "x86_64")]
    r5: Vec<[x86::W5; 3]>,
    #[cfg(target_arch = "x86_64")]
    r2: Vec<[x86::W2; 3]>,
    rp: Vec<[PI16; 3]>,
    ord: Vec<usize>,
}

/// Score a batch of targets with the Viterbi filter; out[i] = score (nats) for targets[i].
pub fn vit_batch(vp: &VitProfile, isa: Isa, targets: &[Target], out: &mut [f32], ws: &mut VitWorkspace) {
    assert!(out.len() >= targets.len());
    if targets.is_empty() {
        return;
    }
    unsafe {
        match isa {
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => vit_avx512(vp, targets, out, ws),
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => vit_avx2(vp, targets, out, ws),
            _ => vit_batch_kernel::<PI16>(vp, targets, out, &mut ws.rp, &mut ws.ord),
        }
    }
}
