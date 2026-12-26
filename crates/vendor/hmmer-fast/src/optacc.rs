//! Optimal accuracy alignment (port of impl_sse/optacc.c): p7_OptimalAccuracy and p7_OATrace.
#![allow(unexpected_cfgs)]

use crate::fwdback::{FbProfile, Omx, F4, NXCELLS, OC, OE, OJ, OLOOP, OMOVE, ON, O_BM, O_DM, O_IM, O_MD, O_MI, O_II, O_MM, SD, SI, SM, XB_, XC_, XE_, XJ_, XN_};
use crate::trace::*;

const NINF: f32 = f32::NEG_INFINITY;

#[inline(always)]
fn fmax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

#[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
#[target_feature(enable = "avx2")]
unsafe fn optimal_accuracy_avx2(om: &FbProfile, pp: &Omx, ox: &mut Omx) -> f32 {
    use std::arch::x86_64::*;
    let qn = om.q;
    let l = pp.l;
    let stride4 = 3 * qn * 4;
    ox.grow_to(om.m, l + 1, l);
    ox.m = om.m;
    ox.l = l;
    let pt = om.post();
    assert!(pt.tfv_mask.len() == 8 * qn && pp.dpf.len() >= (l + 1) * 3 * qn && pp.xmx.len() >= (l + 1) * NXCELLS);

    let tmask = pt.tfv_mask.as_ptr() as *const f32;
    let ddmask = tmask.add(7 * qn * 4);
    let xf = &om.xf;
    let px = pp.xmx.as_ptr();
    let pd = pp.dpf.as_ptr() as *const f32;
    let dpf = ox.dpf.as_mut_ptr() as *mut f32;
    let xmx = ox.xmx.as_mut_ptr();
    let infv = _mm_set1_ps(NINF);
    let ninf_ss = _mm_set_ss(NINF);

    for q in 0..qn {
        let o = q * 12;
        _mm_store_ps(dpf.add(o), infv);
        _mm_store_ps(dpf.add(o + 4), infv);
        _mm_store_ps(dpf.add(o + 8), infv);
    }
    *xmx.add(XE_) = NINF;
    *xmx.add(XN_) = 0.0;
    *xmx.add(XJ_) = NINF;
    *xmx.add(XB_) = 0.0;
    *xmx.add(XC_) = NINF;

    let rshift_ninf = |a: __m128| -> __m128 {
        let s = _mm_castsi128_ps(_mm_slli_si128(_mm_castps_si128(a), 4));
        _mm_move_ss(s, ninf_ss)
    };

    for i in 1..=l {
        let dpp = (i - 1) * stride4;
        let dpc = i * stride4;
        let mut dcv = infv;
        let mut xev = infv;
        let xbv = _mm_set1_ps(*xmx.add((i - 1) * NXCELLS + XB_));
        let last = dpp + (qn - 1) * 12;
        let mut mpv = rshift_ninf(_mm_load_ps(dpf.add(last)));
        let mut dpv = rshift_ninf(_mm_load_ps(dpf.add(last + 4)));
        let mut ipv = rshift_ninf(_mm_load_ps(dpf.add(last + 8)));
        let mut tp = tmask;

        for q in 0..qn {
            let oc = dpc + q * 12;
            let op = dpp + q * 12;
            let mut sv = _mm_and_ps(_mm_load_ps(tp), xbv);
            sv = _mm_max_ps(sv, _mm_and_ps(_mm_load_ps(tp.add(4)), mpv));
            sv = _mm_max_ps(sv, _mm_and_ps(_mm_load_ps(tp.add(8)), ipv));
            sv = _mm_max_ps(sv, _mm_and_ps(_mm_load_ps(tp.add(12)), dpv));
            sv = _mm_add_ps(sv, _mm_load_ps(pd.add(oc)));
            xev = _mm_max_ps(xev, sv);

            mpv = _mm_load_ps(dpf.add(op));
            dpv = _mm_load_ps(dpf.add(op + 4));
            ipv = _mm_load_ps(dpf.add(op + 8));

            _mm_store_ps(dpf.add(oc), sv);
            _mm_store_ps(dpf.add(oc + 4), dcv);

            dcv = _mm_and_ps(_mm_load_ps(tp.add(16)), sv);

            let isv = _mm_max_ps(_mm_and_ps(_mm_load_ps(tp.add(20)), mpv), _mm_and_ps(_mm_load_ps(tp.add(24)), ipv));
            _mm_store_ps(dpf.add(oc + 8), _mm_add_ps(isv, _mm_load_ps(pd.add(oc + 8))));
            tp = tp.add(28);
        }

        dcv = rshift_ninf(dcv);
        for q in 0..qn {
            let p = dpf.add(dpc + q * 12 + 4);
            let v = _mm_max_ps(dcv, _mm_load_ps(p));
            _mm_store_ps(p, v);
            dcv = _mm_and_ps(_mm_load_ps(ddmask.add(q * 4)), v);
        }
        for _j in 1..4 {
            dcv = rshift_ninf(dcv);
            for q in 0..qn {
                let p = dpf.add(dpc + q * 12 + 4);
                _mm_store_ps(p, _mm_max_ps(dcv, _mm_load_ps(p)));
                dcv = _mm_and_ps(_mm_load_ps(ddmask.add(q * 4)), dcv);
            }
        }
        for q in 0..qn {
            xev = _mm_max_ps(xev, _mm_load_ps(dpf.add(dpc + q * 12 + 4)));
        }
        let m = _mm_max_ps(xev, _mm_shuffle_ps(xev, xev, 0b10_11_00_01));
        let xe = _mm_cvtss_f32(_mm_max_ss(m, _mm_movehl_ps(m, m)));

        let xi = i * NXCELLS;
        let xp = (i - 1) * NXCELLS;
        *xmx.add(xi + XE_) = xe;

        let t1 = if xf[OJ][OLOOP] == 0.0 { 0.0 } else { *xmx.add(xp + XJ_) + *px.add(xi + XJ_) };
        let t2 = if xf[OE][OLOOP] == 0.0 { 0.0 } else { xe };
        let xj = fmax(t1, t2);
        *xmx.add(xi + XJ_) = xj;

        let t1 = if xf[OC][OLOOP] == 0.0 { 0.0 } else { *xmx.add(xp + XC_) + *px.add(xi + XC_) };
        let t2 = if xf[OE][OMOVE] == 0.0 { 0.0 } else { xe };
        *xmx.add(xi + XC_) = fmax(t1, t2);

        let xn = if xf[ON][OLOOP] == 0.0 { 0.0 } else { *xmx.add(xp + XN_) + *px.add(xi + XN_) };
        *xmx.add(xi + XN_) = xn;

        let t1 = if xf[ON][OMOVE] == 0.0 { 0.0 } else { xn };
        let t2 = if xf[OJ][OMOVE] == 0.0 { 0.0 } else { xj };
        *xmx.add(xi + XB_) = fmax(t1, t2);
    }
    *xmx.add(l * NXCELLS + XC_)
}

/// p7_OptimalAccuracy(): fills `ox` (full matrix) with OA scores from posterior matrix `pp`.
/// Returns the OA score (expected number of correctly aligned residues).
pub fn optimal_accuracy(om: &FbProfile, pp: &Omx, ox: &mut Omx) -> f32 {
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    if crate::simd::detect() >= crate::simd::Isa::Avx2 {
        return unsafe { optimal_accuracy_avx2(om, pp, ox) };
    }
    let qn = om.q;
    let l = pp.l;
    let stride = 3 * qn;
    ox.grow_to(om.m, l + 1, l);
    ox.m = om.m;
    ox.l = l;
    let tfv = &om.tfv[..];
    let xf = &om.xf;
    let infv = F4::NEG_INF;
    let px = &pp.xmx[..];
    let pd = &pp.dpf[..];
    let dpf = &mut ox.dpf[..];
    let xmx = &mut ox.xmx[..];
    for q in 0..qn {
        dpf[q * 3 + SM] = infv;
        dpf[q * 3 + SI] = infv;
        dpf[q * 3 + SD] = infv;
    }
    xmx[XE_] = NINF;
    xmx[XN_] = 0.0;
    xmx[XJ_] = NINF;
    xmx[XB_] = 0.0;
    xmx[XC_] = NINF;

    let dd = &tfv[7 * qn..8 * qn];
    for i in 1..=l {
        let dpp = (i - 1) * stride;
        let dpc = i * stride;
        let ppr = i * stride;
        let mut dcv = infv;
        let mut xev = infv;
        let xbv = F4::splat(xmx[(i - 1) * NXCELLS + XB_]);
        let mut mpv = dpf[dpp + (qn - 1) * 3 + SM].rshift_fill(NINF);
        let mut dpv = dpf[dpp + (qn - 1) * 3 + SD].rshift_fill(NINF);
        let mut ipv = dpf[dpp + (qn - 1) * 3 + SI].rshift_fill(NINF);
        for q in 0..qn {
            let t = &tfv[7 * q..7 * q + 7];
            let mut sv = F4::gt0_and(t[O_BM], xbv);
            sv = sv.max(F4::gt0_and(t[O_MM], mpv));
            sv = sv.max(F4::gt0_and(t[O_IM], ipv));
            sv = sv.max(F4::gt0_and(t[O_DM], dpv));
            sv = sv.add(pd[ppr + q * 3 + SM]);
            xev = xev.max(sv);

            mpv = dpf[dpp + q * 3 + SM];
            dpv = dpf[dpp + q * 3 + SD];
            ipv = dpf[dpp + q * 3 + SI];

            dpf[dpc + q * 3 + SM] = sv;
            dpf[dpc + q * 3 + SD] = dcv;

            dcv = F4::gt0_and(t[O_MD], sv);

            let mut sv = F4::gt0_and(t[O_MI], mpv);
            sv = sv.max(F4::gt0_and(t[O_II], ipv));
            dpf[dpc + q * 3 + SI] = sv.add(pd[ppr + q * 3 + SI]);
        }

        dcv = dcv.rshift_fill(NINF);
        for q in 0..qn {
            let v = dcv.max(dpf[dpc + q * 3 + SD]);
            dpf[dpc + q * 3 + SD] = v;
            dcv = F4::gt0_and(dd[q], v);
        }
        for _j in 1..4 {
            dcv = dcv.rshift_fill(NINF);
            for q in 0..qn {
                dpf[dpc + q * 3 + SD] = dcv.max(dpf[dpc + q * 3 + SD]);
                dcv = F4::gt0_and(dd[q], dcv);
            }
        }
        for q in 0..qn {
            xev = xev.max(dpf[dpc + q * 3 + SD]);
        }
        let xi = i * NXCELLS;
        let xp = (i - 1) * NXCELLS;
        xmx[xi + XE_] = xev.hmax();

        let t1 = if xf[OJ][OLOOP] == 0.0 { 0.0 } else { xmx[xp + XJ_] + px[xi + XJ_] };
        let t2 = if xf[OE][OLOOP] == 0.0 { 0.0 } else { xmx[xi + XE_] };
        xmx[xi + XJ_] = fmax(t1, t2);

        let t1 = if xf[OC][OLOOP] == 0.0 { 0.0 } else { xmx[xp + XC_] + px[xi + XC_] };
        let t2 = if xf[OE][OMOVE] == 0.0 { 0.0 } else { xmx[xi + XE_] };
        xmx[xi + XC_] = fmax(t1, t2);

        xmx[xi + XN_] = if xf[ON][OLOOP] == 0.0 { 0.0 } else { xmx[xp + XN_] + px[xi + XN_] };

        let t1 = if xf[ON][OMOVE] == 0.0 { 0.0 } else { xmx[xi + XN_] };
        let t2 = if xf[OJ][OMOVE] == 0.0 { 0.0 } else { xmx[xi + XJ_] };
        xmx[xi + XB_] = fmax(t1, t2);
    }
    xmx[l * NXCELLS + XC_]
}

#[inline(always)]
fn get_postprob(pp: &Omx, qn: usize, scur: u8, sprv: u8, q: usize, r: usize, i: usize) -> f32 {
    match scur {
        T_M => unsafe { pp.dpf.get_unchecked(i * 3 * qn + q * 3 + SM).0[r] },
        T_I => unsafe { pp.dpf.get_unchecked(i * 3 * qn + q * 3 + SI).0[r] },
        T_N if sprv == scur => unsafe { *pp.xmx.get_unchecked(i * NXCELLS + XN_) },
        T_N | T_C if sprv == scur => unsafe { *pp.xmx.get_unchecked(i * NXCELLS + XC_) },
        T_N | T_C | T_J if sprv == scur => unsafe { *pp.xmx.get_unchecked(i * NXCELLS + XJ_) },
        _ => 0.0,
    }
}

#[inline(always)]
fn select_m(nt_all: &[[f32; 8]], qn: usize, ox: &Omx, i: usize, k: usize, q: usize, r: usize) -> u8 {
    let nt = unsafe { nt_all.get_unchecked(k) };
    let xb = unsafe { *ox.xmx.get_unchecked((i - 1) * NXCELLS + XB_) };
    let p = (i - 1) * 3 * qn;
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
    let p0 = if nt[1] == 0.0 { NINF } else { mp };
    let p1 = if nt[2] == 0.0 { NINF } else { ip };
    let p2 = if nt[3] == 0.0 { NINF } else { dp };
    let p3 = if nt[0] == 0.0 { NINF } else { xb };
    let mut best = T_M;
    let mut bval = p0;
    if p1 > bval { bval = p1; best = T_I; }
    if p2 > bval { bval = p2; best = T_D; }
    if p3 > bval { best = T_B; }
    best
}

#[inline(always)]
fn select_d(nt_all: &[[f32; 8]], qn: usize, ox: &Omx, i: usize, k: usize, q: usize, r: usize) -> u8 {
    let nt = unsafe { nt_all.get_unchecked(k) };
    let p = i * 3 * qn;
    let (mp, dp) = if q > 0 {
        let o = p + (q - 1) * 3;
        unsafe { (ox.dpf.get_unchecked(o + SM).0[r], ox.dpf.get_unchecked(o + SD).0[r]) }
    } else if r > 0 {
        let o = p + (qn - 1) * 3;
        unsafe { (ox.dpf.get_unchecked(o + SM).0[r - 1], ox.dpf.get_unchecked(o + SD).0[r - 1]) }
    } else {
        (0.0, 0.0)
    };
    let p0 = if nt[4] == 0.0 { NINF } else { mp };
    let p1 = if nt[5] == 0.0 { NINF } else { dp };
    if p0 >= p1 { T_M } else { T_D }
}

#[inline(always)]
fn select_i(nt_all: &[[f32; 8]], qn: usize, ox: &Omx, i: usize, k: usize, q: usize, r: usize) -> u8 {
    let nt = unsafe { nt_all.get_unchecked(k) };
    let o = (i - 1) * 3 * qn + q * 3;
    let p0 = if nt[6] == 0.0 { NINF } else { unsafe { ox.dpf.get_unchecked(o + SM).0[r] } };
    let p1 = if nt[7] == 0.0 { NINF } else { unsafe { ox.dpf.get_unchecked(o + SI).0[r] } };
    if p0 >= p1 { T_M } else { T_I }
}

#[inline(always)]
fn select_c(om: &FbProfile, pp: &Omx, ox: &Omx, i: usize) -> u8 {
    let p0 = if om.xf[OC][OLOOP] == 0.0 { NINF } else { ox.x(i - 1, XC_) + pp.x(i, XC_) };
    let p1 = if om.xf[OE][OMOVE] == 0.0 { NINF } else { ox.x(i, XE_) };
    if p0 > p1 { T_C } else { T_E }
}

#[inline(always)]
fn select_j(om: &FbProfile, pp: &Omx, ox: &Omx, i: usize) -> u8 {
    let p0 = if om.xf[OJ][OLOOP] == 0.0 { NINF } else { ox.x(i - 1, XJ_) + pp.x(i, XJ_) };
    let p1 = if om.xf[OE][OLOOP] == 0.0 { NINF } else { ox.x(i, XE_) };
    if p0 > p1 { T_J } else { T_E }
}

fn select_e(om: &FbProfile, ox: &Omx, i: usize, ret_k: &mut usize) -> u8 {
    let qn = om.q;
    let p = ox.row(i);
    let mut max = NINF;
    let mut smax = T_BOGUS;
    let mut kmax = 0usize;
    for q in 0..qn {
        let u = unsafe { *ox.dpf.get_unchecked(p + q * 3 + SM) };
        for r in 0..4 {
            if u.0[r] >= max {
                max = u.0[r];
                smax = T_M;
                kmax = r * qn + q + 1;
            }
        }
        let u = unsafe { *ox.dpf.get_unchecked(p + q * 3 + SD) };
        for r in 0..4 {
            if u.0[r] > max {
                max = u.0[r];
                smax = T_D;
                kmax = r * qn + q + 1;
            }
        }
    }
    assert!(smax != T_BOGUS, "OA traceback: no E predecessor at i={i}");
    *ret_k = kmax;
    smax
}

#[inline(always)]
fn select_b(om: &FbProfile, ox: &Omx, i: usize) -> u8 {
    let p0 = if om.xf[ON][OMOVE] == 0.0 { NINF } else { ox.x(i, XN_) };
    let p1 = if om.xf[OJ][OMOVE] == 0.0 { NINF } else { ox.x(i, XJ_) };
    if p0 > p1 { T_N } else { T_J }
}

/// p7_OATrace(): traceback of the OA matrix `ox` using posteriors `pp`, into empty `tr`.
pub fn oa_trace(om: &FbProfile, pp: &Omx, ox: &Omx, tr: &mut Trace) {
    assert!(tr.n() == 0, "trace not empty; needs to be Reuse()'d?");
    let qn = om.q;
    let l = ox.l;
    let nt_all = &om.post().nt;
    assert!(ox.dpf.len() >= (l + 1) * 3 * qn && pp.dpf.len() >= (l + 1) * 3 * qn && nt_all.len() > om.m);
    let mut i = l;
    let mut k = 0usize;
    let (mut q, mut r) = (0usize, 0usize);
    tr.append(T_T, 0, i as i32, 0.0);
    tr.append(T_C, 0, i as i32, 0.0);
    let mut s0 = T_C;
    while s0 != T_S {
        let s1 = match s0 {
            T_M => {
                let s = select_m(nt_all, qn, ox, i, k, q, r);
                k -= 1;
                if q == 0 { q = qn - 1; r = r.wrapping_sub(1); } else { q -= 1; }
                i -= 1;
                s
            }
            T_D => {
                let s = select_d(nt_all, qn, ox, i, k, q, r);
                k -= 1;
                if q == 0 { q = qn - 1; r = r.wrapping_sub(1); } else { q -= 1; }
                s
            }
            T_I => {
                let s = select_i(nt_all, qn, ox, i, k, q, r);
                i -= 1;
                s
            }
            T_N => {
                if i == 0 { T_S } else { T_N }
            }
            T_C => select_c(om, pp, ox, i),
            T_J => select_j(om, pp, ox, i),
            T_E => {
                let s = select_e(om, ox, i, &mut k);
                q = (k - 1) % qn;
                r = (k - 1) / qn;
                s
            }
            T_B => select_b(om, ox, i),
            _ => panic!("bogus state in OA traceback"),
        };
        let postprob = get_postprob(pp, qn, s1, s0, q, r, i);
        tr.append(s1, k as i32, i as i32, postprob);
        if (s1 == T_N || s1 == T_J || s1 == T_C) && s1 == s0 {
            i -= 1;
        }
        s0 = s1;
    }
    tr.m = om.m;
    tr.l = l;
    tr.reverse();
}
