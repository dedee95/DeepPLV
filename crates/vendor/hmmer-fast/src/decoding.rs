//! Posterior decoding (port of impl_sse/decoding.c): p7_Decoding and p7_DomainDecoding.
#![allow(unexpected_cfgs)]

use crate::fwdback::{fdiv, fmul, FbProfile, Omx, F4, NXCELLS, OC, OJ, OLOOP, ON, SD, SI, SM, XB_, XC_, XE_, XJ_, XN_, XSCALE};

/// Numeric overflow in posterior decoding (C returns eslERANGE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Erange;

#[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
#[target_feature(enable = "avx2")]
unsafe fn decoding_avx2(om: &FbProfile, oxf: &Omx, pp: &mut Omx) -> Result<(), Erange> {
    use std::arch::x86_64::*;
    let l = oxf.l;
    let qn = om.q;
    let stride4 = 3 * qn * 4;
    let mut scaleproduct = (1.0f64 / pp.xmx[XN_] as f64) as f32;
    pp.m = om.m;
    pp.l = l;
    let own = pp.has_own_scales;
    assert!(oxf.dpf.len() >= (l + 1) * 3 * qn && pp.dpf.len() >= (l + 1) * 3 * qn);
    assert!(oxf.xmx.len() >= (l + 1) * NXCELLS && pp.xmx.len() >= (l + 1) * NXCELLS);
    let fx = oxf.xmx.as_ptr();
    let fd = oxf.dpf.as_ptr() as *const f32;
    let px = pp.xmx.as_mut_ptr();
    let pd = pp.dpf.as_mut_ptr() as *mut f32;
    let zero = _mm_setzero_ps();
    for q in 0..qn {
        let o = q * 12;
        _mm_store_ps(pd.add(o), zero);
        _mm_store_ps(pd.add(o + 4), zero);
        _mm_store_ps(pd.add(o + 8), zero);
    }
    *px.add(XE_) = 0.0;
    *px.add(XN_) = 0.0;
    *px.add(XJ_) = 0.0;
    *px.add(XC_) = 0.0;
    *px.add(XB_) = 0.0;
    let xf = &om.xf;
    for i in 1..=l {
        let r = i * stride4;
        let xi = i * NXCELLS;
        let xp = (i - 1) * NXCELLS;
        let totrv = _mm_set1_ps(scaleproduct * *fx.add(xi + XSCALE));
        for q in 0..qn {
            let o = r + q * 12;
            _mm_store_ps(pd.add(o), _mm_mul_ps(_mm_mul_ps(_mm_load_ps(fd.add(o)), _mm_load_ps(pd.add(o))), totrv));
            _mm_store_ps(pd.add(o + 4), zero);
            _mm_store_ps(pd.add(o + 8), _mm_mul_ps(_mm_mul_ps(_mm_load_ps(fd.add(o + 8)), _mm_load_ps(pd.add(o + 8))), totrv));
        }
        *px.add(xi + XE_) = 0.0;
        *px.add(xi + XN_) = *fx.add(xp + XN_) * *px.add(xi + XN_) * xf[ON][OLOOP] * scaleproduct;
        *px.add(xi + XJ_) = *fx.add(xp + XJ_) * *px.add(xi + XJ_) * xf[OJ][OLOOP] * scaleproduct;
        *px.add(xi + XC_) = *fx.add(xp + XC_) * *px.add(xi + XC_) * xf[OC][OLOOP] * scaleproduct;
        *px.add(xi + XB_) = 0.0;
        if own {
            scaleproduct *= *fx.add(xi + XSCALE) / *px.add(xi + XSCALE);
        }
    }
    if scaleproduct.is_infinite() { Err(Erange) } else { Ok(()) }
}

/// p7_Decoding(om, oxf, oxb, pp) with pp == oxb (in place, as p7_domaindef calls it).
/// On return `pp` holds posterior probabilities of M and I states (D = 0) and N/J/C specials.
pub fn decoding(om: &FbProfile, oxf: &Omx, pp: &mut Omx) -> Result<(), Erange> {
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    if crate::simd::detect() >= crate::simd::Isa::Avx2 {
        return unsafe { decoding_avx2(om, oxf, pp) };
    }
    let l = oxf.l;
    let qn = om.q;
    let stride = 3 * qn;
    let mut scaleproduct = (1.0f64 / pp.xmx[XN_] as f64) as f32;
    pp.m = om.m;
    pp.l = l;
    let own = pp.has_own_scales;
    let fx = &oxf.xmx[..];
    let fd = &oxf.dpf[..];
    let px = &mut pp.xmx[..];
    let pd = &mut pp.dpf[..];
    for v in pd[..stride].iter_mut() {
        *v = F4::ZERO;
    }
    px[XE_] = 0.0;
    px[XN_] = 0.0;
    px[XJ_] = 0.0;
    px[XC_] = 0.0;
    px[XB_] = 0.0;
    let xf = &om.xf;
    for i in 1..=l {
        let r = i * stride;
        let totrv = F4::splat(fmul(scaleproduct, fx[i * NXCELLS + XSCALE]));
        for q in 0..qn {
            let o = r + q * 3;
            pd[o + SM] = fd[o + SM].mul(pd[o + SM]).mul(totrv);
            pd[o + SD] = F4::ZERO;
            pd[o + SI] = fd[o + SI].mul(pd[o + SI]).mul(totrv);
        }
        let xi = i * NXCELLS;
        let xp = (i - 1) * NXCELLS;
        px[xi + XE_] = 0.0;
        px[xi + XN_] = fmul(fmul(fmul(fx[xp + XN_], px[xi + XN_]), xf[ON][OLOOP]), scaleproduct);
        px[xi + XJ_] = fmul(fmul(fmul(fx[xp + XJ_], px[xi + XJ_]), xf[OJ][OLOOP]), scaleproduct);
        px[xi + XC_] = fmul(fmul(fmul(fx[xp + XC_], px[xi + XC_]), xf[OC][OLOOP]), scaleproduct);
        px[xi + XB_] = 0.0;
        if own {
            scaleproduct = fmul(scaleproduct, fdiv(fx[xi + XSCALE], px[xi + XSCALE]));
        }
    }
    if scaleproduct.is_infinite() { Err(Erange) } else { Ok(()) }
}

/// p7_DomainDecoding(): fills btot/etot/mocc[0..=L] from parser matrices.
pub fn domain_decoding(
    om: &FbProfile,
    oxf: &Omx,
    oxb: &Omx,
    btot: &mut [f32],
    etot: &mut [f32],
    mocc: &mut [f32],
) -> Result<(), Erange> {
    let l = oxf.l;
    let fx = &oxf.xmx[..];
    let bx = &oxb.xmx[..];
    let xf = &om.xf;
    let mut sp = (1.0f64 / bx[XN_] as f64) as f32;
    btot[0] = 0.0;
    etot[0] = 0.0;
    mocc[0] = 0.0;
    for i in 1..=l {
        let xp = (i - 1) * NXCELLS;
        let xi = i * NXCELLS;
        btot[i] = btot[i - 1] + fmul(fmul(fmul(fx[xp + XB_], bx[xp + XB_]), fx[xp + XSCALE]), sp);
        if oxb.has_own_scales {
            sp = fmul(sp, fdiv(fx[xp + XSCALE], bx[xp + XSCALE]));
        }
        etot[i] = etot[i - 1] + fmul(fmul(fmul(fx[xi + XE_], bx[xi + XE_]), fx[xi + XSCALE]), sp);
        let mut njcp = fmul(fmul(fmul(fx[xp + XN_], bx[xi + XN_]), xf[ON][OLOOP]), sp);
        njcp += fmul(fmul(fmul(fx[xp + XJ_], bx[xi + XJ_]), xf[OJ][OLOOP]), sp);
        njcp += fmul(fmul(fmul(fx[xp + XC_], bx[xi + XC_]), xf[OC][OLOOP]), sp);
        mocc[i] = (1.0f64 - njcp as f64) as f32;
    }
    if sp.is_infinite() { Err(Erange) } else { Ok(()) }
}
