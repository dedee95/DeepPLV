//! Ad hoc "null2" biased-composition model (port of impl_sse/null2.c).
#![allow(unexpected_cfgs)]

use crate::alphabet::{DEGEN, K, KP};
use crate::fwdback::{fmul, FbProfile, Omx, F4, NXCELLS, SI, SM, XC_, XJ_, XN_};
#[allow(unused_imports)]
use crate::simd::{detect, Isa};
use crate::trace::{Trace, T_C, T_J, T_N};

/// esl_abc_FAvgScVec(): degenerate codes get the unweighted mean of their residues' values.
fn favg_sc_vec(sc: &mut [f32; KP]) {
    for x in (K + 1)..=(KP - 3) {
        let mut result = 0.0f32;
        for i in 0..K {
            if DEGEN.degen[x][i] {
                result += sc[i];
            }
        }
        result /= DEGEN.ndegen[x] as f32;
        sc[x] = result;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accum_trace_avx2(rfv_t: &[F4], m_slots: &mut [F4], bits: &mut [u64], norm: f32, null2: &mut [f32; KP]) {
    use std::arch::x86_64::*;
    let normv = _mm_set1_ps(norm);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut a4 = _mm256_setzero_ps();
    let mut a5 = _mm256_setzero_ps();
    let mut a6 = _mm256_setzero_ps();
    let mut a7 = _mm256_setzero_ps();
    let mut a8 = _mm256_setzero_ps();
    let mut a9 = _mm256_setzero_ps();
    let rptr = rfv_t.as_ptr() as *const f32;
    for (wi, w) in bits.iter_mut().enumerate() {
        let mut word = *w;
        if word == 0 {
            continue;
        }
        *w = 0;
        let qbase = wi << 6;
        while word != 0 {
            let b = word.trailing_zeros() as usize;
            word &= word - 1;
            let q = qbase + b;
            let mv = _mm_mul_ps(_mm_load_ps(m_slots.get_unchecked(q).0.as_ptr()), normv);
            *m_slots.get_unchecked_mut(q) = F4::ZERO;
            let m2 = _mm256_set_m128(mv, mv);
            let rp = rptr.add(q * (K * 4));
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(m2, _mm256_loadu_ps(rp)));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(8))));
            a2 = _mm256_add_ps(a2, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(16))));
            a3 = _mm256_add_ps(a3, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(24))));
            a4 = _mm256_add_ps(a4, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(32))));
            a5 = _mm256_add_ps(a5, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(40))));
            a6 = _mm256_add_ps(a6, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(48))));
            a7 = _mm256_add_ps(a7, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(56))));
            a8 = _mm256_add_ps(a8, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(64))));
            a9 = _mm256_add_ps(a9, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(72))));
        }
    }
    let accs = [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9];
    let mut tmp = [0.0f32; 8];
    for (u, v) in accs.iter().enumerate() {
        _mm256_storeu_ps(tmp.as_mut_ptr(), *v);
        null2[2 * u] = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
        null2[2 * u + 1] = (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn accum_trace_avx512(rfv_t: &[F4], m_slots: &mut [F4], bits: &mut [u64], norm: f32, null2: &mut [f32; KP]) {
    use std::arch::x86_64::*;
    let normv = _mm_set1_ps(norm);
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut a4 = _mm512_setzero_ps();
    let rptr = rfv_t.as_ptr() as *const f32;
    for (wi, w) in bits.iter_mut().enumerate() {
        let mut word = *w;
        if word == 0 {
            continue;
        }
        *w = 0;
        let qbase = wi << 6;
        while word != 0 {
            let b = word.trailing_zeros() as usize;
            word &= word - 1;
            let q = qbase + b;
            let mv = _mm_mul_ps(_mm_load_ps(m_slots.get_unchecked(q).0.as_ptr()), normv);
            *m_slots.get_unchecked_mut(q) = F4::ZERO;
            let m4 = _mm512_broadcast_f32x4(mv);
            let rp = rptr.add(q * (K * 4));
            a0 = _mm512_add_ps(a0, _mm512_mul_ps(m4, _mm512_loadu_ps(rp)));
            a1 = _mm512_add_ps(a1, _mm512_mul_ps(m4, _mm512_loadu_ps(rp.add(16))));
            a2 = _mm512_add_ps(a2, _mm512_mul_ps(m4, _mm512_loadu_ps(rp.add(32))));
            a3 = _mm512_add_ps(a3, _mm512_mul_ps(m4, _mm512_loadu_ps(rp.add(48))));
            a4 = _mm512_add_ps(a4, _mm512_mul_ps(m4, _mm512_loadu_ps(rp.add(64))));
        }
    }
    let accs = [a0, a1, a2, a3, a4];
    let mut tmp = [0.0f32; 16];
    for (u, v) in accs.iter().enumerate() {
        _mm512_storeu_ps(tmp.as_mut_ptr(), *v);
        for j in 0..4 {
            let o = j * 4;
            null2[4 * u + j] = (tmp[o] + tmp[o + 1]) + (tmp[o + 2] + tmp[o + 3]);
        }
    }
}

fn accum_trace_scalar(rfv_t: &[F4], m_slots: &mut [F4], bits: &mut [u64], norm: f32, null2: &mut [f32; KP]) {
    let normv = F4::splat(norm);
    let mut sv = [F4::ZERO; K];
    for (wi, w) in bits.iter_mut().enumerate() {
        let mut word = *w;
        if word == 0 {
            continue;
        }
        *w = 0;
        let qbase = wi << 6;
        while word != 0 {
            let b = word.trailing_zeros() as usize;
            word &= word - 1;
            let q = qbase + b;
            let m = m_slots[q].mul(normv);
            m_slots[q] = F4::ZERO;
            let row = &rfv_t[q * K..q * K + K];
            for (x, acc) in sv.iter_mut().enumerate() {
                *acc = acc.add(m.mul(row[x]));
            }
        }
    }
    for (x, acc) in sv.iter().enumerate() {
        null2[x] = acc.hsum();
    }
}

/// Fast sparse null2 from a domain's `(k, count)` list (strictly equivalent to `null2_by_trace`
/// on a `B..E` domain segment, where N/C/J and I slots are zero).
/// `m_slots` must be all-zero on entry (length >= om.q) and is left all-zero on exit.
/// `bits` must be all-zero on entry (length >= om.q.div_ceil(64)) and is left all-zero on exit.
pub fn null2_by_domain_counts(
    om: &FbProfile,
    pairs: &[(u16, u16)],
    ld: usize,
    has_degen: bool,
    m_slots: &mut [F4],
    bits: &mut [u64],
    null2: &mut [f32; KP],
) {
    let qn = om.q;
    debug_assert!(m_slots.len() >= qn && bits.len() >= qn.div_ceil(64));
    for &(k, cnt) in pairs {
        let idx = k as usize - 1;
        let q = idx % qn;
        let r = idx / qn;
        unsafe {
            m_slots.get_unchecked_mut(q).0[r] += cnt as f32;
            *bits.get_unchecked_mut(q >> 6) |= 1u64 << (q & 63);
        }
    }
    let norm = (1.0f64 / (ld as f32) as f64) as f32;
    let rfv_t = &om.post().rfv_t;
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    match detect() {
        Isa::Avx512 => unsafe { accum_trace_avx512(rfv_t, m_slots, bits, norm, null2) },
        Isa::Avx2 => unsafe { accum_trace_avx2(rfv_t, m_slots, bits, norm, null2) },
        Isa::Portable => accum_trace_scalar(rfv_t, m_slots, bits, norm, null2),
    }
    #[cfg(any(not(target_arch = "x86_64"), hmmer_fast_portable))]
    accum_trace_scalar(rfv_t, m_slots, bits, norm, null2);

    if has_degen {
        favg_sc_vec(null2);
        null2[K] = 1.0;
        null2[KP - 2] = 1.0;
        null2[KP - 1] = 1.0;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn accum_exp_avx2(rfv_t: &[F4], dpf: &[F4], qn: usize, xfactor: f32, null2: &mut [f32; KP]) {
    use std::arch::x86_64::*;
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut a4 = _mm256_setzero_ps();
    let mut a5 = _mm256_setzero_ps();
    let mut a6 = _mm256_setzero_ps();
    let mut a7 = _mm256_setzero_ps();
    let mut a8 = _mm256_setzero_ps();
    let mut a9 = _mm256_setzero_ps();
    let rptr = rfv_t.as_ptr() as *const f32;
    for q in 0..qn {
        let mv = _mm_load_ps(dpf.get_unchecked(q * 3 + SM).0.as_ptr());
        let iv = _mm_load_ps(dpf.get_unchecked(q * 3 + SI).0.as_ptr());
        let m2 = _mm256_set_m128(mv, mv);
        let i2 = _mm256_set_m128(iv, iv);
        let rp = rptr.add(q * (K * 4));
        a0 = _mm256_add_ps(_mm256_add_ps(a0, _mm256_mul_ps(m2, _mm256_loadu_ps(rp))), i2);
        a1 = _mm256_add_ps(_mm256_add_ps(a1, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(8)))), i2);
        a2 = _mm256_add_ps(_mm256_add_ps(a2, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(16)))), i2);
        a3 = _mm256_add_ps(_mm256_add_ps(a3, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(24)))), i2);
        a4 = _mm256_add_ps(_mm256_add_ps(a4, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(32)))), i2);
        a5 = _mm256_add_ps(_mm256_add_ps(a5, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(40)))), i2);
        a6 = _mm256_add_ps(_mm256_add_ps(a6, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(48)))), i2);
        a7 = _mm256_add_ps(_mm256_add_ps(a7, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(56)))), i2);
        a8 = _mm256_add_ps(_mm256_add_ps(a8, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(64)))), i2);
        a9 = _mm256_add_ps(_mm256_add_ps(a9, _mm256_mul_ps(m2, _mm256_loadu_ps(rp.add(72)))), i2);
    }
    let accs = [a0, a1, a2, a3, a4, a5, a6, a7, a8, a9];
    let mut tmp = [0.0f32; 8];
    for (u, v) in accs.iter().enumerate() {
        _mm256_storeu_ps(tmp.as_mut_ptr(), *v);
        null2[2 * u] = ((tmp[0] + tmp[1]) + (tmp[2] + tmp[3])) + xfactor;
        null2[2 * u + 1] = ((tmp[4] + tmp[5]) + (tmp[6] + tmp[7])) + xfactor;
    }
}

/// Shared tail: normalise row-0 counts by Ld, then null2[x] = sum_k f(k) e_k(x) + f(NCJ).
///
/// `by_trace`: the I slots are all zero and most M slots are zero (one domain's states), so only
/// the q with a nonzero M lane are summed: the skipped terms are +0.0 products and +0.0 I values,
/// and adding +0.0 to a non-negative running sum (never -0.0) leaves it bit-identical.
fn null2_from_row0(om: &FbProfile, w: &mut Omx, ld: usize, null2: &mut [f32; KP], by_trace: bool) {
    let qn = om.q;
    let norm = (1.0f64 / (ld as f32) as f64) as f32;
    let sv = F4::splat(norm);
    for q in 0..qn {
        w.dpf[q * 3 + SM] = w.dpf[q * 3 + SM].mul(sv);
        w.dpf[q * 3 + SI] = w.dpf[q * 3 + SI].mul(sv);
    }
    w.xmx[XN_] = fmul(w.xmx[XN_], norm);
    w.xmx[XC_] = fmul(w.xmx[XC_], norm);
    w.xmx[XJ_] = fmul(w.xmx[XJ_], norm);
    let xfactor = (w.xmx[XN_] + w.xmx[XC_]) + w.xmx[XJ_];
    const _: () = assert!(K % 4 == 0);
    let rfv_t = &om.post().rfv_t;
    if by_trace {
        let mut sv = [F4::ZERO; K];
        for q in 0..qn {
            let m = w.dpf[q * 3 + SM];
            if m.0 == [0.0; 4] {
                continue;
            }
            let row = &rfv_t[q * K..q * K + K];
            for (x, acc) in sv.iter_mut().enumerate() {
                *acc = acc.add(m.mul(row[x]));
            }
        }
        for (x, acc) in sv.iter().enumerate() {
            null2[x] = acc.hsum() + xfactor;
        }
        favg_sc_vec(null2);
        null2[K] = 1.0;
        null2[KP - 2] = 1.0;
        null2[KP - 1] = 1.0;
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(hmmer_fast_portable)))]
    if detect() >= Isa::Avx2 {
        unsafe { accum_exp_avx2(rfv_t, &w.dpf, qn, xfactor, null2) };
        favg_sc_vec(null2);
        null2[K] = 1.0;
        null2[KP - 2] = 1.0;
        null2[KP - 1] = 1.0;
        return;
    }
    let mut sv = [F4::ZERO; K];
    for q in 0..qn {
        let m = w.dpf[q * 3 + SM];
        let i = w.dpf[q * 3 + SI];
        let row = &rfv_t[q * K..q * K + K];
        for (x, acc) in sv.iter_mut().enumerate() {
            *acc = acc.add(m.mul(row[x]));
            *acc = acc.add(i);
        }
    }
    for (x, acc) in sv.iter().enumerate() {
        null2[x] = acc.hsum() + xfactor;
    }
    favg_sc_vec(null2);
    null2[K] = 1.0;
    null2[KP - 2] = 1.0;
    null2[KP - 1] = 1.0;
}

/// p7_Null2_ByExpectation(): `pp` is a full posterior-decoding matrix; its row 0 is clobbered.
pub fn null2_by_expectation(om: &FbProfile, pp: &mut Omx, null2: &mut [f32; KP]) {
    let qn = om.q;
    let ld = pp.l;
    let stride = 3 * qn;
    {
        let (row0, rest) = pp.dpf.split_at_mut(stride);
        row0.copy_from_slice(&rest[..stride]);
    }
    pp.xmx[XN_] = pp.xmx[NXCELLS + XN_];
    pp.xmx[XC_] = pp.xmx[NXCELLS + XC_];
    pp.xmx[XJ_] = pp.xmx[NXCELLS + XJ_];
    for i in 2..=ld {
        let r = i * stride;
        for q in 0..qn {
            unsafe {
                let s0 = q * 3;
                let sr = r + s0;
                *pp.dpf.get_unchecked_mut(s0 + SM) = pp.dpf.get_unchecked(sr + SM).add(*pp.dpf.get_unchecked(s0 + SM));
                *pp.dpf.get_unchecked_mut(s0 + SI) = pp.dpf.get_unchecked(sr + SI).add(*pp.dpf.get_unchecked(s0 + SI));
            }
        }
        pp.xmx[XN_] += pp.xmx[i * NXCELLS + XN_];
        pp.xmx[XC_] += pp.xmx[i * NXCELLS + XC_];
        pp.xmx[XJ_] += pp.xmx[i * NXCELLS + XJ_];
    }
    null2_from_row0(om, pp, ld, null2, false);
}

/// p7_Null2_ByTrace(): state usage counted from trace elements zstart..=zend; uses row 0 of `wrk`.
pub fn null2_by_trace(om: &FbProfile, tr: &Trace, zstart: usize, zend: usize, wrk: &mut Omx, null2: &mut [f32; KP]) {
    let qn = om.q;
    wrk.grow_to(om.m, 1, 0);
    for q in 0..qn {
        wrk.dpf[q * 3 + SM] = F4::ZERO;
        wrk.dpf[q * 3 + SI] = F4::ZERO;
    }
    wrk.xmx[XN_] = 0.0;
    wrk.xmx[XC_] = 0.0;
    wrk.xmx[XJ_] = 0.0;
    let mut ld = 0usize;
    for z in zstart..=zend {
        if tr.i[z] == 0 {
            continue;
        }
        ld += 1;
        if tr.k[z] > 0 {
            // C quirk preserved: I-state usage is also counted in the M slot.
            let k = tr.k[z] as usize;
            let q = 3 * ((k - 1) % qn) + SM;
            let r = (k - 1) / qn;
            wrk.dpf[q].0[r] += 1.0;
        } else {
            match tr.st[z] {
                T_N => wrk.xmx[XN_] += 1.0,
                T_C => wrk.xmx[XC_] += 1.0,
                T_J => wrk.xmx[XJ_] += 1.0,
                _ => {}
            }
        }
    }
    null2_from_row0(om, wrk, ld, null2, true);
}
