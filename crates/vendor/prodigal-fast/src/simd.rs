//! Runtime CPUID dispatch into the C SIMD kernels (csrc/simd.c).
//! `PF_SIMD=scalar|avx2|avx512` caps the level (for testing the fallbacks).
use std::sync::OnceLock;

extern "C" {
    fn pf_simd_level() -> i32;
    fn pf_ups_sum(level: i32, idx: *const u8, nblk: usize, w: *const f64, out: *mut f64);
    fn pf_chain_multi(
        level: i32,
        terms: *const u16,
        ev: *const [u32; 2],
        nev: usize,
        dc: *const f64,
        mids: *const i32,
        nm: i32,
        out: *mut f64,
        nn: usize,
    );
}

pub fn level() -> i32 {
    static L: OnceLock<i32> = OnceLock::new();
    *L.get_or_init(|| {
        let hw = unsafe { pf_simd_level() };
        let cap = match std::env::var("PF_SIMD").as_deref() {
            Ok("scalar") => 0,
            Ok("avx2") => 1,
            _ => 2,
        };
        hw.min(cap)
    })
}

pub fn level_name() -> &'static str {
    match level() {
        2 => "avx512",
        1 => "avx2",
        _ => "scalar",
    }
}

/// Sum `w[idx]` over 32 ordered terms for 8-node blocks (see csrc/simd.c).
pub fn ups_sum(idx: &[u8], w: &[f64; 128], out: &mut [f64]) {
    let nblk = idx.len() / 256;
    assert!(idx.len() == nblk * 256 && out.len() >= nblk * 8);
    unsafe { pf_ups_sum(level(), idx.as_ptr(), nblk, w.as_ptr(), out.as_mut_ptr()) }
}

/// Run one coding chain for up to 8 models at once; `dc` holds every model's
/// 4096-entry table, lane l uses table mids[l]; `out` gets mids.len()
/// consecutive arrays of nn scores.
pub fn chain_multi(terms: &[u16], ev: &[[u32; 2]], dc: &[f64], mids: &[i32], out: &mut [f64], nn: usize) {
    let nm = mids.len();
    assert!((1..=8).contains(&nm) && out.len() >= nm * nn);
    assert!(mids.iter().all(|&m| m >= 0 && (m as usize + 1) * 4096 <= dc.len()));
    if let Some(&[end, _]) = ev.last() {
        assert!(end as usize <= terms.len());
    }
    for &[_, node] in ev {
        assert!(node == u32::MAX || (node as usize) < nn);
    }
    unsafe {
        pf_chain_multi(level(), terms.as_ptr(), ev.as_ptr(), ev.len(), dc.as_ptr(), mids.as_ptr(), nm as i32, out.as_mut_ptr(), nn)
    }
}
