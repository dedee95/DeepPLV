//! Platform-optimized SGEMM backend:
//! - macOS: Apple Accelerate (`cblas_sgemm`, hardware AMX on Apple Silicon)
//! - Linux / other: fast `m <= 4` SIMD micro-kernel (runtime AVX2+FMA on x86_64,
//!   auto-vectorized NEON/scalar fallback) for BiLSTM timesteps + pure-Rust `gemm`
//!   for larger `m` (Conv1D im2col).

#[cfg(target_os = "macos")]
mod imp {
    use std::ffi::{c_char, c_int, c_void};
    use std::sync::Once;

    const CBLAS_ROW_MAJOR: i32 = 101;
    const CBLAS_NO_TRANS: i32 = 111;
    const CBLAS_TRANS: i32 = 112;
    const RTLD_DEFAULT: *mut c_void = (-2isize) as *mut c_void;
    const BLAS_THREADING_SINGLE_THREADED: c_int = 1;

    static INIT_BLAS: Once = Once::new();

    extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn cblas_sgemm(
            order: i32,
            trans_a: i32,
            trans_b: i32,
            m: i32,
            n: i32,
            k: i32,
            alpha: f32,
            a: *const f32,
            lda: i32,
            b: *const f32,
            ldb: i32,
            beta: f32,
            c: *mut f32,
            ldc: i32,
        );
    }

    pub const BACKEND_NAME: &str = "accelerate";

    #[inline]
    fn ensure_single_threaded_blas() {
        INIT_BLAS.call_once(|| unsafe {
            let sym = dlsym(RTLD_DEFAULT, c"BLASSetThreading".as_ptr());
            if !sym.is_null() {
                let f: extern "C" fn(c_int) -> c_int = std::mem::transmute(sym);
                let _ = f(BLAS_THREADING_SINGLE_THREADED);
            }
        });
    }

    /// Compute C[m, n] = alpha * A[m, k] * B[n, k]^T + beta * C[m, n] (all row-major).
    #[inline]
    pub fn sgemm_nt(
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        beta: f32,
        c: &mut [f32],
    ) {
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        ensure_single_threaded_blas();
        debug_assert!(a.len() >= m * k);
        debug_assert!(b.len() >= n * k);
        debug_assert!(c.len() >= m * n);
        unsafe {
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                m as i32,
                n as i32,
                k as i32,
                alpha,
                a.as_ptr(),
                k as i32,
                b.as_ptr(),
                k as i32,
                beta,
                c.as_mut_ptr(),
                n as i32,
            );
        }
    }
}

#[cfg(any(not(target_os = "macos"), test))]
mod small_m {
    #[inline(always)]
    fn store_result(dst: &mut f32, sum: f32, alpha: f32, beta: f32) {
        if beta == 0.0 {
            *dst = alpha * sum;
        } else {
            *dst = alpha * sum + beta * *dst;
        }
    }

    /// Portable 4-way k-unrolled register-blocked micro-kernel for `m <= 4`
    /// (auto-vectorizes cleanly with NEON FMLA on ARM64 and AVX/SSE on x86_64).
    fn sgemm_nt_small_generic<const M: usize, const NR: usize>(
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        beta: f32,
        c: &mut [f32],
    ) {
        let mut j = 0usize;
        while j + NR <= n {
            let mut acc0 = [[0.0f32; NR]; M];
            let mut acc1 = [[0.0f32; NR]; M];
            let mut acc2 = [[0.0f32; NR]; M];
            let mut acc3 = [[0.0f32; NR]; M];

            let mut p = 0usize;
            while p + 4 <= k {
                for r in 0..NR {
                    let br = &b[(j + r) * k + p..(j + r) * k + p + 4];
                    let b0 = br[0];
                    let b1 = br[1];
                    let b2 = br[2];
                    let b3 = br[3];
                    for i in 0..M {
                        let ai = &a[i * k + p..i * k + p + 4];
                        acc0[i][r] = ai[0].mul_add(b0, acc0[i][r]);
                        acc1[i][r] = ai[1].mul_add(b1, acc1[i][r]);
                        acc2[i][r] = ai[2].mul_add(b2, acc2[i][r]);
                        acc3[i][r] = ai[3].mul_add(b3, acc3[i][r]);
                    }
                }
                p += 4;
            }
            while p < k {
                for r in 0..NR {
                    let bv = b[(j + r) * k + p];
                    for i in 0..M {
                        acc0[i][r] = a[i * k + p].mul_add(bv, acc0[i][r]);
                    }
                }
                p += 1;
            }

            for i in 0..M {
                for r in 0..NR {
                    let sum = (acc0[i][r] + acc1[i][r]) + (acc2[i][r] + acc3[i][r]);
                    store_result(&mut c[i * n + j + r], sum, alpha, beta);
                }
            }
            j += NR;
        }

        while j < n {
            let bj = &b[j * k..(j + 1) * k];
            for i in 0..M {
                let ai = &a[i * k..(i + 1) * k];
                let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let mut p = 0usize;
                while p + 4 <= k {
                    s0 = ai[p].mul_add(bj[p], s0);
                    s1 = ai[p + 1].mul_add(bj[p + 1], s1);
                    s2 = ai[p + 2].mul_add(bj[p + 2], s2);
                    s3 = ai[p + 3].mul_add(bj[p + 3], s3);
                    p += 4;
                }
                while p < k {
                    s0 = ai[p].mul_add(bj[p], s0);
                    p += 1;
                }
                let sum = (s0 + s1) + (s2 + s3);
                store_result(&mut c[i * n + j], sum, alpha, beta);
            }
            j += 1;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
        use std::arch::x86_64::*;
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let sum4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(sum4);
        let sum2 = _mm_add_ps(sum4, shuf);
        let hi2 = _mm_movehl_ps(sum2, sum2);
        _mm_cvtss_f32(_mm_add_ss(sum2, hi2))
    }

    /// Runtime-dispatched x86_64 AVX2+FMA register-blocked micro-kernel for `m <= 4`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn sgemm_nt_small_avx2<const M: usize, const NR: usize>(
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        beta: f32,
        c: &mut [f32],
    ) {
        use std::arch::x86_64::*;
        let a_ptr = a.as_ptr();
        let b_ptr = b.as_ptr();
        let c_ptr = c.as_mut_ptr();

        let mut j = 0usize;
        while j + NR <= n {
            let mut acc = [[_mm256_setzero_ps(); NR]; M];
            let mut p = 0usize;
            while p + 8 <= k {
                let mut av = [_mm256_setzero_ps(); M];
                for i in 0..M {
                    av[i] = _mm256_loadu_ps(a_ptr.add(i * k + p));
                }
                for r in 0..NR {
                    let bv = _mm256_loadu_ps(b_ptr.add((j + r) * k + p));
                    for i in 0..M {
                        acc[i][r] = _mm256_fmadd_ps(av[i], bv, acc[i][r]);
                    }
                }
                p += 8;
            }
            let mut rem = [[0.0f32; NR]; M];
            while p < k {
                for r in 0..NR {
                    let bv = *b_ptr.add((j + r) * k + p);
                    for i in 0..M {
                        rem[i][r] = (*a_ptr.add(i * k + p)).mul_add(bv, rem[i][r]);
                    }
                }
                p += 1;
            }
            for i in 0..M {
                for r in 0..NR {
                    let sum = hsum256_ps(acc[i][r]) + rem[i][r];
                    store_result(&mut *c_ptr.add(i * n + j + r), sum, alpha, beta);
                }
            }
            j += NR;
        }

        while j < n {
            let bj = b_ptr.add(j * k);
            for i in 0..M {
                let ai = a_ptr.add(i * k);
                let mut acc = _mm256_setzero_ps();
                let mut p = 0usize;
                while p + 8 <= k {
                    let av = _mm256_loadu_ps(ai.add(p));
                    let bv = _mm256_loadu_ps(bj.add(p));
                    acc = _mm256_fmadd_ps(av, bv, acc);
                    p += 8;
                }
                let mut sum = hsum256_ps(acc);
                while p < k {
                    sum = (*ai.add(p)).mul_add(*bj.add(p), sum);
                    p += 1;
                }
                store_result(&mut *c_ptr.add(i * n + j), sum, alpha, beta);
            }
            j += 1;
        }
    }

    /// Fast `m <= 4` SGEMM-NT dispatch (primary hot path for BiLSTM timestep recurrence).
    #[inline]
    pub fn sgemm_nt_small_m(
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        beta: f32,
        c: &mut [f32],
    ) {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                unsafe {
                    match m {
                        1 => sgemm_nt_small_avx2::<1, 4>(n, k, alpha, a, b, beta, c),
                        2 => sgemm_nt_small_avx2::<2, 4>(n, k, alpha, a, b, beta, c),
                        3 => sgemm_nt_small_avx2::<3, 2>(n, k, alpha, a, b, beta, c),
                        4 => sgemm_nt_small_avx2::<4, 2>(n, k, alpha, a, b, beta, c),
                        _ => unreachable!(),
                    }
                }
                return;
            }
        }
        match m {
            1 => sgemm_nt_small_generic::<1, 4>(n, k, alpha, a, b, beta, c),
            2 => sgemm_nt_small_generic::<2, 4>(n, k, alpha, a, b, beta, c),
            3 => sgemm_nt_small_generic::<3, 2>(n, k, alpha, a, b, beta, c),
            4 => sgemm_nt_small_generic::<4, 2>(n, k, alpha, a, b, beta, c),
            _ => unreachable!(),
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use super::small_m::sgemm_nt_small_m;

    pub const BACKEND_NAME: &str = "gemm-simd";

    /// Compute C[m, n] = alpha * A[m, k] * B[n, k]^T + beta * C[m, n] (all row-major).
    #[inline]
    pub fn sgemm_nt(
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        beta: f32,
        c: &mut [f32],
    ) {
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        debug_assert!(a.len() >= m * k);
        debug_assert!(b.len() >= n * k);
        debug_assert!(c.len() >= m * n);
        if m <= 4 {
            sgemm_nt_small_m(m, n, k, alpha, a, b, beta, c);
            return;
        }
        unsafe {
            gemm::gemm(
                m,
                n,
                k,
                c.as_mut_ptr(),
                1,
                n as isize,
                beta != 0.0,
                a.as_ptr(),
                1,
                k as isize,
                b.as_ptr(),
                k as isize,
                1,
                beta,
                alpha,
                false,
                false,
                false,
                gemm::Parallelism::None,
            );
        }
    }
}

pub use imp::{sgemm_nt, BACKEND_NAME};

#[cfg(test)]
mod tests {
    use super::small_m::sgemm_nt_small_m;

    fn naive_sgemm_nt(
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        b: &[f32],
        beta: f32,
        c: &mut [f32],
    ) {
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f64;
                for p in 0..k {
                    sum += a[i * k + p] as f64 * b[j * k + p] as f64;
                }
                let prev = if beta == 0.0 {
                    0.0
                } else {
                    beta as f64 * c[i * n + j] as f64
                };
                c[i * n + j] = (alpha as f64 * sum + prev) as f32;
            }
        }
    }

    #[test]
    fn small_m_kernel_matches_reference() {
        for m in 1..=4 {
            for &n in &[1usize, 3, 7, 16, 129, 768] {
                for &k in &[1usize, 3, 7, 8, 15, 192] {
                    let a: Vec<f32> = (0..m * k)
                        .map(|idx| ((idx * 17 % 29) as f32 - 14.0) * 0.07)
                        .collect();
                    let b: Vec<f32> = (0..n * k)
                        .map(|idx| ((idx * 31 % 37) as f32 - 18.0) * 0.05)
                        .collect();
                    for &(alpha, beta) in &[(1.0f32, 0.0f32), (0.5, 1.0), (1.25, 0.25)] {
                        let init: Vec<f32> = (0..m * n)
                            .map(|idx| ((idx % 11) as f32 - 5.0) * 0.1)
                            .collect();
                        let mut got = init.clone();
                        let mut expected = init;
                        sgemm_nt_small_m(m, n, k, alpha, &a, &b, beta, &mut got);
                        naive_sgemm_nt(m, n, k, alpha, &a, &b, beta, &mut expected);
                        for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                            let diff = (g - e).abs();
                            assert!(
                                diff < 1e-4,
                                "mismatch m={m} n={n} k={k} alpha={alpha} beta={beta} idx={idx}: got={g} exp={e} diff={diff}"
                            );
                        }
                    }
                }
            }
        }
    }
}
