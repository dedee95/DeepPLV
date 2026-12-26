//! Port of nlm_linear_algebra.c (the routines used by the composition code).

/// A dense lower-triangular matrix stored row by row (Nlm_LtriangMatrixNew layout:
/// row `i` holds `i + 1` elements and starts at offset `i * (i + 1) / 2`).
#[derive(Clone, Debug)]
pub struct LtriangMatrix {
    n: usize,
    data: Vec<f64>,
}

impl LtriangMatrix {
    /// Port of Nlm_LtriangMatrixNew (nlm_linear_algebra.c); elements start at 0.0.
    pub fn new(n: usize) -> LtriangMatrix {
        LtriangMatrix {
            n,
            data: vec![0.0; n * (n + 1) / 2],
        }
    }

    #[inline]
    fn off(i: usize) -> usize {
        i * (i + 1) / 2
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f64 {
        debug_assert!(j <= i && i < self.n);
        self.data[Self::off(i) + j]
    }

    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        debug_assert!(j <= i && i < self.n);
        self.data[Self::off(i) + j] = v;
    }

    /// Row `i` (length `i + 1`).
    #[inline]
    pub fn row_mut(&mut self, i: usize) -> &mut [f64] {
        let o = Self::off(i);
        &mut self.data[o..o + i + 1]
    }
}

/// Port of Nlm_FactorLtriangPosDef (nlm_linear_algebra.c).
pub fn nlm_factor_ltriang_pos_def(a: &mut LtriangMatrix, n: usize) {
    for i in 0..n {
        for j in 0..i {
            let mut temp = a.get(i, j);
            for k in 0..j {
                temp -= a.get(i, k) * a.get(j, k);
            }
            let v = temp / a.get(j, j);
            a.set(i, j, v);
        }
        let mut temp = a.get(i, i);
        for k in 0..i {
            temp -= a.get(i, k) * a.get(i, k);
        }
        a.set(i, i, temp.sqrt());
    }
}

/// Port of Nlm_SolveLtriangPosDef (nlm_linear_algebra.c).
pub fn nlm_solve_ltriang_pos_def(x: &mut [f64], n: usize, l: &LtriangMatrix) {
    for i in 0..n {
        let mut temp = x[i];
        for j in 0..i {
            temp -= l.get(i, j) * x[j];
        }
        x[i] = temp / l.get(i, i);
    }
    for j in (0..n).rev() {
        x[j] /= l.get(j, j);
        for i in 0..j {
            x[i] -= l.get(j, i) * x[j];
        }
    }
}

/// Port of Nlm_EuclideanNorm (nlm_linear_algebra.c).
pub fn nlm_euclidean_norm(v: &[f64]) -> f64 {
    let mut sum = 1.0f64;
    let mut scale = 0.0f64;
    for &vi in v {
        if vi != 0.0 {
            let absvi = vi.abs();
            if scale < absvi {
                sum = 1.0 + sum * (scale / absvi) * (scale / absvi);
                scale = absvi;
            } else {
                sum += (absvi / scale) * (absvi / scale);
            }
        }
    }
    scale * sum.sqrt()
}

/// Port of Nlm_AddVectors (nlm_linear_algebra.c): y += alpha * x.
pub fn nlm_add_vectors(y: &mut [f64], n: usize, alpha: f64, x: &[f64]) {
    for i in 0..n {
        y[i] += alpha * x[i];
    }
}

/// Port of Nlm_StepBound (nlm_linear_algebra.c).
pub fn nlm_step_bound(x: &[f64], n: usize, step_x: &[f64], max: f64) -> f64 {
    let mut alpha = max;
    for i in 0..n {
        let alpha_i = -x[i] / step_x[i];
        if alpha_i >= 0.0 && alpha_i < alpha {
            alpha = alpha_i;
        }
    }
    alpha
}
