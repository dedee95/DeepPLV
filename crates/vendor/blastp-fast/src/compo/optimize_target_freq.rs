//! Port of optimize_target_freq.c: Newton's method for optimal target frequencies.

use super::nlm_linear_algebra::{
    nlm_add_vectors, nlm_euclidean_norm, nlm_factor_ltriang_pos_def, nlm_solve_ltriang_pos_def,
    nlm_step_bound, LtriangMatrix,
};

/// Port of ScaledSymmetricProductA (optimize_target_freq.c).
fn scaled_symmetric_product_a(w: &mut LtriangMatrix, diagonal: &[f64], alphsize: usize) {
    let m = 2 * alphsize - 1;
    for row_w in 0..m {
        for col_w in 0..=row_w {
            w.set(row_w, col_w, 0.0);
        }
    }
    for i in 0..alphsize {
        for j in 0..alphsize {
            let dd = diagonal[i * alphsize + j];
            let v = w.get(j, j) + dd;
            w.set(j, j, v);
            if i > 0 {
                let r = i + alphsize - 1;
                let v = w.get(r, j) + dd;
                w.set(r, j, v);
                let v = w.get(r, r) + dd;
                w.set(r, r, v);
            }
        }
    }
}

/// Port of MultiplyByA (optimize_target_freq.c): y = beta * y + alpha * A * x.
fn multiply_by_a(beta: f64, y: &mut [f64], alphsize: usize, alpha: f64, x: &[f64]) {
    if beta == 0.0 {
        for v in y[..2 * alphsize - 1].iter_mut() {
            *v = 0.0;
        }
    } else if beta != 1.0 {
        for v in y[..2 * alphsize - 1].iter_mut() {
            *v *= beta;
        }
    }
    for i in 0..alphsize {
        for j in 0..alphsize {
            y[j] += alpha * x[i * alphsize + j];
        }
    }
    for i in 1..alphsize {
        for j in 0..alphsize {
            y[i + alphsize - 1] += alpha * x[i * alphsize + j];
        }
    }
}

/// Port of MultiplyByAtranspose (optimize_target_freq.c): y = beta * y + alpha * A^T * x.
fn multiply_by_atranspose(beta: f64, y: &mut [f64], alphsize: usize, alpha: f64, x: &[f64]) {
    let n = alphsize * alphsize;
    if beta == 0.0 {
        for v in y[..n].iter_mut() {
            *v = 0.0;
        }
    } else if beta != 1.0 {
        for v in y[..n].iter_mut() {
            *v *= beta;
        }
    }
    for i in 0..alphsize {
        for j in 0..alphsize {
            let k = i * alphsize + j;
            y[k] += alpha * x[j];
            if i > 0 {
                y[k] += alpha * x[i + alphsize - 1];
            }
        }
    }
}

/// Port of ResidualsLinearConstraints (optimize_target_freq.c).
fn residuals_linear_constraints(
    r_a: &mut [f64],
    alphsize: usize,
    x: &[f64],
    row_sums: &[f64],
    col_sums: &[f64],
) {
    for i in 0..alphsize {
        r_a[i] = col_sums[i];
    }
    for i in 1..alphsize {
        r_a[i + alphsize - 1] = row_sums[i];
    }
    multiply_by_a(1.0, r_a, alphsize, -1.0, x);
}

/// Port of DualResiduals (optimize_target_freq.c).
fn dual_residuals(
    resids_x: &mut [f64],
    alphsize: usize,
    grads: &[Vec<f64>; 2],
    z: &[f64],
    constrain_rel_entropy: bool,
) {
    let n = alphsize * alphsize;
    if constrain_rel_entropy {
        let eta = z[2 * alphsize - 1];
        for i in 0..n {
            resids_x[i] = -grads[0][i] + eta * grads[1][i];
        }
    } else {
        for i in 0..n {
            resids_x[i] = -grads[0][i];
        }
    }
    multiply_by_atranspose(1.0, resids_x, alphsize, 1.0, z);
}

/// Port of CalculateResiduals (optimize_target_freq.c); returns rnorm.
#[allow(clippy::too_many_arguments)]
fn calculate_residuals(
    resids_x: &mut [f64],
    alphsize: usize,
    resids_z: &mut [f64],
    values: &[f64; 2],
    grads: &[Vec<f64>; 2],
    row_sums: &[f64],
    col_sums: &[f64],
    x: &[f64],
    z: &[f64],
    constrain_rel_entropy: bool,
    relative_entropy: f64,
) -> f64 {
    dual_residuals(resids_x, alphsize, grads, z, constrain_rel_entropy);
    let norm_resids_x = nlm_euclidean_norm(&resids_x[..alphsize * alphsize]);
    residuals_linear_constraints(resids_z, alphsize, x, row_sums, col_sums);
    let norm_resids_z = if constrain_rel_entropy {
        resids_z[2 * alphsize - 1] = relative_entropy - values[1];
        nlm_euclidean_norm(&resids_z[..2 * alphsize])
    } else {
        nlm_euclidean_norm(&resids_z[..2 * alphsize - 1])
    };
    (norm_resids_x * norm_resids_x + norm_resids_z * norm_resids_z).sqrt()
}

/// ReNewtonSystem (optimize_target_freq.c).
struct ReNewtonSystem {
    alphsize: usize,
    constrain_rel_entropy: bool,
    w: LtriangMatrix,
    dinv: Vec<f64>,
    grad_re: Vec<f64>,
}

impl ReNewtonSystem {
    /// Port of ReNewtonSystemNew (optimize_target_freq.c).
    fn new(alphsize: usize) -> ReNewtonSystem {
        ReNewtonSystem {
            alphsize,
            constrain_rel_entropy: true,
            w: LtriangMatrix::new(2 * alphsize),
            dinv: vec![0.0; alphsize * alphsize],
            grad_re: vec![0.0; alphsize * alphsize],
        }
    }
}

/// Port of FactorReNewtonSystem (optimize_target_freq.c).
fn factor_re_newton_system(
    ns: &mut ReNewtonSystem,
    x: &[f64],
    z: &[f64],
    grads: &[Vec<f64>; 2],
    constrain_rel_entropy: bool,
    workspace: &mut [f64],
) {
    let alphsize = ns.alphsize;
    let n = alphsize * alphsize;
    let m = if constrain_rel_entropy {
        2 * alphsize
    } else {
        2 * alphsize - 1
    };
    ns.constrain_rel_entropy = constrain_rel_entropy;
    if constrain_rel_entropy {
        let eta = z[m - 1];
        for i in 0..n {
            ns.dinv[i] = x[i] / (1.0 - eta);
        }
    } else {
        ns.dinv[..n].copy_from_slice(&x[..n]);
    }
    scaled_symmetric_product_a(&mut ns.w, &ns.dinv, alphsize);
    if constrain_rel_entropy {
        ns.grad_re[..n].copy_from_slice(&grads[1][..n]);
        let mut wmm = 0.0;
        for i in 0..n {
            workspace[i] = ns.dinv[i] * ns.grad_re[i];
            wmm += ns.grad_re[i] * workspace[i];
        }
        ns.w.set(m - 1, m - 1, wmm);
        multiply_by_a(0.0, ns.w.row_mut(m - 1), alphsize, 1.0, workspace);
    }
    nlm_factor_ltriang_pos_def(&mut ns.w, m);
}

/// Port of SolveReNewtonSystem (optimize_target_freq.c).
fn solve_re_newton_system(
    x: &mut [f64],
    z: &mut [f64],
    ns: &ReNewtonSystem,
    workspace: &mut [f64],
) {
    let alphsize = ns.alphsize;
    let n = alphsize * alphsize;
    let m_a = 2 * alphsize - 1;
    let m = if ns.constrain_rel_entropy {
        m_a + 1
    } else {
        m_a
    };
    for i in 0..n {
        workspace[i] = x[i] * ns.dinv[i];
    }
    multiply_by_a(1.0, z, alphsize, -1.0, workspace);
    if ns.constrain_rel_entropy {
        for i in 0..n {
            z[m - 1] -= ns.grad_re[i] * workspace[i];
        }
    }
    nlm_solve_ltriang_pos_def(z, m, &ns.w);
    if ns.constrain_rel_entropy {
        for i in 0..n {
            x[i] += ns.grad_re[i] * z[m - 1];
        }
    }
    multiply_by_atranspose(1.0, x, alphsize, 1.0, z);
    for i in 0..n {
        x[i] *= ns.dinv[i];
    }
}

/// Port of EvaluateReFunctions (optimize_target_freq.c).
fn evaluate_re_functions(
    values: &mut [f64; 2],
    grads: &mut [Vec<f64>; 2],
    alphsize: usize,
    x: &[f64],
    q: &[f64],
    scores: &[f64],
    constrain_rel_entropy: bool,
) {
    values[0] = 0.0;
    values[1] = 0.0;
    for k in 0..alphsize * alphsize {
        let mut temp = (x[k] / q[k]).ln();
        values[0] += x[k] * temp;
        grads[0][k] = temp + 1.0;
        if constrain_rel_entropy {
            temp += scores[k];
            values[1] += x[k] * temp;
            grads[1][k] = temp + 1.0;
        }
    }
}

/// Port of ComputeScoresFromProbs (optimize_target_freq.c).
fn compute_scores_from_probs(
    scores: &mut [f64],
    alphsize: usize,
    target_freqs: &[f64],
    row_freqs: &[f64],
    col_freqs: &[f64],
) {
    for i in 0..alphsize {
        for j in 0..alphsize {
            let k = i * alphsize + j;
            scores[k] = (target_freqs[k] / (row_freqs[i] * col_freqs[j])).ln();
        }
    }
}

/// Port of Blast_OptimizeTargetFrequencies (optimize_target_freq.c).
///
/// `x` and `q` are `alphsize * alphsize` row-major matrices. Returns the status
/// (0 converged to a minimizer, 1 failed to converge) and the iteration count.
#[allow(clippy::too_many_arguments)]
pub fn blast_optimize_target_frequencies(
    x: &mut [f64],
    alphsize: usize,
    q: &[f64],
    row_sums: &[f64],
    col_sums: &[f64],
    constrain_rel_entropy: bool,
    relative_entropy: f64,
    tol: f64,
    maxits: i32,
) -> (i32, i32) {
    let n = alphsize * alphsize;
    let m_a = 2 * alphsize - 1;
    let m = if constrain_rel_entropy { m_a + 1 } else { m_a };
    let mut ns = ReNewtonSystem::new(alphsize);
    let mut resids_x = vec![0.0f64; n];
    let mut resids_z = vec![0.0f64; m_a + 1];
    let mut z = vec![0.0f64; m_a + 1];
    let mut old_scores = vec![0.0f64; n];
    let mut workspace = vec![0.0f64; n];
    let mut grads: [Vec<f64>; 2] = [vec![0.0; n], vec![0.0; n]];
    let mut values = [0.0f64; 2];
    let mut rnorm;

    compute_scores_from_probs(&mut old_scores, alphsize, q, row_sums, col_sums);
    x[..n].copy_from_slice(&q[..n]);
    let mut its = 0i32;
    loop {
        evaluate_re_functions(
            &mut values,
            &mut grads,
            alphsize,
            x,
            q,
            &old_scores,
            constrain_rel_entropy,
        );
        rnorm = calculate_residuals(
            &mut resids_x,
            alphsize,
            &mut resids_z,
            &values,
            &grads,
            row_sums,
            col_sums,
            x,
            &z,
            constrain_rel_entropy,
            relative_entropy,
        );
        if !(rnorm > tol) {
            break;
        }
        its += 1;
        if its <= maxits {
            factor_re_newton_system(
                &mut ns,
                x,
                &z,
                &grads,
                constrain_rel_entropy,
                &mut workspace,
            );
            solve_re_newton_system(&mut resids_x, &mut resids_z, &ns, &mut workspace);
            let mut alpha = nlm_step_bound(x, n, &resids_x, 1.0 / 0.95);
            alpha *= 0.95;
            nlm_add_vectors(x, n, alpha, &resids_x);
            nlm_add_vectors(&mut z, m, alpha, &resids_z);
        } else {
            break;
        }
    }
    let mut converged = false;
    if its <= maxits && rnorm <= tol && (!constrain_rel_entropy || z[m - 1] < 1.0) {
        converged = true;
    }
    (if converged { 0 } else { 1 }, its)
}
