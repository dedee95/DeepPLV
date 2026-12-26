//! Port of composition_adjustment.c.

use super::compo_mode_condition::blast_choose_matrix_adjust_rule;
use super::matrix_frequency_data::blast_get_joint_probs_for_matrix;
use super::nlm_linear_algebra::nlm_add_vectors;
use super::optimize_target_freq::blast_optimize_target_frequencies;
use super::unified_pvalues::{blast_composition_pvalue, COMPO_MIN_LAMBDA};
use super::*;

/// trueCharPositions: positions of the 20 true amino acids in NCBIstdaa.
pub const TRUE_CHAR_POSITIONS: [usize; COMPO_NUM_TRUE_AA] = [
    1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 22,
];

/// alphaConvert: NCBIstdaa -> 20-letter ARNDCQEGHILKMFPSTWYV order (-1 = not a true aa).
pub const ALPHA_CONVERT: [i32; COMPO_LARGEST_ALPHABET] = [
    -1, 0, -1, 4, 3, 6, 13, 7, 8, 9, 11, 10, 12, 2, 14, 5, 1, 15, 16, 19, 17, -1, 18, -1, -1, -1,
    -1, -1,
];

const K_COMPOSITION_MARGIN: i32 = 20;
/// kLambdaIterationLimit
pub const K_LAMBDA_ITERATION_LIMIT: i32 = 100;
/// kLambdaErrorTolerance
pub const K_LAMBDA_ERROR_TOLERANCE: f64 = 0.0000001;
/// kLambdaFunctionTolerance
pub const K_LAMBDA_FUNCTION_TOLERANCE: f64 = 0.00001;
const K_COMPO_ADJUST_ERR_TOLERANCE: f64 = 0.00000001;
const K_COMPO_ADJUST_ITERATION_LIMIT: i32 = 2000;
const K_FIXED_RE_BLOSUM62: f64 = 0.44;
const K_MAXIMUM_XSCORE: f64 = -1.0;
const LAMBDA_RATIO_LOWER_BOUND: f64 = 0.5;

/// BLOS62: BLOSUM62 in the ARND... alphabet, standard scale.
#[rustfmt::skip]
static BLOS62: [[f64; COMPO_NUM_TRUE_AA]; COMPO_NUM_TRUE_AA] = [
 [4., -1., -2., -2., 0., -1., -1., 0., -2., -1., -1., -1., -1., -2., -1., 1., 0., -3., -2., 0.],
 [-1., 5., 0., -2., -3., 1., 0., -2., 0., -3., -2., 2., -1., -3., -2., -1., -1., -3., -2., -3.],
 [-2., 0., 6., 1., -3., 0., 0., 0., 1., -3., -3., 0., -2., -3., -2., 1., 0., -4., -2., -3.],
 [-2., -2., 1., 6., -3., 0., 2., -1., -1., -3., -4., -1., -3., -3., -1., 0., -1., -4., -3., -3.],
 [0., -3., -3., -3., 9., -3., -4., -3., -3., -1., -1., -3., -1., -2., -3., -1., -1., -2., -2., -1.],
 [-1., 1., 0., 0., -3., 5., 2., -2., 0., -3., -2., 1., 0., -3., -1., 0., -1., -2., -1., -2.],
 [-1., 0., 0., 2., -4., 2., 5., -2., 0., -3., -3., 1., -2., -3., -1., 0., -1., -3., -2., -2.],
 [0., -2., 0., -1., -3., -2., -2., 6., -2., -4., -4., -2., -3., -3., -2., 0., -2., -2., -3., -3.],
 [-2., 0., 1., -1., -3., 0., 0., -2., 8., -3., -3., -1., -2., -1., -2., -1., -2., -2., 2., -3.],
 [-1., -3., -3., -3., -1., -3., -3., -4., -3., 4., 2., -3., 1., 0., -3., -2., -1., -3., -1., 3.],
 [-1., -2., -3., -4., -1., -2., -3., -4., -3., 2., 4., -2., 2., 0., -3., -2., -1., -2., -1., 1.],
 [-1., 2., 0., -1., -3., 1., 1., -2., -1., -3., -2., 5., -1., -3., -1., 0., -1., -3., -2., -2.],
 [-1., -1., -2., -3., -1., 0., -2., -3., -2., 1., 2., -1., 5., 0., -2., -1., -1., -1., -1., 1.],
 [-2., -3., -3., -3., -2., -3., -3., -3., -1., 0., 0., -3., 0., 6., -4., -2., -2., 1., 3., -1.],
 [-1., -2., -2., -1., -3., -1., -1., -2., -2., -3., -3., -1., -2., -4., 7., -1., -1., -4., -3., -2.],
 [1., -1., 1., 0., -1., 0., 0., 0., -1., -2., -2., 0., -1., -2., -1., 4., 1., -3., -2., -2.],
 [0., -1., 0., -1., -1., -1., -1., -2., -2., -1., -1., -1., -1., -2., -1., 1., 5., -2., -2., 0.],
 [-3., -3., -4., -4., -2., -2., -3., -2., -2., -3., -2., -3., -1., 1., -4., -3., -2., 11., 2., -3.],
 [-2., -2., -2., -3., -2., -1., -2., -3., 2., -1., -1., -2., -1., 3., -3., -2., -2., 2., 7., -1.],
 [0., -3., -3., -3., -1., -2., -2., -3., -3., 3., 1., -2., 1., -1., -2., -2., 0., -3., -1., 4.],
];

/// C `MIN(a,b)` = `((a)>(b)?(b):(a))` (NaN-propagation identical to the macro).
#[inline]
fn c_min(a: f64, b: f64) -> f64 {
    if a > b {
        b
    } else {
        a
    }
}

/// Blast_AminoAcidComposition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlastAminoAcidComposition {
    pub prob: [f64; COMPO_LARGEST_ALPHABET],
    pub num_true_amino_acids: i32,
}

impl Default for BlastAminoAcidComposition {
    fn default() -> Self {
        BlastAminoAcidComposition {
            prob: [0.0; COMPO_LARGEST_ALPHABET],
            num_true_amino_acids: 0,
        }
    }
}

/// Blast_MatrixInfo: information about an amino-acid substitution matrix.
#[derive(Clone, Debug)]
pub struct BlastMatrixInfo {
    /// matrixName
    pub matrix_name: String,
    /// startMatrix: `rows + 1` rows; the last row is COMPO_SCORE_MIN.
    pub start_matrix: Vec<ScoreRow>,
    /// startFreqRatios: `rows + 1` rows; the last row is COMPO_SCORE_MIN.
    pub start_freq_ratios: Vec<FreqRow>,
    pub rows: usize,
    pub cols: usize,
    /// positionBased
    pub position_based: bool,
    /// ungappedLambda
    pub ungapped_lambda: f64,
}

impl BlastMatrixInfo {
    /// Port of Blast_MatrixInfoNew (composition_adjustment.c).
    pub fn new(rows: usize, cols: usize, position_based: bool) -> BlastMatrixInfo {
        assert!(cols <= COMPO_LARGEST_ALPHABET);
        let mut start_matrix = vec![[0i32; COMPO_LARGEST_ALPHABET]; rows + 1];
        let mut start_freq_ratios = vec![[0.0f64; COMPO_LARGEST_ALPHABET]; rows + 1];
        for i in 0..cols {
            start_matrix[rows][i] = COMPO_SCORE_MIN;
            start_freq_ratios[rows][i] = COMPO_SCORE_MIN as f64;
        }
        BlastMatrixInfo {
            matrix_name: String::new(),
            start_matrix,
            start_freq_ratios,
            rows,
            cols,
            position_based,
            ungapped_lambda: 0.0,
        }
    }
}

/// Blast_CompositionWorkspace: work arrays for composition-based matrix adjustment.
#[derive(Clone, Debug)]
pub struct BlastCompositionWorkspace {
    /// mat_b: joint probabilities for the matrix in standard context.
    pub mat_b: [[f64; COMPO_NUM_TRUE_AA]; COMPO_NUM_TRUE_AA],
    /// mat_final: optimized target frequencies.
    pub mat_final: [[f64; COMPO_NUM_TRUE_AA]; COMPO_NUM_TRUE_AA],
    pub first_standard_freq: [f64; COMPO_NUM_TRUE_AA],
    pub second_standard_freq: [f64; COMPO_NUM_TRUE_AA],
}

impl Default for BlastCompositionWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl BlastCompositionWorkspace {
    /// Port of Blast_CompositionWorkspaceNew (composition_adjustment.c).
    pub fn new() -> BlastCompositionWorkspace {
        BlastCompositionWorkspace {
            mat_b: [[0.0; COMPO_NUM_TRUE_AA]; COMPO_NUM_TRUE_AA],
            mat_final: [[0.0; COMPO_NUM_TRUE_AA]; COMPO_NUM_TRUE_AA],
            first_standard_freq: [0.0; COMPO_NUM_TRUE_AA],
            second_standard_freq: [0.0; COMPO_NUM_TRUE_AA],
        }
    }

    /// Port of Blast_CompositionWorkspaceInit (composition_adjustment.c).
    pub fn init(&mut self, matrix_name: &str) -> Result<(), String> {
        blast_get_joint_probs_for_matrix(
            &mut self.mat_b,
            &mut self.first_standard_freq,
            &mut self.second_standard_freq,
            matrix_name,
        )
        .map_err(|_| {
            format!("Matrix {matrix_name} not currently supported for RE based adjustment")
        })
    }
}

/// Port of Blast_ApplyPseudocounts (composition_adjustment.c).
pub fn blast_apply_pseudocounts(
    probs20: &mut [f64],
    number_of_observations: i32,
    background_probs20: &[f64],
    pseudocounts: i32,
) {
    let dpseudocounts = pseudocounts as f64;
    let mut sum = 0.0;
    for &p in probs20[..COMPO_NUM_TRUE_AA].iter() {
        sum += p;
    }
    if sum == 0.0 {
        sum = 1.0;
    }
    let weight = dpseudocounts / (number_of_observations as f64 + dpseudocounts);
    for i in 0..COMPO_NUM_TRUE_AA {
        probs20[i] = (1.0 - weight) * probs20[i] / sum + weight * background_probs20[i];
    }
}

/// Port of Blast_GetRelativeEntropy (composition_adjustment.c).
pub fn blast_get_relative_entropy(a: &[f64], b: &[f64]) -> f64 {
    let mut value = 0.0f64;
    for i in 0..COMPO_NUM_TRUE_AA {
        let temp = (a[i] + b[i]) / 2.0;
        if temp > 0.0 {
            if a[i] > 0.0 {
                value += a[i] * (a[i] / temp).ln() / 2.0;
            }
            if b[i] > 0.0 {
                value += b[i] * (b[i] / temp).ln() / 2.0;
            }
        }
    }
    if value < 0.0 {
        value = 0.0;
    }
    value.sqrt()
}

/// Port of Blast_CalcLambdaFullPrecision (composition_adjustment.c).
/// Returns `(lambda, iterations)`; lambda is -1.0 when it does not exist / did not converge.
#[allow(clippy::too_many_arguments)]
pub fn blast_calc_lambda_full_precision<const N: usize>(
    score: &[[f64; N]],
    alphsize: usize,
    row_prob: &[f64],
    col_prob: &[f64],
    lambda_tolerance: f64,
    function_tolerance: f64,
    max_iterations: i32,
) -> (f64, i32) {
    let mut f = 4.0f64;
    let mut left = 0.0f64;
    let mut right = 1.0f64;
    let mut x = 0.367879441171f64;
    let mut is_newton = false;
    let mut max_score = COMPO_SCORE_MIN as f64;
    let mut avg_score = 0.0f64;
    for i in 0..alphsize {
        if row_prob[i] == 0.0 {
            continue;
        }
        for j in 0..alphsize {
            if col_prob[j] == 0.0 {
                continue;
            }
            if max_score < score[i][j] {
                max_score = score[i][j];
            }
            avg_score += row_prob[i] * col_prob[j] * score[i][j];
        }
    }
    if max_score <= 0.0 || avg_score >= 0.0 {
        return (-1.0, max_iterations);
    }
    let mut k = 0;
    while k < max_iterations {
        let fold = f;
        let lambda = -x.ln();
        let was_newton = is_newton;
        let x_pow_max_score = (-max_score * lambda).exp();
        f = -x_pow_max_score;
        let mut slope = max_score * f / x;
        for i in 0..alphsize {
            if row_prob[i] == 0.0 {
                continue;
            }
            for j in 0..alphsize {
                if col_prob[j] == 0.0 {
                    continue;
                }
                let ff;
                if max_score != score[i][j] {
                    let diff_score = max_score - score[i][j];
                    ff = row_prob[i] * col_prob[j] * (-lambda * diff_score).exp();
                    slope += diff_score * ff / x;
                } else {
                    ff = row_prob[i] * col_prob[j];
                }
                f += ff;
            }
        }
        if f > 0.0 {
            left = x;
        } else if f < 0.0 {
            right = x;
        } else {
            break;
        }
        if right - left <= 2.0 * left * (1.0 - right) * lambda_tolerance
            && (f / x_pow_max_score).abs() <= function_tolerance
        {
            x = (left + right) / 2.0;
            break;
        }
        if (was_newton && f.abs() > 0.9 * fold.abs()) || slope >= 0.0 {
            x = (left + right) / 2.0;
        } else {
            let p = -f / slope;
            let y = x + p;
            if y <= left || y >= right {
                x = (left + right) / 2.0;
            } else {
                is_newton = true;
                x = y;
                if p.abs() <= lambda_tolerance * x * (1.0 - x)
                    && (f / x_pow_max_score).abs() <= function_tolerance
                {
                    break;
                }
            }
        }
        k += 1;
    }
    let lambda = if k < max_iterations { -x.ln() } else { -1.0 };
    (lambda, k)
}

/// Port of Blast_MatrixEntropy (composition_adjustment.c).
pub fn blast_matrix_entropy<const N: usize>(
    matrix: &[[f64; N]],
    alphsize: usize,
    row_prob: &[f64],
    col_prob: &[f64],
    lambda: f64,
) -> f64 {
    let mut entropy = 0.0;
    for i in 0..alphsize {
        for j in 0..alphsize {
            let nat_score = lambda * matrix[i][j];
            entropy += nat_score * nat_score.exp() * row_prob[i] * col_prob[j];
        }
    }
    entropy
}

/// Port of Blast_TargetFreqEntropy (composition_adjustment.c).
pub fn blast_target_freq_entropy(
    target_freq: &[[f64; COMPO_NUM_TRUE_AA]; COMPO_NUM_TRUE_AA],
) -> f64 {
    let mut row_prob = [0.0f64; COMPO_NUM_TRUE_AA];
    let mut col_prob = [0.0f64; COMPO_NUM_TRUE_AA];
    for i in 0..COMPO_NUM_TRUE_AA {
        for j in 0..COMPO_NUM_TRUE_AA {
            row_prob[i] += target_freq[i][j];
            col_prob[j] += target_freq[i][j];
        }
    }
    let mut entropy = 0.0;
    for i in 0..COMPO_NUM_TRUE_AA {
        for j in 0..COMPO_NUM_TRUE_AA {
            let freq = target_freq[i][j];
            entropy += freq * (freq / row_prob[i] / col_prob[j]).ln();
        }
    }
    entropy
}

/// Port of Blast_CalcFreqRatios (composition_adjustment.c).
pub fn blast_calc_freq_ratios<const N: usize>(
    ratios: &mut [[f64; N]],
    alphsize: usize,
    row_prob: &[f64],
    col_prob: &[f64],
) {
    for i in 0..alphsize {
        if row_prob[i] > 0.0 {
            for j in 0..alphsize {
                if col_prob[j] > 0.0 {
                    ratios[i][j] /= row_prob[i] * col_prob[j];
                }
            }
        }
    }
}

/// Port of Blast_FreqRatioToScore (composition_adjustment.c).
pub fn blast_freq_ratio_to_score<const N: usize>(
    matrix: &mut [[f64; N]],
    rows: usize,
    cols: usize,
    lambda: f64,
) {
    for row in matrix[..rows].iter_mut() {
        for v in row[..cols].iter_mut() {
            if 0.0 == *v {
                *v = COMPO_SCORE_MIN as f64;
            } else {
                *v = v.ln() / lambda;
            }
        }
    }
}

/// Port of s_GatherLetterProbs (composition_adjustment.c).
fn s_gather_letter_probs(output: &mut [f64; COMPO_NUM_TRUE_AA], input: &[f64], alphsize: usize) {
    for c in 0..alphsize {
        if ALPHA_CONVERT[c] != -1 {
            output[ALPHA_CONVERT[c] as usize] = input[c];
        }
    }
}

/// Port of s_UnpackLetterProbs (composition_adjustment.c).
fn s_unpack_letter_probs(std_probs: &mut [f64], alphsize: usize, probs: &[f64]) {
    for c in 0..alphsize {
        std_probs[c] = if ALPHA_CONVERT[c] != -1 {
            probs[ALPHA_CONVERT[c] as usize]
        } else {
            0.0
        };
    }
}

/// Port of s_SetPairAmbigProbsToSum (composition_adjustment.c).
fn s_set_pair_ambig_probs_to_sum(probs: &mut [f64], alphsize: usize) {
    probs[E_BCHAR] = probs[E_DCHAR] + probs[E_NCHAR];
    probs[E_ZCHAR] = probs[E_ECHAR] + probs[E_QCHAR];
    if alphsize > E_JCHAR {
        probs[E_JCHAR] = probs[E_ICHAR] + probs[E_LCHAR];
    }
}

/// Port of Blast_EntropyOldFreqNewContext (composition_adjustment.c).
/// Returns `(status, entropy, lambda, iter_count)`; status 0 on success, 1 on failure.
pub fn blast_entropy_old_freq_new_context(
    target_freq: &[[f64; COMPO_NUM_TRUE_AA]; COMPO_NUM_TRUE_AA],
    row_prob: &[f64],
    col_prob: &[f64],
) -> (i32, f64, f64, i32) {
    let mut entropy = 0.0;
    let mut status = 1;
    let mut old_col_prob = [0.0f64; COMPO_NUM_TRUE_AA];
    let mut old_row_prob = [0.0f64; COMPO_NUM_TRUE_AA];
    for i in 0..COMPO_NUM_TRUE_AA {
        for j in 0..COMPO_NUM_TRUE_AA {
            old_row_prob[i] += target_freq[i][j];
            old_col_prob[j] += target_freq[i][j];
        }
    }
    let mut scores = *target_freq;
    blast_calc_freq_ratios(&mut scores, COMPO_NUM_TRUE_AA, &old_row_prob, &old_col_prob);
    blast_freq_ratio_to_score(&mut scores, COMPO_NUM_TRUE_AA, COMPO_NUM_TRUE_AA, 1.0);
    let (lambda, iter_count) = blast_calc_lambda_full_precision(
        &scores,
        COMPO_NUM_TRUE_AA,
        row_prob,
        col_prob,
        K_LAMBDA_ERROR_TOLERANCE,
        K_LAMBDA_FUNCTION_TOLERANCE,
        K_LAMBDA_ITERATION_LIMIT,
    );
    if iter_count < K_LAMBDA_ITERATION_LIMIT {
        entropy = blast_matrix_entropy(&scores, COMPO_NUM_TRUE_AA, row_prob, col_prob, lambda);
        status = 0;
    }
    (status, entropy, lambda, iter_count)
}

/// Port of Blast_TrueAaToStdTargetFreqs (composition_adjustment.c).
pub fn blast_true_aa_to_std_target_freqs(
    std_freq: &mut [FreqRow],
    std_alphsize: usize,
    freq: &[[f64; COMPO_NUM_TRUE_AA]; COMPO_NUM_TRUE_AA],
) {
    let mut sum = 0.0;
    for a in 0..COMPO_NUM_TRUE_AA {
        for b in 0..COMPO_NUM_TRUE_AA {
            sum += freq[a][b];
        }
    }
    for big_a in 0..std_alphsize {
        if ALPHA_CONVERT[big_a] < 0 {
            for big_b in 0..std_alphsize {
                std_freq[big_a][big_b] = 0.0;
            }
        } else {
            let a = ALPHA_CONVERT[big_a] as usize;
            for big_b in 0..std_alphsize {
                if ALPHA_CONVERT[big_b] < 0 {
                    std_freq[big_a][big_b] = 0.0;
                } else {
                    let b = ALPHA_CONVERT[big_b] as usize;
                    std_freq[big_a][big_b] = freq[a][b] / sum;
                }
            }
            let row = &mut std_freq[big_a];
            row[E_BCHAR] = row[E_DCHAR] + row[E_NCHAR];
            row[E_ZCHAR] = row[E_ECHAR] + row[E_QCHAR];
            if std_alphsize > E_JCHAR {
                row[E_JCHAR] = row[E_ICHAR] + row[E_LCHAR];
            }
        }
    }
    std_freq[E_BCHAR] = std_freq[E_DCHAR];
    let n_row = std_freq[E_NCHAR];
    nlm_add_vectors(&mut std_freq[E_BCHAR], std_alphsize, 1.0, &n_row);
    std_freq[E_ZCHAR] = std_freq[E_ECHAR];
    let q_row = std_freq[E_QCHAR];
    nlm_add_vectors(&mut std_freq[E_ZCHAR], std_alphsize, 1.0, &q_row);
    if std_alphsize > E_JCHAR {
        std_freq[E_JCHAR] = std_freq[E_ICHAR];
        let l_row = std_freq[E_LCHAR];
        nlm_add_vectors(&mut std_freq[E_JCHAR], std_alphsize, 1.0, &l_row);
    }
}

/// Port of s_CalcAvgScore (composition_adjustment.c) for a matrix row.
fn s_calc_avg_score_row(m: &FreqRow, alphsize: usize, probs: &[f64]) -> f64 {
    let mut score_ix = 0.0;
    for j in 0..alphsize {
        if ALPHA_CONVERT[j] >= 0 {
            score_ix += m[j] * probs[j];
        }
    }
    score_ix
}

/// Port of s_CalcAvgScore (composition_adjustment.c) for matrix column `col` (incM = cols).
fn s_calc_avg_score_col(m: &[FreqRow], col: usize, alphsize: usize, probs: &[f64]) -> f64 {
    let mut score_ix = 0.0;
    for j in 0..alphsize {
        if ALPHA_CONVERT[j] >= 0 {
            score_ix += m[j][col] * probs[j];
        }
    }
    score_ix
}

/// Port of s_SetXUOScores (composition_adjustment.c).
fn s_set_xuo_scores(m: &mut [FreqRow], alphsize: usize, row_probs: &[f64], col_probs: &[f64]) {
    let mut score_xx = 0.0;
    for i in 0..alphsize {
        if ALPHA_CONVERT[i] >= 0 {
            let avg_ix = s_calc_avg_score_row(&m[i], alphsize, col_probs);
            m[i][E_XCHAR] = c_min(avg_ix, K_MAXIMUM_XSCORE);
            score_xx += avg_ix * row_probs[i];
            m[E_XCHAR][i] = c_min(
                s_calc_avg_score_col(m, i, alphsize, row_probs),
                K_MAXIMUM_XSCORE,
            );
        }
    }
    m[E_XCHAR][E_XCHAR] = c_min(score_xx, K_MAXIMUM_XSCORE);
    m[E_BCHAR][E_XCHAR] = c_min(
        s_calc_avg_score_row(&m[E_BCHAR], alphsize, col_probs),
        K_MAXIMUM_XSCORE,
    );
    m[E_XCHAR][E_BCHAR] = c_min(
        s_calc_avg_score_col(m, E_BCHAR, alphsize, row_probs),
        K_MAXIMUM_XSCORE,
    );
    m[E_ZCHAR][E_XCHAR] = c_min(
        s_calc_avg_score_row(&m[E_ZCHAR], alphsize, col_probs),
        K_MAXIMUM_XSCORE,
    );
    m[E_XCHAR][E_ZCHAR] = c_min(
        s_calc_avg_score_col(m, E_ZCHAR, alphsize, row_probs),
        K_MAXIMUM_XSCORE,
    );
    if alphsize > E_JCHAR {
        m[E_JCHAR][E_XCHAR] = c_min(
            s_calc_avg_score_row(&m[E_JCHAR], alphsize, col_probs),
            K_MAXIMUM_XSCORE,
        );
        m[E_XCHAR][E_JCHAR] = c_min(
            s_calc_avg_score_col(m, E_JCHAR, alphsize, row_probs),
            K_MAXIMUM_XSCORE,
        );
    }
    let c_row = m[E_CCHAR];
    m[E_SELENOCYSTEINE][..alphsize].copy_from_slice(&c_row[..alphsize]);
    for row in m[..alphsize].iter_mut() {
        row[E_SELENOCYSTEINE] = row[E_CCHAR];
    }
    if alphsize > E_OCHAR {
        let x_row = m[E_XCHAR];
        m[E_OCHAR][..alphsize].copy_from_slice(&x_row[..alphsize]);
        for row in m[..alphsize].iter_mut() {
            row[E_OCHAR] = row[E_XCHAR];
        }
    }
}

/// Port of Nint (composition_adjustment.c): `(long)(x +/- 0.5)` then stored in an int,
/// with x86-64 conversion semantics (out-of-range / NaN -> LONG_MIN).
const TWO_POW_63: f64 = (1u64 << 63) as f64;

#[inline]
fn nint(x: f64) -> i32 {
    let x = x + if x >= 0.0 { 0.5 } else { -0.5 };
    let l: i64 = if x.is_nan() || x >= TWO_POW_63 || x < -TWO_POW_63 {
        i64::MIN
    } else {
        x as i64
    };
    l as i32
}

/// Port of s_RoundScoreMatrix (composition_adjustment.c).
fn s_round_score_matrix(
    matrix: &mut [ScoreRow],
    rows: usize,
    cols: usize,
    float_scores: &[FreqRow],
) {
    for p in 0..rows {
        for c in 0..cols {
            matrix[p][c] = if float_scores[p][c] < i32::MIN as f64 {
                i32::MIN
            } else {
                nint(float_scores[p][c])
            };
        }
    }
}

/// Port of s_ScoresStdAlphabet (composition_adjustment.c).
fn s_scores_std_alphabet(
    matrix: &mut [ScoreRow],
    alphsize: usize,
    target_freq: &[[f64; COMPO_NUM_TRUE_AA]; COMPO_NUM_TRUE_AA],
    start_matrix: &[ScoreRow],
    row_prob: &[f64],
    col_prob: &[f64],
    lambda: f64,
) -> i32 {
    let mut row_prob_std = [0.0f64; COMPO_LARGEST_ALPHABET];
    let mut col_prob_std = [0.0f64; COMPO_LARGEST_ALPHABET];
    let mut scores = vec![[0.0f64; COMPO_LARGEST_ALPHABET]; alphsize];
    s_unpack_letter_probs(&mut row_prob_std, alphsize, row_prob);
    s_set_pair_ambig_probs_to_sum(&mut row_prob_std, alphsize);
    s_unpack_letter_probs(&mut col_prob_std, alphsize, col_prob);
    s_set_pair_ambig_probs_to_sum(&mut col_prob_std, alphsize);
    blast_true_aa_to_std_target_freqs(&mut scores, alphsize, target_freq);
    blast_calc_freq_ratios(&mut scores, alphsize, &row_prob_std, &col_prob_std);
    blast_freq_ratio_to_score(&mut scores, alphsize, alphsize, lambda);
    s_set_xuo_scores(&mut scores, alphsize, &row_prob_std, &col_prob_std);
    s_round_score_matrix(matrix, alphsize, alphsize, &scores);
    for i in 0..alphsize {
        matrix[i][E_STOP_CHAR] = start_matrix[i][E_STOP_CHAR];
        matrix[E_STOP_CHAR][i] = start_matrix[E_STOP_CHAR][i];
    }
    0
}

/// Port of s_GetScoreRange (composition_adjustment.c).
fn s_get_score_range(matrix: &[ScoreRow], rows: usize) -> (i32, i32) {
    let mut min_score = 0;
    let mut max_score = 0;
    for row in matrix[..rows].iter() {
        for &jcol in TRUE_CHAR_POSITIONS.iter() {
            let v = row[jcol];
            if v < min_score && v > COMPO_SCORE_MIN {
                min_score = v;
            }
            if v > max_score {
                max_score = v;
            }
        }
    }
    (min_score, max_score)
}

/// Port of s_GetMatrixScoreProbs (composition_adjustment.c).
/// Returns `(score_prob, obs_min, obs_max)`; `score_prob[0]` is the probability of `obs_min`.
fn s_get_matrix_score_probs(
    matrix: &[ScoreRow],
    alphsize: usize,
    subject_prob_array: &[f64],
    query_prob_array: &[f64],
) -> (Vec<f64>, i32, i32) {
    let (obs_min, obs_max) = s_get_score_range(matrix, alphsize);
    let range = (obs_max - obs_min + 1) as usize;
    let mut score_prob = vec![0.0f64; range];
    for irow in 0..alphsize {
        for &jcol in TRUE_CHAR_POSITIONS.iter() {
            let v = matrix[irow][jcol];
            if v >= obs_min {
                score_prob[(v - obs_min) as usize] +=
                    query_prob_array[irow] * subject_prob_array[jcol];
            }
        }
    }
    (score_prob, obs_min, obs_max)
}

/// Port of s_GetPssmScoreProbs (composition_adjustment.c).
fn s_get_pssm_score_probs(
    matrix: &[ScoreRow],
    rows: usize,
    subject_prob_array: &[f64],
) -> (Vec<f64>, i32, i32) {
    let (obs_min, obs_max) = s_get_score_range(matrix, rows);
    let range = (obs_max - obs_min + 1) as usize;
    let mut score_prob = vec![0.0f64; range];
    let one_pos_frac = 1.0 / (rows as f64);
    for irow in 0..rows {
        for &jcol in TRUE_CHAR_POSITIONS.iter() {
            let v = matrix[irow][jcol];
            if v >= obs_min {
                score_prob[(v - obs_min) as usize] += one_pos_frac * subject_prob_array[jcol];
            }
        }
    }
    (score_prob, obs_min, obs_max)
}

/// Port of Blast_Int4MatrixFromFreq (composition_adjustment.c).
pub fn blast_int4_matrix_from_freq(
    matrix: &mut [ScoreRow],
    alphsize: usize,
    freq: &[FreqRow],
    lambda: f64,
) {
    for i in 0..alphsize {
        let mut d = [[0.0f64; COMPO_LARGEST_ALPHABET]; 1];
        d[0][..alphsize].copy_from_slice(&freq[i][..alphsize]);
        blast_freq_ratio_to_score(&mut d, 1, alphsize, lambda);
        s_round_score_matrix(&mut matrix[i..i + 1], 1, alphsize, &d);
    }
}

/// Port of s_ScalePSSM (composition_adjustment.c).
fn s_scale_pssm(
    matrix: &mut [ScoreRow],
    rows: usize,
    cols: usize,
    freq_ratios: &[FreqRow],
    start_matrix: &[ScoreRow],
    col_prob: &[f64],
    lambda: f64,
) {
    for p in 0..rows {
        let mut row = [[0.0f64; COMPO_LARGEST_ALPHABET]; 1];
        row[0][..cols].copy_from_slice(&freq_ratios[p][..cols]);
        blast_freq_ratio_to_score(&mut row, 1, cols, lambda);
        let xscore = c_min(
            s_calc_avg_score_row(&row[0], cols, col_prob),
            K_MAXIMUM_XSCORE,
        );
        row[0][E_XCHAR] = xscore;
        row[0][E_SELENOCYSTEINE] = row[0][E_CCHAR];
        if cols > E_OCHAR {
            row[0][E_OCHAR] = xscore;
        }
        s_round_score_matrix(&mut matrix[p..p + 1], 1, cols, &row);
        matrix[p][E_STOP_CHAR] = start_matrix[p][E_STOP_CHAR];
    }
}

/// Port of s_ScaleSquareMatrix (composition_adjustment.c).
fn s_scale_square_matrix(
    matrix: &mut [ScoreRow],
    alphsize: usize,
    freq_ratios: &[FreqRow],
    start_matrix: &[ScoreRow],
    row_prob: &[f64],
    col_prob: &[f64],
    lambda: f64,
) -> i32 {
    let mut scores = vec![[0.0f64; COMPO_LARGEST_ALPHABET]; alphsize];
    for i in 0..alphsize {
        scores[i][..alphsize].copy_from_slice(&freq_ratios[i][..alphsize]);
    }
    blast_freq_ratio_to_score(&mut scores, alphsize, alphsize, lambda);
    s_set_xuo_scores(&mut scores, alphsize, row_prob, col_prob);
    s_round_score_matrix(matrix, alphsize, alphsize, &scores);
    for i in 0..alphsize {
        matrix[i][E_STOP_CHAR] = start_matrix[i][E_STOP_CHAR];
        matrix[E_STOP_CHAR][i] = start_matrix[E_STOP_CHAR][i];
    }
    0
}

/// calc_lambda_type: compute Lambda from score probabilities
/// (`probs[0]` is the probability of `min_score`), given an initial guess `lambda0`.
pub type CalcLambdaFn<'a> = &'a dyn Fn(&[f64], i32, i32, f64) -> f64;

/// Port of Blast_CompositionBasedStats (composition_adjustment.c).
/// Writes the scaled matrix and `*lambda_ratio`; returns 0.
pub fn blast_composition_based_stats(
    matrix: &mut [ScoreRow],
    lambda_ratio: &mut f64,
    ss: &BlastMatrixInfo,
    query_prob: &[f64],
    res_prob: &[f64],
    calc_lambda: CalcLambdaFn,
    p_value_adjustment: bool,
) -> i32 {
    let (score_array, obs_min, obs_max) = if ss.position_based {
        s_get_pssm_score_probs(&ss.start_matrix, ss.rows, res_prob)
    } else {
        s_get_matrix_score_probs(&ss.start_matrix, ss.cols, res_prob, query_prob)
    };
    let correct_ungapped_lambda = calc_lambda(&score_array, obs_min, obs_max, ss.ungapped_lambda);
    *lambda_ratio = correct_ungapped_lambda / ss.ungapped_lambda;
    if !p_value_adjustment {
        *lambda_ratio = c_min(1.0, *lambda_ratio);
    }
    // MAX(a,b) = ((a)>=(b)?(a):(b))
    *lambda_ratio = if *lambda_ratio >= LAMBDA_RATIO_LOWER_BOUND {
        *lambda_ratio
    } else {
        LAMBDA_RATIO_LOWER_BOUND
    };
    if *lambda_ratio > 0.0 {
        let scaled_lambda = ss.ungapped_lambda / *lambda_ratio;
        if ss.position_based {
            s_scale_pssm(
                matrix,
                ss.rows,
                ss.cols,
                &ss.start_freq_ratios,
                &ss.start_matrix,
                res_prob,
                scaled_lambda,
            );
        } else {
            s_scale_square_matrix(
                matrix,
                ss.cols,
                &ss.start_freq_ratios,
                &ss.start_matrix,
                query_prob,
                res_prob,
                scaled_lambda,
            );
        }
    }
    0
}

/// Port of Blast_ReadAaComposition (composition_adjustment.c).
pub fn blast_read_aa_composition(alphsize: usize, sequence: &[u8]) -> BlastAminoAcidComposition {
    let mut comp = BlastAminoAcidComposition::default();
    let prob = &mut comp.prob;
    let mut num_true_amino_acids = 0i32;
    for &c in sequence {
        let c = c as usize;
        if ALPHA_CONVERT[c] >= 0 || c == E_SELENOCYSTEINE {
            prob[c] += 1.0;
            num_true_amino_acids += 1;
        }
    }
    if prob[E_SELENOCYSTEINE] > 0.0 {
        prob[E_CCHAR] += prob[E_SELENOCYSTEINE];
        prob[E_SELENOCYSTEINE] = 0.0;
    }
    comp.num_true_amino_acids = num_true_amino_acids;
    if num_true_amino_acids > 0 {
        for p in prob[..alphsize].iter_mut() {
            *p /= num_true_amino_acids as f64;
        }
    }
    comp
}

/// Port of Blast_GetCompositionRange (composition_adjustment.c); returns `(left, right)`.
pub fn blast_get_composition_range(
    subject_data: &[u8],
    length: i32,
    start: i32,
    finish: i32,
) -> (i32, i32) {
    let mut left = start;
    let mut i = left;
    while i > 0 {
        if subject_data[(i - 1) as usize] as usize == E_STOP_CHAR {
            if i + K_COMPOSITION_MARGIN < left {
                left = i + K_COMPOSITION_MARGIN;
            }
            break;
        }
        i -= 1;
    }
    if i == 0 {
        left = 0;
    }
    let mut right = finish;
    i = right;
    while i < length {
        if subject_data[i as usize] as usize == E_STOP_CHAR {
            if i - K_COMPOSITION_MARGIN > right {
                right = i - K_COMPOSITION_MARGIN;
            }
            break;
        }
        i += 1;
    }
    if i == length {
        right = length;
    }
    (left, right)
}

/// Port of Blast_CompositionMatrixAdj (composition_adjustment.c).
/// Returns 0 on success, 1 on failure to converge.
#[allow(clippy::too_many_arguments)]
pub fn blast_composition_matrix_adj(
    matrix: &mut [ScoreRow],
    alphsize: usize,
    matrix_adjust_rule: EMatrixAdjustRule,
    length1: i32,
    length2: i32,
    stdaa_row_probs: &[f64],
    stdaa_col_probs: &[f64],
    pseudocounts: i32,
    specified_re: f64,
    nr_record: &mut BlastCompositionWorkspace,
    matrix_info: &BlastMatrixInfo,
) -> i32 {
    let mut row_probs = [0.0f64; COMPO_NUM_TRUE_AA];
    let mut col_probs = [0.0f64; COMPO_NUM_TRUE_AA];
    s_gather_letter_probs(&mut row_probs, stdaa_row_probs, alphsize);
    s_gather_letter_probs(&mut col_probs, stdaa_col_probs, alphsize);
    let desired_re = match matrix_adjust_rule {
        EMatrixAdjustRule::UnconstrainedRelEntropy => 0.0,
        EMatrixAdjustRule::RelEntropyOldMatrixNewContext => {
            let (status, re, _, _) =
                blast_entropy_old_freq_new_context(&nr_record.mat_b, &row_probs, &col_probs);
            if status > 0 {
                0.0
            } else {
                re
            }
        }
        EMatrixAdjustRule::RelEntropyOldMatrixOldContext => {
            blast_target_freq_entropy(&nr_record.mat_b)
        }
        EMatrixAdjustRule::UserSpecifiedRelEntropy => specified_re,
        r => panic!(
            "Unknown flag for setting relative entropy in composition matrix adjustment: {r:?}"
        ),
    };
    blast_apply_pseudocounts(
        &mut row_probs,
        length1,
        &nr_record.first_standard_freq,
        pseudocounts,
    );
    blast_apply_pseudocounts(
        &mut col_probs,
        length2,
        &nr_record.second_standard_freq,
        pseudocounts,
    );
    let (status, _iterations) = blast_optimize_target_frequencies(
        nr_record.mat_final.as_flattened_mut(),
        COMPO_NUM_TRUE_AA,
        nr_record.mat_b.as_flattened(),
        &row_probs,
        &col_probs,
        desired_re > 0.0,
        desired_re,
        K_COMPO_ADJUST_ERR_TOLERANCE,
        K_COMPO_ADJUST_ITERATION_LIMIT,
    );
    if status != 0 {
        return status;
    }
    s_scores_std_alphabet(
        matrix,
        alphsize,
        &nr_record.mat_final,
        &matrix_info.start_matrix,
        &row_probs,
        &col_probs,
        matrix_info.ungapped_lambda,
    )
}

/// Port of Blast_AdjustScores (composition_adjustment.c).
/// Returns 0 on success, 1 when no adjustment could be made.
#[allow(clippy::too_many_arguments)]
pub fn blast_adjust_scores(
    matrix: &mut [ScoreRow],
    query_composition: &BlastAminoAcidComposition,
    query_length: i32,
    subject_composition: &BlastAminoAcidComposition,
    subject_length: i32,
    matrix_info: &BlastMatrixInfo,
    composition_adjust_mode: ECompoAdjustModes,
    re_pseudocounts: i32,
    nr_record: &mut BlastCompositionWorkspace,
    matrix_adjust_rule: &mut EMatrixAdjustRule,
    calc_lambda: CalcLambdaFn,
    pvalue_for_this_pair: &mut f64,
    composition_test_index: i32,
    ratio_to_pass_back: &mut f64,
) -> i32 {
    let alphsize = matrix_info.cols;
    let mut permuted_query_probs = [0.0f64; COMPO_NUM_TRUE_AA];
    let mut permuted_match_probs = [0.0f64; COMPO_NUM_TRUE_AA];
    if query_composition.num_true_amino_acids == 0 || subject_composition.num_true_amino_acids == 0
    {
        return 1;
    }
    if composition_test_index > 0
        || (!matrix_info.position_based
            && composition_adjust_mode != ECompoAdjustModes::CompositionBasedStats)
    {
        s_gather_letter_probs(&mut permuted_query_probs, &query_composition.prob, alphsize);
        s_gather_letter_probs(
            &mut permuted_match_probs,
            &subject_composition.prob,
            alphsize,
        );
    }
    if composition_test_index > 0 {
        let (mut lambda_for_pair, iter_count) = blast_calc_lambda_full_precision(
            &BLOS62,
            COMPO_NUM_TRUE_AA,
            &permuted_query_probs,
            &permuted_match_probs,
            K_LAMBDA_ERROR_TOLERANCE,
            K_LAMBDA_FUNCTION_TOLERANCE,
            K_LAMBDA_ITERATION_LIMIT,
        );
        if iter_count >= K_LAMBDA_ITERATION_LIMIT {
            lambda_for_pair = COMPO_MIN_LAMBDA;
        }
        *pvalue_for_this_pair = blast_composition_pvalue(lambda_for_pair);
    }
    if matrix_info.position_based
        || composition_adjust_mode == ECompoAdjustModes::CompositionBasedStats
    {
        *matrix_adjust_rule = EMatrixAdjustRule::CompoScaleOldMatrix;
    } else {
        *matrix_adjust_rule = blast_choose_matrix_adjust_rule(
            query_length,
            subject_length,
            &permuted_query_probs,
            &permuted_match_probs,
            &matrix_info.matrix_name,
            composition_adjust_mode,
        );
    }
    if *matrix_adjust_rule != EMatrixAdjustRule::CompoScaleOldMatrix {
        let status = blast_composition_matrix_adj(
            matrix,
            alphsize,
            *matrix_adjust_rule,
            query_composition.num_true_amino_acids,
            subject_composition.num_true_amino_acids,
            &query_composition.prob,
            &subject_composition.prob,
            re_pseudocounts,
            K_FIXED_RE_BLOSUM62,
            nr_record,
            matrix_info,
        );
        *ratio_to_pass_back = 1.0;
        if status <= 0 {
            return status;
        }
    }
    *matrix_adjust_rule = EMatrixAdjustRule::CompoScaleOldMatrix;
    blast_composition_based_stats(
        matrix,
        ratio_to_pass_back,
        matrix_info,
        &query_composition.prob,
        &subject_composition.prob,
        calc_lambda,
        composition_test_index > 0,
    )
}
