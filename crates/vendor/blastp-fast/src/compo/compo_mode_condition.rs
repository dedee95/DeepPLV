//! Port of compo_mode_condition.c: choose the rule for compositional matrix adjustment.

use super::composition_adjustment::blast_get_relative_entropy;
use super::matrix_frequency_data::blast_get_matrix_background_freq;
use super::{ECompoAdjustModes, EMatrixAdjustRule, COMPO_NUM_TRUE_AA};

const HALF_CIRCLE_DEGREES: f64 = 180.0;
const PI: f64 = 3.1415926543;
const QUERY_MATCH_DISTANCE_THRESHOLD: f64 = 0.16;
const LENGTH_RATIO_THRESHOLD: f64 = 3.0;
const ANGLE_DEGREE_THRESHOLD: f64 = 70.0;
const HIGH_PAIR_THRESHOLD: f64 = 0.4;
const LENGTH_LOWER_THRESHOLD: i32 = 50;

/// Port of s_HighPairFrequencies (compo_mode_condition.c).
fn s_high_pair_frequencies(letter_probs: &[f64], length: i32) -> bool {
    if length <= LENGTH_LOWER_THRESHOLD {
        return false;
    }
    let mut max = 0.0f64;
    let mut second = 0.0f64;
    for &p in letter_probs[..COMPO_NUM_TRUE_AA].iter() {
        if p > second {
            second = p;
            if p > max {
                second = max;
                max = p;
            }
        }
    }
    (max + second) > HIGH_PAIR_THRESHOLD
}

/// Port of s_HighPairEitherSeq (compo_mode_condition.c).
fn s_high_pair_either_seq(p_query: &[f64], length1: i32, p_match: &[f64], length2: i32) -> bool {
    let result1 = s_high_pair_frequencies(p_query, length1);
    let result2 = s_high_pair_frequencies(p_match, length2);
    result1 || result2
}

/// Port of s_TestToApplyREAdjustmentConditional (compo_mode_condition.c).
fn s_test_to_apply_re_adjustment_conditional(
    len_query: i32,
    len_match: i32,
    p_query_in: &[f64],
    p_match_in: &[f64],
    matrix_name: &str,
) -> EMatrixAdjustRule {
    let p_matrix = blast_get_matrix_background_freq(matrix_name)
        .unwrap_or_else(|| panic!("matrix {matrix_name} is not supported for RE based adjustment"));
    let mut p_query = [0.0f64; COMPO_NUM_TRUE_AA];
    let mut p_match = [0.0f64; COMPO_NUM_TRUE_AA];
    p_query.copy_from_slice(&p_query_in[..COMPO_NUM_TRUE_AA]);
    p_match.copy_from_slice(&p_match_in[..COMPO_NUM_TRUE_AA]);
    let d_m_mat = blast_get_relative_entropy(&p_match, p_matrix);
    let d_q_mat = blast_get_relative_entropy(&p_query, p_matrix);
    let d_m_q = blast_get_relative_entropy(&p_match, &p_query);
    let mut angle =
        ((d_m_mat * d_m_mat + d_q_mat * d_q_mat - d_m_q * d_m_q) / 2.0 / d_m_mat / d_q_mat).acos();
    angle = angle * HALF_CIRCLE_DEGREES / PI;
    let len_q = 1.0 * len_query as f64;
    let len_m = 1.0 * len_match as f64;
    let (len_large, len_small) = if len_q > len_m {
        (len_q, len_m)
    } else {
        (len_m, len_q)
    };
    if s_high_pair_either_seq(p_query_in, len_query, p_match_in, len_match) {
        EMatrixAdjustRule::UserSpecifiedRelEntropy
    } else if d_m_q > QUERY_MATCH_DISTANCE_THRESHOLD
        && len_large / len_small > LENGTH_RATIO_THRESHOLD
        && angle > ANGLE_DEGREE_THRESHOLD
    {
        EMatrixAdjustRule::CompoScaleOldMatrix
    } else {
        EMatrixAdjustRule::UserSpecifiedRelEntropy
    }
}

/// Port of Blast_ChooseMatrixAdjustRule (compo_mode_condition.c), dispatching through
/// Cond_func: s_NeverAdjustMatrix, s_JustScaleOldMatrix,
/// s_TestToApplyREAdjustmentConditional, s_TestToApplyREAdjustmentUnconditional.
pub fn blast_choose_matrix_adjust_rule(
    length1: i32,
    length2: i32,
    prob_array1: &[f64],
    prob_array2: &[f64],
    matrix_name: &str,
    composition_adjust_mode: ECompoAdjustModes,
) -> EMatrixAdjustRule {
    match composition_adjust_mode {
        ECompoAdjustModes::NoCompositionBasedStats => EMatrixAdjustRule::DontAdjustMatrix,
        ECompoAdjustModes::CompositionBasedStats => EMatrixAdjustRule::CompoScaleOldMatrix,
        ECompoAdjustModes::CompositionMatrixAdjust => s_test_to_apply_re_adjustment_conditional(
            length1,
            length2,
            prob_array1,
            prob_array2,
            matrix_name,
        ),
        ECompoAdjustModes::CompoForceFullMatrixAdjust => EMatrixAdjustRule::UserSpecifiedRelEntropy,
    }
}
