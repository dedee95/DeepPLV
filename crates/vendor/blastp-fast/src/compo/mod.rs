//! Port of NCBI BLAST+ 2.9.0 `algo/blast/composition_adjustment` (composition-based
//! statistics and compositional score-matrix adjustment, Smith-Waterman, the heap of
//! redone matches and the generic redo-alignment framework used by `blast_kappa.c`).
//!
//! Matrices with a fixed row width are passed as slices of rows (`&[[T; N]]`) so that a
//! `[[i32; 28]; 28]` and a `Vec<[i32; 28]>` (position-based, one row per query position)
//! can both be used. Floating-point evaluation order follows the C sources exactly.

#![allow(
    clippy::needless_range_loop,
    clippy::manual_range_contains,
    clippy::excessive_precision,
    clippy::manual_memcpy,
    clippy::neg_cmp_op_on_partial_ord
)]

pub mod compo_heap;
pub mod compo_mode_condition;
pub mod composition_adjustment;
pub mod matrix_freq_ratios;
pub mod matrix_frequency_data;
pub mod nlm_linear_algebra;
pub mod optimize_target_freq;
pub mod redo_alignment;
pub mod smith_waterman;
pub mod unified_pvalues;

pub use compo_heap::BlastCompoHeap;
pub use compo_mode_condition::blast_choose_matrix_adjust_rule;
pub use composition_adjustment::*;
pub use matrix_freq_ratios::{psi_matrix_frequency_ratios_new, SFreqRatios};
pub use matrix_frequency_data::{
    blast_frequency_data_is_available, blast_get_joint_probs_for_matrix,
    blast_get_matrix_background_freq,
};
pub use optimize_target_freq::blast_optimize_target_frequencies;
pub use redo_alignment::*;
pub use smith_waterman::{
    blast_smith_waterman_find_start, blast_smith_waterman_score_only, BlastForbiddenRanges,
};
pub use unified_pvalues::{blast_composition_pvalue, blast_overall_p_value, COMPO_MIN_LAMBDA};

/// COMPO_SCORE_MIN (= INT2_MIN): minimum score in a matrix.
pub const COMPO_SCORE_MIN: i32 = -32768;
/// COMPO_NUM_TRUE_AA: number of standard amino acids.
pub const COMPO_NUM_TRUE_AA: usize = 20;
/// COMPO_LARGEST_ALPHABET: the largest supported alphabet (NCBIstdaa, 28 letters).
pub const COMPO_LARGEST_ALPHABET: usize = 28;

/// Integer score matrix row (NCBIstdaa columns).
pub type ScoreRow = [i32; COMPO_LARGEST_ALPHABET];
/// Floating-point matrix row (NCBIstdaa columns).
pub type FreqRow = [f64; COMPO_LARGEST_ALPHABET];

/// Selected NCBIstdaa codes (enum in composition_adjustment.h).
pub const E_GAP_CHAR: usize = 0;
pub const E_BCHAR: usize = 2;
pub const E_CCHAR: usize = 3;
pub const E_DCHAR: usize = 4;
pub const E_ECHAR: usize = 5;
pub const E_ICHAR: usize = 9;
pub const E_LCHAR: usize = 11;
pub const E_NCHAR: usize = 13;
pub const E_QCHAR: usize = 15;
pub const E_XCHAR: usize = 21;
pub const E_ZCHAR: usize = 23;
pub const E_SELENOCYSTEINE: usize = 24;
pub const E_STOP_CHAR: usize = 25;
pub const E_OCHAR: usize = 26;
pub const E_JCHAR: usize = 27;

/// ECompoAdjustModes (composition_constants.h).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(i32)]
pub enum ECompoAdjustModes {
    NoCompositionBasedStats = 0,
    CompositionBasedStats = 1,
    CompositionMatrixAdjust = 2,
    CompoForceFullMatrixAdjust = 3,
}

impl ECompoAdjustModes {
    /// Map `-comp_based_stats` / `compositionBasedStats` to the enum; panics on other values.
    pub fn from_i32(v: i32) -> ECompoAdjustModes {
        match v {
            0 => ECompoAdjustModes::NoCompositionBasedStats,
            1 => ECompoAdjustModes::CompositionBasedStats,
            2 => ECompoAdjustModes::CompositionMatrixAdjust,
            3 => ECompoAdjustModes::CompoForceFullMatrixAdjust,
            _ => panic!("invalid ECompoAdjustModes value {v}"),
        }
    }
}

/// EMatrixAdjustRule (composition_constants.h).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(i32)]
pub enum EMatrixAdjustRule {
    DontAdjustMatrix = -1,
    CompoScaleOldMatrix = 0,
    UnconstrainedRelEntropy = 1,
    RelEntropyOldMatrixNewContext = 2,
    RelEntropyOldMatrixOldContext = 3,
    UserSpecifiedRelEntropy = 4,
}
