//! Composition-based statistics traceback: port of blast_kappa.c (Blast_RedoAlignmentCore_MT
//! and its callbacks) for blastp with comp_based_stats 1/2/3 and `-use_sw_tback`.
//!
//! Parallelism contract: `redo_subject` is the per-match body of Blast_RedoAlignmentCore_MT up
//! to the heap insertion; `merge_batch` replays BlastCompo_EarlyTermination /
//! BlastCompo_HeapInsert in stream order. The only state NCBI carries from one match to the
//! next is the working score matrix (`sbp->matrix->data`, overwritten by Blast_AdjustScores);
//! `RedoResult::used_stale_matrix` flags the matches whose alignments were computed with a
//! matrix left over from an earlier match, which a parallel caller must redo sequentially.
//! The Smith-Waterman variant reads the heap while aligning and is therefore sequential.

mod freq_ratios;
pub mod seg;
mod seg_lnfact;

use crate::compo::{
    blast_compo_early_termination, blast_frequency_data_is_available, blast_int4_matrix_from_freq,
    blast_overall_p_value, blast_read_aa_composition, blast_redo_one_match,
    blast_redo_one_match_smith_waterman, BlastCompoAlignment, BlastCompoGappingParams, BlastCompoHeap,
    BlastCompoMatchingSequence, BlastCompoQueryInfo, BlastCompoSequenceRange, BlastCompositionWorkspace,
    BlastForbiddenRanges, BlastMatrixInfo, BlastRedoAlignParams, ECompoAdjustModes, EMatrixAdjustRule,
    RedoAlignCallbacks, ScoreRow,
};
use crate::gapalign::{GapAligner, PrelimEditBlock};
use crate::setup::QuerySetup;
use crate::stat::{GumbelBlk, KarlinBlk, NCBIMATH_LN2};
use crate::traceback::deps as prim;
use crate::traceback::{GapParams, ScoreMatrix, SubjectSeqs};
use crate::types::{EditScript, Hsp, HspList, SearchOptions, Seg};

/// SCALING_FACTOR (blast_kappa.c).
const SCALING_FACTOR: i32 = 32;
/// NEAR_IDENTICAL_BITS_PER_POSITION (blast_kappa.c).
const NEAR_IDENTICAL_BITS_PER_POSITION: f64 = 1.74;
/// PSI_INCLUSION_ETHRESH (blast_options.h): the compo heap's `ecutoff`.
const PSI_INCLUSION_ETHRESH: f64 = 0.002;
/// BLASTAA_SIZE.
const BLASTAA_SIZE: usize = 28;
/// BLAST_KARLIN_LAMBDA_ACCURACY_DEFAULT (blast_stat.c).
const LAMBDA_ACCURACY: f64 = 1.0e-5;
/// BLAST_KARLIN_LAMBDA_ITER_DEFAULT (blast_stat.c).
const LAMBDA_ITER: i32 = 17;
/// Marker written into the working matrix before a match; a matrix that still holds it when
/// an alignment is computed was not rewritten by Blast_AdjustScores during this match.
const STALE_MARK: i32 = i32::MIN + 0x2E3A;

/// One query of a concatenated-query batch (NCBI runs Blast_RedoAlignmentCore_MT over all
/// queries of a batch at once; early termination looks at every query's heap).
#[derive(Clone, Copy)]
pub struct KappaQuery<'a> {
    pub setup: &'a QuerySetup,
    pub opts: &'a SearchOptions,
    /// Query residues (NCBIstdaa, no sentinels).
    pub query: &'a [u8],
}

/// Port of BLAST_Nint (ncbi_math.c).
#[inline]
fn blast_nint(x: f64) -> i32 {
    let y = x + if x >= 0.0 { 0.5 } else { -0.5 };
    y as i64 as i32
}

/// Per-query state precomputed once (s_RecordInitialSearch + s_RescaleSearch, s_GetQueryInfo,
/// s_GetAlignParams).
pub struct KappaCtx {
    pub(crate) mode: ECompoAdjustModes,
    pub(crate) smith_waterman: bool,
    matrix_name: String,
    /// localScalingFactor.
    scale: f64,
    /// `sbp->kbp_gap[0]` after s_RescaleSearch (Lambda / scale, logK = log K).
    kbp: KarlinBlk,
    gbp: Option<GumbelBlk>,
    /// Scaled `scoringParams->gap_open` / `gap_extend`.
    gap_open: i32,
    gap_extend: i32,
    params: BlastRedoAlignParams,
    query_info: BlastCompoQueryInfo,
    /// Unscaled `sbp->matrix->data` on entry.
    orig_matrix: ScoreMatrix,
    query_length: i32,
    length_adjustment: i32,
    eff_searchsp: i64,
    expect: f64,
}

impl KappaCtx {
    pub fn new(q: &KappaQuery) -> Result<KappaCtx, String> {
        let setup = q.setup;
        let matrix_name = setup.matrix.name.clone();
        let mode = ECompoAdjustModes::from_i32(setup.comp_based_stats as i32);
        if setup.do_sum_stats {
            return Err("Blast_RedoAlignmentCore: sum statistics are not supported for blastp".into());
        }
        if crate::traceback::per_subject_db(setup) {
            return Err("Blast_RedoAlignmentCore: per-subject (bl2seq) searches are not supported".into());
        }
        if matrix_name == "BLOSUM62_20" && mode == ECompoAdjustModes::NoCompositionBasedStats {
            return Err("Blast_RedoAlignmentCore: BLOSUM62_20 requires composition-based statistics".into());
        }
        if (mode as i32) > 1 && !blast_frequency_data_is_available(&matrix_name) {
            return Err(format!("Blast_RedoAlignmentCore: no frequency data for matrix {matrix_name}"));
        }
        let scale = if mode != ECompoAdjustModes::NoCompositionBasedStats {
            if matrix_name == "BLOSUM62_20" {
                (SCALING_FACTOR / 10) as f64
            } else {
                SCALING_FACTOR as f64
            }
        } else {
            1.0
        };
        let mut kbp = setup.kbp_gap.ok_or("Blast_RedoAlignmentCore: missing gapped Karlin block")?;
        kbp.lambda /= scale;
        kbp.log_k = kbp.k.ln();
        let gap_open = blast_nint(setup.gap_open as f64 * scale);
        let gap_extend = blast_nint(setup.gap_extend as f64 * scale);

        let query_info = BlastCompoQueryInfo {
            origin: 0,
            seq: q.query.to_vec(),
            composition: blast_read_aa_composition(BLASTAA_SIZE, q.query),
            eff_search_space: setup.eff_searchsp as f64,
            words: create_word_array(q.query),
        };

        let near_identical_cutoff = if setup.is_valid {
            (NEAR_IDENTICAL_BITS_PER_POSITION * NCBIMATH_LN2) / kbp.lambda
        } else {
            0.0
        };
        let mut matrix_info = BlastMatrixInfo::new(BLASTAA_SIZE, BLASTAA_SIZE, false);
        matrix_info_init(&mut matrix_info, setup, scale, &matrix_name)?;
        let x_dropoff =
            (q.opts.xdrop_gap_final * NCBIMATH_LN2 / kbp.lambda).max(setup.gap_x_dropoff_final as f64) as i32;
        let gapping = BlastCompoGappingParams { gap_open, gap_extend, decline_align: 0, x_dropoff };
        let params = BlastRedoAlignParams::new(
            matrix_info,
            gapping,
            mode,
            false,
            false,
            false,
            setup.query_length,
            1,
            setup.expect,
            false,
            near_identical_cutoff,
        );
        Ok(KappaCtx {
            mode,
            smith_waterman: q.opts.use_sw_tback,
            matrix_name,
            scale,
            kbp,
            gbp: setup.gbp,
            gap_open,
            gap_extend,
            params,
            query_info,
            orig_matrix: setup.matrix.s,
            query_length: setup.query_length,
            length_adjustment: setup.length_adjustment,
            eff_searchsp: setup.eff_searchsp,
            expect: setup.expect,
        })
    }
}

/// Thread-local working state of Blast_RedoAlignmentCore_MT for one batch of queries
/// (matrix_tld, NRrecord_tld, gap_align_tld, forbidden ranges, query_info_tld).
pub struct KappaWork {
    matrix: Vec<ScoreRow>,
    nr_record: BlastCompositionWorkspace,
    aligner: GapAligner,
    forbidden: BlastForbiddenRanges,
    query_info: Vec<Vec<BlastCompoQueryInfo>>,
}

impl KappaWork {
    /// Fresh thread-local state for the batch `ctxs` (all built from the same options).
    pub fn new(ctxs: &[KappaCtx]) -> Result<KappaWork, String> {
        let first = ctxs.first().ok_or("KappaWork: empty query batch")?;
        let mut nr_record = BlastCompositionWorkspace::new();
        if (first.mode as i32) > 1 {
            nr_record.init(&first.matrix_name)?;
        }
        let max_length = ctxs.iter().map(|c| c.query_length).max().unwrap_or(0);
        Ok(KappaWork {
            matrix: first.orig_matrix.to_vec(),
            nr_record,
            aligner: GapAligner::new(),
            forbidden: BlastForbiddenRanges::new(max_length),
            query_info: ctxs.iter().map(|c| vec![c.query_info.clone()]).collect(),
        })
    }

    /// The working matrix (`sbp->matrix->data`) carried into the next match.
    pub fn matrix(&self) -> &[ScoreRow] {
        &self.matrix
    }

    /// Sets the working matrix carried into the next match.
    pub fn set_matrix(&mut self, m: &[ScoreRow]) {
        self.matrix.copy_from_slice(m);
    }
}

/// Port of s_MatrixInfoInit (non position-based).
fn matrix_info_init(info: &mut BlastMatrixInfo, setup: &QuerySetup, scale: f64, matrix_name: &str) -> Result<(), String> {
    info.matrix_name = matrix_name.to_string();
    info.ungapped_lambda = setup.kbp_ideal.lambda / scale;
    let (ratios, _) = freq_ratios::matrix_freq_ratios(matrix_name)
        .ok_or_else(|| format!("s_GetStartFreqRatios: unknown matrix {matrix_name}"))?;
    for (i, row) in ratios.iter().enumerate().take(BLASTAA_SIZE) {
        info.start_freq_ratios[i].copy_from_slice(row);
    }
    let cols = info.cols;
    let lambda = info.ungapped_lambda;
    let freqs = info.start_freq_ratios.clone();
    blast_int4_matrix_from_freq(&mut info.start_matrix, cols, &freqs, lambda);
    Ok(())
}

/// Port of s_GetHash (blast_kappa.c).
#[inline]
fn get_hash(data: &[u8], word_size: usize) -> u64 {
    let mut hash: u64 = 0;
    for &d in &data[..word_size] {
        hash <<= 5;
        hash = hash.wrapping_add(d as u64);
    }
    hash
}

const WORD_MASK: u64 = 0xFF_FFFF_FFFF;

/// Port of s_CreateWordArray (blast_kappa.c); empty (NULL) when the sequence is shorter
/// than 8. The last entry is left 0, as in NCBI.
fn create_word_array(seq: &[u8]) -> Vec<u64> {
    let word_size = 8usize;
    if seq.len() < word_size {
        return Vec::new();
    }
    let mut h = vec![0u64; seq.len() - word_size + 1];
    h[0] = get_hash(seq, word_size);
    for i in 1..seq.len() - word_size {
        h[i] = ((h[i - 1] << 5) & WORD_MASK).wrapping_add(seq[i + word_size - 1] as u64);
    }
    h
}

/// Port of s_ExtendRight (blast_kappa.c). Returns (num_identical, query_ext_len,
/// subject_ext_len).
fn extend_right(q: &[u8], s: &[u8], max_shift: i32) -> (i32, i32, i32) {
    let query_len = q.len() as i32;
    let subject_len = s.len() as i32;
    let qa = |i: i32| q[i as usize];
    let sa = |i: i32| s[i as usize];
    let mut num_identical = 0;
    let (mut q_pos, mut s_pos) = (0i32, 0i32);
    while q_pos < query_len && s_pos < subject_len {
        let mut matched = false;
        while q_pos < query_len && s_pos < subject_len && qa(q_pos) == sa(s_pos) {
            num_identical += 1;
            q_pos += 1;
            s_pos += 1;
        }
        let mut n = 1;
        while n < max_shift && q_pos + n + 1 < query_len && s_pos + n + 1 < subject_len && !matched {
            if qa(q_pos + n) == sa(s_pos + n) && qa(q_pos + n + 1) == sa(s_pos + n + 1) {
                q_pos += n + 2;
                s_pos += n + 2;
                num_identical += 2;
                matched = true;
            }
            if !matched && qa(q_pos + n) == sa(s_pos) && qa(q_pos + n + 1) == sa(s_pos + 1) {
                q_pos += n + 2;
                s_pos += 2;
                num_identical += 2;
                matched = true;
            }
            if !matched && qa(q_pos) == sa(s_pos + n) && qa(q_pos + 1) == sa(s_pos + n + 1) {
                q_pos += 2;
                s_pos += n + 2;
                num_identical += 2;
                matched = true;
            }
            n += 1;
        }
        if !matched {
            break;
        }
    }
    (num_identical, q_pos, s_pos)
}

/// Port of s_ExtendLeft (blast_kappa.c). Returns (num_identical, query_ext_len,
/// subject_ext_len).
fn extend_left(q: &[u8], s: &[u8], max_shift: i32) -> (i32, i32, i32) {
    let query_len = q.len() as i32;
    let subject_len = s.len() as i32;
    let qa = |i: i32| q[i as usize];
    let sa = |i: i32| s[i as usize];
    let mut q_pos = query_len - 1;
    let mut s_pos = subject_len - 1;
    let mut num_identical = 0;
    while q_pos >= 0 && s_pos >= 0 {
        let mut matched = false;
        while q_pos > 0 && s_pos > 0 && qa(q_pos) == sa(s_pos) {
            num_identical += 1;
            q_pos -= 1;
            s_pos -= 1;
        }
        let mut n = 1;
        while n < max_shift && q_pos - n - 1 > 0 && s_pos - n - 1 > 0 && !matched {
            if qa(q_pos - n) == sa(s_pos - n) && qa(q_pos - n - 1) == sa(s_pos - n - 1) {
                q_pos -= n + 2;
                s_pos -= n + 2;
                num_identical += 2;
                matched = true;
            }
            if !matched && qa(q_pos - n) == sa(s_pos) && qa(q_pos - n - 1) == sa(s_pos - 1) {
                q_pos -= n + 2;
                s_pos -= 2;
                num_identical += 2;
                matched = true;
            }
            if !matched && qa(q_pos) == sa(s_pos - n) && qa(q_pos - 1) == sa(s_pos - n - 1) {
                q_pos -= 2;
                s_pos -= n + 2;
                num_identical += 2;
                matched = true;
            }
            n += 1;
        }
        if !matched {
            break;
        }
    }
    (num_identical, query_len - q_pos - 1, subject_len - s_pos - 1)
}

/// Port of s_FindNumIdentical (blast_kappa.c). `query_hashes[i]` is the hash of the word at
/// `query_seq[i]` (None models a NULL array).
fn find_num_identical(query_seq: &[u8], query_hashes: Option<&[u64]>, subject_seq: &[u8], max_shift: i32) -> i32 {
    let word_size = 8i32;
    let query_len = query_seq.len() as i32;
    let subject_len = subject_seq.len() as i32;
    let query_hashes = match query_hashes {
        Some(h) if query_len >= word_size && subject_len >= word_size => h,
        _ => return 0,
    };
    let mut hash: u64 = 0;
    let mut query_from = 0i32;
    let mut subject_from = 0i32;
    let mut num_identical = 0;
    let mut matched = false;
    let mut s_pos = 0i32;
    while s_pos < subject_len - word_size {
        if s_pos == 0 || matched {
            hash = get_hash(&subject_seq[s_pos as usize..], word_size as usize);
        } else {
            hash <<= 5;
            hash &= WORD_MASK;
            hash = hash.wrapping_add(subject_seq[(s_pos + word_size - 1) as usize] as u64);
        }
        let mut q_pos = query_from;
        while q_pos < query_len - word_size {
            if query_hashes[q_pos as usize] == hash {
                break;
            }
            q_pos += 1;
        }
        if q_pos < query_len - word_size {
            let query_start = q_pos;
            let subject_start = s_pos;
            matched = true;
            num_identical += word_size;
            num_identical += extend_left(
                &query_seq[query_from as usize..query_start as usize],
                &subject_seq[subject_from as usize..subject_start as usize],
                max_shift,
            )
            .0;
            let (n_right, query_right_len, subject_right_len) = extend_right(
                &query_seq[(query_start + word_size) as usize..],
                &subject_seq[(subject_start + word_size) as usize..],
                max_shift,
            );
            num_identical += n_right;
            query_from = query_start + word_size + query_right_len;
            subject_from = subject_start + word_size + subject_right_len;
            s_pos = subject_from - 1;
        } else {
            matched = false;
        }
        s_pos += 1;
    }
    num_identical
}

/// Port of s_TestNearIdentical (blast_kappa.c) with seqOffset 0. `query_data` is the query
/// window starting at `query_offset`; `query_words` is indexed like NCBI indexes it.
fn test_near_identical<C>(
    seq_data: &[u8],
    query_data: &[u8],
    query_offset: i32,
    query_words: &[u64],
    align: &BlastCompoAlignment<C>,
) -> bool {
    const MIN_FRACTION_NEAR_IDENTICAL: f64 = 0.96;
    let q_start = align.query_start - query_offset;
    let q_end = align.query_end - query_offset - 1;
    let s_start = align.match_start;
    let s_end = align.match_end - 1;
    let max_shift = 8;
    let query_len = q_end - q_start + 1;
    let subject_len = s_end - s_start + 1;
    let align_len = query_len.min(subject_len);
    let near = |num_identical: i32| num_identical as f64 / align_len as f64 > MIN_FRACTION_NEAR_IDENTICAL;

    let qd = &query_data[q_start as usize..(q_start + query_len) as usize];
    let sd = &seq_data[s_start as usize..(s_start + subject_len) as usize];
    let (mut num_identical, query_right_len, subject_right_len) = extend_right(qd, sd, max_shift);
    if query_right_len >= query_len || subject_right_len >= subject_len {
        return near(num_identical);
    }
    let (n_left, query_left_len, subject_left_len) =
        extend_left(&qd[query_right_len as usize..], &sd[subject_right_len as usize..], max_shift);
    num_identical += n_left;
    if query_left_len + query_right_len >= query_len || subject_left_len + subject_right_len >= subject_len {
        return near(num_identical);
    }
    let words = if query_words.is_empty() {
        None
    } else {
        // NCBI forms `query_words + qStart + query_right_len` even when that points past the
        // word array; it is then never read (the middle part is shorter than a word).
        Some(query_words.get((q_start + query_right_len) as usize..).unwrap_or(&[]))
    };
    num_identical += find_num_identical(
        &qd[query_right_len as usize..(query_len - query_left_len) as usize],
        words,
        &sd[subject_right_len as usize..(subject_len - subject_left_len) as usize],
        max_shift,
    );
    near(num_identical)
}

/// Port of NlmKarlinLambdaNR (blast_stat.c). `probs[k]` is the probability of score
/// `k + low`.
#[allow(clippy::too_many_arguments)]
fn nlm_karlin_lambda_nr(probs: &[f64], d: i32, low: i32, high: i32, lambda0: f64, tolx: f64, itmax: i32, max_newton: i32) -> f64 {
    assert!(d > 0);
    let p = |score: i32| probs[(score - low) as usize];
    let (mut a, mut b) = (0.0f64, 1.0f64);
    let mut f = 4.0f64;
    let mut is_newton = false;
    let x0 = (-lambda0).exp();
    let mut x = if 0.0 < x0 && x0 < 1.0 { x0 } else { 0.5 };
    let mut k = 0;
    while k < itmax {
        let fold = f;
        let was_newton = is_newton;
        is_newton = false;
        let mut g = 0.0;
        f = p(low);
        let mut i = low + d;
        while i < 0 {
            g = x * g + f;
            f = f * x + p(i);
            i += d;
        }
        g = x * g + f;
        f = f * x + p(0) - 1.0;
        i = d;
        while i <= high {
            g = x * g + f;
            f = f * x + p(i);
            i += d;
        }
        if f > 0.0 {
            a = x;
        } else if f < 0.0 {
            b = x;
        } else {
            break;
        }
        if b - a < 2.0 * a * (1.0 - b) * tolx {
            x = (a + b) / 2.0;
            break;
        }
        if k >= max_newton || (was_newton && f.abs() > 0.9 * fold.abs()) || g >= 0.0 {
            x = (a + b) / 2.0;
        } else {
            let step = -f / g;
            let y = x + step;
            if y <= a || y >= b {
                x = (a + b) / 2.0;
            } else {
                is_newton = true;
                x = y;
                if step.abs() < tolx * x * (1.0 - x) {
                    break;
                }
            }
        }
        k += 1;
    }
    -x.ln() / d as f64
}

/// Port of BLAST_Gcd (ncbi_math.c).
fn blast_gcd(mut a: i32, mut b: i32) -> i32 {
    b = b.abs();
    if b > a {
        std::mem::swap(&mut a, &mut b);
    }
    while b != 0 {
        let c = a % b;
        a = b;
        b = c;
    }
    a
}

/// Port of s_CalcLambda (blast_kappa.c) + Blast_KarlinLambdaNR (blast_stat.c).
fn calc_lambda(probs: &[f64], min_score: i32, max_score: i32, lambda0: f64) -> f64 {
    let score_range = max_score - min_score + 1;
    let mut avg = 0.0;
    for i in 0..score_range {
        avg += (min_score + i) as f64 * probs[i as usize];
    }
    let low = min_score;
    let high = max_score;
    if avg >= 0.0 {
        return -1.0;
    }
    if low >= 0 || high <= 0 || low < i16::MIN as i32 || high > i16::MAX as i32 {
        return -1.0;
    }
    let mut d = -low;
    let mut i = 1;
    while i <= high - low && d > 1 {
        if probs[i as usize] != 0.0 {
            d = blast_gcd(d, i);
        }
        i += 1;
    }
    nlm_karlin_lambda_nr(probs, d, low, high, lambda0, LAMBDA_ACCURACY, 20, 20 + LAMBDA_ITER)
}

/// BlastCompo_SequenceData: a buffer and the window of it handed to the alignment code.
pub struct SeqData {
    buf: Vec<u8>,
    begin: usize,
    len: usize,
}

impl AsRef<[u8]> for SeqData {
    fn as_ref(&self) -> &[u8] {
        &self.buf[self.begin..self.begin + self.len]
    }
}

/// Starting point of the preliminary HSP an incoming alignment came from.
#[derive(Clone, Copy, Debug)]
pub struct InHsp {
    q_gapped_start: i32,
    s_gapped_start: i32,
}

/// The blast_kappa.c callbacks (redo_align_callbacks) bound to one subject.
struct KappaCallbacks<'a> {
    subject: &'a [u8],
    aligner: &'a mut GapAligner,
    gap_open: i32,
    gap_extend: i32,
    /// The working matrix as it was on entry to this match.
    prior: Vec<ScoreRow>,
    stale: bool,
}

fn is_stale_mark(m: &[ScoreRow]) -> bool {
    m.iter().all(|r| r.iter().all(|&x| x == STALE_MARK))
}

fn as_matrix(m: &[ScoreRow]) -> &ScoreMatrix {
    <&ScoreMatrix>::try_from(&m[..BLASTAA_SIZE]).expect("28-row score matrix")
}

impl<'a> KappaCallbacks<'a> {
    /// Whether `matrix` was not rewritten in this match, so NCBI aligns with the prior one.
    fn effective(&mut self, matrix: &[ScoreRow]) -> bool {
        let stale = is_stale_mark(matrix);
        self.stale |= stale;
        stale
    }
}

impl<'a> RedoAlignCallbacks for KappaCallbacks<'a> {
    type InCtx = InHsp;
    type OutCtx = Option<EditScript>;
    type Seq = SeqData;

    fn calc_lambda(&self, probs: &[f64], min_score: i32, max_score: i32, lambda0: f64) -> f64 {
        calc_lambda(probs, min_score, max_score, lambda0)
    }

    /// Port of s_SequenceGetRange + s_SequenceGetProteinRange.
    fn get_range(
        &mut self,
        _sequence: &BlastCompoMatchingSequence,
        s_range: &BlastCompoSequenceRange,
        orig_query: &[u8],
        q_range: &BlastCompoSequenceRange,
        query_words: &[u64],
        align: &BlastCompoAlignment<InHsp>,
        should_test_identical: bool,
        compo_adjust_mode: ECompoAdjustModes,
        _is_smith_waterman: bool,
        subject_maybe_biased: Option<&mut bool>,
    ) -> Result<(SeqData, SeqData), i32> {
        let qlen = (q_range.end - q_range.begin) as usize;
        let qbuf: Vec<u8> = orig_query[q_range.begin as usize..q_range.begin as usize + qlen]
            .iter()
            .map(|&c| if c != 24 { c } else { 3 })
            .collect();
        let mut sbuf = self.subject.to_vec();
        if compo_adjust_mode != ECompoAdjustModes::NoCompositionBasedStats {
            let maybe = subject_maybe_biased.as_ref().is_none_or(|b| **b);
            if maybe
                && (!should_test_identical || !test_near_identical(&sbuf, &qbuf, q_range.begin, query_words, align))
            {
                let biased = seg::seg_mask_subject(&mut sbuf);
                if let Some(b) = subject_maybe_biased {
                    *b = biased;
                }
            }
        }
        let subject = SeqData { buf: sbuf, begin: s_range.begin as usize, len: (s_range.end - s_range.begin) as usize };
        let query = SeqData { buf: qbuf, begin: 0, len: qlen };
        Ok((subject, query))
    }

    /// Port of s_RedoOneAlignment + s_NewAlignmentFromGapAlign.
    fn redo_one_alignment(
        &mut self,
        in_align: &BlastCompoAlignment<InHsp>,
        matrix_adjust_rule: EMatrixAdjustRule,
        query_data: &SeqData,
        query_range: &BlastCompoSequenceRange,
        _ccat_query_length: i32,
        subject_data: &SeqData,
        subject_range: &BlastCompoSequenceRange,
        _full_subject_length: i32,
        gapping_params: &BlastCompoGappingParams,
        matrix: &[ScoreRow],
    ) -> Option<BlastCompoAlignment<Option<EditScript>>> {
        let m = if self.effective(matrix) { as_matrix(&self.prior) } else { as_matrix(matrix) };
        let hsp = in_align.context;
        let q_start = hsp.q_gapped_start - query_range.begin;
        let s_start = hsp.s_gapped_start - subject_range.begin;
        let gp = GapParams { matrix: m, gap_open: self.gap_open, gap_extend: self.gap_extend, x_dropoff: gapping_params.x_dropoff };
        let ga = prim::gapped_alignment_with_traceback(self.aligner, &gp, query_data.as_ref(), subject_data.as_ref(), q_start, s_start);
        Some(BlastCompoAlignment {
            score: ga.score,
            matrix_adjust_rule,
            query_index: query_range.context,
            query_start: ga.query_start + query_range.begin,
            query_end: ga.query_stop + query_range.begin,
            match_start: ga.subject_start + subject_range.begin,
            match_end: ga.subject_stop + subject_range.begin,
            frame: subject_range.context,
            context: ga.edit_script,
        })
    }

    /// Port of s_NewAlignmentUsingXdrop + s_SWFindFinalEndsUsingXdrop.
    fn new_xdrop_align(
        &mut self,
        query_end: &mut i32,
        match_end: &mut i32,
        query_start: i32,
        match_start: i32,
        score: i32,
        query: &SeqData,
        query_range: &BlastCompoSequenceRange,
        _ccat_query_length: i32,
        subject: &SeqData,
        subject_range: &BlastCompoSequenceRange,
        _full_subject_length: i32,
        gapping_params: &BlastCompoGappingParams,
        matrix_adjust_rule: EMatrixAdjustRule,
        matrix: &[ScoreRow],
    ) -> Result<BlastCompoAlignment<Option<EditScript>>, i32> {
        let m = if self.effective(matrix) { as_matrix(&self.prior) } else { as_matrix(matrix) };
        let qa = &query.as_ref()[query_start as usize..(*query_end + 1) as usize];
        let sa = &subject.as_ref()[match_start as usize..(*match_end + 1) as usize];
        let rev = PrelimEditBlock::new();
        let mut fwd = PrelimEditBlock::new();
        let mut x_dropoff = gapping_params.x_dropoff;
        let mut doubling_count = 0;
        let (xdrop_score, q_ext, s_ext) = loop {
            let gp = GapParams { matrix: m, gap_open: self.gap_open, gap_extend: self.gap_extend, x_dropoff };
            let r = prim::align_ex_forward(self.aligner, &gp, qa, sa, &mut fwd);
            x_dropoff *= 2;
            doubling_count += 1;
            if r.0 < score && doubling_count < 3 {
                fwd.reset();
                continue;
            }
            break r;
        };
        *query_end = query_start + q_ext;
        *match_end = match_start + s_ext;
        match prim::prelim_edit_block_to_gap_edit_script(&rev, &fwd) {
            None => Err(-1),
            Some(es) => Ok(BlastCompoAlignment {
                score: xdrop_score,
                matrix_adjust_rule,
                query_index: query_range.context,
                query_start: query_start + query_range.begin,
                query_end: *query_end + query_range.begin,
                match_start: match_start + subject_range.begin,
                match_end: *match_end + subject_range.begin,
                frame: subject_range.context,
                context: Some(es),
            }),
        }
    }
}

/// Outcome of redoing one (query, subject) match whose best e-value passed `expect`.
#[derive(Clone, Debug)]
pub struct SubjectOutcome {
    pub hsp_list: HspList,
    pub best_evalue: f64,
    /// Best (scaled) score: the heap's tie-breaker.
    pub best_score: i32,
}

/// Result of `redo_subject`.
#[derive(Clone, Debug)]
pub struct RedoResult {
    /// None when nothing significant survived.
    pub outcome: Option<SubjectOutcome>,
    /// An alignment was computed with the matrix left by an earlier match.
    pub used_stale_matrix: bool,
    /// The working matrix this match left behind, when it rewrote it (Blast_AdjustScores);
    /// None when the matrix carried into the match stays in place for the next one.
    pub final_matrix: Option<Vec<ScoreRow>>,
}

/// Port of s_ResultHspToDistinctAlign (one query context).
fn result_hsp_to_distinct_align(hsps: &[Hsp], scale: f64) -> Vec<BlastCompoAlignment<InHsp>> {
    hsps.iter()
        .map(|h| BlastCompoAlignment {
            score: (h.score as f64 * scale) as i32,
            matrix_adjust_rule: EMatrixAdjustRule::DontAdjustMatrix,
            query_index: 0,
            query_start: h.query.offset,
            query_end: h.query.end,
            match_start: h.subject.offset,
            match_end: h.subject.end,
            frame: 0,
            context: InHsp { q_gapped_start: h.query.gapped_start, s_gapped_start: h.subject.gapped_start },
        })
        .collect()
}

/// Port of s_HSPListFromDistinctAlignments.
fn hsp_list_from_distinct_alignments(aligns: Vec<BlastCompoAlignment<Option<EditScript>>>, prelim: &HspList) -> HspList {
    let context = prelim.hsps.first().map_or(0, |h| h.context);
    let mut l = HspList { oid: prelim.oid, query_index: prelim.query_index, ..Default::default() };
    for a in aligns {
        let method = match a.matrix_adjust_rule {
            EMatrixAdjustRule::DontAdjustMatrix => 0,
            EMatrixAdjustRule::CompoScaleOldMatrix => 1,
            _ => 2,
        };
        l.hsps.push(Hsp {
            score: a.score,
            num_ident: 0,
            bit_score: 0.0,
            evalue: 0.0,
            query: Seg { offset: a.query_start, end: a.query_end, gapped_start: 0 },
            subject: Seg { offset: a.match_start, end: a.match_end, gapped_start: 0 },
            context,
            gap_info: a.context,
            comp_adjustment_method: method,
            num_positives: 0,
        });
    }
    prim::hsp_list_sort_by_score(&mut l);
    l
}

/// Port of s_HitlistReapContained.
fn hitlist_reap_contained(hsps: &mut Vec<Hsp>) {
    let contained = |a: i32, b: i32, c: i32, d: i32, e: i32, f: i32| (a <= c && b >= c) && (d <= f && e >= f);
    let n = hsps.len();
    if n <= 64 {
        let mut alive = vec![true; n];
        for iread in 1..n {
            for iback in 0..iread {
                if !alive[iread] {
                    break;
                }
                if !alive[iback] {
                    continue;
                }
                let (h2, h1) = (&hsps[iback], &hsps[iread]);
                if contained(h2.query.offset, h2.query.end, h1.query.offset, h2.subject.offset, h2.subject.end, h1.subject.offset)
                    && contained(h2.query.offset, h2.query.end, h1.query.end, h2.subject.offset, h2.subject.end, h1.subject.end)
                    && h1.score <= h2.score
                {
                    alive[iread] = false;
                }
            }
        }
        let mut k = 0;
        hsps.retain(|_| {
            k += 1;
            alive[k - 1]
        });
        return;
    }
    // 128-aa query bin index over alive HSPs: any HSP containing `h1` covers bin `h1.query.offset >> 7`.
    let mut alive = vec![false; n];
    let mut boxes: Vec<(i32, i32, i32, i32, i32)> = Vec::with_capacity(n);
    let mut bins: Vec<Vec<u32>> = Vec::new();
    for (iread, h1) in hsps.iter().enumerate() {
        let b = (h1.query.offset.max(0) as usize) >> 7;
        let mut dead = false;
        if let Some(bucket) = bins.get(b) {
            let (q1o, q1e, s1o, s1e, sc1) =
                (h1.query.offset, h1.query.end, h1.subject.offset, h1.subject.end, h1.score);
            for &bi in bucket {
                let (q2o, q2e, s2o, s2e, sc2) = boxes[bi as usize];
                if sc1 <= sc2 && q2o <= q1o && q1e <= q2e && s2o <= s1o && s1e <= s2e {
                    dead = true;
                    break;
                }
            }
        }
        if !dead {
            alive[iread] = true;
            let idx = boxes.len() as u32;
            boxes.push((h1.query.offset, h1.query.end, h1.subject.offset, h1.subject.end, h1.score));
            let b0 = (h1.query.offset.max(0) as usize) >> 7;
            let b1 = (h1.query.end.max(0) as usize) >> 7;
            if b1 >= bins.len() {
                bins.resize(b1 + 1, Vec::new());
            }
            for bin in &mut bins[b0..=b1] {
                bin.push(idx);
            }
        }
    }
    let mut k = 0;
    hsps.retain(|_| {
        k += 1;
        alive[k - 1]
    });
}

/// Port of s_AdjustEvaluesForComposition.
fn adjust_evalues_for_composition(l: &mut HspList, comp_p_value: f64, subject_length: i32, ctx: &KappaCtx) {
    let mut best_evalue = f64::MAX;
    let query_eff = ((ctx.query_length - ctx.length_adjustment) as f64).max(1.0);
    let subject_eff = ((subject_length - ctx.length_adjustment) as f64).max(1.0);
    let dblen_eff = ctx.eff_searchsp as f64 / query_eff;
    let db_to_sequence_scale = subject_eff / dblen_eff;
    for hsp in l.hsps.iter_mut() {
        hsp.evalue *= db_to_sequence_scale;
        let align_p_value = crate::stat::karlin_e_to_p(hsp.evalue);
        let combined = blast_overall_p_value(comp_p_value, align_p_value);
        hsp.evalue = crate::stat::karlin_p_to_e(combined);
        hsp.evalue /= db_to_sequence_scale;
        if hsp.evalue < best_evalue {
            best_evalue = hsp.evalue;
        }
    }
    l.best_evalue = best_evalue;
}

/// Writes the stale mark into the working matrix (composition-adjusting modes only) and
/// returns the matrix as it was on entry.
fn begin_match(ctx: &KappaCtx, work: &mut KappaWork) -> Vec<ScoreRow> {
    let prior = work.matrix.clone();
    if ctx.mode != ECompoAdjustModes::NoCompositionBasedStats {
        for r in work.matrix.iter_mut() {
            r.fill(STALE_MARK);
        }
    }
    prior
}

/// Restores the entry matrix when Blast_AdjustScores never rewrote it.
fn end_match(work: &mut KappaWork, prior: &[ScoreRow]) {
    if is_stale_mark(&work.matrix) {
        work.matrix.copy_from_slice(prior);
    }
}

/// The per-match body of Blast_RedoAlignmentCore_MT (non-SW) up to the heap insertion:
/// Blast_RedoOneMatch, s_HSPListFromDistinctAlignments, s_HitlistReapContained,
/// s_HitlistEvaluateAndPurge, s_HSPListNormalizeScores, s_ComputeNumIdentities.
/// `query_index` indexes the batch `work` was built for.
pub fn redo_subject(
    ctx: &KappaCtx,
    query_index: usize,
    work: &mut KappaWork,
    subject: &[u8],
    prelim: &HspList,
) -> Result<RedoResult, String> {
    assert!(!ctx.smith_waterman, "redo_subject: Smith-Waterman matches go through redo_alignment_batch");
    let incoming = result_hsp_to_distinct_align(&prelim.hsps, ctx.scale);
    let matching = BlastCompoMatchingSequence { length: subject.len() as i32, index: prelim.oid as i32 };
    let mut alignments: Vec<Vec<BlastCompoAlignment<Option<EditScript>>>> = vec![Vec::new()];
    let mut pvalue_for_this_pair = -1.0f64;
    let mut lambda_ratio = 0.0f64;
    let prior = begin_match(ctx, work);
    let mut cb = KappaCallbacks {
        subject,
        aligner: &mut work.aligner,
        gap_open: ctx.gap_open,
        gap_extend: ctx.gap_extend,
        prior,
        stale: false,
    };
    let status = blast_redo_one_match(
        &mut alignments,
        &ctx.params,
        &incoming,
        ctx.kbp.lambda,
        &matching,
        -1,
        &mut work.query_info[query_index],
        &mut work.matrix,
        BLASTAA_SIZE,
        &mut work.nr_record,
        &mut pvalue_for_this_pair,
        0,
        &mut lambda_ratio,
        &mut cb,
    );
    let (prior, used_stale_matrix) = (std::mem::take(&mut cb.prior), cb.stale);
    let final_matrix = if ctx.mode != ECompoAdjustModes::NoCompositionBasedStats && !is_stale_mark(&work.matrix) {
        Some(work.matrix.clone())
    } else {
        None
    };
    end_match(work, &prior);
    status.map_err(|s| format!("Blast_RedoOneMatch failed with status {s} (oid {})", prelim.oid))?;
    let aligns = std::mem::take(&mut alignments[0]);
    let outcome = finish_subject(ctx, query_index, work, subject, prelim, aligns, pvalue_for_this_pair);
    Ok(RedoResult { outcome, used_stale_matrix, final_matrix })
}

/// From the redone alignments of one match to the outcome (s_HSPListFromDistinctAlignments
/// .. s_ComputeNumIdentities).
fn finish_subject(
    ctx: &KappaCtx,
    query_index: usize,
    work: &KappaWork,
    subject: &[u8],
    prelim: &HspList,
    aligns: Vec<BlastCompoAlignment<Option<EditScript>>>,
    pvalue_for_this_pair: f64,
) -> Option<SubjectOutcome> {
    let mut hsp_list = hsp_list_from_distinct_alignments(aligns, prelim);
    if hsp_list.hsps.len() > 1 {
        hitlist_reap_contained(&mut hsp_list.hsps);
    }
    let subject_length = subject.len() as i32;
    let mut best_evalue = f64::MAX;
    let mut best_score = 0;
    prim::hsp_list_get_evalues(&mut hsp_list, ctx.query_length, subject_length, &ctx.kbp, ctx.gbp.as_ref(), ctx.eff_searchsp);
    if (0.0..=1.0).contains(&pvalue_for_this_pair) {
        adjust_evalues_for_composition(&mut hsp_list, pvalue_for_this_pair, subject_length, ctx);
    }
    prim::hsp_list_reap_by_evalue(&mut hsp_list, ctx.expect);
    if !hsp_list.hsps.is_empty() {
        best_evalue = hsp_list.best_evalue;
        best_score = hsp_list.hsps[0].score;
    }
    if best_evalue > ctx.expect || best_evalue.is_nan() {
        return None;
    }
    for hsp in hsp_list.hsps.iter_mut() {
        hsp.score = blast_nint(hsp.score as f64 / ctx.scale);
        hsp.bit_score = (hsp.score as f64 * ctx.kbp.lambda * ctx.scale - ctx.kbp.log_k) / NCBIMATH_LN2;
    }
    let m = as_matrix(&work.matrix);
    let query = &work.query_info[query_index][0].seq;
    for hsp in hsp_list.hsps.iter_mut() {
        prim::num_identities_and_positives(query, subject, hsp, m);
    }
    Some(SubjectOutcome { hsp_list, best_evalue, best_score })
}

/// The Smith-Waterman per-match body (Blast_RedoOneMatchSmithWaterman); reads the heaps of
/// significant matches.
fn redo_subject_sw(
    ctx: &KappaCtx,
    query_index: usize,
    work: &mut KappaWork,
    subject: &[u8],
    prelim: &HspList,
    heaps: &mut [BlastCompoHeap<HspList>],
) -> Result<Option<SubjectOutcome>, String> {
    let incoming = result_hsp_to_distinct_align(&prelim.hsps, ctx.scale);
    let matching = BlastCompoMatchingSequence { length: subject.len() as i32, index: prelim.oid as i32 };
    let mut alignments: Vec<Vec<BlastCompoAlignment<Option<EditScript>>>> = vec![Vec::new()];
    let mut pvalue_for_this_pair = -1.0f64;
    let mut lambda_ratio = 0.0f64;
    let prior = begin_match(ctx, work);
    let mut cb = KappaCallbacks {
        subject,
        aligner: &mut work.aligner,
        gap_open: ctx.gap_open,
        gap_extend: ctx.gap_extend,
        prior,
        stale: false,
    };
    let status = blast_redo_one_match_smith_waterman(
        &mut alignments,
        &ctx.params,
        &incoming,
        ctx.kbp.lambda,
        ctx.kbp.log_k,
        &matching,
        &mut work.query_info[query_index],
        &mut work.matrix,
        BLASTAA_SIZE,
        &mut work.nr_record,
        &mut work.forbidden,
        &mut heaps[query_index..query_index + 1],
        &mut pvalue_for_this_pair,
        0,
        &mut lambda_ratio,
        &mut cb,
    );
    let prior = std::mem::take(&mut cb.prior);
    end_match(work, &prior);
    status.map_err(|s| format!("Blast_RedoOneMatchSmithWaterman failed with status {s} (oid {})", prelim.oid))?;
    let aligns = std::mem::take(&mut alignments[0]);
    Ok(finish_subject(ctx, query_index, work, subject, prelim, aligns, pvalue_for_this_pair))
}

/// One entry of the HSP stream as Blast_RedoAlignmentCore_MT reads it, with the outcome a
/// (possibly parallel) caller computed for it.
pub struct StreamEntry {
    pub query_index: usize,
    pub prelim: HspList,
    pub outcome: Option<SubjectOutcome>,
}

fn new_heaps(queries: &[KappaQuery]) -> Vec<BlastCompoHeap<HspList>> {
    queries.iter().map(|q| BlastCompoHeap::new(q.setup.hitlist_size, PSI_INCLUSION_ETHRESH)).collect()
}

/// BlastCompo_HeapWouldInsert + BlastCompo_HeapInsert.
fn heap_offer(heap: &mut BlastCompoHeap<HspList>, o: SubjectOutcome, oid: u32) {
    if heap.would_insert(o.best_evalue, o.best_score, oid as i32) {
        let _discarded = heap.insert(o.hsp_list, o.best_evalue, o.best_score, oid as i32);
    }
}

/// Heap replay (BlastCompo_EarlyTermination, BlastCompo_HeapInsert) over `stream` in stream
/// read order, then s_FillResultsFromCompoHeaps and the result-level steps of
/// BLAST_ComputeTraceback_MT. Outcomes of entries that early termination skips are ignored.
pub fn merge_batch(queries: &[KappaQuery], stream: Vec<StreamEntry>) -> Vec<Vec<HspList>> {
    let mut heaps = new_heaps(queries);
    for e in stream {
        if e.prelim.hsps.is_empty() || blast_compo_early_termination(e.prelim.best_evalue, &heaps) {
            continue;
        }
        if let Some(o) = e.outcome {
            heap_offer(&mut heaps[e.query_index], o, e.prelim.oid);
        }
    }
    fill_results(queries, heaps)
}

/// Incremental form of `merge_batch` for callers that redo matches in parallel chunks of the
/// stream: `terminated` answers BlastCompo_EarlyTermination against the heaps so far (the
/// test is monotonic along the e-value-sorted stream), `offer` inserts one outcome.
pub struct BatchMerger {
    heaps: Vec<BlastCompoHeap<HspList>>,
}

impl BatchMerger {
    pub fn new(queries: &[KappaQuery]) -> BatchMerger {
        BatchMerger { heaps: new_heaps(queries) }
    }

    pub fn terminated(&self, best_evalue: f64) -> bool {
        blast_compo_early_termination(best_evalue, &self.heaps)
    }

    pub fn offer(&mut self, query_index: usize, outcome: SubjectOutcome, oid: u32) {
        heap_offer(&mut self.heaps[query_index], outcome, oid);
    }

    pub fn finish(self, queries: &[KappaQuery]) -> Vec<Vec<HspList>> {
        fill_results(queries, self.heaps)
    }
}

/// s_FillResultsFromCompoHeaps + Blast_HSPResultsSortByEvalue, s_FilterBlastResults and
/// s_BlastPruneExtraHits.
fn fill_results(queries: &[KappaQuery], heaps: Vec<BlastCompoHeap<HspList>>) -> Vec<Vec<HspList>> {
    queries
        .iter()
        .zip(heaps)
        .map(|(q, mut heap)| {
            let mut hl = prim::HitList::new(q.setup.hitlist_size as usize);
            while let Some(l) = heap.pop() {
                hl.update(l);
            }
            hl.reverse_order();
            crate::traceback::finish_hit_list(q.setup, q.opts, hl.hsp_lists)
        })
        .collect()
}

/// BlastHSPStreamClose + BlastHSPStreamRead over a whole query batch: with
/// composition-based statistics (sort_by_score) query by query, each in ascending
/// s_EvalueCompareHSPLists order; otherwise all lists by ascending oid, the higher query
/// index first among equal oids.
pub fn batch_stream_order(prelim: Vec<Vec<HspList>>, comp_based_stats: u8) -> Vec<(usize, HspList)> {
    if comp_based_stats != 0 {
        return prelim
            .into_iter()
            .enumerate()
            .flat_map(|(qi, lists)| crate::traceback::stream_read_order(lists, comp_based_stats).into_iter().map(move |l| (qi, l)))
            .collect();
    }
    let mut all: Vec<(usize, HspList)> = prelim
        .into_iter()
        .enumerate()
        .flat_map(|(qi, lists)| lists.into_iter().filter(|l| !l.hsps.is_empty()).map(move |l| (qi, l)))
        .collect();
    all.sort_by(|a, b| b.1.oid.cmp(&a.1.oid));
    all.reverse();
    all
}

/// Full composition-adjusted (or Smith-Waterman) traceback for a batch of queries:
/// Blast_RedoAlignmentCore_MT with one thread, then the result-level steps of
/// BLAST_ComputeTraceback_MT. `prelim[i]` is query i's prelim hit list as it sits in the HSP
/// stream after the collector's finalisation.
pub fn redo_alignment_batch(
    queries: &[KappaQuery],
    subjects: &dyn SubjectSeqs,
    prelim: Vec<Vec<HspList>>,
) -> Result<Vec<Vec<HspList>>, String> {
    assert_eq!(queries.len(), prelim.len());
    let ctxs: Vec<KappaCtx> = queries.iter().map(KappaCtx::new).collect::<Result<_, _>>()?;
    let mut work = KappaWork::new(&ctxs)?;
    let cbs = queries[0].setup.comp_based_stats;
    if queries.iter().any(|q| q.setup.comp_based_stats != cbs || q.opts.use_sw_tback != queries[0].opts.use_sw_tback) {
        return Err("redo_alignment_batch: queries of one batch must share their options".into());
    }
    let mut heaps = new_heaps(queries);
    for (qi, l) in batch_stream_order(prelim, cbs) {
        if blast_compo_early_termination(l.best_evalue, &heaps) {
            continue;
        }
        let subject = subjects.subject(l.oid);
        let outcome = if ctxs[qi].smith_waterman {
            redo_subject_sw(&ctxs[qi], qi, &mut work, subject, &l, &mut heaps)?
        } else {
            redo_subject(&ctxs[qi], qi, &mut work, subject, &l)?.outcome
        };
        if let Some(o) = outcome {
            heap_offer(&mut heaps[qi], o, l.oid);
        }
    }
    Ok(fill_results(queries, heaps))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nint_rounds_half_away_from_zero() {
        assert_eq!(blast_nint(2.5), 3);
        assert_eq!(blast_nint(-2.5), -3);
        assert_eq!(blast_nint(352.0), 352);
    }

    #[test]
    fn word_array_last_entry_zero() {
        let seq: Vec<u8> = (1..=12).collect();
        let w = create_word_array(&seq);
        assert_eq!(w.len(), 5);
        assert_eq!(w[0], get_hash(&seq, 8));
        assert_eq!(w[3], get_hash(&seq[3..], 8));
        assert_eq!(w[4], 0);
    }

    #[test]
    fn gcd() {
        assert_eq!(blast_gcd(12, 18), 6);
        assert_eq!(blast_gcd(4, -6), 2);
    }

    #[test]
    fn near_identical_detects_identity() {
        let q: Vec<u8> = (0..120).map(|i| (i * 7 % 20 + 1) as u8).collect();
        let a = BlastCompoAlignment {
            score: 0,
            matrix_adjust_rule: EMatrixAdjustRule::DontAdjustMatrix,
            query_index: 0,
            query_start: 0,
            query_end: 120,
            match_start: 0,
            match_end: 120,
            frame: 0,
            context: (),
        };
        assert!(test_near_identical(&q, &q, 0, &create_word_array(&q), &a));
        let s: Vec<u8> = q.iter().map(|&c| if c % 3 == 0 { 21 } else { c }).collect();
        assert!(!test_near_identical(&s, &q, 0, &create_word_array(&q), &a));
    }

    /// A short alignment at the query end whose unmatched middle starts past the last query
    /// word (NCBI forms that pointer without reading it).
    #[test]
    fn near_identical_middle_past_last_word() {
        let q: Vec<u8> = (0..104).map(|i| (i * 7 % 20 + 1) as u8).collect();
        let mut s = q[95..].to_vec();
        s[3..].fill(23);
        let a = BlastCompoAlignment {
            score: 0,
            matrix_adjust_rule: EMatrixAdjustRule::DontAdjustMatrix,
            query_index: 0,
            query_start: 95,
            query_end: 104,
            match_start: 0,
            match_end: 9,
            frame: 0,
            context: (),
        };
        assert!(!test_near_identical(&s, &q, 0, &create_word_array(&q), &a));
    }
}
