//! Karlin-Altschul statistics for blastp: port of the protein parts of blast_stat.c,
//! ncbi_math.c and boost_erf.c.

use crate::alphabet::AA_SIZE;
use crate::matrix::{Matrix, BLAST_SCORE_MAX, BLAST_SCORE_MIN};

/// `NCBIMATH_LN2`.
pub const NCBIMATH_LN2: f64 = std::f64::consts::LN_2;

/// `BLAST_SCORE_RANGE_MAX`.
const BLAST_SCORE_RANGE_MAX: i32 = BLAST_SCORE_MAX - BLAST_SCORE_MIN;
/// `BLAST_KARLIN_K_SUMLIMIT_DEFAULT`.
const BLAST_KARLIN_K_SUMLIMIT_DEFAULT: f64 = 0.0001;
/// `BLAST_KARLIN_LAMBDA_ACCURACY_DEFAULT`.
const BLAST_KARLIN_LAMBDA_ACCURACY_DEFAULT: f64 = 1.0e-5;
/// `BLAST_KARLIN_LAMBDA_ITER_DEFAULT`.
const BLAST_KARLIN_LAMBDA_ITER_DEFAULT: i32 = 17;
/// `BLAST_KARLIN_LAMBDA0_DEFAULT`.
const BLAST_KARLIN_LAMBDA0_DEFAULT: f64 = 0.5;
/// `BLAST_KARLIN_K_ITER_MAX`.
const BLAST_KARLIN_K_ITER_MAX: i32 = 100;
/// `INT2_MAX` as stored in the parameter tables.
const I2M: f64 = 32767.0;

/// `Blast_KarlinBlk`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct KarlinBlk {
    /// `Lambda`.
    pub lambda: f64,
    /// `K`.
    pub k: f64,
    /// `logK`.
    pub log_k: f64,
    /// `H`.
    pub h: f64,
    /// `paramC`.
    pub param_c: f64,
}

impl KarlinBlk {
    /// `s_BlastKarlinBlkIsValid` (blast_parameters.c).
    pub fn is_valid(&self) -> bool {
        self.lambda > 0.0 && self.k > 0.0 && self.h > 0.0
    }
}

/// `Blast_GumbelBlk` (Spouge finite-size-correction parameters; filled for blastp unless the
/// environment variable `OLD_FSC` is set).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GumbelBlk {
    /// `Lambda` (unscaled).
    pub lambda: f64,
    /// `C`.
    pub c: f64,
    /// `G` = gap_open + gap_extend.
    pub g: f64,
    /// `a`.
    pub a: f64,
    /// `Alpha`.
    pub alpha: f64,
    /// `Sigma`.
    pub sigma: f64,
    /// `a_un`.
    pub a_un: f64,
    /// `Alpha_un`.
    pub alpha_un: f64,
    /// `b`.
    pub b: f64,
    /// `Beta`.
    pub beta: f64,
    /// `Tau`.
    pub tau: f64,
    /// `db_length` (set in BLAST_GapAlignSetUp).
    pub db_length: i64,
    /// `filled`.
    pub filled: bool,
}

/// `Blast_ScoreFreq`: score probabilities indexed by `score - score_min`.
#[derive(Clone, Debug, Default)]
pub struct ScoreFreq {
    /// `score_min`.
    pub score_min: i32,
    /// `score_max`.
    pub score_max: i32,
    /// `obs_min`.
    pub obs_min: i32,
    /// `obs_max`.
    pub obs_max: i32,
    /// `score_avg`.
    pub score_avg: f64,
    /// `sprob0` (`sprob[score]` == `sprob0[score - score_min]`).
    pub sprob0: Vec<f64>,
}

impl ScoreFreq {
    #[inline]
    pub fn sprob(&self, score: i32) -> f64 {
        self.sprob0[(score - self.score_min) as usize]
    }

    #[inline]
    fn sprob_mut(&mut self, score: i32) -> &mut f64 {
        &mut self.sprob0[(score - self.score_min) as usize]
    }
}

/// `Blast_ResFreq::prob`: residue probabilities in NCBIstdaa order.
pub type ResFreq = [f64; AA_SIZE];

/// `Robinson_prob` (STD_AMINO_ACID_FREQS), in table order.
const ROBINSON_PROB: [(u8, f64); 20] = [
    (b'A', 78.05),
    (b'C', 19.25),
    (b'D', 53.64),
    (b'E', 62.95),
    (b'F', 38.56),
    (b'G', 73.77),
    (b'H', 21.99),
    (b'I', 51.42),
    (b'K', 57.44),
    (b'L', 90.19),
    (b'M', 22.43),
    (b'N', 44.87),
    (b'P', 52.03),
    (b'Q', 42.64),
    (b'R', 51.29),
    (b'S', 71.20),
    (b'T', 58.41),
    (b'V', 64.41),
    (b'W', 13.30),
    (b'Y', 32.16),
];

/// Port of `Blast_ResFreqNormalize` (alphabet_start 0, size 28).
fn res_freq_normalize(rfp: &mut ResFreq, norm: f64) -> i32 {
    if norm == 0.0 {
        return 1;
    }
    let mut sum = 0.0;
    for &p in rfp.iter() {
        if p < 0.0 {
            return 1;
        }
        sum += p;
    }
    if sum <= 0.0 {
        return 0;
    }
    for p in rfp.iter_mut() {
        *p /= sum;
        *p *= norm;
    }
    0
}

/// Port of `Blast_ResFreqStdComp` (Robinson & Robinson background, normalized).
pub fn res_freq_std_comp() -> ResFreq {
    let mut rfp = [0.0; AA_SIZE];
    for &(ch, p) in ROBINSON_PROB.iter() {
        rfp[crate::alphabet::ASCII_TO_STDAA[ch as usize] as usize] = p;
    }
    res_freq_normalize(&mut rfp, 1.0);
    rfp
}

/// Port of `Blast_ResFreqString` (`BlastResCompStr` with ambiguous residue X not counted,
/// then `Blast_ResFreqResComp`): residue composition of a query.
pub fn res_freq_string(seq: &[u8]) -> ResFreq {
    let mut comp = [0i32; AA_SIZE];
    for &c in seq {
        comp[c as usize] += 1;
    }
    comp[crate::alphabet::X as usize] = 0;
    let mut rfp = [0.0; AA_SIZE];
    let mut sum = 0.0;
    for &c in comp.iter() {
        sum += c as f64;
    }
    if sum == 0.0 {
        return rfp;
    }
    for i in 0..AA_SIZE {
        rfp[i] = comp[i] as f64 / sum;
    }
    rfp
}

/// Port of `BlastScoreChk`.
fn score_chk(lo: i32, hi: i32) -> bool {
    !(lo >= 0 || hi <= 0 || lo < BLAST_SCORE_MIN || hi > BLAST_SCORE_MAX || hi - lo > BLAST_SCORE_RANGE_MAX)
}

/// Port of `Blast_ScoreFreqNew` + `BlastScoreFreqCalc`.
pub fn score_freq_calc(matrix: &Matrix, rfp1: &ResFreq, rfp2: &ResFreq) -> ScoreFreq {
    assert!(score_chk(matrix.loscore, matrix.hiscore), "Blast_ScoreFreqNew: bad score range");
    let range = (matrix.hiscore - matrix.loscore + 1) as usize;
    let mut sfp = ScoreFreq {
        score_min: matrix.loscore,
        score_max: matrix.hiscore,
        obs_min: 0,
        obs_max: 0,
        score_avg: 0.0,
        sprob0: vec![0.0; range],
    };
    for (i, r1) in rfp1.iter().enumerate().take(AA_SIZE) {
        for (j, r2) in rfp2.iter().enumerate().take(AA_SIZE) {
            let score = matrix.s[i][j];
            if score >= matrix.loscore {
                *sfp.sprob_mut(score) += r1 * r2;
            }
        }
    }
    let mut score_sum = 0.0;
    let mut obs_min = BLAST_SCORE_MIN;
    let mut obs_max = BLAST_SCORE_MIN;
    for score in sfp.score_min..=sfp.score_max {
        let p = sfp.sprob(score);
        if p > 0.0 {
            score_sum += p;
            obs_max = score;
            if obs_min == BLAST_SCORE_MIN {
                obs_min = score;
            }
        }
    }
    sfp.obs_min = obs_min;
    sfp.obs_max = obs_max;
    let mut score_avg = 0.0;
    if !(-0.0001..=0.0001).contains(&score_sum) {
        for score in obs_min..=obs_max {
            *sfp.sprob_mut(score) /= score_sum;
            score_avg += score as f64 * sfp.sprob(score);
        }
    }
    sfp.score_avg = score_avg;
    sfp
}

/// Port of `BLAST_Gcd`.
fn gcd(mut a: i32, mut b: i32) -> i32 {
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

/// Port of `BLAST_Powi`.
pub fn powi(mut x: f64, mut n: i32) -> f64 {
    if n == 0 {
        return 1.0;
    }
    if x == 0.0 {
        if n < 0 {
            return f64::INFINITY;
        }
        return 0.0;
    }
    if n < 0 {
        x = 1.0 / x;
        n = -n;
    }
    let mut y = 1.0;
    while n > 0 {
        if n & 1 != 0 {
            y *= x;
        }
        n /= 2;
        x *= x;
    }
    y
}

/// Port of `BLAST_Expm1`.
pub fn expm1(x: f64) -> f64 {
    let absx = x.abs();
    if absx > 0.33 {
        return x.exp() - 1.0;
    }
    if absx < 1.0e-16 {
        return x;
    }
    x * (1.0
        + x * (1.0 / 2.0
            + x * (1.0 / 6.0
                + x * (1.0 / 24.0
                    + x * (1.0 / 120.0
                        + x * (1.0 / 720.0
                            + x * (1.0 / 5040.0
                                + x * (1.0 / 40320.0
                                    + x * (1.0 / 362880.0
                                        + x * (1.0 / 3628800.0
                                            + x * (1.0 / 39916800.0
                                                + x * (1.0 / 479001600.0 + x / 6227020800.0))))))))))))
}

/// Port of `BLAST_Log1p`.
pub fn log1p(x: f64) -> f64 {
    if x.abs() >= 0.2 {
        return (x + 1.0).ln();
    }
    let mut sum = 0.0;
    let mut y = x;
    let mut i = 0i32;
    while i < 500 {
        i += 1;
        sum += y / i as f64;
        if y.abs() < f64::EPSILON {
            break;
        }
        y *= x;
        i += 1;
        sum -= y / i as f64;
        if y < f64::EPSILON {
            break;
        }
        y *= x;
    }
    sum
}

/// Port of `BLAST_Nint`.
pub fn nint(x: f64) -> i64 {
    let x = x + if x >= 0.0 { 0.5 } else { -0.5 };
    x as i64
}

/// Port of `BlastKarlinLHtoK`.
fn karlin_lh_to_k(sfp: &ScoreFreq, lambda: f64, h: f64) -> f64 {
    if lambda <= 0.0 || h <= 0.0 {
        return -1.0;
    }
    if sfp.score_avg >= 0.0 {
        return -1.0;
    }
    let mut low = sfp.obs_min;
    let mut high = sfp.obs_max;
    let mut range = high - low;
    let p0 = (low - sfp.score_min) as usize;
    let prob = &sfp.sprob0[p0..];
    let mut divisor = -low;
    let mut i = 1;
    while i <= range && divisor > 1 {
        if prob[i as usize] != 0.0 {
            divisor = gcd(divisor, i);
        }
        i += 1;
    }
    high /= divisor;
    low /= divisor;
    let lambda = lambda * divisor as f64;
    range = high - low;
    let mut first_term_closed_form = h / lambda;
    let exp_minus_lambda = (-lambda).exp();

    if low == -1 && high == 1 {
        let pl = sfp.sprob(low * divisor);
        let ph = sfp.sprob(high * divisor);
        return (pl - ph) * (pl - ph) / pl;
    }
    if low == -1 || high == 1 {
        if high != 1 {
            let score_avg = sfp.score_avg / divisor as f64;
            first_term_closed_form = (score_avg * score_avg) / first_term_closed_form;
        }
        return first_term_closed_form * (1.0 - exp_minus_lambda);
    }

    let sumlimit = BLAST_KARLIN_K_SUMLIMIT_DEFAULT;
    let iterlimit = BLAST_KARLIN_K_ITER_MAX;
    let mut asp = vec![0.0f64; (iterlimit * range + 1) as usize];
    let mut outer_sum = 0.0;
    let mut low_as = 0i32;
    let mut high_as = 0i32;
    let mut inner_sum = 1.0;
    asp[0] = 1.0;
    let mut iter_counter = 0;
    while iter_counter < iterlimit && inner_sum > sumlimit {
        let mut first = range;
        let mut last = range;
        low_as += low;
        high_as += high;
        let mut ptr_p = (high_as - low_as) as isize;
        while ptr_p >= 0 {
            let mut ptr1 = ptr_p - first as isize;
            let ptr1e = ptr_p - last as isize;
            let mut ptr2 = first as isize;
            inner_sum = 0.0;
            while ptr1 >= ptr1e {
                inner_sum += asp[ptr1 as usize] * prob[ptr2 as usize];
                ptr1 -= 1;
                ptr2 += 1;
            }
            if first != 0 {
                first -= 1;
            }
            if ptr_p <= range as isize {
                last -= 1;
            }
            asp[ptr_p as usize] = inner_sum;
            ptr_p -= 1;
        }
        ptr_p += 1;
        inner_sum = asp[ptr_p as usize];
        let mut i = low_as + 1;
        while i < 0 {
            ptr_p += 1;
            inner_sum = asp[ptr_p as usize] + inner_sum * exp_minus_lambda;
            i += 1;
        }
        inner_sum *= exp_minus_lambda;
        while i <= high_as {
            ptr_p += 1;
            inner_sum += asp[ptr_p as usize];
            i += 1;
        }
        iter_counter += 1;
        inner_sum /= iter_counter as f64;
        outer_sum += inner_sum;
    }
    -(-2.0 * outer_sum).exp() / (first_term_closed_form * expm1(-lambda))
}

/// Port of `NlmKarlinLambdaNR`; `probs(i)` is `probs[i]` for low <= i <= high.
#[allow(clippy::too_many_arguments)]
fn nlm_karlin_lambda_nr(
    sfp: &ScoreFreq,
    d: i32,
    low: i32,
    high: i32,
    lambda0: f64,
    tolx: f64,
    itmax: i32,
    max_newton: i32,
) -> f64 {
    assert!(d > 0);
    let probs = |i: i32| sfp.sprob(i);
    let x0 = (-lambda0).exp();
    let mut x = if 0.0 < x0 && x0 < 1.0 { x0 } else { 0.5 };
    let mut a = 0.0;
    let mut b = 1.0;
    let mut f = 4.0;
    let mut is_newton = false;
    let mut k = 0;
    while k < itmax {
        let fold = f;
        let was_newton = is_newton;
        is_newton = false;
        let mut g = 0.0;
        f = probs(low);
        let mut i = low + d;
        while i < 0 {
            g = x * g + f;
            f = f * x + probs(i);
            i += d;
        }
        g = x * g + f;
        f = f * x + probs(0) - 1.0;
        i = d;
        while i <= high {
            g = x * g + f;
            f = f * x + probs(i);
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
            let p = -f / g;
            let y = x + p;
            if y <= a || y >= b {
                x = (a + b) / 2.0;
            } else {
                is_newton = true;
                x = y;
                if p.abs() < tolx * x * (1.0 - x) {
                    break;
                }
            }
        }
        k += 1;
    }
    -x.ln() / d as f64
}

/// Port of `Blast_KarlinLambdaNR`.
pub fn karlin_lambda_nr(sfp: &ScoreFreq, initial_lambda_guess: f64) -> f64 {
    let low = sfp.obs_min;
    let high = sfp.obs_max;
    if sfp.score_avg >= 0.0 {
        return -1.0;
    }
    if !score_chk(low, high) {
        return -1.0;
    }
    let mut d = -low;
    let mut i = 1;
    while i <= high - low && d > 1 {
        if sfp.sprob(i + low) != 0.0 {
            d = gcd(d, i);
        }
        i += 1;
    }
    nlm_karlin_lambda_nr(
        sfp,
        d,
        low,
        high,
        initial_lambda_guess,
        BLAST_KARLIN_LAMBDA_ACCURACY_DEFAULT,
        20,
        20 + BLAST_KARLIN_LAMBDA_ITER_DEFAULT,
    )
}

/// Port of `BlastKarlinLtoH`.
fn karlin_l_to_h(sfp: &ScoreFreq, lambda: f64) -> f64 {
    let low = sfp.obs_min;
    let high = sfp.obs_max;
    if lambda < 0.0 {
        return -1.0;
    }
    if !score_chk(low, high) {
        return -1.0;
    }
    let etonlam = (-lambda).exp();
    let mut sum = low as f64 * sfp.sprob(low);
    for score in low + 1..=high {
        sum = score as f64 * sfp.sprob(score) + etonlam * sum;
    }
    let scale = powi(etonlam, high);
    if scale > 0.0 {
        lambda * sum / scale
    } else {
        lambda * (lambda * high as f64 + sum.ln()).exp()
    }
}

/// Port of `Blast_KarlinBlkUngappedCalc`. `None` when NCBI returns an error status.
pub fn karlin_blk_ungapped_calc(sfp: &ScoreFreq) -> Option<KarlinBlk> {
    let lambda = karlin_lambda_nr(sfp, BLAST_KARLIN_LAMBDA0_DEFAULT);
    if lambda < 0.0 {
        return None;
    }
    let h = karlin_l_to_h(sfp, lambda);
    if h < 0.0 {
        return None;
    }
    let k = karlin_lh_to_k(sfp, lambda, h);
    if k < 0.0 {
        return None;
    }
    Some(KarlinBlk { lambda, k, log_k: k.ln(), h, param_c: 0.0 })
}

/// Per-query ungapped KA block as `Blast_ScoreBlkKbpUngappedCalc` computes it for blastp
/// (query composition vs. standard composition). `None` => context invalid.
pub fn query_ungapped_kbp(matrix: &Matrix, query: &[u8]) -> Option<KarlinBlk> {
    let stdrfp = res_freq_std_comp();
    let rfp = res_freq_string(query);
    let sfp = score_freq_calc(matrix, &rfp, &stdrfp);
    karlin_blk_ungapped_calc(&sfp)
}

/// Port of `Blast_ScoreBlkKbpIdealCalc`. NCBI ignores the status here; a failed calculation
/// leaves Lambda = K = H = -1, logK = HUGE_VAL.
pub fn kbp_ideal(matrix: &Matrix) -> KarlinBlk {
    let stdrfp = res_freq_std_comp();
    let sfp = score_freq_calc(matrix, &stdrfp, &stdrfp);
    karlin_blk_ungapped_calc(&sfp).unwrap_or(KarlinBlk {
        lambda: -1.0,
        k: -1.0,
        log_k: f64::INFINITY,
        h: -1.0,
        param_c: 0.0,
    })
}

/// Row of `BlastLoadMatrixValues` for (matrix, gap_open, gap_extend): Err(1) unknown matrix,
/// Err(2) unsupported gap costs (status codes of Blast_KarlinBlkGappedLoadFromTables).
fn find_values(matrix_name: &str, gap_open: i32, gap_extend: i32) -> Result<(&'static [[f64; 11]], usize), i32> {
    let values = MATRIX_VALUES
        .iter()
        .find(|(n, _)| n.eq_ignore_ascii_case(matrix_name))
        .map(|(_, v)| *v)
        .ok_or(1)?;
    for (index, row) in values.iter().enumerate() {
        if nint(row[0]) == gap_open as i64 && nint(row[1]) == gap_extend as i64 {
            return Ok((values, index));
        }
    }
    Err(2)
}

/// Port of `BLAST_PrintMatrixMessage(matrix_name, FALSE)`: the text BlastScoringOptionsValidate
/// reports for an unknown matrix.
pub fn print_matrix_message(matrix_name: &str) -> String {
    let mut s = format!("{} is not a supported matrix, supported matrices are:\n", matrix_name);
    for (name, _) in MATRIX_VALUES {
        s.push_str(name);
        s.push_str(" \n");
    }
    s
}

/// Port of `BLAST_PrintAllowedValues`: the text BlastScoringOptionsValidate reports for
/// unsupported gap costs.
pub fn print_allowed_values(matrix_name: &str, gap_open: i32, gap_extend: i32) -> String {
    let mut s = format!(
        "Gap existence and extension values of {} and {} not supported for {}\nsupported values are:\n",
        gap_open, gap_extend, matrix_name
    );
    if let Some((_, values)) = MATRIX_VALUES.iter().find(|(n, _)| n.eq_ignore_ascii_case(matrix_name)) {
        for row in values.iter() {
            if nint(row[2]) == 32767 {
                s.push_str(&format!("{}, {}\n", nint(row[0]), nint(row[1])));
            } else {
                s.push_str(&format!("{}, {}, {}\n", nint(row[0]), nint(row[1]), nint(row[2])));
            }
        }
    }
    s
}

/// Port of the protein-matrix branch of `BlastScoringOptionsValidate` (blastp: all tabulated
/// matrices allowed). Returns the error text NCBI reports.
pub fn validate_gapped(matrix_name: &str, gap_open: i32, gap_extend: i32) -> Result<(), String> {
    match find_values(matrix_name, gap_open, gap_extend) {
        Ok(_) => Ok(()),
        Err(1) => Err(print_matrix_message(matrix_name)),
        Err(_) => Err(print_allowed_values(matrix_name, gap_open, gap_extend)),
    }
}

/// Port of `Blast_KarlinBlkGappedCalc` / `Blast_KarlinBlkGappedLoadFromTables`. The error
/// string is the validation text NCBI reports for unsupported matrix / gap costs.
pub fn karlin_blk_gapped_calc(gap_open: i32, gap_extend: i32, matrix_name: &str) -> Result<KarlinBlk, String> {
    match find_values(matrix_name, gap_open, gap_extend) {
        Ok((values, index)) => {
            let row = &values[index];
            Ok(KarlinBlk { lambda: row[3], k: row[4], log_k: row[4].ln(), h: row[5], param_c: 0.0 })
        }
        Err(_) => validate_gapped(matrix_name, gap_open, gap_extend).map(|_| unreachable!()),
    }
}

/// Port of `Blast_GumbelBlkCalc` / `Blast_GumbelBlkLoadFromTables` (db_length left 0).
pub fn gumbel_blk_calc(gap_open: i32, gap_extend: i32, matrix_name: &str) -> Result<GumbelBlk, String> {
    match find_values(matrix_name, gap_open, gap_extend) {
        Ok((values, index)) => {
            let row = &values[index];
            let g = (gap_open + gap_extend) as f64;
            let a_un = values[0][6];
            let alpha_un = values[0][9];
            Ok(GumbelBlk {
                lambda: row[3],
                c: row[8],
                g,
                a: row[6],
                alpha: row[9],
                sigma: row[10],
                a_un,
                alpha_un,
                b: 2.0 * g * (a_un - row[6]),
                beta: 2.0 * g * (alpha_un - row[9]),
                tau: 2.0 * g * (alpha_un - row[10]),
                db_length: 0,
                filled: true,
            })
        }
        Err(_) => validate_gapped(matrix_name, gap_open, gap_extend).map(|_| unreachable!()),
    }
}

/// Port of `BLAST_GetAlphaBeta`: returns (alpha, beta). Values the C code would leave untouched
/// come back as 0 (the callers initialise them to 0).
pub fn get_alpha_beta(
    matrix_name: &str,
    gapped: bool,
    gap_open: i32,
    gap_extend: i32,
    kbp_ungap: &KarlinBlk,
) -> (f64, f64) {
    let values = MATRIX_VALUES.iter().find(|(n, _)| n.eq_ignore_ascii_case(matrix_name)).map(|(_, v)| *v);
    let num_values = values.map_or(0, |v| v.len());
    if gapped {
        let (go, ge) = if gap_open == 0 && gap_extend == 0 {
            default_gap_costs(matrix_name).unwrap_or((gap_open, gap_extend))
        } else {
            (gap_open, gap_extend)
        };
        if let Some(v) = values {
            for row in v.iter().skip(1) {
                if row[0] as i32 == go && row[1] as i32 == ge {
                    return (row[6], row[7]);
                }
            }
        }
        (0.0, 0.0)
    } else if num_values > 0 {
        let v = values.unwrap();
        (v[0][6], v[0][7])
    } else {
        (kbp_ungap.lambda / kbp_ungap.h, 0.0)
    }
}

/// `BLAST_MATRIX_BEST` entry of each matrix's `*_prefs` array (blast_stat.c).
const MATRIX_BEST: &[(&str, i32, i32)] = &[
    ("BLOSUM45", 14, 2),
    ("BLOSUM50", 13, 2),
    ("BLOSUM62", 11, 1),
    ("BLOSUM80", 10, 1),
    ("BLOSUM90", 10, 1),
    ("PAM250", 14, 2),
    ("PAM30", 9, 1),
    ("PAM70", 10, 1),
    ("IDENTITY", 15, 2),
];

/// Port of `BLAST_GetProteinGapExistenceExtendParams`: the default (open, extend) the blastp
/// app uses for `-matrix` when `-gapopen/-gapextend` are not given.
pub fn default_gap_costs(matrix_name: &str) -> Option<(i32, i32)> {
    MATRIX_BEST.iter().find(|(n, _, _)| n.eq_ignore_ascii_case(matrix_name)).map(|&(_, o, e)| (o, e))
}

/// Port of `BLAST_GetSuggestedThreshold` (blastp).
pub fn suggested_threshold(matrix_name: &str) -> f64 {
    let m = matrix_name.to_ascii_uppercase();
    match m.as_str() {
        "BLOSUM45" => 14.0,
        "BLOSUM62_20" => 100.0,
        "BLOSUM80" => 12.0,
        "PAM30" => 16.0,
        "PAM70" => 14.0,
        "IDENTITY" => 27.0,
        _ => 11.0,
    }
}

/// Port of `BLAST_GetSuggestedWindowSize` (blastp).
pub fn suggested_window_size(matrix_name: &str) -> i32 {
    let m = matrix_name.to_ascii_uppercase();
    match m.as_str() {
        "BLOSUM45" => 60,
        "BLOSUM80" => 25,
        "PAM30" => 15,
        "PAM70" => 20,
        _ => 40,
    }
}

/// Port of `BLAST_ComputeLengthAdjustment`: returns (length_adjustment, status).
pub fn compute_length_adjustment(
    k: f64,
    log_k: f64,
    alpha_d_lambda: f64,
    beta: f64,
    query_length: i32,
    db_length: i64,
    db_num_seqs: i32,
) -> (i32, i32) {
    const K_MAX_ITERATIONS: i32 = 20;
    let m = query_length as f64;
    let n = db_length as f64;
    let nn = db_num_seqs as f64;
    let mut ell_min = 0.0f64;
    let mut ell_max;
    let mut converged = false;
    let mut ell_next = 0.0f64;
    {
        let a = nn;
        let mb = m * nn + n;
        let c = n * m - m.max(n) / k;
        if c < 0.0 {
            return (0, 1);
        }
        ell_max = 2.0 * c / (mb + (mb * mb - 4.0 * a * c).sqrt());
    }
    let mut i = 1;
    while i <= K_MAX_ITERATIONS {
        let ell = ell_next;
        let ss = (m - ell) * (n - nn * ell);
        let ell_bar = alpha_d_lambda * (log_k + ss.ln()) + beta;
        if ell_bar >= ell {
            ell_min = ell;
            if ell_bar - ell_min <= 1.0 {
                converged = true;
                break;
            }
            if ell_min == ell_max {
                break;
            }
        } else {
            ell_max = ell;
        }
        if ell_min <= ell_bar && ell_bar <= ell_max {
            ell_next = ell_bar;
        } else {
            ell_next = if i == 1 { ell_max } else { (ell_min + ell_max) / 2.0 };
        }
        i += 1;
    }
    let mut length_adjustment;
    if converged {
        length_adjustment = ell_min as i32;
        let ell = ell_min.ceil();
        if ell <= ell_max {
            let ss = (m - ell) * (n - nn * ell);
            if alpha_d_lambda * (log_k + ss.ln()) + beta >= ell {
                length_adjustment = ell as i32;
            }
        }
    } else {
        length_adjustment = ell_min as i32;
    }
    (length_adjustment, if converged { 0 } else { 1 })
}

/// Port of `BLAST_GapDecayDivisor`.
pub fn gap_decay_divisor(decayrate: f64, nsegs: u32) -> f64 {
    (1.0 - decayrate) * powi(decayrate, nsegs as i32 - 1)
}

/// Port of `BLAST_Cutoffs`. `s`/`e` are in/out like the C pointers; returns the status.
pub fn cutoffs(s: &mut i32, e: &mut f64, kbp: &KarlinBlk, searchsp: i64, dodecay: bool, gap_decay_rate: f64) -> i32 {
    if kbp.lambda == -1.0 || kbp.k == -1.0 || kbp.h == -1.0 {
        return 1;
    }
    let mut sv = *s;
    let mut ev = *e;
    let mut es = 1;
    let esave = ev;
    let mut s_changed = false;
    if ev > 0.0 {
        if dodecay && gap_decay_rate > 0.0 && gap_decay_rate < 1.0 {
            ev *= gap_decay_divisor(gap_decay_rate, 1);
        }
        es = karlin_e_to_s_simple(ev, kbp, searchsp);
    }
    if es > sv {
        s_changed = true;
        sv = es;
        *s = sv;
    }
    if esave <= 0.0 || !s_changed {
        ev = karlin_s_to_e_simple(sv, kbp, searchsp);
        if dodecay && gap_decay_rate > 0.0 && gap_decay_rate < 1.0 {
            ev /= gap_decay_divisor(gap_decay_rate, 1);
        }
        *e = ev;
    }
    0
}

/// Port of `BlastKarlinEtoS_simple`.
pub fn karlin_e_to_s_simple(e: f64, kbp: &KarlinBlk, searchsp: i64) -> i32 {
    const K_SMALL_FLOAT: f64 = 1.0e-297;
    if kbp.lambda < 0.0 || kbp.k < 0.0 || kbp.h < 0.0 {
        return BLAST_SCORE_MIN;
    }
    let e = e.max(K_SMALL_FLOAT);
    ((kbp.k * searchsp as f64 / e).ln() / kbp.lambda).ceil() as i32
}

/// Port of `BLAST_KarlinStoE_simple`.
pub fn karlin_s_to_e_simple(s: i32, kbp: &KarlinBlk, searchsp: i64) -> f64 {
    if kbp.lambda < 0.0 || kbp.k < 0.0 || kbp.h < 0.0 {
        return -1.0;
    }
    searchsp as f64 * ((-kbp.lambda * s as f64) + kbp.log_k).exp()
}

/// Port of `BLAST_KarlinPtoE`.
pub fn karlin_p_to_e(p: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) {
        return i32::MIN as f64;
    }
    if p == 1.0 {
        return i32::MAX as f64;
    }
    -log1p(-p)
}

/// Port of `BLAST_KarlinEtoP`.
pub fn karlin_e_to_p(x: f64) -> f64 {
    -expm1(-x)
}

/// Port of `BLAST_SpougeStoE`.
pub fn spouge_s_to_e(y: i32, kbp: &KarlinBlk, gbp: &GumbelBlk, m: i32, n: i32) -> f64 {
    let scale_factor = kbp.lambda / gbp.lambda;
    let db_scale_factor = if gbp.db_length != 0 { gbp.db_length as f64 / n as f64 } else { 1.0 };
    let lambda = kbp.lambda;
    let k = kbp.k;
    let ai_hat = gbp.a * scale_factor;
    let bi_hat = gbp.b;
    let alphai_hat = gbp.alpha * scale_factor;
    let betai_hat = gbp.beta;
    let sigma_hat = gbp.sigma * scale_factor;
    let tau_hat = gbp.tau;
    let aj_hat = ai_hat;
    let bj_hat = bi_hat;
    let alphaj_hat = alphai_hat;
    let betaj_hat = betai_hat;
    const CONST_VAL: f64 = 0.39894228040143267793994605993438;
    let yf = y as f64;

    let m_li_y = m as f64 - (ai_hat * yf + bi_hat);
    let vi_y = (2.0 * alphai_hat / lambda).max(alphai_hat * yf + betai_hat);
    let sqrt_vi_y = vi_y.sqrt();
    let m_f = m_li_y / sqrt_vi_y;
    let p_m_f = erfc(-m_f / 2.0f64.sqrt()) / 2.0;
    let p1 = m_li_y * p_m_f + sqrt_vi_y * CONST_VAL * (-0.5 * m_f * m_f).exp();

    let n_lj_y = n as f64 - (aj_hat * yf + bj_hat);
    let vj_y = (2.0 * alphaj_hat / lambda).max(alphaj_hat * yf + betaj_hat);
    let sqrt_vj_y = vj_y.sqrt();
    let n_f = n_lj_y / sqrt_vj_y;
    let p_n_f = erfc(-n_f / 2.0f64.sqrt()) / 2.0;
    let p2 = n_lj_y * p_n_f + sqrt_vj_y * CONST_VAL * (-0.5 * n_f * n_f).exp();

    let c_y = (2.0 * sigma_hat / lambda).max(sigma_hat * yf + tau_hat);
    let area = p1 * p2 + c_y * p_m_f * p_n_f;
    area * k * (-lambda * yf).exp() * db_scale_factor
}

/// Port of `BLAST_SpougeEtoS`.
pub fn spouge_e_to_s(e0: f64, kbp: &KarlinBlk, gbp: &GumbelBlk, m: i32, n: i32) -> i32 {
    let db_scale_factor = if gbp.db_length != 0 { gbp.db_length as f64 } else { 1.0 };
    let mut a = 0i32;
    let mut b = (((db_scale_factor / e0).ln() / kbp.lambda) as i32).max(2);
    let mut e = spouge_s_to_e(b, kbp, gbp, m, n);
    if e > e0 {
        while e > e0 {
            a = b;
            b *= 2;
            e = spouge_s_to_e(b, kbp, gbp, m, n);
        }
    } else {
        a = 0;
    }
    while b - a > 1 {
        let c = (a + b) / 2;
        e = spouge_s_to_e(c, kbp, gbp, m, n);
        if e > e0 {
            a = c;
        } else {
            b = c;
        }
    }
    a
}

/// Bit score as `Blast_HSPListGetBitScores` computes it: `(score*Lambda - logK) / ln 2`.
#[inline]
pub fn bit_score(score: i32, kbp: &KarlinBlk) -> f64 {
    (score as f64 * kbp.lambda - kbp.log_k) / NCBIMATH_LN2
}

/// Port of `ErfC` (boost_erf.c).
pub fn erfc(z: f64) -> f64 {
    erf_impl(z, true)
}

/// Port of `Erf` (boost_erf.c).
pub fn erf(z: f64) -> f64 {
    erf_impl(z, false)
}

/// Port of `ErfImpl` (boost_erf.c). The `result *= expl(-z * z) / z` steps are evaluated in
/// emulated x87 extended precision exactly as the C code does.
fn erf_impl(z: f64, invert: bool) -> f64 {
    if z < 0.0 {
        if !invert {
            return -erf_impl(-z, invert);
        } else if z < -0.5 {
            return 2.0 - erf_impl(-z, invert);
        } else {
            return 1.0 + erf_impl(-z, false);
        }
    }
    let mut invert = invert;
    let mut result;
    #[allow(clippy::excessive_precision)]
    if z < 0.5 {
        if z < 1e-10 {
            if z == 0.0 {
                result = 0.0;
            } else {
                const C: f64 = 0.003379167095512573896158903121545171688;
                result = z * 1.125 + z * C;
            }
        } else {
            const Y: f64 = 1.044948577880859375;
            const P: [f64; 5] = [
                0.0834305892146531832907,
                -0.338165134459360935041,
                -0.0509990735146777432841,
                -0.00772758345802133288487,
                -0.000322780120964605683831,
            ];
            const Q: [f64; 5] = [
                1.0,
                0.455004033050794024546,
                0.0875222600142252549554,
                0.00858571925074406212772,
                0.000370900071787748000569,
            ];
            let zz = z * z;
            let p = (((P[4] * zz + P[3]) * zz + P[2]) * zz + P[1]) * zz + P[0];
            let q = (((Q[4] * zz + Q[3]) * zz + Q[2]) * zz + Q[1]) * zz + Q[0];
            result = z * (Y + p / q);
        }
    } else if if invert { z < 28.0 } else { z < 5.8 } {
        invert = !invert;
        if z < 1.5 {
            const Y: f64 = 0.405935764312744140625;
            const P: [f64; 6] = [
                -0.098090592216281240205,
                0.178114665841120341155,
                0.191003695796775433986,
                0.0888900368967884466578,
                0.0195049001251218801359,
                0.00180424538297014223957,
            ];
            const Q: [f64; 7] = [
                1.0,
                1.84759070983002217845,
                1.42628004845511324508,
                0.578052804889902404909,
                0.12385097467900864233,
                0.0113385233577001411017,
                0.337511472483094676155e-5,
            ];
            let x = z - 0.5;
            let p = ((((P[5] * x + P[4]) * x + P[3]) * x + P[2]) * x + P[1]) * x + P[0];
            let q = ((((Q[5] * x + Q[4]) * x + Q[3]) * x + Q[2]) * x + Q[1]) * x + Q[0];
            result = Y + p / q;
            result = x87::mul_expl_div(result, z);
        } else if z < 2.5 {
            const Y: f64 = 0.50672817230224609375;
            const P: [f64; 6] = [
                -0.0243500476207698441272,
                0.0386540375035707201728,
                0.04394818964209516296,
                0.0175679436311802092299,
                0.00323962406290842133584,
                0.000235839115596880717416,
            ];
            const Q: [f64; 6] = [
                1.0,
                1.53991494948552447182,
                0.982403709157920235114,
                0.325732924782444448493,
                0.0563921837420478160373,
                0.00410369723978904575884,
            ];
            let x = z - 1.5;
            let p = ((((P[5] * x + P[4]) * x + P[3]) * x + P[2]) * x + P[1]) * x + P[0];
            let q = ((((Q[5] * x + Q[4]) * x + Q[3]) * x + Q[2]) * x + Q[1]) * x + Q[0];
            result = Y + p / q;
            result = x87::mul_expl_div(result, z);
        } else if z < 4.5 {
            const Y: f64 = 0.5405750274658203125;
            const P: [f64; 6] = [
                0.00295276716530971662634,
                0.0137384425896355332126,
                0.00840807615555585383007,
                0.00212825620914618649141,
                0.000250269961544794627958,
                0.113212406648847561139e-4,
            ];
            const Q: [f64; 6] = [
                1.0,
                1.04217814166938418171,
                0.442597659481563127003,
                0.0958492726301061423444,
                0.0105982906484876531489,
                0.000479411269521714493907,
            ];
            let x = z - 3.5;
            let p = ((((P[5] * x + P[4]) * x + P[3]) * x + P[2]) * x + P[1]) * x + P[0];
            let q = ((((Q[5] * x + Q[4]) * x + Q[3]) * x + Q[2]) * x + Q[1]) * x + Q[0];
            result = Y + p / q;
            result = x87::mul_expl_div(result, z);
        } else {
            const Y: f64 = 0.5579090118408203125;
            const P: [f64; 7] = [
                0.00628057170626964891937,
                0.0175389834052493308818,
                -0.212652252872804219852,
                -0.687717681153649930619,
                -2.5518551727311523996,
                -3.22729451764143718517,
                -2.8175401114513378771,
            ];
            const Q: [f64; 7] = [
                1.0,
                2.79257750980575282228,
                11.0567237927800161565,
                15.930646027911794143,
                22.9367376522880577224,
                13.5064170191802889145,
                5.48409182238641741584,
            ];
            let x = 1.0 / z;
            let p = (((((P[6] * x + P[5]) * x + P[4]) * x + P[3]) * x + P[2]) * x + P[1]) * x + P[0];
            let q = (((((Q[6] * x + Q[5]) * x + Q[4]) * x + Q[3]) * x + Q[2]) * x + Q[1]) * x + Q[0];
            result = Y + p / q;
            result = x87::mul_expl_div(result, z);
        }
    } else {
        result = 0.0;
        invert = !invert;
    }
    if invert {
        result = 1.0 - result;
    }
    result
}

/// Emulation of the x87 80-bit (64-bit mantissa, round-to-nearest-even) arithmetic that
/// `boost_erf.c` performs through `long double`.
mod x87 {
    /// A finite nonzero extended value `mant * 2^exp2` with the top mantissa bit set.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct F80 {
        pub neg: bool,
        pub mant: u64,
        pub exp2: i32,
    }

    /// Round `m * 2^e` (m != 0, plus a sticky flag for nonzero bits below m) to 64 bits.
    fn round64(neg: bool, m: u128, e: i32, sticky: bool) -> F80 {
        assert!(m != 0);
        let nbits = 128 - m.leading_zeros() as i32;
        if nbits <= 64 {
            return F80 { neg, mant: (m << (64 - nbits)) as u64, exp2: e - (64 - nbits) };
        }
        let shift = (nbits - 64) as u32;
        let mut kept = m >> shift;
        let rem = m & ((1u128 << shift) - 1);
        let half = 1u128 << (shift - 1);
        let up = rem > half || (rem == half && (sticky || kept & 1 == 1));
        let mut exp2 = e + shift as i32;
        if up {
            kept += 1;
            if kept >> 64 != 0 {
                kept >>= 1;
                exp2 += 1;
            }
        }
        F80 { neg, mant: kept as u64, exp2 }
    }

    pub fn from_f64(x: f64) -> F80 {
        assert!(x.is_finite() && x != 0.0);
        let bits = x.to_bits();
        let neg = bits >> 63 != 0;
        let be = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let (m, e) = if be == 0 { (frac, -1074) } else { (frac | (1u64 << 52), be - 1075) };
        let lz = m.leading_zeros() as i32;
        F80 { neg, mant: m << lz, exp2: e - lz }
    }

    pub fn mul(a: F80, b: F80) -> F80 {
        round64(a.neg != b.neg, a.mant as u128 * b.mant as u128, a.exp2 + b.exp2, false)
    }

    pub fn div(a: F80, b: F80) -> F80 {
        let num = (a.mant as u128) << 64;
        let d = b.mant as u128;
        let q1 = num / d;
        let r1 = num % d;
        let q2 = (r1 << 2) / d;
        let r2 = (r1 << 2) % d;
        let q = (q1 << 2) | q2;
        round64(a.neg != b.neg, q, a.exp2 - 66 - b.exp2, r2 != 0)
    }

    /// Conversion to double (round to nearest even, gradual underflow).
    pub fn to_f64(a: F80) -> f64 {
        let lead = a.exp2 + 63;
        let kept_bits = if lead >= -1022 { 53 } else { lead + 1075 };
        let v = if kept_bits <= 0 {
            let half_exp = -1075;
            if lead < half_exp || (lead == half_exp && a.mant == 1u64 << 63) {
                0.0
            } else {
                f64::from_bits(1)
            }
        } else {
            let shift = (64 - kept_bits) as u32;
            let m = a.mant as u128;
            let mut kept = m >> shift;
            let rem = m & ((1u128 << shift) - 1);
            let half = 1u128 << (shift - 1);
            if rem > half || (rem == half && kept & 1 == 1) {
                kept += 1;
            }
            let e = a.exp2 + shift as i32;
            assert!(kept < (1u128 << 54) && e <= 971, "x87 to_f64 overflow");
            ((kept as f64) * pow2(e + 600)) * pow2(-600)
        };
        if a.neg {
            -v
        } else {
            v
        }
    }

    fn pow2(e: i32) -> f64 {
        assert!((-1022..=1023).contains(&e));
        f64::from_bits(((e + 1023) as u64) << 52)
    }

    /// Double-double helpers.
    #[inline]
    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let s = a + b;
        let bb = s - a;
        let err = (a - (s - bb)) + (b - bb);
        (s, err)
    }

    #[inline]
    fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
        let s = a + b;
        (s, b - (s - a))
    }

    #[inline]
    fn two_prod(a: f64, b: f64) -> (f64, f64) {
        let p = a * b;
        (p, a.mul_add(b, -p))
    }

    #[inline]
    fn dd_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
        let (s, e) = two_sum(a.0, b.0);
        let (t, f) = two_sum(a.1, b.1);
        let (s, e) = quick_two_sum(s, e + t);
        quick_two_sum(s, e + f)
    }

    #[inline]
    fn dd_mul(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
        let (p, e) = two_prod(a.0, b.0);
        quick_two_sum(p, e + (a.0 * b.1 + a.1 * b.0))
    }

    #[inline]
    fn dd_div_d(a: (f64, f64), b: f64) -> (f64, f64) {
        let q1 = a.0 / b;
        let (p, e) = two_prod(q1, b);
        let (s, f) = two_sum(a.0, -p);
        let f = f - e + a.1;
        let q2 = (s + f) / b;
        quick_two_sum(q1, q2)
    }

    /// exp(y) as a double-double (relative error far below 2^-64) for -800 < y < 0.
    #[allow(clippy::excessive_precision, clippy::approx_constant)]
    fn dd_exp(y: f64) -> ((f64, f64), i32) {
        const LN2: (f64, f64) = (6.93147180559945286227e-01, 2.31904681384629955842e-17);
        let k = (y / LN2.0).round();
        let (p1, e1) = two_prod(k, LN2.0);
        let r = dd_add((y, 0.0), (-p1, -e1));
        let r = dd_add(r, (-(k * LN2.1), 0.0));
        let r = dd_add(r, (-(k.mul_add(LN2.1, -(k * LN2.1))), 0.0));
        const SQ: i32 = 10;
        let s = 1.0 / (1u32 << SQ) as f64;
        let r = (r.0 * s, r.1 * s);
        let mut term = r;
        let mut sum = r;
        let mut n = 2.0;
        while n < 30.0 {
            term = dd_div_d(dd_mul(term, r), n);
            sum = dd_add(sum, term);
            if term.0.abs() < 1e-40 {
                break;
            }
            n += 1.0;
        }
        for _ in 0..SQ {
            sum = dd_add(dd_mul(sum, (2.0, 0.0)), dd_mul(sum, sum));
        }
        (dd_add((1.0, 0.0), sum), k as i32)
    }

    /// `expl(y)` rounded to 64 bits.
    pub fn expl(y: f64) -> F80 {
        let ((hi, lo), k) = dd_exp(y);
        let h = from_f64(hi);
        let base = h.exp2 - 60;
        let hm = (h.mant as u128) << 60;
        if lo == 0.0 {
            return round64(false, hm, base + k, false);
        }
        let l = from_f64(lo);
        let sh = l.exp2 - base;
        let (lmag, lsticky) = if sh >= 0 {
            ((l.mant as u128) << sh, false)
        } else if -sh >= 128 {
            (0u128, true)
        } else {
            let s = (-sh) as u32;
            ((l.mant as u128) >> s, (l.mant as u128) & ((1u128 << s) - 1) != 0)
        };
        if !l.neg {
            round64(false, hm + lmag, base + k, lsticky)
        } else if lsticky {
            round64(false, hm - lmag - 1, base + k, true)
        } else {
            round64(false, hm - lmag, base + k, false)
        }
    }

    /// `(double)((long double)result * (expl(-z * z) / (long double)z))`.
    pub fn mul_expl_div(result: f64, z: f64) -> f64 {
        let e = expl(-z * z);
        let q = div(e, from_f64(z));
        if result == 0.0 {
            return 0.0;
        }
        to_f64(mul(from_f64(result), q))
    }
}

#[doc(hidden)]
pub fn x87_expl_parts(y: f64) -> (bool, u64, i32) {
    let v = x87::expl(y);
    (v.neg, v.mant, v.exp2)
}

const T_BLOSUM80: &[[f64; 11]] = &[
    [I2M, I2M, I2M, 0.3430, 0.177, 0.6568, 0.5222, -1.6, 0.564057, 1.918130, 1.918130],
    [25.0, 2.0, I2M, 0.342, 0.17, 0.66, 0.52, -1.6, 0.563956, 1.731000, 1.731300],
    [13.0, 2.0, I2M, 0.336, 0.15, 0.57, 0.59, -3.0, 0.570979, 2.673470, 2.692300],
    [9.0, 2.0, I2M, 0.319, 0.11, 0.42, 0.76, -6.0, 0.587837, 5.576090, 5.667860],
    [8.0, 2.0, I2M, 0.308, 0.090, 0.35, 0.89, -9.0, 0.597556, 7.536950, 7.686230],
    [7.0, 2.0, I2M, 0.293, 0.070, 0.27, 1.1, -14.0, 0.615254, 11.586600, 11.840400],
    [6.0, 2.0, I2M, 0.268, 0.045, 0.19, 1.4, -19.0, 0.644054, 19.958100, 20.441200],
    [11.0, 1.0, I2M, 0.314, 0.095, 0.35, 0.90, -9.0, 0.590702, 8.808610, 9.223320],
    [10.0, 1.0, I2M, 0.299, 0.071, 0.27, 1.1, -14.0, 0.609620, 13.833800, 14.533400],
    [9.0, 1.0, I2M, 0.279, 0.048, 0.20, 1.4, -19.0, 0.623800, 24.252000, 25.490400],
];
const T_BLOSUM62: &[[f64; 11]] = &[
    [I2M, I2M, I2M, 0.3176, 0.134, 0.4012, 0.7916, -3.2, 0.623757, 4.964660, 4.964660],
    [11.0, 2.0, I2M, 0.297, 0.082, 0.27, 1.1, -10.0, 0.641766, 12.673800, 12.757600],
    [10.0, 2.0, I2M, 0.291, 0.075, 0.23, 1.3, -15.0, 0.649362, 16.474000, 16.602600],
    [9.0, 2.0, I2M, 0.279, 0.058, 0.19, 1.5, -19.0, 0.659245, 22.751900, 22.950000],
    [8.0, 2.0, I2M, 0.264, 0.045, 0.15, 1.8, -26.0, 0.672692, 35.483800, 35.821300],
    [7.0, 2.0, I2M, 0.239, 0.027, 0.10, 2.5, -46.0, 0.702056, 61.238300, 61.886000],
    [6.0, 2.0, I2M, 0.201, 0.012, 0.061, 3.3, -58.0, 0.740802, 140.417000, 141.882000],
    [13.0, 1.0, I2M, 0.292, 0.071, 0.23, 1.2, -11.0, 0.647715, 19.506300, 19.893100],
    [12.0, 1.0, I2M, 0.283, 0.059, 0.19, 1.5, -19.0, 0.656391, 27.856200, 28.469900],
    [11.0, 1.0, I2M, 0.267, 0.041, 0.14, 1.9, -30.0, 0.669720, 42.602800, 43.636200],
    [10.0, 1.0, I2M, 0.243, 0.024, 0.10, 2.5, -44.0, 0.693267, 83.178700, 85.065600],
    [9.0, 1.0, I2M, 0.206, 0.010, 0.052, 4.0, -87.0, 0.731887, 210.333000, 214.842000],
];
const T_BLOSUM50: &[[f64; 11]] = &[
    [I2M, I2M, I2M, 0.2318, 0.112, 0.3362, 0.6895, -4.0, 0.609639, 5.388310, 5.388310],
    [13.0, 3.0, I2M, 0.212, 0.063, 0.19, 1.1, -16.0, 0.639287, 18.113800, 18.202800],
    [12.0, 3.0, I2M, 0.206, 0.055, 0.17, 1.2, -18.0, 0.644715, 22.654600, 22.777700],
    [11.0, 3.0, I2M, 0.197, 0.042, 0.14, 1.4, -25.0, 0.656327, 29.861100, 30.045700],
    [10.0, 3.0, I2M, 0.186, 0.031, 0.11, 1.7, -34.0, 0.671150, 42.393800, 42.674000],
    [9.0, 3.0, I2M, 0.172, 0.022, 0.082, 2.1, -48.0, 0.694326, 66.069600, 66.516400],
    [16.0, 2.0, I2M, 0.215, 0.066, 0.20, 1.05, -15.0, 0.633899, 17.951800, 18.092100],
    [15.0, 2.0, I2M, 0.210, 0.058, 0.17, 1.2, -20.0, 0.641985, 21.940100, 22.141800],
    [14.0, 2.0, I2M, 0.202, 0.045, 0.14, 1.4, -27.0, 0.650682, 28.681200, 28.961900],
    [13.0, 2.0, I2M, 0.193, 0.035, 0.12, 1.6, -32.0, 0.660984, 42.059500, 42.471600],
    [12.0, 2.0, I2M, 0.181, 0.025, 0.095, 1.9, -41.0, 0.678090, 63.747600, 64.397300],
    [19.0, 1.0, I2M, 0.212, 0.057, 0.18, 1.2, -21.0, 0.635714, 26.311200, 26.923300],
    [18.0, 1.0, I2M, 0.207, 0.050, 0.15, 1.4, -28.0, 0.643523, 34.903700, 35.734800],
    [17.0, 1.0, I2M, 0.198, 0.037, 0.12, 1.6, -33.0, 0.654504, 48.895800, 50.148600],
    [16.0, 1.0, I2M, 0.186, 0.025, 0.10, 1.9, -42.0, 0.667750, 76.469100, 78.443000],
    [15.0, 1.0, I2M, 0.171, 0.015, 0.063, 2.7, -76.0, 0.694575, 140.053000, 144.160000],
];
const T_BLOSUM45: &[[f64; 11]] = &[
    [I2M, I2M, I2M, 0.2291, 0.0924, 0.2514, 0.9113, -5.7, 0.641318, 9.611060, 9.611060],
    [13.0, 3.0, I2M, 0.207, 0.049, 0.14, 1.5, -22.0, 0.671128, 35.855900, 35.963900],
    [12.0, 3.0, I2M, 0.199, 0.039, 0.11, 1.8, -34.0, 0.691530, 45.693600, 45.851700],
    [11.0, 3.0, I2M, 0.190, 0.031, 0.095, 2.0, -38.0, 0.691181, 62.874100, 63.103700],
    [10.0, 3.0, I2M, 0.179, 0.023, 0.075, 2.4, -51.0, 0.710529, 88.286800, 88.639100],
    [16.0, 2.0, I2M, 0.210, 0.051, 0.14, 1.5, -24.0, 0.666680, 36.279800, 36.452400],
    [15.0, 2.0, I2M, 0.203, 0.041, 0.12, 1.7, -31.0, 0.673871, 44.825700, 45.060400],
    [14.0, 2.0, I2M, 0.195, 0.032, 0.10, 1.9, -36.0, 0.685753, 60.736200, 61.102300],
    [13.0, 2.0, I2M, 0.185, 0.024, 0.084, 2.2, -45.0, 0.698480, 85.148100, 85.689400],
    [12.0, 2.0, I2M, 0.171, 0.016, 0.061, 2.8, -65.0, 0.713429, 127.758000, 128.582000],
    [19.0, 1.0, I2M, 0.205, 0.040, 0.11, 1.9, -43.0, 0.672302, 53.071400, 53.828200],
    [18.0, 1.0, I2M, 0.198, 0.032, 0.10, 2.0, -43.0, 0.682580, 72.342400, 73.403900],
    [17.0, 1.0, I2M, 0.189, 0.024, 0.079, 2.4, -57.0, 0.695035, 103.055000, 104.721000],
    [16.0, 1.0, I2M, 0.176, 0.016, 0.063, 2.8, -67.0, 0.712966, 170.100000, 173.003000],
];
const T_PAM250: &[[f64; 11]] = &[
    [I2M, I2M, I2M, 0.2252, 0.0868, 0.2223, 0.98, -5.0, 0.660059, 11.754300, 11.754300],
    [15.0, 3.0, I2M, 0.205, 0.049, 0.13, 1.6, -23.0, 0.687656, 34.578400, 34.928000],
    [14.0, 3.0, I2M, 0.200, 0.043, 0.12, 1.7, -26.0, 0.689768, 43.353000, 43.443800],
    [13.0, 3.0, I2M, 0.194, 0.036, 0.10, 1.9, -31.0, 0.697431, 50.948500, 51.081700],
    [12.0, 3.0, I2M, 0.186, 0.029, 0.085, 2.2, -41.0, 0.704565, 69.606500, 69.793600],
    [11.0, 3.0, I2M, 0.174, 0.020, 0.070, 2.5, -48.0, 0.722438, 98.653500, 98.927100],
    [17.0, 2.0, I2M, 0.204, 0.047, 0.12, 1.7, -28.0, 0.684799, 41.583800, 41.735800],
    [16.0, 2.0, I2M, 0.198, 0.038, 0.11, 1.8, -29.0, 0.691098, 51.635200, 51.843900],
    [15.0, 2.0, I2M, 0.191, 0.031, 0.087, 2.2, -44.0, 0.699051, 67.256700, 67.558500],
    [14.0, 2.0, I2M, 0.182, 0.024, 0.073, 2.5, -53.0, 0.714103, 96.315100, 96.756800],
    [13.0, 2.0, I2M, 0.171, 0.017, 0.059, 2.9, -64.0, 0.728738, 135.653000, 136.339000],
    [21.0, 1.0, I2M, 0.205, 0.045, 0.11, 1.8, -34.0, 0.683265, 48.728200, 49.218800],
    [20.0, 1.0, I2M, 0.199, 0.037, 0.10, 1.9, -35.0, 0.689380, 60.832000, 61.514100],
    [19.0, 1.0, I2M, 0.192, 0.029, 0.083, 2.3, -52.0, 0.696344, 84.019700, 84.985600],
    [18.0, 1.0, I2M, 0.183, 0.021, 0.070, 2.6, -60.0, 0.710525, 113.829000, 115.184000],
    [17.0, 1.0, I2M, 0.171, 0.014, 0.052, 3.3, -86.0, 0.727000, 175.071000, 177.196000],
];
const T_BLOSUM90: &[[f64; 11]] = &[
    [I2M, I2M, I2M, 0.3346, 0.190, 0.7547, 0.4434, -1.4, 0.544178, 1.377760, 1.377760],
    [9.0, 2.0, I2M, 0.310, 0.12, 0.46, 0.67, -6.0, 0.570267, 4.232290, 4.334170],
    [8.0, 2.0, I2M, 0.300, 0.099, 0.39, 0.76, -7.0, 0.581580, 5.797020, 5.961420],
    [7.0, 2.0, I2M, 0.283, 0.072, 0.30, 0.93, -11.0, 0.600024, 9.040880, 9.321600],
    [6.0, 2.0, I2M, 0.259, 0.048, 0.22, 1.2, -16.0, 0.629344, 16.024400, 16.531600],
    [11.0, 1.0, I2M, 0.302, 0.093, 0.39, 0.78, -8.0, 0.576919, 7.143250, 7.619190],
    [10.0, 1.0, I2M, 0.290, 0.075, 0.28, 1.04, -15.0, 0.591366, 11.483900, 12.269800],
    [9.0, 1.0, I2M, 0.265, 0.044, 0.20, 1.3, -19.0, 0.613013, 21.408300, 22.840900],
];
const T_PAM30: &[[f64; 11]] = &[
    [I2M, I2M, I2M, 0.3400, 0.283, 1.754, 0.1938, -0.3, 0.436164, 0.161818, 0.161818],
    [7.0, 2.0, I2M, 0.305, 0.15, 0.87, 0.35, -3.0, 0.479087, 1.014010, 1.162730],
    [6.0, 2.0, I2M, 0.287, 0.11, 0.68, 0.42, -4.0, 0.499980, 1.688060, 1.951430],
    [5.0, 2.0, I2M, 0.264, 0.079, 0.45, 0.59, -7.0, 0.533009, 3.377010, 3.871950],
    [10.0, 1.0, I2M, 0.309, 0.15, 0.88, 0.35, -3.0, 0.474741, 1.372050, 1.788770],
    [9.0, 1.0, I2M, 0.294, 0.11, 0.61, 0.48, -6.0, 0.492716, 2.463920, 3.186150],
    [8.0, 1.0, I2M, 0.270, 0.072, 0.40, 0.68, -10.0, 0.521286, 5.368130, 6.763480],
    [15.0, 3.0, I2M, 0.339, 0.28, 1.70, 0.20, -0.5, 0.437688, 0.157089, 0.155299],
    [14.0, 2.0, I2M, 0.337, 0.27, 1.62, 0.21, -0.8, 0.440010, 0.206970, 0.198524],
    [14.0, 1.0, I2M, 0.333, 0.27, 1.43, 0.23, -1.4, 0.444817, 0.436301, 0.361947],
    [13.0, 3.0, I2M, 0.338, 0.27, 1.69, 0.20, -0.5, 0.439086, 0.178973, 0.175436],
];
const T_PAM70: &[[f64; 11]] = &[
    [I2M, I2M, I2M, 0.3345, 0.229, 1.029, 0.3250, -0.7, 0.511296, 0.633439, 0.633439],
    [8.0, 2.0, I2M, 0.301, 0.12, 0.54, 0.56, -5.0, 0.549019, 2.881650, 3.025710],
    [7.0, 2.0, I2M, 0.286, 0.093, 0.43, 0.67, -7.0, 0.565659, 4.534540, 4.785780],
    [6.0, 2.0, I2M, 0.264, 0.064, 0.29, 0.90, -12.0, 0.596330, 7.942630, 8.402720],
    [11.0, 1.0, I2M, 0.305, 0.12, 0.52, 0.59, -6.0, 0.543514, 3.681400, 4.108020],
    [10.0, 1.0, I2M, 0.291, 0.091, 0.41, 0.71, -9.0, 0.560723, 6.002970, 6.716570],
    [9.0, 1.0, I2M, 0.270, 0.060, 0.28, 0.97, -14.0, 0.585186, 11.360800, 12.636700],
    [11.0, 2.0, I2M, 0.323, 0.186, 0.80, 1.32, -27.0, 0.524062, 1.321301, 1.281671],
    [12.0, 3.0, I2M, 0.330, 0.219, 0.93, 0.82, -16.0, 0.516845, 0.818768, 0.811240],
];
const T_IDENTITY: &[[f64; 11]] = &[
    [I2M, I2M, I2M, 0.28768, 0.282, 1.69, 0.1703, -0.3, 0.43828, 0.16804, 0.16804],
    [15.0, 2.0, I2M, 0.2835, 0.255, 1.49, 0.19, -1.0, 0.44502, 0.24613, 0.22743],
];
/// `BlastLoadMatrixValues(FALSE)` list order.
const MATRIX_VALUES: &[(&str, &[[f64; 11]])] = &[("BLOSUM80", T_BLOSUM80), ("BLOSUM62", T_BLOSUM62), ("BLOSUM50", T_BLOSUM50), ("BLOSUM45", T_BLOSUM45), ("PAM250", T_PAM250), ("BLOSUM90", T_BLOSUM90), ("PAM30", T_PAM30), ("PAM70", T_PAM70), ("IDENTITY", T_IDENTITY)];
