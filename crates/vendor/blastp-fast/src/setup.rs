//! Per-query parameter setup for blastp: port of BlastSetup_ScoreBlkInit, BLAST_CalcEffLengths,
//! BLAST_GapAlignSetUp, BlastInitialWordParametersNew/Update, BlastExtensionParametersNew,
//! BlastHitSavingParametersNew/Update, BLAST_OneSubjectUpdateParameters,
//! CalculateLinkHSPCutoffs and the prelim hit-list sizing (one query = one context).

use crate::matrix::Matrix;
use crate::stat::{self, GumbelBlk, KarlinBlk, NCBIMATH_LN2};
use crate::types::{DbStats, Query, QueryStats, SearchOptions};

/// `BLAST_SEQSRC_MINLENGTH`: what CSeqDB reports as the minimum sequence length when the
/// index carries none.
pub const BLAST_SEQSRC_MINLENGTH: i32 = 10;
/// `CUTOFF_E_BLASTP`.
const CUTOFF_E_BLASTP: f64 = 1e-300;
/// `RESTRICTED_ALIGNMENT_WORST_EVALUE`.
const RESTRICTED_ALIGNMENT_WORST_EVALUE: f64 = 10.0;

/// `kBlastErrMsg_CantCalculateUngappedKAParams` (warning issued for an invalid query).
pub const CANT_CALCULATE_UNGAPPED_KA_PARAMS: &str = "Could not calculate ungapped Karlin-Altschul parameters due to an invalid query sequence or its translation. Please verify the query sequence(s) and/or filtering options";

/// Warning from CSetupFactory::CreateScoreBlock when `-matrix IDENTITY` meets composition-based
/// statistics (cbs is then reset to 0).
pub const IDENTITY_CBS_WARNING: &str = "Composition-based statistics cannot be used with the IDENTITY matrix, resetting the composition-based statistics option to 0";

/// What the subject `BlastSeqSrc` reports to the setup code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubjectSource {
    /// `BlastSeqSrcGetTotLenStats` / `BlastSeqSrcGetTotLen` (0 => not a database search,
    /// i.e. legacy bl2seq where each subject is its own database).
    pub total_length: i64,
    /// `BlastSeqSrcGetNumSeqsStats` / `BlastSeqSrcGetNumSeqs`.
    pub num_seqs: i64,
    /// `BlastSeqSrcGetAvgSeqLen` (used by BlastInitialWordParametersNew).
    pub avg_seq_len: i32,
    /// `BlastSeqSrcGetMinSeqLen` (used as `avg_subj_length` by BlastHitSavingParametersNew
    /// when the Gumbel block is in use).
    pub min_seq_len: i32,
    /// `BlastSeqSrcGetSeqLen(oid 0)`: only used when `total_length == 0`.
    pub first_seq_len: i32,
}

impl SubjectSource {
    /// A BLAST database (CSeqDB, no alias-file statistics): `s_SeqDbGetAvgLength` and
    /// `CSeqDBImpl::GetMinLength` (which is `BLAST_SEQSRC_MINLENGTH` for v4/v5 volumes).
    pub fn seqdb(db: DbStats) -> SubjectSource {
        SubjectSource {
            total_length: db.total_length,
            num_seqs: db.num_seqs,
            avg_seq_len: (db.total_length / db.num_seqs.max(1)) as i32,
            min_seq_len: BLAST_SEQSRC_MINLENGTH,
            first_seq_len: 0,
        }
    }

    /// `-subject` FASTA in 2.9.0's default db-scan mode (`CMultiSeqInfo` with
    /// dbscan_mode = true; blast_app_util.cpp unless `BL2SEQ_LEGACY` is set).
    pub fn subjects_dbscan(lengths: &[i32]) -> SubjectSource {
        assert!(!lengths.is_empty(), "no subject sequences");
        let total: i64 = lengths.iter().map(|&l| l as i64).sum();
        SubjectSource {
            total_length: total,
            num_seqs: lengths.len() as i64,
            avg_seq_len: (total / lengths.len() as i64) as u32 as i32,
            min_seq_len: lengths.iter().copied().min().unwrap().max(BLAST_SEQSRC_MINLENGTH),
            first_seq_len: lengths[0],
        }
    }

    /// `-subject` FASTA with `BL2SEQ_LEGACY` set (`CMultiSeqInfo` dbscan_mode = false):
    /// total length 0, every subject is its own database.
    pub fn subjects_legacy(lengths: &[i32]) -> SubjectSource {
        let mut s = SubjectSource::subjects_dbscan(lengths);
        s.total_length = 0;
        s
    }
}

/// Everything the search needs for one blastp query.
#[derive(Clone, Debug)]
pub struct QuerySetup {
    /// `sbp->matrix` (+ `sbp->name`, `loscore`, `hiscore`).
    pub matrix: Matrix,
    /// `sbp->scale_factor` (1.0 for blastp).
    pub scale_factor: f64,
    /// `query_info->contexts[0].query_length`.
    pub query_length: i32,
    /// `query_info->contexts[0].is_valid` after `Blast_ScoreBlkKbpUngappedCalc`.
    pub is_valid: bool,
    /// Search messages NCBI attaches to this query (warnings; text without query prefix).
    pub warnings: Vec<String>,
    /// `sbp->kbp_std[0]` (== `sbp->kbp[0]`): ungapped KA from query composition
    /// (all zero when `!is_valid`).
    pub kbp_std: KarlinBlk,
    /// `sbp->kbp_ideal`.
    pub kbp_ideal: KarlinBlk,
    /// `sbp->kbp_gap_std[0]` (== `sbp->kbp_gap[0]`); None for `-ungapped`.
    pub kbp_gap: Option<KarlinBlk>,
    /// `sbp->gbp` (Spouge FSC) with `db_length` set; None for `-ungapped` or `OLD_FSC`.
    pub gbp: Option<GumbelBlk>,
    /// `scoring_options->gapped_calculation`.
    pub gapped_calculation: bool,
    /// `score_params->gap_open` (scaled).
    pub gap_open: i32,
    /// `score_params->gap_extend` (scaled).
    pub gap_extend: i32,
    /// alpha from `BLAST_GetAlphaBeta` as used by `BLAST_CalcEffLengths`.
    pub alpha: f64,
    /// beta from `BLAST_GetAlphaBeta` as used by `BLAST_CalcEffLengths`.
    pub beta: f64,
    /// `db_length` inside BLAST_CalcEffLengths (after the `-dbsize` override).
    pub db_length: i64,
    /// `db_num_seqs` inside BLAST_CalcEffLengths.
    pub db_num_seqs: i64,
    /// `query_info->contexts[0].length_adjustment`.
    pub length_adjustment: i32,
    /// `query_info->contexts[0].eff_searchsp`.
    pub eff_searchsp: i64,
    /// `word_params->cutoffs[0].x_dropoff_init`.
    pub x_dropoff_init: i32,
    /// `word_params->cutoffs[0].x_dropoff` (== `word_params->x_dropoff_max`).
    pub x_dropoff: i32,
    /// `word_params->cutoffs[0].cutoff_score` (== `word_params->cutoff_score_min`). INT4_MAX for
    /// an invalid query.
    pub ungapped_cutoff_score: i32,
    /// `ext_params->gap_x_dropoff`.
    pub gap_x_dropoff: i32,
    /// `ext_params->gap_x_dropoff_final`.
    pub gap_x_dropoff_final: i32,
    /// `hit_params->cutoffs[0].cutoff_score` (== `hit_params->cutoff_score_min` for a single
    /// query; NCBI takes the minimum over all queries of a batch). INT4_MAX for an invalid query.
    pub cutoff_score: i32,
    /// `hit_params->cutoffs[0].cutoff_score_max`.
    pub cutoff_score_max: i32,
    /// `hit_params->options->expect_value`.
    pub expect: f64,
    /// `hit_params->prelim_evalue`.
    pub prelim_evalue: f64,
    /// `hit_params->restricted_align`.
    pub restricted_align: bool,
    /// `hit_params->do_sum_stats`: always false for the blastp app (CBlastOptionsLocal starts
    /// from calloc and blastp never sets it, so `-ungapped` does not link HSPs either).
    pub do_sum_stats: bool,
    /// `hit_params->link_hsp_params->gap_decay_rate` (0: no link_hsp_params).
    pub gap_decay_rate: f64,
    /// `hit_options->hitlist_size`.
    pub hitlist_size: i32,
    /// `prelim_hitlist_size` (SBlastHitsParametersNew / BlastHSPCollectorParamsNew).
    pub prelim_hitlist_size: i32,
    /// `hsp_num_max` (BlastHspNumMax).
    pub hsp_num_max: i32,
    /// `ext_params->options->compositionBasedStats` (after the IDENTITY reset).
    pub comp_based_stats: u8,
    /// `BlastSeqSrcGetTotLen` as seen by BLAST_PreliminarySearchEngine (`db_length` there);
    /// 0 => every subject is its own database (BLAST_OneSubjectUpdateParameters).
    pub engine_db_length: i64,
    /// `eff_len_options->db_length` (`-dbsize`, 0 = unset).
    pub opt_db_length: i64,
    /// `eff_len_options->searchsp_eff[0]` (`-searchsp`, 0 = unset).
    pub opt_searchsp: i64,
    /// `word_options->gap_trigger` (bits).
    pub gap_trigger_bits: f64,
}

/// Values NCBI recomputes for each subject sequence.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SubjectParams {
    /// `query_info->contexts[0].eff_searchsp` in effect for this subject.
    pub eff_searchsp: i64,
    /// `query_info->contexts[0].length_adjustment` in effect for this subject.
    pub length_adjustment: i32,
    /// `word_params->cutoffs[0].cutoff_score`.
    pub ungapped_cutoff_score: i32,
    /// `word_params->cutoffs[0].x_dropoff`.
    pub x_dropoff: i32,
    /// `hit_params->cutoffs[0].cutoff_score`.
    pub cutoff_score: i32,
    /// `hit_params->cutoffs[0].cutoff_score_max`.
    pub cutoff_score_max: i32,
    /// `hit_params->prelim_evalue`.
    pub prelim_evalue: f64,
}

/// Result of `BLAST_CalcEffLengths` for the single context.
struct EffLengths {
    eff_searchsp: i64,
    length_adjustment: i32,
}

/// Result of `BlastHitSavingParametersUpdate` for the single context.
struct HitCutoffs {
    cutoff_score: i32,
    cutoff_score_max: i32,
    prelim_evalue: f64,
}

/// Result of `BlastInitialWordParametersUpdate` for the single context.
struct WordCutoffs {
    cutoff_score: i32,
    x_dropoff: i32,
}

impl QuerySetup {
    /// Setup for a database search: `avg_subject_len` is `BlastSeqSrcGetAvgSeqLen`.
    pub fn new(
        opts: &SearchOptions,
        query: &Query,
        db: DbStats,
        avg_subject_len: i64,
    ) -> Result<QuerySetup, String> {
        let mut src = SubjectSource::seqdb(db);
        src.avg_seq_len = avg_subject_len as i32;
        QuerySetup::with_source(opts, query, src)
    }

    /// Setup against an explicit subject source (database or `-subject`).
    pub fn with_source(opts: &SearchOptions, query: &Query, src: SubjectSource) -> Result<QuerySetup, String> {
        let gapped = !opts.ungapped;
        let mut warnings = Vec::new();

        if gapped {
            stat::validate_gapped(&opts.matrix, opts.gap_open, opts.gap_extend)?;
        }
        let mut cbs = opts.comp_based_stats;
        if opts.matrix.eq_ignore_ascii_case("identity") && cbs > 0 {
            cbs = 0;
            warnings.push(IDENTITY_CBS_WARNING.to_string());
        }

        let matrix = Matrix::load(&opts.matrix)?;
        let scale_factor = 1.0f64;
        let query_length = query.seq.len() as i32;

        let kbp_ideal = stat::kbp_ideal(&matrix);
        let kbp_std = if query_length > 0 { stat::query_ungapped_kbp(&matrix, &query.seq) } else { None };
        let is_valid = kbp_std.is_some();
        if !is_valid {
            warnings.push(CANT_CALCULATE_UNGAPPED_KA_PARAMS.to_string());
        }
        let kbp_std = kbp_std.unwrap_or_default();

        let (kbp_gap, mut gbp) = if gapped {
            // blast_args.cpp sets OLD_FSC in the environment whenever -searchsp is given.
            let gbp = if std::env::var_os("OLD_FSC").is_none() && opts.searchsp.is_none() {
                Some(stat::gumbel_blk_calc(opts.gap_open, opts.gap_extend, &matrix.name)?)
            } else {
                None
            };
            let kbp_gap = stat::karlin_blk_gapped_calc(opts.gap_open, opts.gap_extend, &matrix.name)?;
            (if is_valid { Some(kbp_gap) } else { None }, gbp)
        } else {
            (None, None)
        };

        let opt_db_length = opts.dbsize.unwrap_or(0);
        let opt_searchsp = opts.searchsp.unwrap_or(0);

        // BLAST_GapAlignSetUp
        let mut total_length = src.total_length;
        if let Some(g) = gbp.as_mut() {
            g.db_length = if opt_db_length != 0 { opt_db_length } else { total_length };
        }
        let num_seqs = if total_length > 0 {
            src.num_seqs
        } else {
            total_length = src.first_seq_len as i64;
            1
        };

        let alpha_beta = stat::get_alpha_beta(&matrix.name, gapped, opts.gap_open, opts.gap_extend, &kbp_std);
        let mut setup = QuerySetup {
            matrix,
            scale_factor,
            query_length,
            is_valid,
            warnings,
            kbp_std,
            kbp_ideal,
            kbp_gap,
            gbp,
            gapped_calculation: gapped,
            gap_open: opts.gap_open * scale_factor as i32,
            gap_extend: opts.gap_extend * scale_factor as i32,
            alpha: alpha_beta.0,
            beta: alpha_beta.1,
            db_length: 0,
            db_num_seqs: num_seqs,
            length_adjustment: 0,
            eff_searchsp: 0,
            x_dropoff_init: 0,
            x_dropoff: 0,
            ungapped_cutoff_score: 0,
            gap_x_dropoff: 0,
            gap_x_dropoff_final: 0,
            cutoff_score: 0,
            cutoff_score_max: 0,
            expect: opts.evalue,
            prelim_evalue: opts.evalue,
            restricted_align: opts.evalue <= RESTRICTED_ALIGNMENT_WORST_EVALUE,
            do_sum_stats: false,
            gap_decay_rate: 0.0,
            hitlist_size: opts.max_target_seqs as i32,
            prelim_hitlist_size: 0,
            // blastp's -max_hsps sets max_hsps_per_subject (applied after the traceback);
            // hit_options->hsp_num_max stays 0, so BlastHspNumMax is INT4_MAX.
            hsp_num_max: i32::MAX,
            comp_based_stats: cbs,
            engine_db_length: src.total_length,
            opt_db_length,
            opt_searchsp,
            gap_trigger_bits: opts.gap_trigger,
        };

        let db_length = if opt_db_length > 0 { opt_db_length } else { total_length };
        setup.db_length = db_length;
        if let Some(el) = setup.calc_eff_lengths(total_length) {
            setup.eff_searchsp = el.eff_searchsp;
            setup.length_adjustment = el.length_adjustment;
        }

        if !setup.is_valid {
            setup.cutoff_score = i32::MAX;
            setup.ungapped_cutoff_score = i32::MAX;
            setup.prelim_hitlist_size = setup.prelim_hitlist_size_calc();
            return Ok(setup);
        }

        // BlastExtensionParametersNew
        if let Some(kg) = setup.kbp_gap {
            setup.gap_x_dropoff = (opts.xdrop_gap * NCBIMATH_LN2 / kg.lambda) as i32;
            setup.gap_x_dropoff_final =
                (opts.xdrop_gap_final * NCBIMATH_LN2 / kg.lambda).max(setup.gap_x_dropoff as f64) as i32;
        }

        // BlastHitSavingParametersNew
        let min_subject_length = if setup.gbp.is_some() {
            src.min_seq_len
        } else {
            (total_length / num_seqs) as i32
        };
        let hc = setup.hit_saving_update(setup.eff_searchsp, min_subject_length, cbs);
        setup.cutoff_score = hc.cutoff_score;
        setup.cutoff_score_max = hc.cutoff_score_max;
        setup.prelim_evalue = hc.prelim_evalue;

        // BlastInitialWordParametersNew
        setup.x_dropoff_init =
            (scale_factor * (opts.xdrop_ungap * NCBIMATH_LN2 / setup.kbp_std.lambda).ceil()) as i32;
        let wc = setup.word_update(src.avg_seq_len as u32, setup.cutoff_score_max);
        setup.ungapped_cutoff_score = wc.cutoff_score;
        setup.x_dropoff = wc.x_dropoff;

        setup.prelim_hitlist_size = setup.prelim_hitlist_size_calc();
        Ok(setup)
    }

    /// `prelim_hitlist_size` from SBlastHitsParametersNew / BlastHSPCollectorParamsNew.
    fn prelim_hitlist_size_calc(&self) -> i32 {
        let mut p = self.hitlist_size;
        if self.comp_based_stats != 0 {
            p = p * 2 + 50;
        } else if self.gapped_calculation {
            p = (2 * p).min(p + 50);
        }
        p.max(10)
    }

    /// Port of `BLAST_CalcEffLengths` for the single context with `real_db_length`; None when
    /// NCBI returns early (no db length and no `-searchsp`).
    fn calc_eff_lengths(&self, real_db_length: i64) -> Option<EffLengths> {
        let db_length = if self.opt_db_length > 0 { self.opt_db_length } else { real_db_length };
        if db_length == 0 && self.opt_searchsp <= 0 {
            return None;
        }
        let db_num_seqs = self.db_num_seqs as i32;
        let mut effective_search_space = self.opt_searchsp;
        let mut length_adjustment = 0;
        if self.is_valid && self.query_length > 0 {
            let kbp = if self.gapped_calculation { self.kbp_gap.unwrap() } else { self.kbp_std };
            let (la, _) = stat::compute_length_adjustment(
                kbp.k,
                kbp.log_k,
                self.alpha / kbp.lambda,
                self.beta,
                self.query_length,
                db_length,
                db_num_seqs,
            );
            length_adjustment = la;
            if effective_search_space == 0 {
                let mut effective_db_length = db_length - db_num_seqs as i64 * length_adjustment as i64;
                if effective_db_length <= 0 {
                    effective_db_length = 1;
                }
                effective_search_space = effective_db_length * (self.query_length - length_adjustment) as i64;
            }
        }
        Some(EffLengths { eff_searchsp: effective_search_space, length_adjustment })
    }

    /// Port of `BlastHitSavingParametersUpdate` (blastp, single valid context).
    fn hit_saving_update(&self, eff_searchsp: i64, avg_subject_length: i32, cbs: u8) -> HitCutoffs {
        let kbp = self.kbp_gap.unwrap_or(self.kbp_std);
        let evalue = self.expect;
        let mut prelim_evalue = evalue;
        let new_cutoff = match self.gbp {
            Some(g) if g.filled => {
                let cbs_stretch = if cbs > 1 { 5.0 } else { 1.0 };
                prelim_evalue = cbs_stretch * evalue;
                stat::spouge_e_to_s(cbs_stretch * evalue, &kbp, &g, self.query_length, avg_subject_length)
            }
            _ => {
                let mut s = 1;
                let mut e = evalue;
                stat::cutoffs(&mut s, &mut e, &kbp, eff_searchsp, false, 0.0);
                s
            }
        };
        let sf = self.scale_factor as i32;
        HitCutoffs { cutoff_score: new_cutoff * sf, cutoff_score_max: new_cutoff * sf, prelim_evalue }
    }

    /// Port of `BlastInitialWordParametersUpdate` (blastp, single valid context).
    fn word_update(&self, subj_length: u32, hit_cutoff_score_max: i32) -> WordCutoffs {
        let mut gap_trigger = i32::MAX;
        if self.kbp_std.is_valid() {
            gap_trigger =
                ((self.gap_trigger_bits * NCBIMATH_LN2 + self.kbp_std.log_k) / self.kbp_std.lambda) as i32;
        }
        let mut new_cutoff;
        if !self.gapped_calculation {
            let mut cutoff_e = CUTOFF_E_BLASTP;
            let searchsp = (subj_length as u64).min(self.query_length as u64) * subj_length as u64;
            new_cutoff = 1;
            stat::cutoffs(&mut new_cutoff, &mut cutoff_e, &self.kbp_std, searchsp as i64, true, self.gap_decay_rate);
            new_cutoff = new_cutoff.min(gap_trigger);
        } else {
            new_cutoff = gap_trigger;
        }
        new_cutoff *= self.scale_factor as i32;
        new_cutoff = new_cutoff.min(hit_cutoff_score_max);
        let x_dropoff = if self.x_dropoff_init == 0 { new_cutoff } else { self.x_dropoff_init };
        WordCutoffs { cutoff_score: new_cutoff, x_dropoff }
    }

    /// Per-subject parameters: BLAST_OneSubjectUpdateParameters when `engine_db_length == 0`
    /// (legacy bl2seq, `BL2SEQ_LEGACY`); for a database or default `-subject` (db-scan) search
    /// NCBI recomputes nothing and the query-level values are returned.
    pub fn subject_update(&self, subject_len: i32) -> SubjectParams {
        let mut p = SubjectParams {
            eff_searchsp: self.eff_searchsp,
            length_adjustment: self.length_adjustment,
            ungapped_cutoff_score: self.ungapped_cutoff_score,
            x_dropoff: self.x_dropoff,
            cutoff_score: self.cutoff_score,
            cutoff_score_max: self.cutoff_score_max,
            prelim_evalue: self.prelim_evalue,
        };
        if !self.is_valid {
            return p;
        }
        if self.engine_db_length == 0 {
            if let Some(el) = self.calc_eff_lengths(subject_len as i64) {
                p.eff_searchsp = el.eff_searchsp;
                p.length_adjustment = el.length_adjustment;
            }
            let hc = self.hit_saving_update(p.eff_searchsp, subject_len, 0);
            p.cutoff_score = hc.cutoff_score;
            p.cutoff_score_max = hc.cutoff_score_max;
            p.prelim_evalue = hc.prelim_evalue;
            let wc = self.word_update(subject_len as u32, hc.cutoff_score_max);
            p.ungapped_cutoff_score = wc.cutoff_score;
            p.x_dropoff = wc.x_dropoff;
        }
        p
    }

    /// Statistics block for the `-outfmt 0` footer. Mapping of the Gumbel values (the footer
    /// prints `a_un alpha_un` on the ungapped line and `a Alpha Sigma` on the gapped line):
    /// `alpha` = `gbp->a`, `alpha_v` = `gbp->Alpha`, `sigma` = `gbp->Sigma`, `beta` =
    /// `gbp->a_un`; use `self.gbp` directly for `Alpha_un`.
    pub fn query_stats(&self) -> QueryStats {
        let kg = self.kbp_gap.unwrap_or_default();
        let g = self.gbp.unwrap_or_default();
        QueryStats {
            ungapped_lambda: self.kbp_std.lambda,
            ungapped_k: self.kbp_std.k,
            ungapped_h: self.kbp_std.h,
            gapped_lambda: kg.lambda,
            gapped_k: kg.k,
            gapped_h: kg.h,
            alpha: g.a,
            beta: g.a_un,
            alpha_v: g.alpha,
            sigma: g.sigma,
            length_adjustment: self.length_adjustment,
            eff_searchsp: self.eff_searchsp,
            gap_open: self.gap_open,
            gap_extend: self.gap_extend,
        }
    }
}
