//! Traceback stage for blastp: port of blast_traceback.c (BLAST_ComputeTraceback_MT,
//! Blast_TracebackFromHSPList, s_HSPListPostTracebackUpdate, s_FilterBlastResults,
//! s_BlastPruneExtraHits) plus the HSP-stream ordering it reads from (blast_hspstream.c).
//!
//! Composition-based statistics (comp_based_stats 1/2/3) and `-use_sw_tback` are routed to
//! `crate::kappa` exactly like BLAST_ComputeTraceback_MT does.
//!
//! Parallelism contract: `traceback_subject` is a pure function of (query, subject, prelim
//! HSP list); `finish_results` is the deterministic merge.

pub(crate) mod deps;

pub use deps::{evalue_compare_hsp_lists, score_compare_hsps, GapAlignResult, GapParams, ScoreMatrix};

use crate::gapalign::GapAligner;
pub(crate) use deps as prim;

use crate::setup::QuerySetup;
use crate::types::{Hsp, HspList, Query, QueryResult, SearchOptions};

/// Source of subject residues (NCBIstdaa, no sentinels) by ordinal id.
pub trait SubjectSeqs: Sync {
    fn subject(&self, oid: u32) -> &[u8];
}

impl<T: AsRef<[u8]> + Sync> SubjectSeqs for [T] {
    fn subject(&self, oid: u32) -> &[u8] {
        self[oid as usize].as_ref()
    }
}

impl<T: AsRef<[u8]> + Sync> SubjectSeqs for Vec<T> {
    fn subject(&self, oid: u32) -> &[u8] {
        self[oid as usize].as_ref()
    }
}

/// Everything the traceback of one query needs.
#[derive(Clone, Copy)]
pub struct TracebackCtx<'a> {
    pub setup: &'a QuerySetup,
    pub opts: &'a SearchOptions,
    /// Query residues (NCBIstdaa, no sentinels).
    pub query: &'a [u8],
}

/// Order in which BLAST_ComputeTraceback_MT / Blast_RedoAlignmentCore_MT read the prelim HSP
/// lists of one query out of the HSP stream (BlastHSPStreamClose + BlastHSPStreamRead /
/// BlastHSPStreamBatchRead). `prelim` is the query's prelim hit list as it sits in
/// `hsp_stream->results` after the collector's finalisation.
pub fn stream_read_order(mut prelim: Vec<HspList>, comp_based_stats: u8) -> Vec<HspList> {
    prelim.retain(|l| !l.hsps.is_empty());
    if comp_based_stats != 0 {
        // Blast_HSPResultsReverseSort (sort_on_read) then read from the end.
        prelim.sort_by(|a, b| evalue_compare_hsp_lists(b, a));
        prelim.reverse();
    } else {
        // qsort by decreasing oid, then read from the end.
        prelim.sort_by(|a, b| b.oid.cmp(&a.oid));
        prelim.reverse();
    }
    prelim
}

/// `hit_params->options` values used by the traceback.
fn percent_identity(_opts: &SearchOptions) -> f64 {
    0.0
}

fn min_hit_length(_opts: &SearchOptions) -> i32 {
    0
}

/// Port of Blast_TracebackFromHSPList (blast_traceback.c, protein, non-SW, non-greedy path)
/// including s_HSPListPostTracebackUpdate. Returns the final HSP list for this subject
/// (possibly empty).
pub fn traceback_subject(ctx: &TracebackCtx, subject: &[u8], mut hsp_list: HspList) -> HspList {
    let setup = ctx.setup;
    let query = ctx.query;
    let query_length = query.len() as i32;
    let subject_length = subject.len() as i32;
    if hsp_list.hsps.is_empty() {
        return hsp_list;
    }
    assert!(
        prim::hsps_sorted_by_score(&hsp_list.hsps),
        "Blast_TracebackFromHSPList: prelim HSP list not sorted by score (oid {})",
        hsp_list.oid
    );
    let kbp = setup.kbp_gap.as_ref().expect("traceback requires a gapped Karlin block");
    let gp = GapParams {
        matrix: &setup.matrix.s,
        gap_open: setup.gap_open,
        gap_extend: setup.gap_extend,
        x_dropoff: setup.gap_x_dropoff_final,
    };
    let mut aligner = GapAligner::new();
    let mut tree = prim::IntervalTree::new(query_length + 1, subject_length + 1);
    let input = std::mem::take(&mut hsp_list.hsps);
    let mut kept: Vec<Hsp> = Vec::with_capacity(input.len());
    for mut hsp in input {
        if tree.contains_hsp(&hsp, 0) {
            continue;
        }
        let (q_start, s_start);
        if hsp.query.gapped_start == 0 && hsp.subject.gapped_start == 0 {
            match prim::get_offsets_for_gapped_alignment(query, subject, gp.matrix, &hsp) {
                None => continue,
                Some((q, s)) => {
                    hsp.query.gapped_start = q;
                    hsp.subject.gapped_start = s;
                    q_start = q;
                    s_start = s;
                }
            }
        } else {
            q_start = hsp.query.gapped_start;
            s_start = hsp.subject.gapped_start;
        }
        let (s_start, adjusted_s_length, start_shift) =
            prim::adjust_subject_range(s_start, subject_length, q_start, query_length);
        let adjusted_subject = &subject[start_shift as usize..(start_shift + adjusted_s_length) as usize];
        hsp.subject.gapped_start = s_start;

        let ga = prim::gapped_alignment_with_traceback(&mut aligner, &gp, query, adjusted_subject, q_start, s_start);
        hsp_update_with_traceback(&mut hsp, ga);

        let align_length = prim::num_identities_and_positives(query, adjusted_subject, &mut hsp, gp.matrix);
        if prim::hsp_test(&hsp, percent_identity(ctx.opts), min_hit_length(ctx.opts), align_length) {
            continue;
        }
        prim::hsp_adjust_subject_offset(&mut hsp, start_shift);
        tree.add_hsp(&hsp);
        kept.push(hsp);
    }
    hsp_list.hsps = kept;

    prim::purge_hsps_with_common_endpoints(&mut hsp_list);
    prim::hsp_list_sort_by_score(&mut hsp_list);

    tree.reset();
    let kept = std::mem::take(&mut hsp_list.hsps);
    for hsp in kept {
        if tree.contains_hsp(&hsp, 0) {
            continue;
        }
        tree.add_hsp(&hsp);
        hsp_list.hsps.push(hsp);
    }

    // s_HSPListPostTracebackUpdate
    let (eff_searchsp, _) = subject_params(setup, subject_length);
    prim::hsp_list_get_evalues(&mut hsp_list, query_length, subject_length, kbp, setup.gbp.as_ref(), eff_searchsp);
    prim::hsp_list_reap_by_evalue(&mut hsp_list, setup.expect);
    hsp_list_rescale_scores(&mut hsp_list, setup.scale_factor);
    prim::hsp_list_get_bit_scores(&mut hsp_list, kbp);
    hsp_list
}

/// eff_searchsp / length_adjustment in effect for a subject (BLAST_OneSubjectUpdateParameters
/// for per-subject databases).
pub(crate) fn subject_params(setup: &QuerySetup, subject_length: i32) -> (i64, i32) {
    if per_subject_db(setup) {
        let sp = setup.subject_update(subject_length);
        (sp.eff_searchsp, sp.length_adjustment)
    } else {
        (setup.eff_searchsp, setup.length_adjustment)
    }
}

/// Port of Blast_HSPUpdateWithTraceback.
fn hsp_update_with_traceback(hsp: &mut Hsp, ga: GapAlignResult) {
    hsp.score = ga.score;
    hsp.query.offset = ga.query_start;
    hsp.subject.offset = ga.subject_start;
    hsp.query.end = ga.query_stop;
    hsp.subject.end = ga.subject_stop;
    hsp.gap_info = ga.edit_script;
}

/// Port of s_HSPListRescaleScores (blast_traceback.c).
fn hsp_list_rescale_scores(l: &mut HspList, scale_factor: f64) {
    for hsp in l.hsps.iter_mut() {
        hsp.score = ((hsp.score as f64 + 0.5 * scale_factor) / scale_factor) as i32;
    }
    prim::hsp_list_sort_by_score(l);
}

/// Result-level steps of BLAST_ComputeTraceback_MT after the per-subject traceback:
/// Blast_HSPResultsInsertHSPList (hitlist_size), Blast_HSPResultsSortByEvalue,
/// s_FilterBlastResults (-max_hsps) and s_BlastPruneExtraHits. `lists` must be in stream
/// read order and contain only non-empty lists.
pub fn finish_results(ctx: &TracebackCtx, lists: Vec<HspList>) -> Vec<HspList> {
    let hitlist_size = ctx.setup.hitlist_size as usize;
    let mut hl = prim::HitList::new(hitlist_size);
    for l in lists {
        if !l.hsps.is_empty() {
            hl.update(l);
        }
    }
    finish_hit_list(ctx.setup, ctx.opts, hl.hsp_lists)
}

/// Blast_HSPResultsSortByEvalue + s_FilterBlastResults + s_BlastPruneExtraHits for one
/// query's hit list.
pub fn finish_hit_list(setup: &QuerySetup, opts: &SearchOptions, mut lists: Vec<HspList>) -> Vec<HspList> {
    if !per_subject_db(setup) {
        lists.sort_by(evalue_compare_hsp_lists);
        hit_list_purge(&mut lists);
    }
    if let Some(m) = opts.max_hsps {
        for l in lists.iter_mut() {
            prim::trim_hsp_list_by_max_hsps(l, m);
        }
    }
    lists.truncate(setup.hitlist_size as usize);
    lists
}

/// Port of s_BlastHitListPurge: drop everything from the first empty list on.
fn hit_list_purge(lists: &mut Vec<HspList>) {
    if let Some(p) = lists.iter().position(|l| l.hsps.is_empty()) {
        lists.truncate(p);
    }
}

/// Full traceback stage for one query (BLAST_ComputeTraceback_MT, single-query batch).
pub fn traceback_query(
    setup: &QuerySetup,
    query: &Query,
    subjects: &dyn SubjectSeqs,
    prelim: Vec<HspList>,
    opts: &SearchOptions,
) -> Result<QueryResult, String> {
    let mut r = traceback_batch(&[(setup, query)], subjects, vec![prelim], opts)?;
    Ok(r.pop().expect("one query in, one result out"))
}

/// Full traceback stage for one query batch (BLAST_ComputeTraceback_MT). With
/// composition-based statistics the batch composition matters: early termination looks at
/// the heaps of every query of the batch (blastp batches queries up to 10000 residues).
/// `prelim[i]` is query i's prelim hit list; results carry the batch-local query index.
pub fn traceback_batch(
    queries: &[(&QuerySetup, &Query)],
    subjects: &dyn SubjectSeqs,
    prelim: Vec<Vec<HspList>>,
    opts: &SearchOptions,
) -> Result<Vec<QueryResult>, String> {
    if opts.culling_limit.is_some() {
        return Err("traceback: -culling_limit is not supported".into());
    }
    if queries.len() != prelim.len() {
        return Err("traceback: one prelim hit list per query required".into());
    }
    if queries.iter().any(|(s, _)| !s.gapped_calculation) {
        return Err("traceback: ungapped search has no traceback stage".into());
    }
    let kappa = queries.iter().any(|(s, _)| s.comp_based_stats > 0) || opts.use_sw_tback;
    let hits: Vec<Vec<HspList>> = if kappa {
        let kq: Vec<crate::kappa::KappaQuery> =
            queries.iter().map(|(setup, q)| crate::kappa::KappaQuery { setup, opts, query: &q.seq }).collect();
        crate::kappa::redo_alignment_batch(&kq, subjects, prelim)?
    } else {
        queries
            .iter()
            .zip(prelim)
            .map(|((setup, q), lists)| {
                let ctx = TracebackCtx { setup, opts, query: &q.seq };
                let mut done = Vec::with_capacity(lists.len());
                for l in stream_read_order(lists, 0) {
                    let r = traceback_subject(&ctx, subjects.subject(l.oid), l);
                    if !r.hsps.is_empty() {
                        done.push(r);
                    }
                }
                finish_results(&ctx, done)
            })
            .collect()
    };
    Ok(hits
        .into_iter()
        .zip(queries)
        .enumerate()
        .map(|(i, (hits, (setup, _)))| QueryResult { query_index: i, hits, stats: setup.query_stats() })
        .collect())
}


/// `BlastSeqSrcGetTotLen(seq_src) == 0`: every subject is its own database (legacy bl2seq).
pub(crate) fn per_subject_db(setup: &QuerySetup) -> bool {
    setup.engine_db_length == 0
}
