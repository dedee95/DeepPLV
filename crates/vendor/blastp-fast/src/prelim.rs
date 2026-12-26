//! Preliminary search for one blastp query: the per-subject core of
//! `s_BlastSearchEngineCore` / `s_BlastSearchEngineOneContext` / `BLAST_PreliminarySearchEngine`
//! (blast_engine.c) and the prelim hit list of hspfilter_collector.c (`Blast_HitListUpdate`).
//!
//! `PrelimSearcher::search_subject` is the work for one subject and is thread-safe (`&self`
//! plus a per-thread `Workspace`). `PrelimCollector` reproduces the bounded hit-list heap
//! independently of the order in which subjects arrive: `s_EvalueCompareHSPLists` is a total
//! order (oid is the last key), so the kept set is the top `prelim_hitlist_size` lists in
//! that order, and the lists are e-value sorted iff the heap ever overflowed.

use crate::gapalign::{
    get_gapped_score_with, prot_gapped_alignment_packed, GapAligner, GapCosts, GappedAlignment, GappedScoreParams,
    PackedMatrix,
};
use crate::hits::{
    evalue_comp, evalue_compare_hsp_lists, get_best_evalue, hsp_get_num_identities_and_positives,
    hsp_list_get_bit_scores_kbp, hsp_list_get_evalues, hsp_list_purge_hsps_with_common_endpoints,
    hsp_list_reap_by_prelim_evalue, hsp_list_sort_by_evalue, hsp_list_sort_by_score, hsp_test,
};
use crate::itree::IntervalTree;
use crate::lookup::{AaLookup, ScoreMatrix};
use crate::setup::QuerySetup;
use crate::stat::{karlin_s_to_e_simple, spouge_s_to_e, KarlinBlk};
use crate::types::{Hsp, HspList, InitHsp, SearchOptions, Seg};
use crate::ungapped::{aa_word_finder, UngappedCutoffs, WordFinderScratch};
use std::cmp::Ordering as CmpOrdering;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

/// `MAX_DBSEQ_LEN` (blast_gapalign.h): longer subjects are split into chunks by
/// `s_GetNextSubjectChunk`, which is not ported.
pub const MAX_DBSEQ_LEN: usize = 5_000_000;

/// Per-query state built once: lookup table and search parameters.
#[derive(Clone, Debug)]
pub struct PrelimSearcher {
    pub setup: QuerySetup,
    pub query: Vec<u8>,
    pub lookup: AaLookup,
    pub packed_mat: PackedMatrix,
    /// `word_options->window_size`.
    pub window_size: i32,
}

/// Per-thread mutable state (`BlastCoreAuxStruct`: diagonal table, offset pairs, init hit
/// list, gapped alignment memory).
pub struct Workspace {
    pub word: WordFinderScratch,
    pub aligner: GapAligner,
    pub tree: IntervalTree,
}

/// Per-subject cutoffs in effect (`word_params->cutoffs[0]`, `hit_params`, eff. lengths).
#[derive(Clone, Copy, Debug)]
struct SubjectCutoffs {
    word: UngappedCutoffs,
    cutoff_score: i32,
    prelim_evalue: f64,
    eff_searchsp: i64,
}

impl PrelimSearcher {
    /// Builds the lookup table over the whole query (`lookup_segments` = one range; no
    /// query masking is applied here) and captures the parameters.
    pub fn new(opts: &SearchOptions, setup: &QuerySetup, query: &[u8]) -> Result<Self, String> {
        let locations = if query.is_empty() {
            Vec::new()
        } else {
            vec![(0, query.len() as i32 - 1)]
        };
        Self::with_locations(opts, setup, query, &locations)
    }

    /// As `new`, indexing only the given inclusive query ranges (`lookup_segments`).
    pub fn with_locations(
        opts: &SearchOptions,
        setup: &QuerySetup,
        query: &[u8],
        locations: &[(i32, i32)],
    ) -> Result<Self, String> {
        if setup.do_sum_stats {
            return Err("sum statistics (BLAST_LinkHsps) are not supported".into());
        }
        if setup.hsp_num_max != i32::MAX {
            return Err("hsp_num_max limits are not supported".into());
        }
        let lookup = AaLookup::new(
            &setup.matrix.s,
            query,
            locations,
            opts.word_size,
            opts.threshold,
        )?;
        let packed_mat = PackedMatrix::from_score_matrix(&setup.matrix.s);
        Ok(PrelimSearcher {
            setup: setup.clone(),
            query: query.to_vec(),
            lookup,
            packed_mat,
            window_size: opts.window_size,
        })
    }

    pub fn new_workspace(&self) -> Workspace {
        Workspace {
            word: WordFinderScratch::new(&self.lookup, self.query.len() as i32, self.window_size),
            aligner: GapAligner::new(),
            tree: IntervalTree::new(0, self.query.len() as i32 + 1, 0, 1),
        }
    }

    #[inline]
    fn matrix(&self) -> &ScoreMatrix {
        &self.setup.matrix.s
    }

    fn cutoffs(&self, subject_len: usize) -> SubjectCutoffs {
        let s = &self.setup;
        if s.engine_db_length == 0 {
            let p = s.subject_update(subject_len as i32);
            SubjectCutoffs {
                word: UngappedCutoffs {
                    x_dropoff: p.x_dropoff,
                    cutoff_score: p.ungapped_cutoff_score,
                },
                cutoff_score: p.cutoff_score,
                prelim_evalue: p.prelim_evalue,
                eff_searchsp: p.eff_searchsp,
            }
        } else {
            SubjectCutoffs {
                word: UngappedCutoffs {
                    x_dropoff: s.x_dropoff,
                    cutoff_score: s.ungapped_cutoff_score,
                },
                cutoff_score: s.cutoff_score,
                prelim_evalue: s.prelim_evalue,
                eff_searchsp: s.eff_searchsp,
            }
        }
    }

    /// Word finder stage alone (`BlastAaWordFinder` incl. `Blast_InitHitListSortByScore`):
    /// initial hits for one subject in NCBI order. A GPU seeding kernel must reproduce this.
    pub fn word_hits<'w>(&self, ws: &'w mut Workspace, subject: &[u8]) -> &'w [InitHsp] {
        let c = self.cutoffs(subject.len());
        self.run_word_finder(ws, subject, c.word);
        &ws.word.init_hits
    }

    fn run_word_finder(&self, ws: &mut Workspace, subject: &[u8], cutoffs: UngappedCutoffs) {
        assert!(
            subject.len() <= MAX_DBSEQ_LEN,
            "subject longer than MAX_DBSEQ_LEN needs chunking, which is not ported"
        );
        aa_word_finder(
            &self.lookup,
            &self.query,
            subject,
            cutoffs,
            &mut ws.word,
        );
    }

    /// Full prelim stage for one subject: `s_BlastSearchEngineCore` plus the ungapped
    /// post-processing of `BLAST_PreliminarySearchEngine`. Returns the HSP list that NCBI
    /// writes to the HSP stream (None when nothing survives).
    pub fn search_subject(&self, ws: &mut Workspace, oid: u32, subject: &[u8]) -> Option<HspList> {
        let c = self.cutoffs(subject.len());
        self.run_word_finder(ws, subject, c.word);
        self.finish_subject(ws, oid, subject, c)
    }

    /// Continues `search_subject` from externally computed initial hits without copying them.
    pub fn search_subject_from_hits_ref(
        &self,
        ws: &mut Workspace,
        oid: u32,
        subject: &[u8],
        init_hits: &[InitHsp],
    ) -> Option<HspList> {
        let c = self.cutoffs(subject.len());
        self.finish_subject_hits(ws, oid, subject, c, init_hits, None)
    }

    /// Continues `search_subject` from externally computed initial hits (e.g. a GPU word
    /// finder); `init_hits` must equal what `word_hits` returns for this subject.
    pub fn search_subject_from_hits(
        &self,
        ws: &mut Workspace,
        oid: u32,
        subject: &[u8],
        init_hits: &[InitHsp],
    ) -> Option<HspList> {
        let c = self.cutoffs(subject.len());
        ws.word.init_hits.clear();
        ws.word.init_hits.extend_from_slice(init_hits);
        self.finish_subject(ws, oid, subject, c)
    }

    /// `search_subject_from_hits` with precomputed score-only gapped extensions:
    /// `ext(aligner, q_off, s_off, restricted)` must equal `prot_gapped_alignment`.
    pub fn search_subject_from_hits_with(
        &self,
        ws: &mut Workspace,
        oid: u32,
        subject: &[u8],
        init_hits: &[InitHsp],
        ext: &mut dyn FnMut(&mut GapAligner, i32, i32, bool) -> GappedAlignment,
    ) -> Option<HspList> {
        let c = self.cutoffs(subject.len());
        ws.word.init_hits.clear();
        ws.word.init_hits.extend_from_slice(init_hits);
        self.finish_subject_with(ws, oid, subject, c, Some(ext))
    }

    /// Gapped-stage parameters for this subject (as `finish_subject` builds them).
    pub fn gapped_params(&self, subject_len: usize) -> GappedScoreParams {
        let c = self.cutoffs(subject_len);
        let s = &self.setup;
        GappedScoreParams {
            costs: GapCosts { gap_open: s.gap_open, gap_extend: s.gap_extend, x_dropoff: s.gap_x_dropoff },
            cutoff_score: c.cutoff_score,
            restricted_align: s.restricted_align,
            low_score: None,
            min_diag_separation: 0,
            context: 0,
        }
    }

    /// Ungapped word-finder cutoffs in effect for a subject of this length.
    pub fn word_cutoffs(&self, subject_len: usize) -> UngappedCutoffs {
        self.cutoffs(subject_len).word
    }

    /// (x_dropoff, cutoff_score) of the ungapped word finder, when they do not depend on
    /// the subject (database searches); None for per-subject (legacy bl2seq) parameters.
    pub fn fixed_word_cutoffs(&self) -> Option<(i32, i32)> {
        (self.setup.engine_db_length != 0).then_some((self.setup.x_dropoff, self.setup.ungapped_cutoff_score))
    }

    /// Completes the gapped preliminary stage from pre-collected gapped HSPs (identical to the
    /// tail of `finish_subject_with` for `gapped_calculation == true`).
    pub fn finish_gapped_hsp_list(&self, oid: u32, subject_len: usize, hsps: Vec<Hsp>) -> Option<HspList> {
        if hsps.is_empty() {
            return None;
        }
        let c = self.cutoffs(subject_len);
        let mut list = HspList {
            oid,
            query_index: 0,
            hsps,
            best_evalue: 0.0,
        };
        hsp_list_purge_hsps_with_common_endpoints(&mut list);
        hsp_list_sort_by_score(&mut list);
        if list.hsps.is_empty() {
            return None;
        }
        self.get_evalues(&mut list, subject_len as i32, c.eff_searchsp);
        hsp_list_reap_by_prelim_evalue(&mut list, c.prelim_evalue);
        if list.hsps.is_empty() {
            return None;
        }
        Some(list)
    }

    fn finish_subject(
        &self,
        ws: &mut Workspace,
        oid: u32,
        subject: &[u8],
        c: SubjectCutoffs,
    ) -> Option<HspList> {
        self.finish_subject_with(ws, oid, subject, c, None)
    }

    #[allow(clippy::type_complexity)]
    fn finish_subject_with(
        &self,
        ws: &mut Workspace,
        oid: u32,
        subject: &[u8],
        c: SubjectCutoffs,
        ext: Option<&mut dyn FnMut(&mut GapAligner, i32, i32, bool) -> GappedAlignment>,
    ) -> Option<HspList> {
        let init_hits = std::mem::take(&mut ws.word.init_hits);
        let res = self.finish_subject_hits(ws, oid, subject, c, &init_hits, ext);
        ws.word.init_hits = init_hits;
        res
    }

    #[allow(clippy::type_complexity)]
    fn finish_subject_hits(
        &self,
        ws: &mut Workspace,
        oid: u32,
        subject: &[u8],
        c: SubjectCutoffs,
        init_hits: &[InitHsp],
        ext: Option<&mut dyn FnMut(&mut GapAligner, i32, i32, bool) -> GappedAlignment>,
    ) -> Option<HspList> {
        if init_hits.is_empty() {
            return None;
        }
        let s = &self.setup;
        let mut list = HspList {
            oid,
            query_index: 0,
            hsps: Vec::new(),
            best_evalue: 0.0,
        };

        if s.gapped_calculation {
            let params = GappedScoreParams {
                costs: GapCosts {
                    gap_open: s.gap_open,
                    gap_extend: s.gap_extend,
                    x_dropoff: s.gap_x_dropoff,
                },
                cutoff_score: c.cutoff_score,
                restricted_align: s.restricted_align,
                low_score: None,
                min_diag_separation: 0,
                context: 0,
            };
            match ext {
                Some(ext) => {
                    get_gapped_score_with(
                        &mut ws.aligner,
                        &mut ws.tree,
                        &self.query,
                        subject,
                        self.matrix(),
                        &params,
                        init_hits,
                        &mut list,
                        ext,
                    );
                }
                None => {
                    let packed = &self.packed_mat;
                    let query = &self.query;
                    let costs = &params.costs;
                    get_gapped_score_with(
                        &mut ws.aligner,
                        &mut ws.tree,
                        query,
                        subject,
                        self.matrix(),
                        &params,
                        init_hits,
                        &mut list,
                        &mut |al, q_off, s_off, restricted| {
                            prot_gapped_alignment_packed(al, query, subject, q_off, s_off, packed, costs, restricted)
                        },
                    );
                }
            }
            hsp_list_purge_hsps_with_common_endpoints(&mut list);
            hsp_list_sort_by_score(&mut list);
        } else {
            get_ungapped_hsp_list(init_hits, &mut list);
        }

        if list.hsps.is_empty() {
            return None;
        }

        let stat_length = subject.len() as i32;
        self.get_evalues(&mut list, stat_length, c.eff_searchsp);
        hsp_list_reap_by_prelim_evalue(&mut list, c.prelim_evalue);
        if list.hsps.is_empty() {
            return None;
        }

        if !s.gapped_calculation {
            self.reevaluate_ungapped(&mut list, subject);
            self.get_evalues(&mut list, stat_length, c.eff_searchsp);
            hsp_list_reap_by_prelim_evalue(&mut list, c.prelim_evalue);
            hsp_list_get_bit_scores_kbp(&mut list, self.kbp());
            if list.hsps.is_empty() {
                return None;
            }
        }
        Some(list)
    }

    fn kbp(&self) -> &KarlinBlk {
        if self.setup.gapped_calculation {
            self.setup
                .kbp_gap
                .as_ref()
                .expect("gapped search without gapped Karlin block")
        } else {
            &self.setup.kbp_std
        }
    }

    /// Port of `Blast_HSPListGetEvalues` (blastp: one context, scale factor 1, no gap decay).
    fn get_evalues(&self, list: &mut HspList, subject_length: i32, eff_searchsp: i64) {
        let kbp = *self.kbp();
        let qlen = self.setup.query_length;
        let gbp = self.setup.gbp.as_ref();
        hsp_list_get_evalues(list, self.setup.gapped_calculation, false, |score, _| match gbp {
            Some(g) => spouge_s_to_e(score, &kbp, g, qlen, subject_length),
            None => karlin_s_to_e_simple(score, &kbp, eff_searchsp),
        });
    }

    /// Port of `Blast_HSPListReevaluateUngapped` for a protein subject: identities and
    /// positives (`Blast_HSPGetNumIdentitiesAndPositives`), `Blast_HSPTest` with the default
    /// (disabled) percent identity / length filters, then `Blast_HSPListSortByScore`.
    fn reevaluate_ungapped(&self, list: &mut HspList, subject: &[u8]) {
        let m = self.matrix();
        list.hsps.retain_mut(|h| {
            let align_length = hsp_get_num_identities_and_positives(&self.query, subject, h, Some(m))
                .expect("Blast_HSPGetNumIdentitiesAndPositives failed");
            !hsp_test(h, 0.0, 0, align_length)
        });
        hsp_list_sort_by_score(list);
    }
}

/// Port of `BLAST_GetUngappedHSPList` (blast_gapalign.c) for one context at offset 0.
fn get_ungapped_hsp_list(init_hits: &[InitHsp], list: &mut HspList) {
    for ih in init_hits {
        let Some(u) = ih.ungapped else { continue };
        list.hsps.push(Hsp {
            score: u.score,
            query: Seg {
                offset: u.q_start,
                end: u.length + u.q_start,
                gapped_start: ih.q_off,
            },
            subject: Seg {
                offset: u.s_start,
                end: u.length + u.s_start,
                gapped_start: ih.s_off,
            },
            context: 0,
            ..Hsp::default()
        });
    }
    hsp_list_sort_by_score(list);
}

/// Prelim hit list for one query (`BlastHitList` fed by `s_BlastHSPCollectorRun` /
/// `Blast_HitListUpdate`), insensitive to the order of `add` / `merge` calls.
#[derive(Clone, Debug)]
pub struct PrelimCollector {
    /// `hsplist_max` (prelim_hitlist_size).
    pub max: usize,
    /// Number of HSP lists offered so far.
    pub total: usize,
    kept: Vec<HspList>,
}

impl PrelimCollector {
    pub fn new(prelim_hitlist_size: i32) -> PrelimCollector {
        assert!(prelim_hitlist_size > 0);
        PrelimCollector {
            max: prelim_hitlist_size as usize,
            total: 0,
            kept: Vec::new(),
        }
    }

    /// `Blast_HitListUpdate` for one subject's HSP list.
    pub fn add(&mut self, mut list: HspList) {
        if list.hsps.is_empty() {
            return;
        }
        list.best_evalue = get_best_evalue(&list);
        self.total += 1;
        self.kept.push(list);
        if self.kept.len() >= 2 * self.max + 64 {
            self.shrink();
        }
    }

    /// Absorbs another collector (e.g. from another thread).
    pub fn merge(&mut self, other: PrelimCollector) {
        assert_eq!(self.max, other.max);
        self.total += other.total;
        self.kept.extend(other.kept);
        if self.kept.len() >= 2 * self.max + 64 {
            self.shrink();
        }
    }

    /// Only reached when `total > max`: the NCBI heap has overflowed, so every list it
    /// keeps was e-value sorted.
    fn shrink(&mut self) {
        debug_assert!(self.total > self.max);
        for l in &mut self.kept {
            hsp_list_sort_by_evalue(l);
            l.best_evalue = get_best_evalue(l);
        }
        if self.kept.len() > self.max {
            self.kept
                .select_nth_unstable_by(self.max - 1, evalue_compare_hsp_lists);
            self.kept.truncate(self.max);
        }
    }

    /// An e-value no list in the final top `max` can be worse than, once `max` lists are
    /// kept: every kept list is at least as good, so a list with a strictly greater best
    /// e-value has `max` lists ahead of it.
    fn floor(&self) -> Option<f64> {
        if self.kept.len() < self.max {
            return None;
        }
        self.kept.iter().map(|l| l.best_evalue).reduce(f64::max)
    }

    /// The HSP lists in the order the traceback reads them from the HSP stream:
    /// with composition-based statistics (`sort_by_score`, `sort_on_read`) best first by
    /// `s_EvalueCompareHSPLists` (`Blast_HSPResultsReverseSort`), otherwise by increasing oid
    /// (`BlastHSPStreamClose`).
    pub fn finish(mut self, comp_based_stats: bool) -> Vec<HspList> {
        if self.total > self.max {
            self.shrink();
        }
        if comp_based_stats {
            self.kept.sort_by(evalue_compare_hsp_lists);
        } else {
            self.kept.sort_by_key(|l| l.oid);
        }
        self.kept
    }
}

/// Lists a worker buffers per query before handing them to the shared collector.
const LOCAL_FLUSH: usize = 16;

/// The prelim hit lists of a query batch, shared by worker threads. NCBI keeps one heap of
/// `prelim_hitlist_size` lists per query; a collector per thread would hold up to `threads`
/// times as many, which matters when every list carries thousands of HSPs (low-complexity
/// queries). Workers buffer a few lists and drop the ones the shared floor already excludes.
pub struct SharedCollectors {
    cols: Vec<Mutex<PrelimCollector>>,
    /// `PrelimCollector::floor` of each shared collector (f64 bits; +inf until it exists).
    floors: Vec<AtomicU64>,
}

impl SharedCollectors {
    pub fn new(searchers: &[PrelimSearcher]) -> SharedCollectors {
        SharedCollectors {
            cols: searchers.iter().map(|s| Mutex::new(PrelimCollector::new(s.setup.prelim_hitlist_size))).collect(),
            floors: searchers.iter().map(|_| AtomicU64::new(f64::INFINITY.to_bits())).collect(),
        }
    }

    /// A worker's buffer; it flushes itself when dropped.
    pub fn local(&self) -> LocalCollectors<'_> {
        LocalCollectors {
            shared: self,
            cols: self.cols.iter().map(|c| PrelimCollector::new(c.lock().unwrap().max as i32)).collect(),
        }
    }

    pub fn into_inner(self) -> Vec<PrelimCollector> {
        self.cols.into_iter().map(|c| c.into_inner().unwrap()).collect()
    }

    fn absorb(&self, qi: usize, local: &mut PrelimCollector) {
        let mut g = self.cols[qi].lock().unwrap();
        let fresh = PrelimCollector::new(g.max as i32);
        g.merge(std::mem::replace(local, fresh));
        // Tighter than a lone collector's 2 * max + 64: the shared lists are what stays in memory.
        if g.kept.len() >= g.max + g.max / 4 + 64 {
            g.shrink();
        }
        if let Some(f) = g.floor() {
            self.floors[qi].store(f.to_bits(), Ordering::Relaxed);
        }
    }
}

/// One worker's view of `SharedCollectors`.
pub struct LocalCollectors<'a> {
    shared: &'a SharedCollectors,
    cols: Vec<PrelimCollector>,
}

impl LocalCollectors<'_> {
    /// `Blast_HitListUpdate` for one subject's HSP list of query `qi`.
    pub fn add(&mut self, qi: usize, mut list: HspList) {
        if list.hsps.is_empty() {
            return;
        }
        let c = &mut self.cols[qi];
        list.best_evalue = get_best_evalue(&list);
        let floor = f64::from_bits(self.shared.floors[qi].load(Ordering::Relaxed));
        if evalue_comp(list.best_evalue, floor) == CmpOrdering::Greater {
            c.total += 1;
            return;
        }
        list.hsps.shrink_to_fit();
        c.add(list);
        if c.kept.len() >= LOCAL_FLUSH {
            self.shared.absorb(qi, c);
        }
    }
}

impl Drop for LocalCollectors<'_> {
    fn drop(&mut self) {
        for qi in 0..self.cols.len() {
            if self.cols[qi].total > 0 {
                let mut c = std::mem::replace(&mut self.cols[qi], PrelimCollector::new(1));
                self.shared.absorb(qi, &mut c);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::types::Seg;

    fn hsp(score: i32, qo: i32, qe: i32, so: i32, se: i32, ev: f64) -> Hsp {
        Hsp {
            score,
            evalue: ev,
            query: Seg { offset: qo, end: qe, gapped_start: qo },
            subject: Seg { offset: so, end: se, gapped_start: so },
            ..Hsp::default()
        }
    }

    fn list(oid: u32, score: i32, ev: f64) -> HspList {
        HspList {
            oid,
            query_index: 0,
            hsps: vec![hsp(score, 0, 10, 0, 10, ev)],
            best_evalue: 0.0,
        }
    }

    #[test]
    fn collector_is_order_independent() {
        let lists: Vec<HspList> = (0..200u32)
            .map(|i| list(i, 100 + (i % 37) as i32, 1e-3 * ((i % 37) as f64 + 1.0).recip()))
            .collect();
        let mut a = PrelimCollector::new(50);
        for l in lists.iter().cloned() {
            a.add(l);
        }
        let mut b1 = PrelimCollector::new(50);
        let mut b2 = PrelimCollector::new(50);
        for l in lists.iter().rev().cloned() {
            if l.oid % 2 == 0 { b1.add(l) } else { b2.add(l) }
        }
        b2.merge(b1);
        let fa: Vec<u32> = a.finish(true).iter().map(|l| l.oid).collect();
        let fb: Vec<u32> = b2.finish(true).iter().map(|l| l.oid).collect();
        assert_eq!(fa.len(), 50);
        assert_eq!(fa, fb);
        assert_eq!(fa[0], 184);
        let mut h = crate::hits::HitList::new(50);
        for l in lists.iter().cloned() {
            h.update(l);
        }
        h.reverse_sort();
        let fh: Vec<u32> = h.hsp_lists.iter().rev().map(|l| l.oid).collect();
        assert_eq!(fa, fh);
    }

    #[test]
    fn thread_safety_contract() {
        fn sync<T: Send + Sync>() {}
        fn send<T: Send>() {}
        sync::<PrelimSearcher>();
        send::<Workspace>();
        send::<PrelimCollector>();
    }

    #[test]
    fn collector_oid_order_without_cbs() {
        let mut c = PrelimCollector::new(10);
        for i in [5u32, 2, 9] {
            c.add(list(i, 50, 1.0));
        }
        let o: Vec<u32> = c.finish(false).iter().map(|l| l.oid).collect();
        assert_eq!(o, vec![2, 5, 9]);
    }
}
