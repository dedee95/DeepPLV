//! GPU preliminary stage (ABI v5).
//!
//! 1. Stage 1 on the device: neighbourhood-word scan + two-hit ungapped extension for EVERY
//!    query in a batch (normal queries via uint16_t shared-memory diagonal tables + warp-batched
//!    deferred extensions; long queries > 4056 aa via global-memory uint16_t/int32_t diagonal
//!    tables — zero CPU fallback!). Huge low-complexity queries stream subject sub-ranges to
//!    bound memory.
//! 2. Parallel host prep: bucket hits by query (zero-copy for single-query batches) and sort in
//!    parallel to restore NCBI discovery order `(oid, s_off, seq)` and
//!    `Blast_InitHitListSortByScore`.
//! 3. Multi-wave Stage 2 on the device with stateful incremental replay: 4-tier lock-free GPU
//!    gapped DP (SMEM short2 ring -> Wide 512 -> Mid 4096 -> Huge 65,536) + on-GPU
//!    `BlastGetStartForGappedAlignment`. Each deferred `(query, subject)` pair keeps its live
//!    `IntervalTree`, `hsps`, and `index` across waves and collects spatially-decorrelated
//!    uncontained hits, eliminating redundant tree rebuilds and clustered duplicate GPU DP.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::cuda::{ExtQuery, ExtResult, ExtTask, Gpu, GroupDesc, InitHit, QueryDesc};
use crate::db::SubjectSource;
use crate::gapalign::{
    get_start_for_gapped_alignment, initial_restricted, prot_gapped_alignment, GapAligner, GappedAlignment,
};
use crate::itree::{IndexMethod, IntervalTree, TreeHsp};
use crate::prelim::{PrelimCollector, PrelimSearcher, SharedCollectors};
use crate::types::{Hsp, InitHsp, Seg, UngappedData};
use crate::ungapped::init_hitlist_sort_by_score;

/// Subjects at or above MAX_SUBJECT_OFFSET use AdjustSubjectRange; their extensions stay on host.
const MAX_SUBJECT_OFFSET: usize = 90000;
/// Concatenated length cap of a GPU query group (uint16_t diagonal table of 1024 entries = 2 KB/warp).
const GPU_GROUP_RESIDUES: usize = 980;
/// Max InitHits per Stage-1 sub-range before splitting the subject range to keep RAM/VRAM bounded.
const MAX_HITS_PER_CHUNK: usize = 12_000_000;
/// Max hits per (query, subject) submitted in Stage-2 Wave 1.
const WAVE1_MAX_HITS: usize = 8;
/// Minimum wave tasks to justify a GPU launch (smaller tails finish on host threads).
const MIN_GPU_WAVE_TASKS: usize = 16;
/// Safety cap on GPU follow-up waves per chunk.
const MAX_GPU_WAVES: usize = 32;

pub struct GpuEngine<'g> {
    gpu: &'g Gpu,
    /// Subject block currently on the device: [oid_lo, oid_hi).
    blocks: Vec<(usize, usize)>,
    resident: Option<usize>,
    hit_cap: usize,
}

struct HitGroup {
    query: usize,
    oid: u32,
    hits: Vec<InitHsp>,
    /// Wave-1 range in flat `ext` array (maps 1:1 to `hits[0..ntask]`).
    task0: usize,
    ntask: usize,
    wave1_restricted: bool,
}

/// Incremental replay state for a deferred `(query, subject)` pair across GPU waves.
struct PendingGroup {
    gi: usize,
    index: usize,
    /// Exclusive upper bound up to which `hits[index..scanned_to]` were already checked by
    /// `tree.contains` during the previous wave's pending collection (under current `restricted`).
    scanned_to: usize,
    restricted: bool,
    tree: IntervalTree,
    hsps: Vec<Hsp>,
    /// Unconsumed `(hit_idx, ExtResult)` sorted strictly ascending by `hit_idx` for `restricted`.
    cached: Vec<(usize, ExtResult)>,
}

enum ResultSlice<'a> {
    /// Wave-1 contiguous hits `0..slice.len()` for `res_flag`.
    Contiguous { res_flag: bool, slice: &'a [ExtResult] },
    /// Merged sorted `(hit_idx, ExtResult)` pairs for `res_flag`.
    Sparse { res_flag: bool, pairs: &'a [(usize, ExtResult)] },
}

impl ResultSlice<'_> {
    #[inline]
    fn lookup_at(&self, cursor: &mut usize, idx: usize, want_res: bool) -> Option<ExtResult> {
        match *self {
            ResultSlice::Contiguous { res_flag, slice } => {
                if res_flag != want_res || idx >= slice.len() {
                    return None;
                }
                let r = slice[idx];
                if r.ok != 0 {
                    *cursor = idx + 1;
                    Some(r)
                } else {
                    None
                }
            }
            ResultSlice::Sparse { res_flag, pairs } => {
                if res_flag != want_res {
                    return None;
                }
                let mut c = *cursor;
                while c < pairs.len() && pairs[c].0 < idx {
                    c += 1;
                }
                *cursor = c;
                if c < pairs.len() && pairs[c].0 == idx && pairs[c].1.ok != 0 {
                    *cursor = c + 1;
                    Some(pairs[c].1)
                } else {
                    None
                }
            }
        }
    }

    #[inline]
    fn failed_at(&self, cursor: usize, idx: usize, want_res: bool) -> bool {
        match *self {
            ResultSlice::Contiguous { res_flag, slice } => {
                res_flag == want_res && idx < slice.len() && slice[idx].ok == 0
            }
            ResultSlice::Sparse { res_flag, pairs } => {
                res_flag == want_res && cursor < pairs.len() && pairs[cursor].0 == idx && pairs[cursor].1.ok == 0
            }
        }
    }

    #[inline]
    fn contains_at(&self, cursor: &mut usize, idx: usize, want_res: bool) -> bool {
        match *self {
            ResultSlice::Contiguous { res_flag, slice } => {
                res_flag == want_res && idx < slice.len() && slice[idx].ok != 0
            }
            ResultSlice::Sparse { res_flag, pairs } => {
                if res_flag != want_res {
                    return false;
                }
                let mut c = *cursor;
                while c < pairs.len() && pairs[c].0 < idx {
                    c += 1;
                }
                *cursor = c;
                c < pairs.len() && pairs[c].0 == idx && pairs[c].1.ok != 0
            }
        }
    }

    fn remaining(&self, cursor: usize, want_res: bool) -> Vec<(usize, ExtResult)> {
        match *self {
            ResultSlice::Contiguous { res_flag, slice } => {
                if res_flag != want_res || cursor >= slice.len() {
                    return Vec::new();
                }
                (cursor..slice.len())
                    .filter_map(|i| (slice[i].ok != 0).then_some((i, slice[i])))
                    .collect()
            }
            ResultSlice::Sparse { res_flag, pairs } => {
                if res_flag != want_res || cursor >= pairs.len() {
                    return Vec::new();
                }
                pairs[cursor..].iter().copied().filter(|&(_, r)| r.ok != 0).collect()
            }
        }
    }
}

fn merge_sorted_results(old: Vec<(usize, ExtResult)>, new_pairs: &[(usize, ExtResult)]) -> Vec<(usize, ExtResult)> {
    if old.is_empty() {
        return new_pairs.to_vec();
    }
    if new_pairs.is_empty() {
        return old;
    }
    let mut out = Vec::with_capacity(old.len() + new_pairs.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < old.len() && j < new_pairs.len() {
        let a = old[i];
        let b = new_pairs[j];
        if a.0 < b.0 {
            out.push(a);
            i += 1;
        } else if b.0 < a.0 {
            out.push(b);
            j += 1;
        } else {
            out.push(if b.1.ok != 0 { b } else { a });
            i += 1;
            j += 1;
        }
    }
    out.extend_from_slice(&old[i..]);
    out.extend_from_slice(&new_pairs[j..]);
    out
}

fn gpu_group_residues() -> usize {
    std::env::var("BLASTP_FAST_GPU_GROUP_RESIDUES")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .filter(|&v: &usize| v >= 64)
        .unwrap_or(GPU_GROUP_RESIDUES)
}

fn verbose() -> bool {
    std::env::var_os("BLASTP_FAST_VERBOSE").is_some()
}

fn pack_u16_into_i32(dst: &mut Vec<i32>, src: &[u16]) {
    let mut i = 0;
    while i + 1 < src.len() {
        let w = (src[i] as u32) | ((src[i + 1] as u32) << 16);
        dst.push(w as i32);
        i += 2;
    }
    if i < src.len() {
        dst.push(src[i] as u32 as i32);
    }
}

enum AdvanceOutcome {
    Done,
    NeedMore {
        pending_hit_indices: Vec<usize>,
        leftover: Vec<(usize, ExtResult)>,
        scanned_to: usize,
    },
}

/// Stateful incremental replay: advances `(index, restricted, tree, hsps)` using `results`
/// without re-walking `0..index`. Uses `scanned_to` to skip hits already proved contained
/// during the prior wave's pending scan.
#[allow(clippy::too_many_arguments)]
fn advance_replay(
    srch: &PrelimSearcher,
    aligner: &mut GapAligner,
    subject: &[u8],
    hits: &[InitHsp],
    index: &mut usize,
    scanned_to: &mut usize,
    restricted: &mut bool,
    tree: &mut IntervalTree,
    hsps: &mut Vec<Hsp>,
    results: &ResultSlice<'_>,
    max_collect: usize,
    allow_defer: bool,
    local_host: &mut usize,
) -> AdvanceOutcome {
    let params = srch.gapped_params(subject.len());
    let cutoff = params.cutoff_score;
    let mut cursor = 0usize;

    while *index < hits.len() {
        // Fast-skip hits in [*index, *scanned_to) that were already proved contained in the
        // monotonic IntervalTree during the previous wave's pending scan.
        if *index < *scanned_to {
            if let ResultSlice::Sparse { res_flag, pairs } = *results {
                if res_flag == *restricted {
                    while cursor < pairs.len() && pairs[cursor].0 < *index {
                        cursor += 1;
                    }
                    if cursor < pairs.len() && pairs[cursor].0 < *scanned_to {
                        *index = pairs[cursor].0;
                    } else {
                        *index = *scanned_to;
                        if *index >= hits.len() {
                            break;
                        }
                    }
                }
            }
        }
        let init = hits[*index];
        let u = init.ungapped.unwrap();
        let tmp = TreeHsp {
            q_off: u.q_start,
            q_end: u.q_start + u.length,
            s_off: u.s_start,
            s_end: u.s_start + u.length,
            score: u.score,
        };
        if tree.contains(&tmp, 0, params.min_diag_separation) {
            *index += 1;
            continue;
        }
        let r = match results.lookup_at(&mut cursor, *index, *restricted) {
            Some(r) => r,
            None => {
                let gpu_failed = results.failed_at(cursor, *index, *restricted);
                if allow_defer && !gpu_failed {
                    let mut pending = Vec::new();
                    let mut c2 = cursor;
                    let mut scan_end = hits.len();
                    for (j, hj) in hits.iter().enumerate().skip(*index) {
                        if results.contains_at(&mut c2, j, *restricted) {
                            continue;
                        }
                        if j > *index {
                            let uj = hj.ungapped.unwrap();
                            let tj = TreeHsp {
                                q_off: uj.q_start,
                                q_end: uj.q_start + uj.length,
                                s_off: uj.s_start,
                                s_end: uj.s_start + uj.length,
                                score: uj.score,
                            };
                            if tree.contains(&tj, 0, params.min_diag_separation) {
                                continue;
                            }
                        }
                        pending.push(j);
                        if pending.len() >= max_collect {
                            scan_end = j + 1;
                            break;
                        }
                    }
                    let leftover = results.remaining(cursor, *restricted);
                    return AdvanceOutcome::NeedMore {
                        pending_hit_indices: pending,
                        leftover,
                        scanned_to: scan_end,
                    };
                }
                *local_host += 1;
                let max_off = get_start_for_gapped_alignment(
                    &srch.query,
                    subject,
                    &srch.setup.matrix.s,
                    u.q_start,
                    u.length,
                    u.s_start,
                    u.length,
                );
                let s_off = init.s_off + (max_off - init.q_off);
                let q_off = max_off;
                let g = prot_gapped_alignment(
                    aligner,
                    &srch.query,
                    subject,
                    q_off,
                    s_off,
                    &srch.setup.matrix.s,
                    &params.costs,
                    *restricted,
                );
                ExtResult {
                    score: g.score,
                    q_start: g.query_start,
                    s_start: g.subject_start,
                    q_stop: g.query_stop,
                    s_stop: g.subject_stop,
                    q_off,
                    s_off,
                    ok: 1,
                }
            }
        };
        *index += 1;
        let restricted_cutoff = if *restricted { (0.68 * cutoff as f64) as i32 } else { 0 };
        if *restricted && r.score < cutoff && r.score >= restricted_cutoff {
            *restricted = false;
            tree.reset();
            hsps.clear();
            *index = 0;
            *scanned_to = 0;
            cursor = 0;
            continue;
        }
        if r.score >= cutoff {
            let hsp = Hsp {
                score: r.score,
                query: Seg { offset: r.q_start, end: r.q_stop, gapped_start: r.q_off },
                subject: Seg { offset: r.s_start, end: r.s_stop, gapped_start: r.s_off },
                context: params.context,
                ..Hsp::default()
            };
            let prev_repl = tree.replacements();
            tree.add_hsp(&hsp, 0, IndexMethod::QueryAndSubject);
            if tree.replacements() != prev_repl {
                *scanned_to = 0;
            }
            hsps.push(hsp);
        }
    }
    AdvanceOutcome::Done
}

impl<'g> GpuEngine<'g> {
    pub fn new(gpu: &'g Gpu, subjects: &(dyn SubjectSource + Sync)) -> Result<Self, String> {
        let free = gpu.free_mem()?;
        let budget = (free / 2).max(64 << 20);
        let n = subjects.num_seqs();
        let mut blocks = Vec::new();
        let mut lo = 0;
        let mut bytes = 0usize;
        for oid in 0..n {
            let l = subjects.seq_len(oid as u32) + 1;
            if bytes + l > budget && oid > lo {
                blocks.push((lo, oid));
                lo = oid;
                bytes = 0;
            }
            bytes += l;
        }
        if n > lo {
            blocks.push((lo, n));
        }
        Ok(GpuEngine { gpu, blocks, resident: None, hit_cap: 1 << 20 })
    }

    fn ensure_block(&mut self, b: usize, subjects: &(dyn SubjectSource + Sync)) -> Result<(), String> {
        if self.resident == Some(b) {
            return Ok(());
        }
        let (lo, hi) = self.blocks[b];
        let mut res = Vec::new();
        // Leading NULLB (0) sentinel before oid 0, matching NCBI .psq layout.
        res.push(0);
        let mut starts = Vec::with_capacity(hi - lo);
        let mut lens = Vec::with_capacity(hi - lo);
        for oid in lo..hi {
            let s = subjects.seq(oid as u32);
            starts.push(res.len() as i64);
            lens.push(s.len() as i32);
            res.extend_from_slice(s);
            res.push(0);
        }
        self.gpu.upload_subjects(&res, &starts, &lens)?;
        self.resident = Some(b);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn process_hits(
        &self,
        mut hits: Vec<InitHit>,
        lo: usize,
        r_lo: usize,
        r_hi: usize,
        searchers: &[PrelimSearcher],
        subjects: &(dyn SubjectSource + Sync),
        ext_q: &[ExtQuery],
        qbytes: &[u8],
        mflat: &[i32; 28 * 28],
        collectors: &SharedCollectors,
        threads: usize,
        t_host: &mut f64,
        t_ext: &mut f64,
        t_replay: &mut f64,
        n_tasks: &mut usize,
        n_host_ext: &mut usize,
    ) -> Result<(), String> {
        if hits.is_empty() {
            return Ok(());
        }
        let th = std::time::Instant::now();
        let nq = searchers.len();

        let build_from_slice = |qi: usize, b: &mut [InitHit]| -> Vec<HitGroup> {
            b.sort_unstable_by_key(|h| (h.oid, h.s_off, h.seq));
            let mut groups = Vec::new();
            let mut i = 0;
            while i < b.len() {
                let o = b[i].oid;
                let mut j = i;
                while j < b.len() && b[j].oid == o {
                    j += 1;
                }
                let mut v = Vec::with_capacity(j - i);
                for h in &b[i..j] {
                    v.push(InitHsp {
                        q_off: h.q_off,
                        s_off: h.s_off,
                        ungapped: Some(UngappedData {
                            q_start: h.q_start,
                            s_start: h.s_start,
                            length: h.length,
                            score: h.score,
                        }),
                    });
                }
                init_hitlist_sort_by_score(&mut v);
                groups.push(HitGroup {
                    query: qi,
                    oid: (lo + o as usize) as u32,
                    hits: v,
                    task0: 0,
                    ntask: 0,
                    wave1_restricted: false,
                });
                i = j;
            }
            groups
        };

        let parallel_build_query = |qi: usize, mut qhits: Vec<InitHit>| -> Vec<HitGroup> {
            if threads <= 1 || qhits.len() < 16_384 {
                return build_from_slice(qi, &mut qhits);
            }
            // Parallel 2-pass radix partition + direct oid-bucket scatter.
            let nt = threads.min(32);
            let nb = (threads * 4).min(64);
            let span = (r_hi - r_lo).div_ceil(nb).max(1);
            let chunk_sz = qhits.len().div_ceil(nt);
            let hits_ref: &[InitHit] = &qhits;
            let mut thread_parts: Vec<Mutex<Vec<Vec<InitHit>>>> =
                (0..nt).map(|_| Mutex::new(Vec::new())).collect();
            std::thread::scope(|sc| {
                for (ti, slot) in thread_parts.iter().enumerate() {
                    let c0 = (ti * chunk_sz).min(hits_ref.len());
                    let c1 = ((ti + 1) * chunk_sz).min(hits_ref.len());
                    sc.spawn(move || {
                        let slice = &hits_ref[c0..c1];
                        let mut counts = [0usize; 64];
                        for h in slice {
                            let rel = (h.oid as usize).saturating_sub(r_lo);
                            let bi = (rel / span).min(nb - 1);
                            counts[bi] += 1;
                        }
                        let mut local: Vec<Vec<InitHit>> =
                            (0..nb).map(|bi| Vec::with_capacity(counts[bi])).collect();
                        for &h in slice {
                            let rel = (h.oid as usize).saturating_sub(r_lo);
                            let bi = (rel / span).min(nb - 1);
                            local[bi].push(h);
                        }
                        *slot.lock().unwrap() = local;
                    });
                }
            });
            drop(qhits);
            let mut per_thread: Vec<Vec<Vec<InitHit>>> =
                thread_parts.drain(..).map(|m| m.into_inner().unwrap()).collect();
            let mut by_bucket: Vec<Mutex<Vec<Vec<InitHit>>>> =
                (0..nb).map(|_| Mutex::new(Vec::with_capacity(nt))).collect();
            for tvec in per_thread.iter_mut() {
                for (bi, v) in tvec.drain(..).enumerate() {
                    if !v.is_empty() {
                        by_bucket[bi].get_mut().unwrap().push(v);
                    }
                }
            }
            drop(per_thread);

            let part_groups: Vec<Mutex<Vec<HitGroup>>> = (0..nb).map(|_| Mutex::new(Vec::new())).collect();
            let next_p = AtomicUsize::new(0);
            std::thread::scope(|sc| {
                for _ in 0..threads.min(nb) {
                    sc.spawn(|| loop {
                        let pi = next_p.fetch_add(1, Ordering::Relaxed);
                        if pi >= nb {
                            break;
                        }
                        let chunks = std::mem::take(&mut *by_bucket[pi].lock().unwrap());
                        if chunks.is_empty() {
                            continue;
                        }
                        let base_oid = r_lo + pi * span;
                        let end_oid = (base_oid + span).min(r_hi);
                        let n_oids = end_oid.saturating_sub(base_oid);
                        let mut g = Vec::new();
                        if n_oids > 0 && n_oids <= 2048 {
                            let mut counts = vec![0usize; n_oids];
                            for ch in &chunks {
                                for h in ch {
                                    let idx = (h.oid as usize).saturating_sub(base_oid);
                                    if idx < n_oids {
                                        counts[idx] += 1;
                                    }
                                }
                            }
                            let mut oid_vecs: Vec<Vec<InitHit>> = counts
                                .iter()
                                .map(|&c| if c > 0 { Vec::with_capacity(c) } else { Vec::new() })
                                .collect();
                            for ch in chunks {
                                for h in ch {
                                    let idx = (h.oid as usize).saturating_sub(base_oid);
                                    if idx < n_oids {
                                        oid_vecs[idx].push(h);
                                    }
                                }
                            }
                            for (idx, mut ov) in oid_vecs.into_iter().enumerate() {
                                if ov.is_empty() {
                                    continue;
                                }
                                ov.sort_unstable_by_key(|h| (h.s_off, h.seq));
                                let mut v = Vec::with_capacity(ov.len());
                                for h in ov {
                                    v.push(InitHsp {
                                        q_off: h.q_off,
                                        s_off: h.s_off,
                                        ungapped: Some(UngappedData {
                                            q_start: h.q_start,
                                            s_start: h.s_start,
                                            length: h.length,
                                            score: h.score,
                                        }),
                                    });
                                }
                                init_hitlist_sort_by_score(&mut v);
                                g.push(HitGroup {
                                    query: qi,
                                    oid: (lo + base_oid + idx) as u32,
                                    hits: v,
                                    task0: 0,
                                    ntask: 0,
                                    wave1_restricted: false,
                                });
                            }
                        } else {
                            let total: usize = chunks.iter().map(|c| c.len()).sum();
                            let mut flat = Vec::with_capacity(total);
                            for mut ch in chunks {
                                flat.append(&mut ch);
                            }
                            g = build_from_slice(qi, &mut flat);
                        }
                        *part_groups[pi].lock().unwrap() = g;
                    });
                }
            });
            let mut all = Vec::new();
            for m in part_groups {
                all.append(&mut m.into_inner().unwrap());
            }
            all
        };

        let mut groups: Vec<HitGroup> = if nq == 1 {
            parallel_build_query(0, hits)
        } else {
            let mut buckets: Vec<Vec<InitHit>> = (0..nq).map(|_| Vec::new()).collect();
            for h in hits.drain(..) {
                buckets[h.query as usize].push(h);
            }
            drop(hits);
            let mut huge_queries: Vec<(usize, Vec<InitHit>)> = Vec::new();
            for (qi, bucket) in buckets.iter_mut().enumerate().take(nq) {
                if threads > 1 && bucket.len() >= 131_072 {
                    huge_queries.push((qi, std::mem::take(bucket)));
                }
            }
            let per_q_groups: Vec<Mutex<Vec<HitGroup>>> = (0..nq).map(|_| Mutex::new(Vec::new())).collect();
            let next_q = AtomicUsize::new(0);
            let build_worker = || loop {
                let qi = next_q.fetch_add(1, Ordering::Relaxed);
                if qi >= nq {
                    break;
                }
                let mut b = unsafe {
                    let ptr = buckets.as_ptr().add(qi) as *mut Vec<InitHit>;
                    std::mem::take(&mut *ptr)
                };
                if b.is_empty() {
                    continue;
                }
                let g = build_from_slice(qi, &mut b);
                *per_q_groups[qi].lock().unwrap() = g;
            };
            if threads <= 1 {
                build_worker();
            } else {
                std::thread::scope(|sc| {
                    for _ in 0..threads.min(nq) {
                        sc.spawn(build_worker);
                    }
                });
            }
            for (qi, qh) in huge_queries {
                let g = parallel_build_query(qi, qh);
                *per_q_groups[qi].lock().unwrap() = g;
            }
            let mut all = Vec::new();
            for m in per_q_groups {
                all.append(&mut m.into_inner().unwrap());
            }
            all
        };

        // Build Wave-1 Stage-2 tasks (up to WAVE1_MAX_HITS per group; GPU computes gapped start!).
        let mut raw_tasks: Vec<ExtTask> = Vec::with_capacity(groups.len() * 2);
        for g in groups.iter_mut() {
            let t0 = raw_tasks.len();
            let srch = &searchers[g.query];
            let slen = subjects.seq_len(g.oid);
            if slen < MAX_SUBJECT_OFFSET {
                let params = srch.gapped_params(slen);
                let restricted = initial_restricted(&params, &g.hits);
                g.wave1_restricted = restricted;
                let take = g.hits.len().min(WAVE1_MAX_HITS);
                for h in &g.hits[..take] {
                    let u = h.ungapped.unwrap();
                    raw_tasks.push(ExtTask {
                        query: g.query as i32,
                        oid: (g.oid as usize - lo) as i32,
                        q_off: h.q_off,
                        s_off: h.s_off,
                        q_start: u.q_start,
                        s_start: u.s_start,
                        length: u.length,
                        restricted: restricted as i32,
                    });
                }
            }
            g.task0 = t0;
            g.ntask = raw_tasks.len() - t0;
        }
        // Group tasks by `restricted` flag so GPU warps don't diverge.
        let mut tasks_sorted: Vec<ExtTask> = Vec::with_capacity(raw_tasks.len());
        let mut order: Vec<usize> = Vec::with_capacity(raw_tasks.len());
        for (i, t) in raw_tasks.iter().enumerate() {
            if t.restricted != 0 {
                tasks_sorted.push(*t);
                order.push(i);
            }
        }
        for (i, t) in raw_tasks.iter().enumerate() {
            if t.restricted == 0 {
                tasks_sorted.push(*t);
                order.push(i);
            }
        }
        *t_host += th.elapsed().as_secs_f64();
        *n_tasks += tasks_sorted.len();

        let te = std::time::Instant::now();
        let mut ext_sorted: Vec<ExtResult> = Vec::new();
        self.gpu.gapped(&tasks_sorted, ext_q, qbytes, mflat, &mut ext_sorted)?;
        let mut ext: Vec<ExtResult> = vec![ExtResult::default(); raw_tasks.len()];
        for (pos, &orig) in order.iter().enumerate() {
            ext[orig] = ext_sorted[pos];
        }
        drop(tasks_sorted);
        drop(ext_sorted);
        drop(order);
        drop(raw_tasks);
        *t_ext += te.elapsed().as_secs_f64();

        // Wave-1 stateful replay + spatially-decorrelated GPU follow-up waves.
        let mut t_wave_ext = 0.0f64;
        let tr = std::time::Instant::now();
        let mut active: Vec<(PendingGroup, Vec<usize>)>;
        {
            let next = AtomicUsize::new(0);
            let host_ext = AtomicUsize::new(0);
            let deferred: Mutex<Vec<(PendingGroup, Vec<usize>)>> = Mutex::new(Vec::new());
            let work = || {
                let mut ws: Vec<Option<crate::prelim::Workspace>> = (0..searchers.len()).map(|_| None).collect();
                let mut cols = collectors.local();
                let mut local_host = 0usize;
                let mut local_def: Vec<(PendingGroup, Vec<usize>)> = Vec::new();
                let mut hsps_buf: Vec<Hsp> = Vec::new();
                loop {
                    let k = next.fetch_add(64, Ordering::Relaxed);
                    if k >= groups.len() {
                        break;
                    }
                    for (gi, g) in groups.iter().enumerate().take((k + 64).min(groups.len())).skip(k) {
                        let srch = &searchers[g.query];
                        let w = ws[g.query].get_or_insert_with(|| srch.new_workspace());
                        let subject = subjects.seq(g.oid);
                        if subject.len() >= MAX_SUBJECT_OFFSET {
                            let mut provider = |al: &mut GapAligner, q_off: i32, s_off: i32, restricted: bool| -> GappedAlignment {
                                local_host += 1;
                                let p = srch.gapped_params(subject.len());
                                prot_gapped_alignment(al, &srch.query, subject, q_off, s_off, &srch.setup.matrix.s, &p.costs, restricted)
                            };
                            if let Some(list) = srch.search_subject_from_hits_with(w, g.oid, subject, &g.hits, &mut provider) {
                                cols.add(g.query, list);
                            }
                            continue;
                        }
                        let mut index = 0usize;
                        let mut scanned_to = 0usize;
                        let mut restricted = g.wave1_restricted;
                        w.tree.reinit(0, srch.query.len() as i32 + 1, 0, subject.len() as i32 + 1);
                        hsps_buf.clear();
                        let gr = &ext[g.task0..g.task0 + g.ntask];
                        let rslice = ResultSlice::Contiguous { res_flag: g.wave1_restricted, slice: gr };
                        match advance_replay(
                            srch,
                            &mut w.aligner,
                            subject,
                            &g.hits,
                            &mut index,
                            &mut scanned_to,
                            &mut restricted,
                            &mut w.tree,
                            &mut hsps_buf,
                            &rslice,
                            512,
                            true,
                            &mut local_host,
                        ) {
                            AdvanceOutcome::Done => {
                                let finished_hsps = std::mem::take(&mut hsps_buf);
                                if let Some(list) = srch.finish_gapped_hsp_list(g.oid, subject.len(), finished_hsps) {
                                    cols.add(g.query, list);
                                }
                            }
                            AdvanceOutcome::NeedMore { pending_hit_indices, leftover, scanned_to } => {
                                let moved_tree = std::mem::replace(
                                    &mut w.tree,
                                    IntervalTree::new(0, srch.query.len() as i32 + 1, 0, 1),
                                );
                                let moved_hsps = std::mem::take(&mut hsps_buf);
                                local_def.push((
                                    PendingGroup {
                                        gi,
                                        index,
                                        scanned_to,
                                        restricted,
                                        tree: moved_tree,
                                        hsps: moved_hsps,
                                        cached: leftover,
                                    },
                                    pending_hit_indices,
                                ));
                            }
                        }
                    }
                }
                host_ext.fetch_add(local_host, Ordering::Relaxed);
                if !local_def.is_empty() {
                    deferred.lock().unwrap().extend(local_def);
                }
            };
            if threads <= 1 {
                work();
            } else {
                std::thread::scope(|sc| {
                    for _ in 0..threads {
                        sc.spawn(work);
                    }
                });
            }
            *n_host_ext += host_ext.into_inner();
            active = deferred.into_inner().unwrap();
        }
        drop(ext);

        for wave in 0..MAX_GPU_WAVES {
            if active.is_empty() {
                break;
            }
            let mut wave_tasks: Vec<ExtTask> = Vec::new();
            let mut per_ai_range: Vec<(usize, usize)> = Vec::with_capacity(active.len());
            let mut has_large_group = false;
            for (pg, idxs) in &active {
                let g = &groups[pg.gi];
                if g.hits.len() >= 32 || idxs.len() >= 8 {
                    has_large_group = true;
                }
                let t0 = wave_tasks.len();
                for &hi in idxs {
                    let h = g.hits[hi];
                    let u = h.ungapped.unwrap();
                    wave_tasks.push(ExtTask {
                        query: g.query as i32,
                        oid: (g.oid as usize - lo) as i32,
                        q_off: h.q_off,
                        s_off: h.s_off,
                        q_start: u.q_start,
                        s_start: u.s_start,
                        length: u.length,
                        restricted: pg.restricted as i32,
                    });
                }
                per_ai_range.push((t0, wave_tasks.len()));
            }
            let run_on_gpu = wave_tasks.len() >= MIN_GPU_WAVE_TASKS || has_large_group;
            let allow_more = (wave + 1 < MAX_GPU_WAVES) && run_on_gpu;
            let next_collect = (2048usize << (wave.min(3) * 2)).min(65536);

            let mut wext: Vec<ExtResult> = Vec::new();
            if run_on_gpu {
                *n_tasks += wave_tasks.len();
                let tew = std::time::Instant::now();
                self.gpu.gapped(&wave_tasks, ext_q, qbytes, mflat, &mut wext)?;
                let dt = tew.elapsed().as_secs_f64();
                *t_ext += dt;
                t_wave_ext += dt;
            }
            drop(wave_tasks);

            #[allow(clippy::type_complexity)]
            let slots: Vec<Mutex<Option<(PendingGroup, Vec<usize>)>>> =
                active.into_iter().map(|p| Mutex::new(Some(p))).collect();
            let next_a = AtomicUsize::new(0);
            let host_ext_w = AtomicUsize::new(0);
            let next_def: Mutex<Vec<(PendingGroup, Vec<usize>)>> = Mutex::new(Vec::new());
            let w_work = || {
                let mut aligner = GapAligner::new();
                let mut cols = collectors.local();
                let mut local_host = 0usize;
                let mut ldef: Vec<(PendingGroup, Vec<usize>)> = Vec::new();
                let mut new_pairs: Vec<(usize, ExtResult)> = Vec::new();
                loop {
                    let ai = next_a.fetch_add(1, Ordering::Relaxed);
                    if ai >= slots.len() {
                        break;
                    }
                    let (mut pg, idxs) = slots[ai].lock().unwrap().take().unwrap();
                    let g = &groups[pg.gi];
                    let srch = &searchers[g.query];
                    let subject = subjects.seq(g.oid);
                    let res_flag = pg.restricted;
                    let merged = if run_on_gpu {
                        let (t0, t1) = per_ai_range[ai];
                        new_pairs.clear();
                        new_pairs.extend(idxs.iter().copied().zip(wext[t0..t1].iter().copied()));
                        merge_sorted_results(std::mem::take(&mut pg.cached), &new_pairs)
                    } else {
                        std::mem::take(&mut pg.cached)
                    };
                    let rslice = ResultSlice::Sparse { res_flag, pairs: &merged };
                    match advance_replay(
                        srch,
                        &mut aligner,
                        subject,
                        &g.hits,
                        &mut pg.index,
                        &mut pg.scanned_to,
                        &mut pg.restricted,
                        &mut pg.tree,
                        &mut pg.hsps,
                        &rslice,
                        next_collect,
                        allow_more,
                        &mut local_host,
                    ) {
                        AdvanceOutcome::Done => {
                            if let Some(list) = srch.finish_gapped_hsp_list(g.oid, subject.len(), pg.hsps) {
                                cols.add(g.query, list);
                            }
                        }
                        AdvanceOutcome::NeedMore { pending_hit_indices, leftover, scanned_to } => {
                            pg.cached = leftover;
                            pg.scanned_to = scanned_to;
                            ldef.push((pg, pending_hit_indices));
                        }
                    }
                }
                host_ext_w.fetch_add(local_host, Ordering::Relaxed);
                if !ldef.is_empty() {
                    next_def.lock().unwrap().extend(ldef);
                }
            };
            if threads <= 1 || slots.len() <= 1 {
                w_work();
            } else {
                std::thread::scope(|sc| {
                    for _ in 0..threads.min(slots.len()) {
                        sc.spawn(w_work);
                    }
                });
            }
            drop(slots);
            *n_host_ext += host_ext_w.into_inner();
            active = next_def.into_inner().unwrap();
            if !allow_more {
                break;
            }
        }
        *t_replay += (tr.elapsed().as_secs_f64() - t_wave_ext).max(0.0);
        Ok(())
    }

    pub fn prelim(
        &mut self,
        searchers: &[PrelimSearcher],
        subjects: &(dyn SubjectSource + Sync),
        threads: usize,
    ) -> Result<Vec<PrelimCollector>, String> {
        let gpu_ok = !searchers.is_empty()
            && searchers.iter().all(|s| s.fixed_word_cutoffs().is_some() && s.window_size > 0 && s.setup.gapped_calculation)
            && searchers.iter().all(|s| s.setup.matrix.s == searchers[0].setup.matrix.s)
            && crate::multiscan::supported(searchers)
            && searchers.iter().all(|s| s.lookup.word_length == 3);
        if !gpu_ok {
            return Ok(crate::engine::prelim_cpu(searchers, subjects, threads));
        }
        let t0 = std::time::Instant::now();
        let mut qbytes: Vec<u8> = Vec::new();
        let mut descs: Vec<QueryDesc> = Vec::with_capacity(searchers.len());
        let mut ext_q: Vec<ExtQuery> = Vec::with_capacity(searchers.len());
        for s in searchers {
            let (xd, cut) = s.fixed_word_cutoffs().unwrap();
            let query_off = qbytes.len();
            qbytes.extend_from_slice(&s.query);
            qbytes.push(0);
            while !qbytes.len().is_multiple_of(4) {
                qbytes.push(0);
            }
            descs.push(QueryDesc {
                qlen: s.query.len() as i32,
                query_off: query_off as i32,
                lookup_off: 0,
                diag_mask: 0,
                window: s.window_size,
                word_size: s.lookup.word_length as i32,
                x_dropoff: xd,
                cutoff_score: cut,
                matrix_off: 0,
                pad: 0,
            });
            ext_q.push(ExtQuery {
                qlen: s.query.len() as i32,
                query_off: query_off as i32,
                gap_open: s.setup.gap_open,
                gap_extend: s.setup.gap_extend,
                x_dropoff: s.setup.gap_x_dropoff,
                pad: 0,
            });
        }
        let matrix_off = qbytes.len() / 4;
        let mut qblob: Vec<i32> = qbytes.chunks(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let m = &searchers[0].setup.matrix.s;
        let mut mflat = [0i32; 28 * 28];
        for a in 0..28 {
            for b in 0..28 {
                mflat[a * 28 + b] = m[a][b];
            }
        }
        qblob.extend_from_slice(&mflat);
        for d in descs.iter_mut() {
            d.matrix_off = matrix_off as i32;
        }

        let mut groups = crate::multiscan::build_groups_cap(searchers, gpu_group_residues());
        groups.sort_by_key(|g| g.diag_mask);
        let mut lblob: Vec<i32> = Vec::new();
        let mut gdescs: Vec<GroupDesc> = Vec::with_capacity(groups.len());
        for g in &groups {
            let use_u16 = !g.entries_u16.is_empty() && g.members.len() <= u16::MAX as usize;
            let pv_off = lblob.len() as i32;
            lblob.extend(g.pv.iter().map(|&w| w as i32));
            let start_off = lblob.len() as i32;
            lblob.extend(g.start.iter().map(|&w| w as i32));
            let entries_off = lblob.len() as i32;
            if use_u16 {
                pack_u16_into_i32(&mut lblob, &g.entries_u16);
            } else {
                lblob.extend(g.entries.iter().map(|&w| w as i32));
            }
            let qc2m_off = lblob.len() as i32;
            if use_u16 {
                pack_u16_into_i32(&mut lblob, &g.member_of_u16);
            } else {
                lblob.extend(g.member_of.iter().map(|&w| w as i32));
            }
            let minfo_off = lblob.len() as i32;
            for (k, &mi) in g.members.iter().enumerate() {
                lblob.push(g.qstart[k]);
                lblob.push(mi as i32);
            }
            gdescs.push(GroupDesc {
                pv_off,
                start_off,
                entries_off,
                qc2m_off,
                minfo_off,
                diag_mask: g.diag_mask,
                nmem: g.members.len() as i32,
                use_u16: use_u16 as i32,
            });
        }
        let mut class_ranges: Vec<(usize, usize)> = Vec::new();
        let mut ci = 0;
        while ci < gdescs.len() {
            let dm = gdescs[ci].diag_mask;
            let mut cj = ci + 1;
            while cj < gdescs.len() && gdescs[cj].diag_mask == dm {
                cj += 1;
            }
            class_ranges.push((ci, cj));
            ci = cj;
        }
        let has_long_group = gdescs.iter().any(|g| g.diag_mask + 1 > 4096);
        if has_long_group {
            self.hit_cap = self.hit_cap.max(8_000_000);
        }
        self.gpu.upload_queries(&descs, &qblob, &gdescs, &lblob)?;

        let collectors = SharedCollectors::new(searchers);
        let (mut t_seed, mut t_host, mut t_ext, mut t_replay) = (0.0, 0.0, 0.0, 0.0);
        let (mut n_init, mut n_tasks, mut n_host_ext) = (0usize, 0usize, 0usize);

        for b in 0..self.blocks.len() {
            self.ensure_block(b, subjects)?;
            let (lo, hi) = self.blocks[b];
            let nsub = hi - lo;
            let mut work_ranges: Vec<(usize, usize)> = if has_long_group && nsub > 16384 {
                (0..nsub).step_by(16384).map(|s| (s, (s + 16384).min(nsub))).collect()
            } else {
                vec![(0, nsub)]
            };
            let mut ri = 0;
            while ri < work_ranges.len() {
                let (r_lo, r_hi) = work_ranges[ri];
                ri += 1;
                let ts = std::time::Instant::now();
                let mut hits: Vec<InitHit> = Vec::new();
                let mut split_needed = false;
                for &(g_lo, g_hi) in &class_ranges {
                    let mut part: Vec<InitHit> = Vec::new();
                    loop {
                        match self.gpu.word_hits(g_lo, g_hi, r_lo, r_hi, &mut part, self.hit_cap)? {
                            Ok(_) => break,
                            Err(need) => {
                                if need > MAX_HITS_PER_CHUNK && r_hi - r_lo > 2048 {
                                    let target = ((r_hi - r_lo) as u64 * (MAX_HITS_PER_CHUNK * 3 / 4) as u64
                                        / (need as u64).max(1)) as usize;
                                    let step = target.clamp(2048, (r_hi - r_lo) / 2);
                                    let tail_end = work_ranges.last().map_or(r_hi, |&(_, e)| e);
                                    work_ranges.truncate(ri);
                                    let mut cur = r_lo;
                                    while cur < tail_end {
                                        let nxt = (cur + step).min(tail_end);
                                        work_ranges.push((cur, nxt));
                                        cur = nxt;
                                    }
                                    split_needed = true;
                                    break;
                                }
                                self.hit_cap = (need + need / 4).max(self.hit_cap * 2);
                            }
                        }
                    }
                    if split_needed {
                        break;
                    }
                    hits.append(&mut part);
                }
                t_seed += ts.elapsed().as_secs_f64();
                if split_needed {
                    continue;
                }
                n_init += hits.len();
                self.process_hits(
                    hits,
                    lo,
                    r_lo,
                    r_hi,
                    searchers,
                    subjects,
                    &ext_q,
                    &qbytes,
                    &mflat,
                    &collectors,
                    threads,
                    &mut t_host,
                    &mut t_ext,
                    &mut t_replay,
                    &mut n_tasks,
                    &mut n_host_ext,
                )?;
            }
        }
        if verbose() {
            eprintln!(
                "[blastp-fast] gpu prelim: {} queries ({} groups{}), seed {:.3}s ({} init hits), host prep {:.3}s, ext {:.3}s ({} tasks), replay {:.3}s ({} host extensions), total {:.3}s",
                searchers.len(),
                gdescs.len(),
                if has_long_group { ", long-gpu" } else { "" },
                t_seed,
                n_init,
                t_host,
                t_ext,
                n_tasks,
                t_replay,
                n_host_ext,
                t0.elapsed().as_secs_f64()
            );
        }
        Ok(collectors.into_inner())
    }
}
