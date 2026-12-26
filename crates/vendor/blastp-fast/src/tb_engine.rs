//! Traceback-stage orchestration: threading around the faithful per-subject ports.
//!
//! * comp_based_stats 0: every subject's traceback is independent; lists are computed in
//!   parallel and handed to the result-level steps in HSP-stream order.
//! * comp_based_stats 1-3: matches are redone in parallel chunks of the HSP stream and replayed
//!   in stream order through the composition heaps (early termination + insertion). An entry
//!   is skipped up front only when early termination already holds at the start of its chunk;
//!   the test only gets stricter as heaps fill, so this never skips an entry blastp would
//!   redo. blastp carries one working matrix from match to match; the replay tracks it, and a
//!   match that aligned with a leftover matrix is redone in place with blastp's carried one.
//! * -use_sw_tback: sequential reference.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::kappa::{self, BatchMerger, KappaCtx, KappaQuery, KappaWork, RedoResult};
use crate::setup::QuerySetup;
use crate::traceback::{self, SubjectSeqs, TracebackCtx};
use crate::types::{HspList, Query, QueryResult, SearchOptions};

/// Final results of an ungapped search: there is no traceback stage, the prelim hit list is
/// sorted by e-value, filtered by -max_hsps and pruned to hitlist_size.
pub fn ungapped_results(query_index: usize, setup: &QuerySetup, lists: Vec<HspList>, opts: &SearchOptions) -> QueryResult {
    let lists: Vec<HspList> = lists.into_iter().filter(|l| !l.hsps.is_empty()).collect();
    QueryResult { query_index, hits: traceback::finish_hit_list(setup, opts, lists), stats: setup.query_stats() }
}

/// Run `f(i)` for i in 0..n on up to `threads` threads; results in index order.
fn par_map<T: Send, F: Fn(usize) -> T + Sync>(n: usize, threads: usize, f: F) -> Vec<T> {
    if threads <= 1 || n <= 1 {
        return (0..n).map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<T>>> = (0..n).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|sc| {
        for _ in 0..threads.min(n) {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let v = f(i);
                *slots[i].lock().unwrap() = Some(v);
            });
        }
    });
    slots.into_iter().map(|m| m.into_inner().unwrap().expect("par_map slot filled")).collect()
}

fn results(queries: &[(&QuerySetup, &Query)], hits: Vec<Vec<HspList>>) -> Vec<QueryResult> {
    hits.into_iter()
        .zip(queries)
        .enumerate()
        .map(|(i, (hits, (setup, _)))| QueryResult { query_index: i, hits, stats: setup.query_stats() })
        .collect()
}

fn traceback_cbs0(
    queries: &[(&QuerySetup, &Query)],
    subjects: &dyn SubjectSeqs,
    prelim: Vec<Vec<HspList>>,
    opts: &SearchOptions,
    threads: usize,
) -> Vec<Vec<HspList>> {
    let mut entries: Vec<(usize, Mutex<Option<HspList>>)> = Vec::new();
    for (qi, lists) in prelim.into_iter().enumerate() {
        for l in traceback::stream_read_order(lists, 0) {
            entries.push((qi, Mutex::new(Some(l))));
        }
    }
    let done: Vec<HspList> = par_map(entries.len(), threads, |i| {
        let (qi, cell) = &entries[i];
        let l = cell.lock().unwrap().take().expect("entry taken once");
        let (setup, q) = queries[*qi];
        let ctx = TracebackCtx { setup, opts, query: &q.seq };
        traceback::traceback_subject(&ctx, subjects.subject(l.oid), l)
    });
    let mut per_q: Vec<Vec<HspList>> = vec![Vec::new(); queries.len()];
    for ((qi, _), r) in entries.iter().zip(done) {
        if !r.hsps.is_empty() {
            per_q[*qi].push(r);
        }
    }
    per_q
        .into_iter()
        .zip(queries)
        .map(|(lists, (setup, q))| traceback::finish_results(&TracebackCtx { setup, opts, query: &q.seq }, lists))
        .collect()
}

/// Traceback for one query batch.
pub fn traceback_parallel(
    queries: &[(&QuerySetup, &Query)],
    subjects: &dyn SubjectSeqs,
    prelim: Vec<Vec<HspList>>,
    opts: &SearchOptions,
    threads: usize,
) -> Result<Vec<QueryResult>, String> {
    let kappa_on = queries.iter().any(|(s, _)| s.comp_based_stats > 0) || opts.use_sw_tback;
    if threads <= 1 || opts.use_sw_tback || opts.culling_limit.is_some() {
        return traceback::traceback_batch(queries, subjects, prelim, opts);
    }
    if !kappa_on {
        return Ok(results(queries, traceback_cbs0(queries, subjects, prelim, opts, threads)));
    }
    let kq: Vec<KappaQuery> = queries.iter().map(|(setup, q)| KappaQuery { setup, opts, query: &q.seq }).collect();
    let ctxs: Vec<KappaCtx> = kq.iter().map(KappaCtx::new).collect::<Result<_, _>>()?;
    let cbs = queries[0].0.comp_based_stats;
    let stream = kappa::batch_stream_order(prelim, cbs);
    let mut worker_pool: Vec<Option<KappaWork>> = Vec::with_capacity(threads);
    for _ in 0..threads {
        worker_pool.push(None);
    }
    let mut merger = BatchMerger::new(&kq);
    // The working matrix blastp carries from match to match, replayed in stream order.
    let mut seq_work = KappaWork::new(&ctxs)?;
    let mut carried = seq_work.matrix().to_vec();
    let mut redone = 0usize;
    let chunk = (threads * 8).max(16);
    let mut pos = 0;
    while pos < stream.len() {
        let end = (pos + chunk).min(stream.len());
        let todo: Vec<usize> = (pos..end).filter(|&i| !merger.terminated(stream[i].1.best_evalue)).collect();
        let ntodo = todo.len();
        let nw = threads.min(ntodo);
        let outs: Vec<Result<RedoResult, String>> = if nw <= 1 {
            let w = worker_pool[0].get_or_insert_with(|| KappaWork::new(&ctxs).expect("KappaWork"));
            todo.iter()
                .map(|&idx| {
                    let (qi, l) = &stream[idx];
                    kappa::redo_subject(&ctxs[*qi], *qi, w, subjects.subject(l.oid), l)
                })
                .collect()
        } else {
            let next = AtomicUsize::new(0);
            let slots: Vec<Mutex<Option<Result<RedoResult, String>>>> = (0..ntodo).map(|_| Mutex::new(None)).collect();
            let ws_slice = &mut worker_pool[..nw];
            std::thread::scope(|sc| {
                for slot_w in ws_slice.iter_mut() {
                    let next = &next;
                    let slots = &slots;
                    let todo = &todo;
                    let ctxs = &ctxs;
                    let stream = &stream;
                    sc.spawn(move || {
                        let w = match slot_w {
                            Some(w) => w,
                            None => match KappaWork::new(ctxs) {
                                Ok(w) => slot_w.insert(w),
                                Err(e) => {
                                    loop {
                                        let k = next.fetch_add(1, Ordering::Relaxed);
                                        if k >= todo.len() {
                                            break;
                                        }
                                        *slots[k].lock().unwrap() = Some(Err(e.clone()));
                                    }
                                    return;
                                }
                            },
                        };
                        loop {
                            let k = next.fetch_add(1, Ordering::Relaxed);
                            if k >= todo.len() {
                                break;
                            }
                            let (qi, l) = &stream[todo[k]];
                            let r = kappa::redo_subject(&ctxs[*qi], *qi, w, subjects.subject(l.oid), l);
                            *slots[k].lock().unwrap() = Some(r);
                        }
                    });
                }
            });
            slots.into_iter().map(|m| m.into_inner().unwrap().expect("slot filled")).collect()
        };
        let mut it = todo.iter().zip(outs);
        let mut next = it.next();
        for (i, (qi, l)) in stream.iter().enumerate().take(end).skip(pos) {
            let computed = match &next {
                Some((&j, _)) if j == i => {
                    let (_, r) = next.take().unwrap();
                    next = it.next();
                    Some(r?)
                }
                _ => None,
            };
            if merger.terminated(l.best_evalue) {
                continue;
            }
            let mut r = computed.expect("entry not terminated at chunk start was computed");
            if r.used_stale_matrix {
                // Aligned with whatever matrix the worker held; redo with blastp's carried one.
                seq_work.set_matrix(&carried);
                r = kappa::redo_subject(&ctxs[*qi], *qi, &mut seq_work, subjects.subject(l.oid), l)?;
                redone += 1;
            }
            if let Some(m) = r.final_matrix {
                carried = m;
            }
            if let Some(o) = r.outcome {
                merger.offer(*qi, o, l.oid);
            }
        }
        pos = end;
    }
    if redone > 0 && std::env::var_os("BLASTP_FAST_VERBOSE").is_some() {
        eprintln!("[blastp-fast] traceback: {redone} matches redone with the carried-over matrix");
    }
    Ok(results(queries, merger.finish(&kq)))
}
