//! Metagenomic batch execution.
//!
//! Small sequences: one task per sequence, models evaluated in upstream order
//! with a running best (exactly upstream's loop, zero recomputation).
//! Large sequences: models evaluated in parallel, the first-maximum winner is
//! picked in model order and re-evaluated once to rebuild its node state.

use crate::pipeline::*;
use crate::sequence::*;

const BIG_MIN: usize = 100_000;

fn need_mot(plan: &[(usize, bool)], mm: &MetaModels) -> bool {
    plan.iter().any(|&(m, _)| mm.bins[m].tinf.uses_sd == 0)
}


fn group_of(mm: &MetaModels, m: usize) -> usize {
    if mm.bins[m].tinf.trans_table == 11 { 1 } else { 0 }
}

/// Split the plan into runs of <= 8 consecutive models of the same group
/// (SIMD lanes of the coding-chain kernel). Returns plan index ranges.
fn lane_batches(plan: &[(usize, bool)], mm: &MetaModels, width: usize) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut a = 0;
    while a < plan.len() {
        let g = group_of(mm, plan[a].0);
        let mut b = a + 1;
        while b < plan.len() && b - a < width && group_of(mm, plan[b].0) == g {
            b += 1;
        }
        out.push(a..b);
        a = b;
    }
    out
}

fn build_groups(enc: &EncSeq, rec: &Record, plan: &[(usize, bool)], mm: &MetaModels, opt: &Options) -> [Option<Group>; 2] {
    let mut fresh: [Option<Group>; 2] = [None, None];
    for &(m, _) in plan {
        let g = group_of(mm, m);
        if fresh[g].is_none() {
            fresh[g] = Some(Group::build(enc, rec, mm.bins[m].tinf.trans_table, opt.closed, need_mot(plan, mm)));
        }
    }
    fresh
}

/// Evaluate the models of one lane batch, reusing `scratch`.
/// Calls `f(plan index, path_score)`.
#[allow(clippy::too_many_arguments)]
fn eval_batch(
    enc: &EncSeq,
    grp: &Group,
    plan: &[(usize, bool)],
    r: std::ops::Range<usize>,
    mm: &MetaModels,
    opt: &Options,
    scratch: &mut EvalScratch,
    mut f: impl FnMut(usize, f64),
) {
    let mut mids = [0i32; 8];
    let nm = r.len();
    for (b, q) in r.clone().enumerate() {
        mids[b] = plan[q].0 as i32;
    }
    raw_multi_into(grp, mm, &mids[..nm], &mut scratch.raw);
    let nn = grp.nodes.len();
    let raw = std::mem::take(&mut scratch.raw);
    for (b, q) in r.enumerate() {
        let (m, converted) = plan[q];
        let sc = meta_eval_score(
            enc,
            grp,
            converted,
            &mm.bins[m].tinf,
            &mm.lf[m],
            &mm.rank[m],
            opt.closed,
            Some(&raw[b * nn..(b + 1) * nn]),
            scratch,
        );
        f(q, sc);
    }
    scratch.raw = raw;
}

/// Upstream's per-sequence loop (running best in model order), run on one
/// thread.
fn meta_seq_sequential(rec: &Record, mm: &MetaModels, opt: &Options, sinks: &Sinks, scratch: &mut EvalScratch) -> SeqOut {
    let enc = EncSeq::new(rec.seq.clone(), rec.useq.clone());
    let plan = meta_plan(rec.gc, mm);
    let fresh = build_groups(&enc, rec, &plan, mm, opt);
    let mut max_score = -100.0f64;
    let mut wq = usize::MAX;
    for r in lane_batches(&plan, mm, 8) {
        let grp = fresh[group_of(mm, plan[r.start].0)].as_ref().unwrap();
        eval_batch(&enc, grp, &plan, r, mm, opt, scratch, |q, sc| {
            if sc > max_score {
                max_score = sc;
                wq = q;
            }
        });
    }
    assert!(wq != usize::MAX, "no metagenomic bin within GC range");
    let (winner, converted) = plan[wq];
    let grp = fresh[group_of(mm, winner)].as_ref().unwrap();
    let (_sc, ipath) = meta_eval_into(
        &enc,
        grp,
        converted,
        &mm.bins[winner].tinf,
        &mm.lf[winner],
        &mm.rank[winner],
        opt.closed,
        None,
        scratch,
    );
    let mut win_nodes = std::mem::take(&mut scratch.nodes);
    let out = meta_finish(rec, &enc, mm, winner, grp, &mut win_nodes, ipath, opt, sinks);
    scratch.nodes = win_nodes;
    out
}

/// Large sequences: lane batches evaluated in parallel, the first maximum in
/// model order wins and is re-evaluated to rebuild its node state.
fn meta_seq_parallel(rec: &Record, mm: &MetaModels, opt: &Options, sinks: &Sinks) -> SeqOut {
    let enc = EncSeq::new(rec.seq.clone(), rec.useq.clone());
    let plan = meta_plan(rec.gc, mm);
    let fresh = build_groups(&enc, rec, &plan, mm, opt);
    // enough batches to occupy every thread, SIMD-wide when possible
    let width = plan.len().div_ceil(opt.threads.max(1)).clamp(1, 8);
    let bat = lane_batches(&plan, mm, width);
    let per = crate::pool::par_map_scratch(bat.len(), opt.threads, EvalScratch::default, |scratch, k| {
        let r = bat[k].clone();
        let grp = fresh[group_of(mm, plan[r.start].0)].as_ref().unwrap();
        let mut v = Vec::new();
        eval_batch(&enc, grp, &plan, r, mm, opt, scratch, |q, sc| v.push((q, sc)));
        v
    });
    let mut scores = vec![0.0f64; plan.len()];
    for v in per {
        for (q, sc) in v {
            scores[q] = sc;
        }
    }
    let mut max_score = -100.0f64;
    let mut wq = usize::MAX;
    for (q, &sc) in scores.iter().enumerate() {
        if sc > max_score {
            max_score = sc;
            wq = q;
        }
    }
    let (m, converted) = plan[wq];
    let grp = fresh[group_of(mm, m)].as_ref().unwrap();
    let (_sc, ipath, mut nodes) = meta_eval(&enc, grp, converted, &mm.bins[m].tinf, &mm.lf[m], &mm.rank[m], opt.closed, None);
    meta_finish(rec, &enc, mm, m, grp, &mut nodes, ipath, opt, sinks)
}

pub fn run_meta_batch(batch: &[Record], mm: &MetaModels, opt: &Options, sinks: &Sinks) -> Vec<SeqOut> {
    let all: Vec<usize> = (0..batch.len()).collect();
    let mut outs: Vec<Option<SeqOut>> = (0..batch.len()).map(|_| None).collect();
    for (k, so) in run_meta_cpu(batch, &all, mm, opt, sinks) {
        outs[k] = Some(so);
    }
    outs.into_iter().map(|o| o.unwrap()).collect()
}

/// CPU evaluation of batch[idx]. A sequence whose single-threaded run would
/// exceed a thread's fair share of the work is evaluated with its models in
/// parallel, first; the rest run one sequence per task, largest first.
fn run_meta_cpu(batch: &[Record], idx: &[usize], mm: &MetaModels, opt: &Options, sinks: &Sinks) -> Vec<(usize, SeqOut)> {
    let total: usize = idx.iter().map(|&k| batch[k].seq.len()).sum();
    let share = total / opt.threads.max(1);
    let big = |k: usize| opt.threads > 1 && batch[k].seq.len() >= BIG_MIN && batch[k].seq.len() > share;
    let mut bigs: Vec<usize> = idx.iter().copied().filter(|&k| big(k)).collect();
    bigs.sort_by_key(|&k| std::cmp::Reverse(batch[k].seq.len()));
    let mut outs = Vec::with_capacity(idx.len());
    for &k in &bigs {
        outs.push((k, meta_seq_parallel(&batch[k], mm, opt, sinks)));
    }
    let mut order: Vec<usize> = idx.iter().copied().filter(|&k| !big(k)).collect();
    order.sort_by_key(|&k| std::cmp::Reverse(batch[k].seq.len()));
    let res = crate::pool::par_map_scratch(order.len(), opt.threads, EvalScratch::default, |scratch, q| {
        meta_seq_sequential(&batch[order[q]], mm, opt, sinks, scratch)
    });
    outs.extend(order.into_iter().zip(res));
    outs
}

/// GPU path, in three phases so the driver can overlap them across batches
/// (prepare k+1 on the CPU while the GPU executes k):
/// * prepare: per sequence nodes, model-independent tables and DP plan, the
///   flat device layout; sequences the GPU does not take are run entirely on
///   the CPU here;
/// * execute: every (sequence, model) pair is scored and run through the DP
///   on the GPU; one path score per pair comes back;
/// * finish: winners (first maximum in model order, as upstream) are
///   re-evaluated on the CPU to rebuild their node state, then formatted.
pub struct GpuBatch {
    pub batch: Vec<Record>,
    preps: Vec<Prep>,
    flat: crate::gpu::Flat,
    /// (flat group, model, converted, sequence, plan index)
    pairs: Vec<(usize, usize, bool, usize, usize)>,
    cpu_outs: Vec<Option<SeqOut>>,
}

struct Prep {
    enc: EncSeq,
    plan: Vec<(usize, bool)>,
    fresh: [Option<Group>; 2],
    ok: bool,
}

pub fn gpu_prepare(batch: Vec<Record>, mm: &MetaModels, opt: &Options, sinks: &Sinks) -> GpuBatch {
    let tprep = crate::pool::prof::a(17);
    let mut res: Vec<(Prep, Option<crate::gpu::Flat>)> = crate::pool::par_map(batch.len(), opt.threads, |k| {
        let rec = &batch[k];
        let enc = EncSeq::new(rec.seq.clone(), rec.useq.clone());
        let plan = meta_plan(rec.gc, mm);
        let fresh = build_groups(&enc, rec, &plan, mm, opt);
        let ok = fresh.iter().flatten().all(crate::gpu::eligible);
        if !ok {
            // too large (or untabulated length factor): CPU path, below
            return (Prep { enc, plan, fresh: [None, None], ok }, None);
        }
        let _t = crate::pool::prof::a(13);
        let mut f = crate::gpu::Flat::new();
        for grp in fresh.iter().flatten() {
            f.push(grp);
        }
        (Prep { enc, plan, fresh, ok }, Some(f))
    });
    drop(tprep);
    let mut cpu_outs: Vec<Option<SeqOut>> = (0..batch.len()).map(|_| None).collect();
    let cpu_idx: Vec<usize> = (0..batch.len()).filter(|&k| !res[k].0.ok).collect();
    for (k, so) in run_meta_cpu(&batch, &cpu_idx, mm, opt, sinks) {
        cpu_outs[k] = Some(so);
    }
    let tf = crate::pool::prof::a(15);
    let mut pairs = Vec::new();
    let mut preps = Vec::with_capacity(res.len());
    let mut parts = Vec::new();
    let mut base = 0usize;
    for (k, (p, f)) in res.drain(..).enumerate() {
        if let Some(f) = f {
            let mut gidx = [usize::MAX; 2];
            let mut n = 0;
            for g in 0..2 {
                if p.fresh[g].is_some() {
                    gidx[g] = base + n;
                    n += 1;
                }
            }
            base += f.ngroups();
            for (q, &(m, conv)) in p.plan.iter().enumerate() {
                pairs.push((gidx[group_of(mm, m)], m, conv, k, q));
            }
            parts.push(f);
        }
        preps.push(p);
    }
    let flat = crate::gpu::Flat::merge(&parts, opt.threads);
    // freeing ~GBs of pages is slow; do it off the critical path
    std::thread::spawn(move || drop(parts));
    // similar sizes in a warp: largest first
    pairs.sort_by_key(|x| std::cmp::Reverse(flat.nn[x.0]));
    drop(tf);
    GpuBatch { batch, preps, flat, pairs, cpu_outs }
}

/// Run the batch's pairs on the GPU; None on any GPU error.
pub fn gpu_execute(gb: &mut GpuBatch, gpu: &crate::gpu::Gpu, mm: &MetaModels, opt: &Options) -> Option<Vec<f64>> {
    if gb.pairs.is_empty() {
        return Some(Vec::new());
    }
    let ok = gpu.load(&gb.flat, opt.closed);
    let bulk = gb.flat.take_bulk();
    std::thread::spawn(move || drop(bulk));
    if !ok {
        return None;
    }
    let check = std::env::var_os("PF_CHECK_GPU").is_some();
    // node-pairs per GPU run (bounds device scratch: ~130 B per node-pair)
    let budget: usize = std::env::var("PF_GPU_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(24 << 20);
    let (flat, pairs, preps, batch) = (&gb.flat, &gb.pairs, &gb.preps, &gb.batch);
    let mut out = Vec::with_capacity(pairs.len());
    let mut a = 0;
    while a < pairs.len() {
        let mut b = a;
        let mut n = 0usize;
        while b < pairs.len() && (b == a || n + flat.nn[pairs[b].0] <= budget) {
            n += flat.nn[pairs[b].0];
            b += 1;
        }
        let pl: Vec<(usize, usize, bool)> = pairs[a..b].iter().map(|x| (x.0, x.1, x.2)).collect();
        let (path, ns) = gpu.run(flat, &pl, check)?;
        if let Some(ns) = ns {
            // verification: node scores and path scores vs the CPU, bitwise
            let same = |a: f64, b: f64| a.to_bits() == b.to_bits();
            let mut off = 0usize;
            for (x, &(_, m, conv, k, _)) in pairs[a..b].iter().enumerate() {
                let p = &preps[k];
                let grp = p.fresh[group_of(mm, m)].as_ref().unwrap();
                let nn = grp.nodes.len();
                let t = &mm.bins[m].tinf;
                let mut cpu = crate::mscore::Scores::default();
                grp.score_lite(conv, t, &mm.lf[m], opt.closed, &mm.rank[m], None, &mut cpu);
                for i in 0..nn {
                    assert!(
                        same(cpu.cscore[i], ns.c[off + i])
                            && same(cpu.sscore[i], ns.s[off + i])
                            && same(cpu.rscore[i], ns.r[off + i])
                            && same(cpu.uscore[i], ns.u[off + i]),
                        "GPU/CPU node score mismatch: seq {} model {m} node {i}",
                        batch[k].num
                    );
                }
                let (sc, _, _) = meta_eval(&p.enc, grp, conv, t, &mm.lf[m], &mm.rank[m], opt.closed, None);
                assert!(same(sc, path[x]), "GPU/CPU path score mismatch: seq {} model {m}: cpu {sc} gpu {}", batch[k].num, path[x]);
                off += nn;
            }
        }
        out.extend_from_slice(&path);
        a = b;
    }
    Some(out)
}

pub fn gpu_finish(gb: GpuBatch, path: Option<Vec<f64>>, mm: &MetaModels, opt: &Options, sinks: &Sinks) -> Vec<SeqOut> {
    let GpuBatch { batch, preps, pairs, mut cpu_outs, .. } = gb;
    let gpu_idx: Vec<usize> = (0..batch.len()).filter(|&k| preps[k].ok).collect();
    let Some(path) = path else {
        eprint!("Warning: GPU execution failed; finishing on the CPU.\n");
        drop(preps);
        for (k, so) in run_meta_cpu(&batch, &gpu_idx, mm, opt, sinks) {
            cpu_outs[k] = Some(so);
        }
        return cpu_outs.into_iter().map(|o| o.unwrap()).collect();
    };
    let mut scores: Vec<Vec<f64>> = preps.iter().map(|p| vec![0.0; p.plan.len()]).collect();
    for (x, &(_, _, _, k, q)) in pairs.iter().enumerate() {
        scores[k][q] = path[x];
    }
    let fin = crate::pool::par_map(gpu_idx.len(), opt.threads, |x| {
        let k = gpu_idx[x];
        let p = &preps[k];
        let mut max_score = -100.0f64;
        let mut wq = usize::MAX;
        for (q, &sc) in scores[k].iter().enumerate() {
            if sc > max_score {
                max_score = sc;
                wq = q;
            }
        }
        let (m, converted) = p.plan[wq];
        let grp = p.fresh[group_of(mm, m)].as_ref().unwrap();
        let (_sc, ipath, mut nodes) = meta_eval(&p.enc, grp, converted, &mm.bins[m].tinf, &mm.lf[m], &mm.rank[m], opt.closed, None);
        meta_finish(&batch[k], &p.enc, mm, m, grp, &mut nodes, ipath, opt, sinks)
    });
    for (x, so) in fin.into_iter().enumerate() {
        cpu_outs[gpu_idx[x]] = Some(so);
    }
    cpu_outs.into_iter().map(|o| o.unwrap()).collect()
}
