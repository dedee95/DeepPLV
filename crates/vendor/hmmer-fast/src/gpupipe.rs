//! GPU filter cascade for one model group x sequence batch.
//!
//! GPU: SSV (all pairs) -> bias filter -> Viterbi filter -> Forward parser -> fused Forward +
//! Backward parsers + domain decoding (F3 survivors). Between GPU stages the host applies the
//! P-value gates with the CPU's own functions, so every pass/fail decision is the CPU's. The
//! float kernels flag any comparison whose result they cannot certify bit-exact; those (and
//! models too wide for the SSV kernel) are completed by the CPU code, so the output is
//! identical to `--device cpu`.
//!
//! The CPU thread pool then runs domain definition, null2, alignment and hit construction on
//! the survivors (`Engine::post`), while this module works on the next batch.

use crate::bg::Bg;
use crate::cuda::{gpu_table, Gpu, Job, ModelDesc, RegJob, FLAG_RANGE, FLAG_UNCERTAIN, GPU_MAX_P, VIT_OVERFLOW};
use crate::easel::gumbel_surv;
use crate::filter::{bits, gumbel_inv_bits, MAX_TARGET_LEN};
use crate::domaindef::{region_list, NSAMPLES};
use crate::fwdback::{length_moves, F4, OE, OLOOP, OMOVE};
use crate::hmm::{MLAMBDA, MMU, VLAMBDA, VMU};
use crate::model::ModelCtx;
use crate::pipeline::PliConfig;
use crate::post::f3_pass;
use crate::seqio::SeqBatch;
use crate::simd::Isa;
use crate::types::PipelineStats;
use crate::vit::{vit_batch, Target, VitTrans, VitWorkspace};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::Mutex;

/// GPU-side state of the uploaded model group.
pub struct GpuGroup {
    /// index of each model in the SSV kernel's model list (None: SSV runs on the CPU)
    ssv_slot: Vec<Option<usize>>,
    n_ssv: usize,
    /// models with warp Viterbi / Forward-Backward tables; the others' comparisons run on the CPU
    vit_gpu: Vec<bool>,
    fb_gpu: Vec<bool>,
}

/// A comparison that reaches the CPU post stage.
#[derive(Clone, Copy, Debug)]
pub struct Survivor {
    pub g: u32,
    pub s: u32,
    pub nullsc: f32,
    pub filtersc: f32,
    pub fwdsc: f32,
    /// offset of btot/etot/mocc in `CascadeOut::dd`; None = Forward and the rest on the CPU
    pub dd: Option<usize>,
    /// range of this comparison's GPU region ensembles in `CascadeOut::ens`
    pub ens: (u32, u32),
}

/// A region trace ensemble sampled on the GPU.
#[derive(Clone, Copy, Debug)]
pub struct EnsOut {
    pub ireg: u32,
    pub jreg: u32,
    /// offset of the lr null2 sums in `CascadeOut::n2`
    pub n2: usize,
    /// sampled domains: `CascadeOut::sp[sp .. sp + nsp]`
    pub sp: usize,
    pub nsp: u32,
}

pub struct CascadeOut {
    pub surv: Vec<Survivor>,
    pub dd: Vec<f32>,
    pub ens: Vec<EnsOut>,
    pub n2: Vec<f32>,
    pub sp: Vec<[u16; 5]>,
    /// per model: n_past_msv, n_past_bias, n_past_vit, and n_past_fwd for GPU-decoded survivors
    pub per_model: Vec<PipelineStats>,
    /// per sequence: [msv, bias, vit, fwd] (fwd only for GPU-decoded survivors)
    pub per_seq: Vec<[u32; 4]>,
    /// comparisons the GPU could not certify and the CPU recomputed (bias) or will compute (Forward)
    pub n_cpu_redo: usize,
}

fn die(msg: String) -> ! {
    eprintln!("\nError: {msg}");
    std::process::exit(1);
}

fn push_f4(blob: &mut Vec<u8>, v: &[F4]) -> i64 {
    let off = blob.len();
    debug_assert!(off % 16 == 0);
    let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 16) };
    blob.extend_from_slice(bytes);
    (off / 16) as i64
}

fn align16(blob: &mut Vec<u8>) {
    let rem = blob.len() & 15;
    if rem != 0 {
        blob.resize(blob.len() + (16 - rem), 0);
    }
}

/// Targets longer than this run Forward/Backward on the CPU (HMMER_FAST_GPU_MAXL overrides).
fn gpu_fb_max_len() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HMMER_FAST_GPU_MAXL").ok().and_then(|v| v.parse().ok()).unwrap_or(4000))
}

/// Largest cells-per-lane of the warp kernels (wider models use the thread-per-comparison kernels).
const WARP_MAX_CELLS: usize = 32;

/// Lane-interleaved Forward/Backward table for the warp kernels: lane = z*8 + b holds SSE lane
/// z of striped segments q = b*tw + c. Rows 0..6 are the core transitions (tfv order), row 7 is
/// DD, rows 8 + x the match emission odds. Returns (tw, float offset), tw = 0 if not built.
fn push_warp_fb(blob: &mut Vec<u8>, q: usize, rfv: &[F4], tfv: &[F4]) -> (i32, i64) {
    let tw = q.div_ceil(8);
    if tw > WARP_MAX_CELLS {
        return (0, 0);
    }
    let nx = rfv.len() / q;
    let off = blob.len();
    let nfloats = (8 + nx) * tw * 32;
    let old = blob.len();
    blob.resize(old + nfloats * 4, 0);
    let dst = unsafe { std::slice::from_raw_parts_mut(blob.as_mut_ptr().add(old) as *mut f32, nfloats) };
    let mut idx = 0usize;
    for r in 0..7 {
        for c in 0..tw {
            for z in 0..4 {
                for b in 0..8 {
                    let qq = b * tw + c;
                    dst[idx] = if qq < q { unsafe { tfv.get_unchecked(7 * qq + r).0[z] } } else { 0.0 };
                    idx += 1;
                }
            }
        }
    }
    for c in 0..tw {
        for z in 0..4 {
            for b in 0..8 {
                let qq = b * tw + c;
                dst[idx] = if qq < q { unsafe { tfv.get_unchecked(7 * q + qq).0[z] } } else { 0.0 };
                idx += 1;
            }
        }
    }
    for x in 0..nx {
        let base = x * q;
        for c in 0..tw {
            for z in 0..4 {
                for b in 0..8 {
                    let qq = b * tw + c;
                    dst[idx] = if qq < q { unsafe { rfv.get_unchecked(base + qq).0[z] } } else { 0.0 };
                    idx += 1;
                }
            }
        }
    }
    align16(blob);
    (tw as i32, (off / 4) as i64)
}

/// Viterbi tables for the warp kernel: lane l holds nodes k = l*tv + c + 1. Transitions as int4
/// [c][lane] (the 8 i16 words of node k), emissions i16 [x][c][lane]. Returns (tv, byte offsets).
fn push_warp_vit(blob: &mut Vec<u8>, m: usize, trans: &[VitTrans], em: &[[i16; 32]]) -> (i32, i64, i64) {
    let tv = m.div_ceil(32);
    if tv > WARP_MAX_CELLS {
        return (0, 0, 0);
    }
    let wvt = blob.len();
    let nt_words = tv * 32 * 8;
    blob.resize(wvt + nt_words * 2, 0);
    let tdst = unsafe { std::slice::from_raw_parts_mut(blob.as_mut_ptr().add(wvt) as *mut i16, nt_words) };
    let mut idx = 0usize;
    for c in 0..tv {
        for lane in 0..32 {
            let k = lane * tv + c + 1;
            let t = if k <= m { trans[k] } else { trans[0] };
            tdst[idx] = t.bm; tdst[idx + 1] = t.mm; tdst[idx + 2] = t.im; tdst[idx + 3] = t.dm;
            tdst[idx + 4] = t.md; tdst[idx + 5] = t.mi; tdst[idx + 6] = t.ii; tdst[idx + 7] = t.dd;
            idx += 8;
        }
    }
    let wve = blob.len();
    let ne_words = 32 * tv * 32;
    blob.resize(wve + ne_words * 2, 0);
    let edst = unsafe { std::slice::from_raw_parts_mut(blob.as_mut_ptr().add(wve) as *mut i16, ne_words) };
    let mut eidx = 0usize;
    for x in 0..32 {
        for c in 0..tv {
            for lane in 0..32 {
                let k = lane * tv + c + 1;
                edst[eidx] = if k <= m { unsafe { em.get_unchecked(k)[x] } } else { 0 };
                eidx += 1;
            }
        }
    }
    align16(blob);
    (tv as i32, wvt as i64, wve as i64)
}

/// Pre-packed host buffers for a model group (built in parallel on CPU threads, uploaded via DMA).
pub struct PackedGroup {
    tabs: Vec<u8>,
    moff: Vec<i64>,
    ps: Vec<i32>,
    ssv_slot: Vec<Option<usize>>,
    blob: Vec<u8>,
    desc: Vec<ModelDesc>,
    vit_gpu: Vec<bool>,
    fb_gpu: Vec<bool>,
}

/// Build and upload the SSV tables and the bias/Viterbi/Forward profiles of a model group.
pub fn upload_group(gpu: &Gpu, models: &[ModelCtx]) -> GpuGroup {
    upload_group_par(gpu, models, 1, true)
}

pub fn upload_group_par(gpu: &Gpu, models: &[ModelCtx], threads: usize, need_regions: bool) -> GpuGroup {
    let packed = pack_group(models, threads, need_regions);
    upload_packed(gpu, &packed)
}

pub fn upload_packed(gpu: &Gpu, packed: &PackedGroup) -> GpuGroup {
    if !packed.ps.is_empty() {
        gpu.upload_models(&packed.tabs, &packed.moff, &packed.ps).unwrap_or_else(|e| die(format!("GPU model upload failed: {e}")));
    }
    gpu.upload_profiles(&packed.blob, &packed.desc).unwrap_or_else(|e| die(format!("GPU profile upload failed: {e}")));
    GpuGroup {
        n_ssv: packed.ps.len(),
        ssv_slot: packed.ssv_slot.clone(),
        vit_gpu: packed.vit_gpu.clone(),
        fb_gpu: packed.fb_gpu.clone(),
    }
}

/// Pack per-model GPU buffers in parallel across `threads` (pure CPU, safe to overlap with GPU work).
pub fn pack_group(models: &[ModelCtx], threads: usize, need_regions: bool) -> PackedGroup {
    let n = models.len();
    struct PerModel {
        ssv: Option<(Vec<u8>, i32)>,
        blob: Vec<u8>,
        desc: ModelDesc,
        vit_gpu: bool,
        fb_gpu: bool,
        has_rft: bool,
    }
    let build_one = |c: &ModelCtx| -> PerModel {
        let (t, p) = gpu_table(&c.msv);
        let ssv = if p <= GPU_MAX_P { Some((t, p)) } else { None };
        let fb = &c.fb;
        let vp = &c.vit;
        let mut blob: Vec<u8> = Vec::with_capacity(fb.q * 32 * 40);
        let fits_fb = fb.q.div_ceil(8) <= WARP_MAX_CELLS;
        let fits_vit = c.m.div_ceil(32) <= WARP_MAX_CELLS;
        let (rfv, tfv) = if !fits_fb || need_regions {
            (push_f4(&mut blob, &fb.rfv), push_f4(&mut blob, &fb.tfv))
        } else {
            (0, 0)
        };
        let (vtr, vem) = if !fits_vit {
            let vtr = blob.len() as i64;
            let tbytes = unsafe { std::slice::from_raw_parts(vp.trans.as_ptr() as *const u8, vp.trans.len() * std::mem::size_of::<VitTrans>()) };
            blob.extend_from_slice(tbytes);
            let vem = blob.len() as i64;
            let ebytes = unsafe { std::slice::from_raw_parts(vp.em.as_ptr() as *const u8, vp.em.len() * 64) };
            blob.extend_from_slice(ebytes);
            align16(&mut blob);
            (vtr, vem)
        } else {
            (0, 0)
        };
        let (tw, wfb) = push_warp_fb(&mut blob, fb.q, &fb.rfv, &fb.tfv);
        let (tv, wvt, wve) = push_warp_vit(&mut blob, c.m, &vp.trans, &vp.em);
        let (rft, has_rft) = if need_regions && tw > 0 {
            let off = blob.len();
            let q = fb.q;
            let nf = q * 4 * 20;
            blob.resize(off + nf * 4, 0);
            let dst = unsafe { std::slice::from_raw_parts_mut(blob.as_mut_ptr().add(off) as *mut f32, nf) };
            let mut idx = 0usize;
            let rfv_t = &fb.post().rfv_t;
            for qq in 0..q {
                let row = &rfv_t[qq * 20..qq * 20 + 20];
                for z in 0..4 {
                    for x in 0..20 {
                        dst[idx] = row[x].0[z];
                        idx += 1;
                    }
                }
            }
            align16(&mut blob);
            ((off / 4) as i64, true)
        } else {
            (0, false)
        };
        let mut bg = Bg::new();
        bg.set_filter(c.m, &c.gm.compo);
        let mut eo = [0f32; 58];
        for x in 0..29 {
            eo[2 * x] = bg.eo[x][0];
            eo[2 * x + 1] = bg.eo[x][1];
        }
        let desc = ModelDesc {
            m: c.m as i32,
            q: fb.q as i32,
            rfv,
            tfv,
            vtr,
            vem,
            xe_move: fb.xf[OE][OMOVE],
            xe_loop: fb.xf[OE][OLOOP],
            e_loop: vp.e_loop as i32,
            e_move: vp.e_move as i32,
            eo,
            ft1: bg.ft[1],
            fpi: bg.fpi,
            tw,
            tv,
            pad2: 0,
            wfb,
            wvt,
            wve,
            rft,
        };
        PerModel { ssv, blob, desc, vit_gpu: tv > 0, fb_gpu: tw > 0, has_rft }
    };

    let items: Vec<PerModel> = if threads <= 1 || n < 8 {
        models.iter().map(build_one).collect()
    } else {
        let next = AtomicUsize::new(0);
        let slots: Vec<Mutex<Option<PerModel>>> = (0..n).map(|_| Mutex::new(None)).collect();
        std::thread::scope(|sc| {
            for _ in 0..threads.min(n) {
                sc.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    *slots[i].lock().unwrap() = Some(build_one(&models[i]));
                });
            }
        });
        slots.into_iter().map(|s| s.into_inner().unwrap().unwrap()).collect()
    };

    let tab_tot: usize = items.iter().filter_map(|x| x.ssv.as_ref().map(|v| v.0.len())).sum();
    let blob_tot: usize = items.iter().map(|x| x.blob.len()).sum();
    let mut tabs = Vec::with_capacity(tab_tot);
    let mut moff = Vec::with_capacity(n);
    let mut ps = Vec::with_capacity(n);
    let mut ssv_slot = vec![None; n];
    let mut blob = Vec::with_capacity(blob_tot);
    let mut desc = Vec::with_capacity(n);
    let mut vit_gpu = Vec::with_capacity(n);
    let mut fb_gpu = Vec::with_capacity(n);

    for (g, mut pm) in items.into_iter().enumerate() {
        if let Some((t, p)) = pm.ssv {
            ssv_slot[g] = Some(ps.len());
            moff.push(tabs.len() as i64);
            tabs.extend_from_slice(&t);
            ps.push(p);
        }
        let base = blob.len() as i64;
        debug_assert!(base % 16 == 0);
        pm.desc.rfv += base / 16;
        pm.desc.tfv += base / 16;
        pm.desc.vtr += base;
        pm.desc.vem += base;
        pm.desc.wfb += base / 4;
        pm.desc.wvt += base;
        pm.desc.wve += base;
        if pm.has_rft {
            pm.desc.rft += base / 4;
        }
        blob.extend_from_slice(&pm.blob);
        desc.push(pm.desc);
        vit_gpu.push(pm.vit_gpu);
        fb_gpu.push(pm.fb_gpu);
    }

    PackedGroup { tabs, moff, ps, ssv_slot, blob, desc, vit_gpu, fb_gpu }
}

/// Per-sequence, length-only quantities (all computed with the CPU's own functions).
struct SeqConst {
    nullsc: f32,
    p1: f32,
    add1: f32,
    add2: f32,
}

fn seq_const(l: usize) -> SeqConst {
    let mut bg = Bg::new();
    bg.set_length(l.max(1));
    SeqConst {
        nullsc: bg.null_one(l),
        p1: bg.p1,
        // p7_bg_FilterScore(): nullsc + L * log(p1) + log(1 - p1)
        add1: (l as f32) * bg.p1.ln(),
        add2: ((1.0f64 - bg.p1 as f64) as f32).ln(),
    }
}

#[derive(Clone, Copy)]
struct Cand {
    g: u32,
    s: u32,
    usc: f32,
    filtersc: f32,
}

/// Upload a sequence batch to the GPU once (used by hmmscan across all model groups).
pub fn upload_seqs(gpu: &Gpu, batch: &SeqBatch) {
    let soff: Vec<i64> = batch.off.iter().map(|&o| o as i64).collect();
    let slen: Vec<i32> = batch.len.iter().map(|&l| l as i32).collect();
    gpu.set_seqs(&batch.dsq, &soff, &slen).unwrap_or_else(|e| die(format!("GPU sequence upload failed: {e}")));
}

/// Run the cascade for every (model, sequence) pair of the group x batch.
#[allow(clippy::too_many_arguments)]
pub fn cascade(gpu: &Gpu, grp: &GpuGroup, isa: Isa, threads: usize, models: &[ModelCtx], cfgs: &[PliConfig], batch: &SeqBatch) -> CascadeOut {
    cascade_opts(gpu, grp, isa, threads, models, cfgs, batch, true, true)
}

#[allow(clippy::too_many_arguments)]
pub fn cascade_opts(
    gpu: &Gpu,
    grp: &GpuGroup,
    isa: Isa,
    threads: usize,
    models: &[ModelCtx],
    cfgs: &[PliConfig],
    batch: &SeqBatch,
    do_upload_seqs: bool,
    allow_regions: bool,
) -> CascadeOut {
    let g_n = models.len();
    let s_n = batch.n();
    let fail = |what: &str, e: String| -> ! { die(format!("GPU {what} failed: {e}")) };
    let mut out = CascadeOut {
        surv: Vec::new(),
        dd: Vec::new(),
        ens: Vec::new(),
        n2: Vec::new(),
        sp: Vec::new(),
        per_model: vec![PipelineStats::default(); g_n],
        per_seq: vec![[0u32; 4]; s_n],
        n_cpu_redo: 0,
    };
    if s_n == 0 || g_n == 0 {
        return out;
    }
    for &l in &batch.len {
        if l > MAX_TARGET_LEN {
            panic!("Target sequence length > 100K, over comparison pipeline limit.\n(Did you mean to use nhmmer/nhmmscan?)");
        }
    }
    let sc: Vec<SeqConst> = batch.len.iter().map(|&l| seq_const(l)).collect();
    if do_upload_seqs {
        upload_seqs(gpu, batch);
    }

    // 1. SSV on the GPU
    let mut xe = vec![0i16; grp.n_ssv * s_n];
    if grp.n_ssv > 0 {
        gpu.ssv(&mut xe).unwrap_or_else(|e| fail("SSV", e));
    }

    // 2. MSV gate (CPU threads, one model at a time): bias candidates, or with --nobias the
    //    Viterbi candidates and direct survivors.
    let t_gate = crate::prof::start();
    let next = AtomicUsize::new(0);
    type Gate = (Vec<Cand>, Vec<Cand>, Vec<Cand>, u64);
    let slots: Vec<Mutex<Option<Gate>>> = (0..g_n).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..threads.min(g_n).max(1) {
            scope.spawn(|| loop {
                let g = next.fetch_add(1, Ordering::Relaxed);
                if g >= g_n {
                    break;
                }
                let c = &models[g];
                let cfg = &cfgs[g];
                let mmu = c.gm.evparam[MMU] as f64;
                let mlambda = c.gm.evparam[MLAMBDA] as f64;
                let mf1_bits = gumbel_inv_bits(cfg.f1, mmu, mlambda);
                let mf1_nats_lo: f32 = if mf1_bits.is_finite() {
                    (mf1_bits * std::f64::consts::LN_2 - 0.01) as f32
                } else if mf1_bits.is_sign_negative() {
                    f32::NEG_INFINITY
                } else {
                    f32::INFINITY
                };
                let (mut bias, mut vit, mut surv, mut npass) = (Vec::new(), Vec::new(), Vec::new(), 0u64);
                for s in 0..s_n {
                    let l = batch.len[s];
                    if l == 0 {
                        continue;
                    }
                    let dsq = batch.dsq(s);
                    let usc = match grp.ssv_slot[g] {
                        Some(j) => c.msv.score_from_xe(isa, c.msv.xe_from_signed(xe[j * s_n + s]), dsq, l),
                        None => c.msv.score(isa, dsq, l),
                    };
                    let nullsc = sc[s].nullsc;
                    if usc - nullsc < mf1_nats_lo {
                        continue;
                    }
                    let p = gumbel_surv(bits(usc, nullsc) as f64, mmu, mlambda);
                    if p > cfg.f1 {
                        continue;
                    }
                    npass += 1;
                    let cand = Cand { g: g as u32, s: s as u32, usc, filtersc: nullsc };
                    if cfg.do_biasfilter {
                        bias.push(cand);
                    } else if p > cfg.f2 {
                        vit.push(cand);
                    } else {
                        surv.push(cand);
                    }
                }
                *slots[g].lock().unwrap() = Some((bias, vit, surv, npass));
            });
        }
    });
    let mut bias_c = Vec::new();
    let mut vit_c = Vec::new();
    let mut surv_c = Vec::new();
    for (g, sl) in slots.into_iter().enumerate() {
        let (b, v, s, n) = sl.into_inner().unwrap().unwrap();
        out.per_model[g].n_past_msv += n;
        for c in b.iter().chain(&v).chain(&s) {
            out.per_seq[c.s as usize][0] += 1;
        }
        if !cfgs[g].do_biasfilter {
            // without the bias filter every MSV survivor also "passes" it
            out.per_model[g].n_past_bias += n;
            for c in v.iter().chain(&s) {
                out.per_seq[c.s as usize][1] += 1;
            }
        }
        bias_c.extend(b);
        vit_c.extend(v);
        surv_c.extend(s);
    }
    crate::prof::add(crate::prof::SSV, t_gate, 0);

    // 3. bias filter
    if !bias_c.is_empty() {
        let t = crate::prof::start();
        let jobs: Vec<Job> = bias_c
            .iter()
            .map(|c| {
                let k = &sc[c.s as usize];
                Job { model: c.g as i32, seq: c.s as i32, f: [k.p1, 1.0f32 - k.p1, k.add1, k.add2] }
            })
            .collect();
        let mut fs = vec![0f32; jobs.len()];
        let mut fl = vec![0i32; jobs.len()];
        gpu.bias(&jobs, &mut fs, &mut fl).unwrap_or_else(|e| fail("bias filter", e));
        for (j, c) in bias_c.iter().enumerate() {
            let (g, s) = (c.g as usize, c.s as usize);
            let m = &models[g];
            let l = batch.len[s];
            let filtersc = if fl[j] != 0 {
                out.n_cpu_redo += 1;
                let mut bg = Bg::new();
                bg.set_filter(m.m, &m.gm.compo);
                bg.set_length(l);
                bg.filter_score(batch.dsq(s), l)
            } else {
                fs[j]
            };
            let p = gumbel_surv(bits(c.usc, filtersc) as f64, m.gm.evparam[MMU] as f64, m.gm.evparam[MLAMBDA] as f64);
            if p > cfgs[g].f1 {
                continue;
            }
            out.per_model[g].n_past_bias += 1;
            out.per_seq[s][1] += 1;
            let cand = Cand { filtersc, ..*c };
            if p > cfgs[g].f2 {
                vit_c.push(cand);
            } else {
                surv_c.push(cand);
            }
        }
        crate::prof::add(crate::prof::BIAS, t, jobs.len() as u64);
    }

    // 4. Viterbi filter
    let mut fwd_c: Vec<Cand> = Vec::with_capacity(surv_c.len() + vit_c.len() / 8);
    for c in &surv_c {
        out.per_model[c.g as usize].n_past_vit += 1;
        out.per_seq[c.s as usize][2] += 1;
        fwd_c.push(*c);
    }
    // models too wide for the warp kernel: Viterbi on the CPU (one model at a time, sequence order)
    let (vit_c, vit_cpu): (Vec<Cand>, Vec<Cand>) = vit_c.into_iter().partition(|c| grp.vit_gpu[c.g as usize]);
    if !vit_cpu.is_empty() {
        let mut ws = VitWorkspace::default();
        let mut i = 0;
        while i < vit_cpu.len() {
            let g = vit_cpu[i].g as usize;
            let mut j = i;
            while j < vit_cpu.len() && vit_cpu[j].g as usize == g {
                j += 1;
            }
            let run = &vit_cpu[i..j];
            let targets: Vec<Target> = run.iter().map(|c| Target { dsq: batch.dsq(c.s as usize), l: batch.len[c.s as usize] }).collect();
            let mut vsc = vec![0f32; targets.len()];
            vit_batch(&models[g].vit, isa, &targets, &mut vsc, &mut ws);
            let gm = &models[g].gm;
            for (c, &v) in run.iter().zip(&vsc) {
                let p = gumbel_surv(bits(v, c.filtersc) as f64, gm.evparam[VMU] as f64, gm.evparam[VLAMBDA] as f64);
                if p > cfgs[g].f2 {
                    continue;
                }
                out.per_model[g].n_past_vit += 1;
                out.per_seq[c.s as usize][2] += 1;
                fwd_c.push(*c);
            }
            i = j;
        }
    }
    if !vit_c.is_empty() {
        let t = crate::prof::start();
        let mv: Vec<i16> = vit_c.iter().map(|c| models[c.g as usize].vit.move_w(batch.len[c.s as usize])).collect();
        let jobs: Vec<Job> = vit_c
            .iter()
            .zip(&mv)
            .map(|(c, &m)| Job { model: c.g as i32, seq: c.s as i32, f: [f32::from_bits(m as i32 as u32), 0.0, 0.0, 0.0] })
            .collect();
        let mut xc = vec![0i32; jobs.len()];
        gpu.vit(&jobs, &mut xc).unwrap_or_else(|e| fail("Viterbi filter", e));
        for (j, c) in vit_c.iter().enumerate() {
            let g = c.g as usize;
            let vp = &models[g].vit;
            let vsc = if xc[j] == VIT_OVERFLOW { f32::INFINITY } else { vp.finish(xc[j] as i16, mv[j]) };
            let gm = &models[g].gm;
            let p = gumbel_surv(bits(vsc, c.filtersc) as f64, gm.evparam[VMU] as f64, gm.evparam[VLAMBDA] as f64);
            if p > cfgs[g].f2 {
                continue;
            }
            out.per_model[g].n_past_vit += 1;
            out.per_seq[c.s as usize][2] += 1;
            fwd_c.push(*c);
        }
        crate::prof::add(crate::prof::VIT, t, jobs.len() as u64);
    }
    // HMMER takes the survivors of a model in sequence order
    fwd_c.sort_by_key(|c| (c.g, c.s));

    // 5. Forward parser + F3
    let fjob = |c: &Cand| {
        let fb = &models[c.g as usize].fb;
        let l = batch.len[c.s as usize];
        // p7_oprofile_ReconfigRestLength()
        let pmove = (2.0f32 + fb.nj) / (l as f32 + 2.0f32 + fb.nj);
        Job { model: c.g as i32, seq: c.s as i32, f: [pmove, 1.0f32 - pmove, 0.0, 0.0] }
    };
    let mut fb_c: Vec<(Cand, f32)> = Vec::new();
    // models too wide for the warp kernels, and very long targets (one warp walks the whole
    // sequence serially; a single such comparison would hold up the whole stage): Forward and
    // the rest in the CPU post stage
    let maxl = gpu_fb_max_len();
    let (fwd_c, mut fwd_cpu): (Vec<Cand>, Vec<Cand>) =
        fwd_c.into_iter().partition(|c| grp.fb_gpu[c.g as usize] && batch.len[c.s as usize] <= maxl);
    // load balance: part of the Forward-stage work goes to the CPU post stage
    let pick = cpu_pick(&fwd_c, cpu_share(), models, batch);
    let fwd_c: Vec<Cand> = fwd_c.into_iter().zip(pick).filter_map(|(c, p)| if p { fwd_cpu.push(c); None } else { Some(c) }).collect();
    for c in &fwd_cpu {
        out.surv.push(Survivor { g: c.g, s: c.s, nullsc: sc[c.s as usize].nullsc, filtersc: c.filtersc, fwdsc: 0.0, dd: None, ens: (0, 0) });
    }
    if !fwd_c.is_empty() {
        let t = crate::prof::start();
        let jobs: Vec<Job> = fwd_c.iter().map(fjob).collect();
        let mut fsc = vec![0f32; jobs.len()];
        let mut fl = vec![0i32; jobs.len()];
        gpu.fwd(&jobs, &mut fsc, &mut fl).unwrap_or_else(|e| fail("Forward filter", e));
        for (j, c) in fwd_c.iter().enumerate() {
            let g = c.g as usize;
            if fl[j] & (FLAG_UNCERTAIN | FLAG_RANGE) != 0 {
                out.n_cpu_redo += 1;
                out.surv.push(Survivor { g: c.g, s: c.s, nullsc: sc[c.s as usize].nullsc, filtersc: c.filtersc, fwdsc: 0.0, dd: None, ens: (0, 0) });
                continue;
            }
            if f3_pass(&models[g].gm, &cfgs[g], fsc[j], c.filtersc) {
                fb_c.push((*c, fsc[j]));
            }
        }
        crate::prof::add(crate::prof::FWD, t, jobs.len() as u64);
    }

    // 6. Forward + Backward + domain decoding for the F3 survivors
    if !fb_c.is_empty() {
        let t = crate::prof::start();
        let jobs: Vec<Job> = fb_c.iter().map(|(c, _)| fjob(c)).collect();
        let total: usize = fb_c.iter().map(|(c, _)| 3 * (batch.len[c.s as usize] + 1)).sum();
        out.dd = vec![0f32; total];
        let mut fl = vec![0i32; jobs.len()];
        gpu.fwdbck(&jobs, &mut out.dd, &mut fl).unwrap_or_else(|e| fail("Forward/Backward", e));
        let mut off = 0usize;
        for (j, (c, fwdsc)) in fb_c.iter().enumerate() {
            let n = 3 * (batch.len[c.s as usize] + 1);
            let nullsc = sc[c.s as usize].nullsc;
            if fl[j] != 0 {
                out.n_cpu_redo += 1;
                out.surv.push(Survivor { g: c.g, s: c.s, nullsc, filtersc: c.filtersc, fwdsc: 0.0, dd: None, ens: (0, 0) });
            } else {
                out.per_model[c.g as usize].n_past_fwd += 1;
                out.per_seq[c.s as usize][3] += 1;
                out.surv.push(Survivor { g: c.g, s: c.s, nullsc, filtersc: c.filtersc, fwdsc: *fwdsc, dd: Some(off), ens: (0, 0) });
            }
            off += n;
        }
        crate::prof::add(crate::prof::BCK, t, jobs.len() as u64);
    }
    // 7. trace ensembles of the multidomain regions (domain definition's sampling step)
    if allow_regions && gpu_regions_share() > 0.0 {
        let t = crate::prof::start();
        region_ensembles(gpu, grp, models, cfgs, batch, &mut out, gpu_regions_share());
        crate::prof::add(crate::prof::GPU_REG, t, out.ens.len() as u64);
    }
    out.surv.sort_by_key(|v| (v.g, v.s));
    out
}

/// Share of the Forward-stage work (permille) the cascade hands to the CPU post stage,
/// and share of multidomain regions (permille) offloaded to the GPU warp-cooperative kernel.
static CPU_SHARE: AtomicU32 = AtomicU32::new(0);
static REG_SHARE: AtomicU32 = AtomicU32::new(500);

fn fixed_share() -> Option<f64> {
    static V: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HMMER_FAST_GPU_CPU_SHARE").ok().and_then(|v| v.parse::<f64>().ok()).map(|x| x.clamp(0.0, 1.0)))
}

fn fixed_reg_share() -> Option<f64> {
    static V: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("HMMER_FAST_GPU_REGIONS").ok().map(|v| {
            if v == "0" {
                0.0
            } else if v == "1" {
                1.0
            } else {
                v.parse::<f64>().unwrap_or(1.0).clamp(0.0, 1.0)
            }
        })
    })
}

fn cpu_share() -> f64 {
    fixed_share().unwrap_or_else(|| CPU_SHARE.load(Ordering::Relaxed) as f64 / 1000.0)
}

fn gpu_regions_share() -> f64 {
    fixed_reg_share().unwrap_or_else(|| REG_SHARE.load(Ordering::Relaxed) as f64 / 1000.0)
}

/// Smooth transition between model groups in hmmsearch: keep learned GPU/CPU balance
/// instead of hard-resetting REG_SHARE to 1.0 (which forced every group to re-learn from scratch).
pub fn reset_balance_for_group() {
    // Only clamp extreme CPU_SHARE softly so a hit-heavy group never starts starved on CPU.
    let cs = CPU_SHARE.load(Ordering::Relaxed);
    if cs > 600 {
        CPU_SHARE.store(600, Ordering::Relaxed);
    }
}

/// Feed back one pipeline step: wall seconds of the cascade and of the overlapping post stage.
/// Two-knob damped balance:
///   - when CPU post is slower (`diff < 0`): pull Forward back to GPU (`CPU_SHARE -> 0`),
///     then push multidomain regions to GPU (`REG_SHARE -> 1`);
///   - when GPU cascade is slower (`diff > 0`): pull regions back to CPU (`REG_SHARE -> 0`),
///     then push Forward to CPU (`CPU_SHARE -> 1`).
pub fn balance(t_cascade: f64, t_post: f64) {
    if t_cascade < 0.005 || t_post < 0.005 {
        return;
    }
    let diff = (t_cascade - t_post) / (t_cascade + t_post);
    if diff < 0.0 {
        let mut cs = CPU_SHARE.load(Ordering::Relaxed) as f64 / 1000.0;
        let mut rs = REG_SHARE.load(Ordering::Relaxed) as f64 / 1000.0;
        let step = -diff;
        if fixed_share().is_none() && cs > 0.0 {
            cs = (cs - 0.85 * step).clamp(0.0, 1.0);
            CPU_SHARE.store((cs * 1000.0).round() as u32, Ordering::Relaxed);
        }
        if fixed_reg_share().is_none() && cs < 0.10 {
            rs = (rs + 0.65 * step).clamp(0.0, 1.0);
            REG_SHARE.store((rs * 1000.0).round() as u32, Ordering::Relaxed);
        }
    } else {
        let mut cs = CPU_SHARE.load(Ordering::Relaxed) as f64 / 1000.0;
        let mut rs = REG_SHARE.load(Ordering::Relaxed) as f64 / 1000.0;
        let step = diff;
        if fixed_reg_share().is_none() && rs > 0.0 {
            rs = (rs - 0.70 * step).clamp(0.0, 1.0);
            REG_SHARE.store((rs * 1000.0).round() as u32, Ordering::Relaxed);
        }
        if fixed_share().is_none() && rs < 0.25 {
            cs = (cs + 0.65 * step).clamp(0.0, 1.0);
            CPU_SHARE.store((cs * 1000.0).round() as u32, Ordering::Relaxed);
        }
    }
}

/// The current CPU share (for the stage profile).
pub fn cpu_share_now() -> f64 {
    cpu_share()
}

/// Pick `frac` of the cells (L x Q) of `cands` for the CPU, widest models first (the slowest
/// warp kernels), longest targets next.
fn cpu_pick(cands: &[Cand], frac: f64, models: &[ModelCtx], batch: &SeqBatch) -> Vec<bool> {
    let mut pick = vec![false; cands.len()];
    if frac <= 0.0 || cands.is_empty() {
        return pick;
    }
    let q = |c: &Cand| models[c.g as usize].fb.q;
    let cells = |c: &Cand| (batch.len[c.s as usize] * q(c)) as f64;
    let total: f64 = cands.iter().map(cells).sum();
    let mut ord: Vec<usize> = (0..cands.len()).collect();
    ord.sort_by_key(|&i| (std::cmp::Reverse(q(&cands[i])), std::cmp::Reverse(batch.len[cands[i].s as usize]), i));
    let mut acc = 0.0;
    for i in ord {
        if acc >= frac * total {
            break;
        }
        acc += cells(&cands[i]);
        pick[i] = true;
    }
    pick
}

/// Max multidomain region length offloaded to GPU warp-cooperative traceback (keeps long
/// serial stragglers on the fast CPU cores). HMMER_FAST_GPU_REG_MAXL overrides.
fn gpu_reg_max_len() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("HMMER_FAST_GPU_REG_MAXL").ok().and_then(|v| v.parse().ok()).unwrap_or(1024))
}

/// Sample the trace ensembles of up to `share` of the GPU-decoded survivors' multidomain regions
/// on the GPU (shortest regions first, capped at `gpu_reg_max_len()`). Remaining regions stay
/// with the CPU post stage; both paths produce bit-identical results.
fn region_ensembles(
    gpu: &Gpu,
    grp: &GpuGroup,
    models: &[ModelCtx],
    cfgs: &[PliConfig],
    batch: &SeqBatch,
    out: &mut CascadeOut,
    share: f64,
) {
    let x0 = crate::easel::Randomness::new_fast(cfgs[0].seed).state();
    let max_lr = gpu_reg_max_len();
    let mut cands: Vec<(RegJob, usize)> = Vec::new();
    for (si, sv) in out.surv.iter().enumerate() {
        let Some(o) = sv.dd else { continue };
        let g = sv.g as usize;
        if !grp.fb_gpu[g] || models[g].m >= u16::MAX as usize {
            continue;
        }
        let l = batch.len[sv.s as usize];
        let n = l + 1;
        let dd = &out.dd[o..o + 3 * n];
        // domaindef reconfigures the profile to multihit at the full target length
        let (pmove, ploop) = length_moves(1.0, l);
        for (i, j, multi) in region_list(&dd[..n], &dd[n..2 * n], &dd[2 * n..], l) {
            let lr = j - i + 1;
            if !multi || lr > max_lr || lr >= u16::MAX as usize {
                continue;
            }
            let cap = (NSAMPLES * (4 + lr / 40)).min(NSAMPLES * 64) as i32;
            cands.push((RegJob { model: g as i32, seq: sv.s as i32, ireg: i as i32, lr: lr as i32, f: [pmove, ploop, 0.5, 0.5], x0, cap }, si));
        }
    }
    if cands.is_empty() {
        return;
    }
    // Select shortest regions first up to `share` of candidate work (preserves per-survivor region order).
    let take_n = ((cands.len() as f64) * share).round() as usize;
    if take_n == 0 {
        return;
    }
    let mut keep = vec![true; cands.len()];
    if take_n < cands.len() {
        let mut ord: Vec<usize> = (0..cands.len()).collect();
        ord.sort_unstable_by_key(|&k| cands[k].0.lr);
        keep.fill(false);
        for &k in &ord[..take_n] {
            keep[k] = true;
        }
    }
    let mut jobs: Vec<RegJob> = Vec::with_capacity(take_n);
    let mut owner: Vec<usize> = Vec::with_capacity(take_n);
    for (k, (jb, si)) in cands.into_iter().enumerate() {
        if keep[k] {
            jobs.push(jb);
            owner.push(si);
        }
    }
    let total: usize = jobs.iter().map(|j| j.lr as usize).sum();
    let mut n2 = vec![0f32; total];
    let mut nsp = vec![0i32; jobs.len()];
    let mut fl = vec![0i32; jobs.len()];
    let sp = gpu.regions(&jobs, &mut n2, &mut nsp, &mut fl).unwrap_or_else(|e| die(format!("GPU region ensembles failed: {e}")));
    let (mut n2o, mut spo) = (0usize, 0usize);
    for (k, jb) in jobs.iter().enumerate() {
        let lr = jb.lr as usize;
        if fl[k] == 0 {
            let si = owner[k];
            let e = out.ens.len() as u32;
            let sv = &mut out.surv[si];
            if sv.ens.1 == 0 {
                sv.ens.0 = e;
            }
            sv.ens.1 += 1;
            out.ens.push(EnsOut { ireg: jb.ireg as u32, jreg: (jb.ireg + jb.lr - 1) as u32, n2: n2o, sp: spo, nsp: nsp[k] as u32 });
        } else {
            out.n_cpu_redo += 1;
        }
        n2o += lr;
        spo += nsp[k] as usize;
    }
    out.n2 = n2;
    out.sp = sp;
}

/// `hmmer-fast gpucheck <hmm> <fasta>`: run each GPU stage on real candidates and compare it
/// bit for bit with the CPU implementation. Prints one line per stage; returns the number of
/// mismatches (flagged comparisons are not mismatches: the pipeline recomputes them on the CPU).
pub fn selfcheck(gpu: &Gpu, models: &[ModelCtx], batch: &SeqBatch, isa: Isa, max_pairs: usize) -> usize {
    use crate::fwdback::{backward, forward, Omx};
    crate::simd::hmmer_fp_init();
    let grp = upload_group(gpu, models);
    let s_n = batch.n();
    let soff: Vec<i64> = batch.off.iter().map(|&o| o as i64).collect();
    let slen: Vec<i32> = batch.len.iter().map(|&l| l as i32).collect();
    gpu.set_seqs(&batch.dsq, &soff, &slen).unwrap();
    let sc: Vec<SeqConst> = batch.len.iter().map(|&l| seq_const(l)).collect();
    // candidates: pairs whose MSV P-value passes a loose threshold (more pairs than the pipeline)
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    'outer: for (g, c) in models.iter().enumerate() {
        for s in 0..s_n {
            let l = batch.len[s];
            if l == 0 {
                continue;
            }
            let usc = c.msv.score(isa, batch.dsq(s), l);
            let p = gumbel_surv(bits(usc, sc[s].nullsc) as f64, c.gm.evparam[MMU] as f64, c.gm.evparam[MLAMBDA] as f64);
            if p <= 0.2 {
                pairs.push((g, s));
                if pairs.len() >= max_pairs {
                    break 'outer;
                }
            }
        }
    }
    let _ = grp;
    let mut bad = 0usize;
    let n = pairs.len();
    // bias
    let jobs: Vec<Job> = pairs.iter().map(|&(g, s)| Job { model: g as i32, seq: s as i32, f: [sc[s].p1, 1.0 - sc[s].p1, sc[s].add1, sc[s].add2] }).collect();
    let (mut fs, mut fl) = (vec![0f32; n], vec![0i32; n]);
    let t = std::time::Instant::now();
    gpu.bias(&jobs, &mut fs, &mut fl).unwrap();
    let tg = t.elapsed().as_secs_f64();
    let (mut mis, mut flg) = (0, 0);
    for (j, &(g, s)) in pairs.iter().enumerate() {
        let mut bg = Bg::new();
        bg.set_filter(models[g].m, &models[g].gm.compo);
        bg.set_length(batch.len[s]);
        let cpu = bg.filter_score(batch.dsq(s), batch.len[s]);
        if fl[j] != 0 {
            flg += 1;
        } else if cpu.to_bits() != fs[j].to_bits() {
            mis += 1;
            if mis <= 3 {
                eprintln!("  bias mismatch g={g} s={s}: cpu {cpu:e} gpu {:e}", fs[j]);
            }
        }
    }
    eprintln!("bias     {n:>8} pairs  {mis} mismatches  {flg} flagged  gpu {tg:.3}s");
    bad += mis;
    // Viterbi
    let mv: Vec<i16> = pairs.iter().map(|&(g, s)| models[g].vit.move_w(batch.len[s])).collect();
    let jobs: Vec<Job> = pairs.iter().zip(&mv).map(|(&(g, s), &m)| Job { model: g as i32, seq: s as i32, f: [f32::from_bits(m as i32 as u32), 0.0, 0.0, 0.0] }).collect();
    let mut xc = vec![0i32; n];
    let t = std::time::Instant::now();
    gpu.vit(&jobs, &mut xc).unwrap();
    let tg = t.elapsed().as_secs_f64();
    let mut mis = 0;
    let mut ws = crate::vit::VitWorkspace::default();
    for (j, &(g, s)) in pairs.iter().enumerate() {
        let vp = &models[g].vit;
        let gpu_sc = if xc[j] == VIT_OVERFLOW { f32::INFINITY } else { vp.finish(xc[j] as i16, mv[j]) };
        let mut o = [0f32];
        crate::vit::vit_batch(vp, isa, &[crate::vit::Target { dsq: batch.dsq(s), l: batch.len[s] }], &mut o, &mut ws);
        if o[0].to_bits() != gpu_sc.to_bits() {
            mis += 1;
            if mis <= 3 {
                eprintln!("  vit mismatch g={g} s={s}: cpu {} gpu {gpu_sc}", o[0]);
            }
        }
    }
    eprintln!("viterbi  {n:>8} pairs  {mis} mismatches  gpu {tg:.3}s");
    bad += mis;
    // Forward, then Forward+Backward+decoding
    let jobs: Vec<Job> = pairs
        .iter()
        .map(|&(g, s)| {
            let fb = &models[g].fb;
            let pmove = (2.0f32 + fb.nj) / (batch.len[s] as f32 + 2.0f32 + fb.nj);
            Job { model: g as i32, seq: s as i32, f: [pmove, 1.0 - pmove, 0.0, 0.0] }
        })
        .collect();
    let (mut fsc, mut fl) = (vec![0f32; n], vec![0i32; n]);
    let t = std::time::Instant::now();
    gpu.fwd(&jobs, &mut fsc, &mut fl).unwrap();
    let tg = t.elapsed().as_secs_f64();
    let total: usize = pairs.iter().map(|&(_, s)| 3 * (batch.len[s] + 1)).sum();
    let mut dd = vec![0f32; total];
    let mut fl2 = vec![0i32; n];
    let t = std::time::Instant::now();
    gpu.fwdbck(&jobs, &mut dd, &mut fl2).unwrap();
    let tg2 = t.elapsed().as_secs_f64();
    let (mut mis, mut flg, mut mis2, mut flg2) = (0, 0, 0, 0);
    let (mut ox, mut ob) = (Omx::default(), Omx::default());
    let mut off = 0usize;
    let (mut bt, mut et, mut mo) = (Vec::new(), Vec::new(), Vec::new());
    for (j, &(g, s)) in pairs.iter().enumerate() {
        let l = batch.len[s];
        let mut fb = models[g].fb.clone();
        fb.reconfig_length(l);
        let cpu = forward(false, batch.dsq(s), l, &fb, &mut ox);
        if fl[j] != 0 {
            flg += 1;
        } else if cpu.to_bits() != fsc[j].to_bits() {
            mis += 1;
            if mis <= 3 {
                eprintln!("  fwd mismatch g={g} s={s}: cpu {cpu:e} gpu {:e}", fsc[j]);
            }
        }
        let k = l + 1;
        if fl2[j] != 0 {
            flg2 += 1;
        } else {
            backward(false, batch.dsq(s), l, &fb, &ox, &mut ob);
            bt.resize(k, 0.0);
            et.resize(k, 0.0);
            mo.resize(k, 0.0);
            let ok = crate::decoding::domain_decoding(&fb, &ox, &ob, &mut bt, &mut et, &mut mo).is_ok();
            let gd = &dd[off..off + 3 * k];
            let same = ok
                && (0..k).all(|i| bt[i].to_bits() == gd[i].to_bits() && et[i].to_bits() == gd[k + i].to_bits() && mo[i].to_bits() == gd[2 * k + i].to_bits());
            if !same {
                mis2 += 1;
                if mis2 <= 3 {
                    let i = (0..k).find(|&i| bt[i].to_bits() != gd[i].to_bits() || et[i].to_bits() != gd[k + i].to_bits() || mo[i].to_bits() != gd[2 * k + i].to_bits()).unwrap_or(0);
                    eprintln!("  decode mismatch g={g} s={s} L={l} at i={i}: cpu ({:e},{:e},{:e}) gpu ({:e},{:e},{:e})", bt[i], et[i], mo[i], gd[i], gd[k + i], gd[2 * k + i]);
                }
            }
        }
        off += 3 * k;
    }
    eprintln!("forward  {n:>8} pairs  {mis} mismatches  {flg} flagged  gpu {tg:.3}s");
    eprintln!("fwd+bck+decoding {n:>8} pairs  {mis2} mismatches  {flg2} flagged  gpu {tg2:.3}s");

    // region trace ensembles of the multidomain regions found in the GPU decodings
    let x0 = crate::easel::Randomness::new_fast(42).state();
    let mut rjobs = Vec::new();
    let mut off = 0usize;
    for (j, &(g, s)) in pairs.iter().enumerate() {
        let l = batch.len[s];
        let k = l + 1;
        if fl2[j] == 0 && grp.fb_gpu[g] {
            let gd = &dd[off..off + 3 * k];
            let (pmove, ploop) = length_moves(1.0, l);
            for (i, jr, multi) in region_list(&gd[..k], &gd[k..2 * k], &gd[2 * k..], l) {
                let lr = jr - i + 1;
                if multi && lr < u16::MAX as usize {
                    let cap = (NSAMPLES * (4 + lr / 40)).min(NSAMPLES * 64) as i32;
                    rjobs.push(RegJob { model: g as i32, seq: s as i32, ireg: i as i32, lr: lr as i32, f: [pmove, ploop, 0.5, 0.5], x0, cap });
                }
            }
        }
        off += 3 * k;
    }
    let rtot: usize = rjobs.iter().map(|j| j.lr as usize).sum();
    let (mut n2, mut nsp, mut rfl) = (vec![0f32; rtot], vec![0i32; rjobs.len()], vec![0i32; rjobs.len()]);
    let t = std::time::Instant::now();
    let sp = gpu.regions(&rjobs, &mut n2, &mut nsp, &mut rfl).unwrap();
    let tg3 = t.elapsed().as_secs_f64();
    let mut ddef = crate::domaindef::DomainDef::new(42);
    let (mut mis3, mut flg3, mut n2o, mut spo, mut ndom) = (0, 0, 0usize, 0usize, 0usize);
    for (k, jb) in rjobs.iter().enumerate() {
        let (g, s, lr) = (jb.model as usize, jb.seq as usize, jb.lr as usize);
        if rfl[k] != 0 {
            flg3 += 1;
        } else {
            let mut fb = models[g].fb.clone();
            fb.reconfig_multihit(batch.len[s]);
            let ireg = jb.ireg as usize;
            let (cn2, csp) = ddef.sample_region(&fb, batch.dsq(s), ireg, ireg + lr - 1);
            let gsp = &sp[spo..spo + nsp[k] as usize];
            ndom += csp.len();
            let same_n2 = cn2.iter().zip(&n2[n2o..n2o + lr]).all(|(a, b)| a.to_bits() == b.to_bits());
            let same_sp = csp.len() == gsp.len() && csp.iter().zip(gsp).all(|(c, g)| (0..5).all(|u| c[u] == g[u] as i32));
            if !(same_n2 && same_sp) {
                mis3 += 1;
                if mis3 <= 3 {
                    let p = (0..lr).find(|&p| cn2[p].to_bits() != n2[n2o + p].to_bits());
                    let d = (0..csp.len().min(gsp.len())).find(|&d| (0..5).any(|u| csp[d][u] != gsp[d][u] as i32));
                    eprintln!(
                        "  region mismatch g={g} s={s} region {ireg}+{lr}: n2 first diff {p:?} ({:?} vs {:?}), domains cpu {} gpu {} first diff {d:?} ({:?} vs {:?})",
                        p.map(|p| cn2[p]), p.map(|p| n2[n2o + p]), csp.len(), gsp.len(), d.map(|d| csp[d]), d.map(|d| gsp[d])
                    );
                }
            }
        }
        n2o += lr;
        spo += nsp[k] as usize;
    }
    eprintln!("regions  {:>8} ensembles ({ndom} sampled domains)  {mis3} mismatches  {flg3} flagged  gpu {tg3:.3}s", rjobs.len());
    bad + mis + mis2 + mis3
}
