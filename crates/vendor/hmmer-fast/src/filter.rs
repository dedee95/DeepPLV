//! Filter stages of p7_Pipeline() (MSV/SSV -> bias -> Viterbi), batched per model x chunk.

use crate::bg::Bg;
use crate::easel::gumbel_surv;
use crate::model::ModelCtx;
use crate::msv::{ssv_pair_supported, ssv_xe_pair, tjb_b, Xe};
use crate::pipeline::PliConfig;
use crate::simd::Isa;
use crate::types::PipelineStats;
use crate::vit::{vit_batch, Target, VitWorkspace};

pub const MAX_TARGET_LEN: usize = 100_000;

#[derive(Clone, Copy, Debug)]
pub struct Survivor {
    /// index into the caller's target list
    pub t: usize,
    pub nullsc: f32,
    pub filtersc: f32,
}

#[derive(Default)]
pub struct FilterWorkspace {
    pub vit: VitWorkspace,
    /// per target of the last call: 0 = failed MSV, 1 = passed MSV, 2 = passed bias, 3 = passed Viterbi
    pub level: Vec<u8>,
    vt: Vec<Target<'static>>,
    /// (t, nullsc, filtersc, is_exact_filtersc)
    vidx: Vec<(usize, f32, f32, bool)>,
    vout: Vec<f32>,
    uscs: Vec<f32>,
}

#[inline]
pub fn bits(sc: f32, null: f32) -> f32 {
    // C: seq_score (float) = (sc - null) / eslCONST_LOG2 (double)
    ((sc - null) as f64 / std::f64::consts::LN_2) as f32
}

/// Safe inverse of `gumbel_surv(x, mu, lambda) == p`: returns the bitscore `x` where `gumbel_surv`
/// crosses `p` (+inf if p <= 0, -inf if p >= 1). Used with a wide safety margin to avoid calling
/// `exp()` on pairs far from the threshold while keeping 100% bit-identical decisions.
#[inline]
pub fn gumbel_inv_bits(p: f64, mu: f64, lambda: f64) -> f64 {
    if p >= 1.0 {
        f64::NEG_INFINITY
    } else if p <= 0.0 {
        f64::INFINITY
    } else {
        let neg_ln = -((-p).ln_1p());
        mu - neg_ln.ln() / lambda
    }
}

/// Run MSV, bias and Viterbi filters for one model over `targets` (dsq 1-indexed, len L).
/// `bg` must have `set_filter(M, compo)` applied for this model. Survivors (passed the
/// Viterbi stage) are appended to `out`. Updates nseqs/nres/n_past_* counters.
pub fn run_filters<'a>(
    ctx: &ModelCtx,
    bg: &mut Bg,
    cfg: &PliConfig,
    isa: Isa,
    targets: &[Target<'a>],
    gpu_xe: Option<&[Xe]>,
    stats: &mut PipelineStats,
    ws: &mut FilterWorkspace,
    out: &mut Vec<Survivor>,
) {
    run_filters_with_nullsc(ctx, bg, cfg, isa, targets, None, gpu_xe, stats, ws, out);
}

#[allow(clippy::too_many_arguments)]
pub fn run_filters_with_nullsc<'a>(
    ctx: &ModelCtx,
    bg: &mut Bg,
    cfg: &PliConfig,
    isa: Isa,
    targets: &[Target<'a>],
    pre_nullsc: Option<&[f32]>,
    gpu_xe: Option<&[Xe]>,
    stats: &mut PipelineStats,
    ws: &mut FilterWorkspace,
    out: &mut Vec<Survivor>,
) {
    let mmu = ctx.gm.evparam[crate::hmm::MMU] as f64;
    let mlambda = ctx.gm.evparam[crate::hmm::MLAMBDA] as f64;
    let vmu = ctx.gm.evparam[crate::hmm::VMU] as f64;
    let vlambda = ctx.gm.evparam[crate::hmm::VLAMBDA] as f64;
    let mf1_bits = gumbel_inv_bits(cfg.f1, mmu, mlambda);
    let mf2_bits = gumbel_inv_bits(cfg.f2, mmu, mlambda);
    let vf2_bits = gumbel_inv_bits(cfg.f2, vmu, vlambda);
    // Conservative nats pre-filter: if usc - nullsc < mf1_nats_lo, gumbel_surv > f1 is guaranteed.
    let mf1_nats_lo: f32 = if mf1_bits.is_finite() {
        (mf1_bits * std::f64::consts::LN_2 - 0.01) as f32
    } else if mf1_bits.is_sign_negative() {
        f32::NEG_INFINITY
    } else {
        f32::INFINITY
    };

    ws.vidx.clear();
    // SAFETY: the 'static lifetime never escapes this call; vt is cleared before return.
    let vt: &mut Vec<Target<'a>> = unsafe { std::mem::transmute(&mut ws.vt) };
    vt.clear();
    ws.level.clear();
    ws.level.resize(targets.len(), 0);
    let t_loop = crate::prof::start();
    let mut bias_ns = 0u64;

    // Score SSV/MSV: use 2-sequence lockstep SSV for small models when running on CPU.
    let use_pair = gpu_xe.is_none() && ssv_pair_supported(&ctx.msv, isa);
    ws.uscs.clear();
    ws.uscs.resize(targets.len(), f32::NEG_INFINITY);
    if use_pair {
        let mut t = 0usize;
        let n = targets.len();
        while t + 1 < n {
            let tg0 = &targets[t];
            let tg1 = &targets[t + 1];
            let l0 = tg0.l;
            let l1 = tg1.l;
            if l0 > MAX_TARGET_LEN || l1 > MAX_TARGET_LEN {
                panic!("Target sequence length > 100K, over comparison pipeline limit.\n(Did you mean to use nhmmer/nhmmscan?)");
            }
            if l0 > 0 && l1 > 0 && ctx.msv.ssv_applicable(tjb_b(l0)) && ctx.msv.ssv_applicable(tjb_b(l1)) {
                let (x0, x1) = ssv_xe_pair(&ctx.msv, isa, tg0.dsq, l0, tg1.dsq, l1);
                ws.uscs[t] = ctx.msv.score_from_xe(isa, Xe::Value(x0), tg0.dsq, l0);
                ws.uscs[t + 1] = ctx.msv.score_from_xe(isa, Xe::Value(x1), tg1.dsq, l1);
            } else {
                if l0 > 0 {
                    ws.uscs[t] = ctx.msv.score(isa, tg0.dsq, l0);
                }
                if l1 > 0 {
                    ws.uscs[t + 1] = ctx.msv.score(isa, tg1.dsq, l1);
                }
            }
            t += 2;
        }
        if t < n {
            let tg = &targets[t];
            if tg.l > MAX_TARGET_LEN {
                panic!("Target sequence length > 100K, over comparison pipeline limit.\n(Did you mean to use nhmmer/nhmmscan?)");
            }
            if tg.l > 0 {
                ws.uscs[t] = ctx.msv.score(isa, tg.dsq, tg.l);
            }
        }
    }

    for (t, tg) in targets.iter().enumerate() {
        let l = tg.l;
        stats.nseqs += 1;
        stats.nres += l as u64;
        if l == 0 {
            continue;
        }
        if !use_pair && l > MAX_TARGET_LEN {
            panic!("Target sequence length > 100K, over comparison pipeline limit.\n(Did you mean to use nhmmer/nhmmscan?)");
        }
        let nullsc = match pre_nullsc {
            Some(ns) => unsafe { *ns.get_unchecked(t) },
            None => {
                bg.set_length(l);
                bg.null_one(l)
            }
        };
        let usc = if use_pair {
            unsafe { *ws.uscs.get_unchecked(t) }
        } else {
            match gpu_xe {
                Some(xe) => ctx.msv.score_from_xe(isa, xe[t], tg.dsq, l),
                None => ctx.msv.score(isa, tg.dsq, l),
            }
        };
        if usc - nullsc < mf1_nats_lo {
            continue;
        }
        let mut p = gumbel_surv(bits(usc, nullsc) as f64, mmu, mlambda);
        if p > cfg.f1 {
            continue;
        }
        stats.n_past_msv += 1;
        ws.level[t] = 1;
        let (filtersc, exact_fs, skip_vit) = if cfg.do_biasfilter {
            let tb = crate::prof::start();
            bg.set_length(l);
            let margin = 0.05 + (l as f64) * 1e-5;
            let fs_fast = bg.filter_score_fast(tg.dsq, l);
            let fast_b = bits(usc, fs_fast) as f64;
            let res = if fs_fast.is_finite() && fast_b < mf1_bits - margin {
                None
            } else if fs_fast.is_finite() && fast_b > mf1_bits + margin && fast_b < mf2_bits - margin {
                // Guaranteed to pass f1 and fail f2 -> goes to Viterbi; defer exact filtersc unless it passes Viterbi.
                Some((fs_fast, false, false))
            } else {
                let fs = bg.filter_score(tg.dsq, l);
                p = gumbel_surv(bits(usc, fs) as f64, mmu, mlambda);
                if p > cfg.f1 {
                    None
                } else {
                    Some((fs, true, p <= cfg.f2))
                }
            };
            if let Some(tb) = tb {
                bias_ns += tb.elapsed().as_nanos() as u64;
            }
            match res {
                None => continue,
                Some(v) => v,
            }
        } else {
            (nullsc, true, p <= cfg.f2)
        };
        stats.n_past_bias += 1;
        ws.level[t] = 2;
        if !skip_vit {
            vt.push(*tg);
            ws.vidx.push((t, nullsc, filtersc, exact_fs));
        } else {
            stats.n_past_vit += 1;
            ws.level[t] = 3;
            out.push(Survivor { t, nullsc, filtersc });
        }
    }
    if let Some(t) = t_loop {
        let tot = t.elapsed().as_nanos() as u64;
        crate::prof::add_ns(crate::prof::SSV, tot.saturating_sub(bias_ns), targets.len() as u64);
        crate::prof::add_ns(crate::prof::BIAS, bias_ns, 0);
    }
    if !vt.is_empty() {
        let tv = crate::prof::start();
        ws.vout.clear();
        ws.vout.resize(vt.len(), 0.0);
        vit_batch(&ctx.vit, isa, vt, &mut ws.vout, &mut ws.vit);
        crate::prof::add(crate::prof::VIT, tv, vt.len() as u64);
        for (j, &(t, nullsc, mut filtersc, exact_fs)) in ws.vidx.iter().enumerate() {
            let vsc = ws.vout[j];
            if !exact_fs {
                let l = targets[t].l;
                let margin = 0.05 + (l as f64) * 1e-5;
                let vb = bits(vsc, filtersc) as f64;
                if vb < vf2_bits - margin {
                    continue;
                }
                let tb = crate::prof::start();
                bg.set_length(l);
                filtersc = bg.filter_score(targets[t].dsq, l);
                crate::prof::add(crate::prof::BIAS, tb, 0);
            }
            let p = gumbel_surv(bits(vsc, filtersc) as f64, vmu, vlambda);
            if p > cfg.f2 {
                continue;
            }
            stats.n_past_vit += 1;
            ws.level[t] = 3;
            out.push(Survivor { t, nullsc, filtersc });
        }
    }
    vt.clear();
    // keep survivors in input order (HMMER processes targets sequentially)
    out.sort_by_key(|s| s.t);
}
