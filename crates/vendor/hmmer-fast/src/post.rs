//! The post-Viterbi tail of p7_Pipeline(): Forward parser + F3 filter, Backward parser,
//! domain definition, null2 correction, scores/P-values, and Hit construction.

use crate::alidisplay::SeqInfo;
use crate::bg::Bg;
use crate::domaindef::DomainDef;
use crate::easel::{exp_logsurv, exp_surv, flogsum, CONST_LOG2};
use crate::fwdback::{backward, forward, Omx};
pub use crate::fwdback::FbProfile;
use crate::hmm::{FLAMBDA, FTAU};
use crate::pipeline::{Mode, PliConfig};
use crate::profile::Profile;
use crate::stotrace::fsum;
use crate::types::{Hit, IS_INCLUDED, IS_REPORTED};

/// Reusable per-thread working memory (parser matrices, domain definition state, RNG).
pub struct PostWorkspace {
    pub oxf: Omx,
    pub oxf2: Omx,
    pub oxb: Omx,
    pub oxb2: Omx,
    pub dpf2: Vec<[f32; 8]>,
    ddef: DomainDef,
}

/// Full (envelope) DP matrices larger than this are freed after each call to keep RSS bounded;
/// results are unaffected (matrices are fully rewritten before every use).
const MAX_RETAINED_DP_BYTES: usize = 4 << 20;

impl PostWorkspace {
    pub fn new(seed: u32) -> Self {
        PostWorkspace {
            oxf: Omx::default(),
            oxf2: Omx::default(),
            oxb: Omx::default(),
            oxb2: Omx::default(),
            dpf2: Vec::new(),
            ddef: DomainDef::new(seed),
        }
    }

    fn trim(&mut self) {
        for m in [&mut self.ddef.fwd, &mut self.ddef.bck] {
            if m.dpf.capacity() * std::mem::size_of::<crate::fwdback::F4>() > MAX_RETAINED_DP_BYTES {
                *m = Omx::default();
            }
        }
    }
}

pub enum PostOutcome {
    /// Forward P-value above F3: filtered out.
    FailF3,
    /// Passed F3, but domain definition found no region / envelope / domain.
    NoDomains,
    /// Had domains, but the target fails p7_pli_TargetReportable() (only possible when Z or
    /// bit cutoffs are known up front); C creates no hit in this case.
    NotReportable,
    Hit(Box<Hit>),
}

pub struct PostResult {
    pub fwdsc: f32,
    pub outcome: PostOutcome,
}

#[inline]
fn bits(nats: f32) -> f32 {
    (nats as f64 / CONST_LOG2) as f32
}

/// Runs p7_Pipeline from p7_ForwardParser() onward. Caller already did:
/// bg.set_length(L); om.reconfig_length(L); nullsc = bg.null_one(L);
/// filtersc = bias-filter score (or nullsc if !cfg.do_biasfilter).
/// dsq is 1-indexed with sentinels (dsq[0], dsq[L+1] = 255), len L+2.
/// Search mode: hit name/acc/desc = sequence's; Scan mode: = model's (gm.name/acc/desc).
/// Forward-parser F3 test of p7_Pipeline(): true if the comparison passes.
#[inline]
pub fn f3_pass(gm: &Profile, cfg: &PliConfig, fwdsc: f32, filtersc: f32) -> bool {
    let seq_score = bits(fwdsc - filtersc);
    !(exp_surv(seq_score as f64, gm.evparam[FTAU] as f64, gm.evparam[FLAMBDA] as f64) > cfg.f3)
}

/// Where the post-Viterbi tail gets its Forward/Backward results from.
pub enum Decoded<'a> {
    /// compute Forward + F3 + Backward + domain decoding on the CPU
    Cpu,
    /// Forward parser already computed on the CPU into `ws.oxf` (and F3 already passed)
    CpuPreFwd { fwdsc: f32 },
    /// Forward and Backward parsers already computed on the CPU into `ws.oxf` and `ws.oxb`
    CpuPreFwdBck { fwdsc: f32 },
    /// precomputed on the GPU: Forward score (F3 already passed) and btot/etot/mocc
    Gpu { fwdsc: f32, dd: &'a [f32], ens: &'a [crate::domaindef::Ensemble<'a>] },
}

#[allow(clippy::too_many_arguments)]
pub fn post_viterbi(
    ws: &mut PostWorkspace,
    om: &mut FbProfile,
    gm: &Profile,
    bg: &Bg,
    cfg: &PliConfig,
    sq_name: &str,
    sq_acc: Option<&str>,
    sq_desc: Option<&str>,
    dsq: &[u8],
    l: usize,
    nullsc: f32,
    filtersc: f32,
    seqidx: i64,
) -> PostResult {
    post_tail(ws, om, gm, bg, cfg, sq_name, sq_acc, sq_desc, dsq, l, nullsc, filtersc, seqidx, Decoded::Cpu)
}

/// Runs p7_Pipeline from p7_ForwardParser() onward (or from domain definition onward, when the
/// GPU already did Forward/Backward/decoding). Same preconditions as `post_viterbi`.
#[allow(clippy::too_many_arguments)]
pub fn post_tail(
    ws: &mut PostWorkspace,
    om: &mut FbProfile,
    gm: &Profile,
    bg: &Bg,
    cfg: &PliConfig,
    sq_name: &str,
    sq_acc: Option<&str>,
    sq_desc: Option<&str>,
    dsq: &[u8],
    l: usize,
    nullsc: f32,
    filtersc: f32,
    seqidx: i64,
    src: Decoded,
) -> PostResult {
    assert!(l > 0, "post_viterbi on an empty sequence");
    assert!(l <= 100_000, "Target sequence length > 100K, over comparison pipeline limit");
    assert_eq!(dsq.len(), l + 2, "dsq must be 1-indexed with both sentinels");
    assert_eq!(om.l, l, "FbProfile not length-configured for this sequence");
    let tau = gm.evparam[FTAU] as f64;
    let lambda = gm.evparam[FLAMBDA] as f64;
    let sq = SeqInfo { name: sq_name, acc: sq_acc, desc: sq_desc, dsq, l };

    let mut _tp = PostTimer(None);
    let fwdsc = match src {
        Decoded::Cpu => {
            let tf = crate::prof::start();
            let fwdsc = forward(false, dsq, l, om, &mut ws.oxf);
            crate::prof::add(crate::prof::FWD, tf, 1);
            if !f3_pass(gm, cfg, fwdsc, filtersc) {
                return PostResult { fwdsc, outcome: PostOutcome::FailF3 };
            }
            _tp = PostTimer(crate::prof::start());
            let tb = crate::prof::start();
            backward(false, dsq, l, om, &ws.oxf, &mut ws.oxb);
            crate::prof::add(crate::prof::BCK, tb, 1);
            ws.ddef.by_posterior_heuristics(&sq, om, gm, &ws.oxf, &ws.oxb);
            fwdsc
        }
        Decoded::CpuPreFwd { fwdsc } => {
            _tp = PostTimer(crate::prof::start());
            let tb = crate::prof::start();
            backward(false, dsq, l, om, &ws.oxf, &mut ws.oxb);
            crate::prof::add(crate::prof::BCK, tb, 1);
            ws.ddef.by_posterior_heuristics(&sq, om, gm, &ws.oxf, &ws.oxb);
            fwdsc
        }
        Decoded::CpuPreFwdBck { fwdsc } => {
            _tp = PostTimer(crate::prof::start());
            ws.ddef.by_posterior_heuristics(&sq, om, gm, &ws.oxf, &ws.oxb);
            fwdsc
        }
        Decoded::Gpu { fwdsc, dd, ens } => {
            _tp = PostTimer(crate::prof::start());
            ws.ddef.by_posterior_heuristics_decoded(&sq, om, gm, dd, ens);
            fwdsc
        }
    };
    ws.trim();
    let ddef = &mut ws.ddef;
    if ddef.nregions == 0 || ddef.nenvelopes == 0 || ddef.dcl.is_empty() {
        return PostResult { fwdsc, outcome: PostOutcome::NoDomains };
    }

    let ln_omega = (bg.omega as f64).ln();
    let mut seqbias = if cfg.do_null2 {
        let s = fsum(&ddef.n2sc[..=l]);
        flogsum(0.0, (ln_omega + s as f64) as f32)
    } else {
        0.0
    };
    let mut pre_score = bits(fwdsc - nullsc);
    let mut seq_score = bits(fwdsc - (nullsc + seqbias));

    let mut sum_score = 0.0f32;
    seqbias = 0.0;
    let mut ld: i64 = 0;
    if cfg.do_null2 {
        for d in &ddef.dcl {
            if crate::fwdback::fsub(d.envsc, d.domcorrection) > 0.0 {
                sum_score += d.envsc;
                ld += d.jenv - d.ienv + 1;
                seqbias += d.domcorrection;
            }
        }
        seqbias = flogsum(0.0, (ln_omega + seqbias as f64) as f32);
    } else {
        for d in &ddef.dcl {
            if d.envsc > 0.0 {
                sum_score += d.envsc;
                ld += d.jenv - d.ienv + 1;
            }
        }
        seqbias = 0.0;
    }
    let ln_len = ((l as f32) / ((l + 3) as f32)) as f64;
    let ln_len = ln_len.ln();
    sum_score = (sum_score as f64 + (l as i64 - ld) as f64 * ln_len) as f32;
    let pre2_score = bits(sum_score - nullsc);
    sum_score = bits(sum_score - (nullsc + seqbias));

    if ld > 0 && sum_score > seq_score {
        seq_score = sum_score;
        pre_score = pre2_score;
    }

    let lnp = exp_logsurv(seq_score as f64, tau, lambda);
    if !cfg.target_reportable(seq_score, lnp) {
        return PostResult { fwdsc, outcome: PostOutcome::NotReportable };
    }

    let (name, acc, desc) = match cfg.mode {
        Mode::Search => (
            sq_name.to_string(),
            sq_acc.filter(|s| !s.is_empty()).map(str::to_string),
            sq_desc.filter(|s| !s.is_empty()).map(str::to_string),
        ),
        Mode::Scan => (gm.name.clone(), gm.acc.clone(), gm.desc.clone()),
    };
    let mut hit = Hit {
        name,
        acc,
        desc,
        ndom: ddef.dcl.len() as i32,
        nexpected: ddef.nexpected,
        nregions: ddef.nregions,
        nclustered: ddef.nclustered,
        noverlaps: ddef.noverlaps,
        nenvelopes: ddef.nenvelopes,
        pre_score,
        pre_lnp: exp_logsurv(pre_score as f64, tau, lambda),
        score: seq_score,
        lnp,
        sortkey: if cfg.inc_by_e { -lnp } else { seq_score as f64 },
        sum_score,
        sum_lnp: exp_logsurv(sum_score as f64, tau, lambda),
        dcl: {
            let mut d = std::mem::take(&mut ddef.dcl);
            d.shrink_to_fit();
            d
        },
        best_domain: 0,
        seqidx,
        ..Default::default()
    };

    for d in 0..hit.dcl.len() {
        let dom = &mut hit.dcl[d];
        let dl = dom.jenv - dom.ienv + 1;
        let bitscore = (dom.envsc as f64 + (l as i64 - dl) as f64 * ln_len) as f32;
        dom.dombias = if cfg.do_null2 { flogsum(0.0, (ln_omega + dom.domcorrection as f64) as f32) } else { 0.0 };
        dom.bitscore = bits(bitscore - (nullsc + dom.dombias));
        dom.lnp = exp_logsurv(dom.bitscore as f64, tau, lambda);
        if hit.dcl[d].bitscore > hit.dcl[hit.best_domain].bitscore {
            hit.best_domain = d;
        }
    }

    if cfg.use_bit_cutoffs.is_some() {
        if cfg.target_reportable(hit.score, hit.lnp) {
            hit.flags |= IS_REPORTED;
            if cfg.target_includable(hit.score, hit.lnp) {
                hit.flags |= IS_INCLUDED;
            }
        }
        for dom in &mut hit.dcl {
            if cfg.domain_reportable(dom.bitscore, dom.lnp) {
                dom.is_reported = true;
                if cfg.domain_includable(dom.bitscore, dom.lnp) {
                    dom.is_included = true;
                }
            }
        }
    }

    PostResult { fwdsc, outcome: PostOutcome::Hit(Box::new(hit)) }
}

struct PostTimer(Option<std::time::Instant>);
impl Drop for PostTimer {
    fn drop(&mut self) {
        crate::prof::add(crate::prof::POST, self.0, 1);
    }
}
