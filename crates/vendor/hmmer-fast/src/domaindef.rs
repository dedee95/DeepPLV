//! Domain definition by posterior decoding heuristics (port of p7_domaindef.c, plus the
//! P7_SPENSEMBLE segment-pair clustering of p7_spensemble.c and esl_cluster single linkage).

use crate::alidisplay::{alidisplay_create, SeqInfo};
use crate::alphabet::{K, KP};
use crate::decoding::{decoding, domain_decoding};
use crate::easel::Randomness;
use crate::fwdback::{backward, forward, FbProfile, Omx, F4};
use crate::null2::{null2_by_domain_counts, null2_by_expectation};
use crate::optacc::{oa_trace, optimal_accuracy};
use crate::profile::Profile;
use crate::stotrace::{stochastic_trace_onthefly, ECache, SampledDom};
use crate::trace::Trace;
use crate::types::Domain;

// ---------------------------------------------------------------- segment-pair ensemble

#[derive(Clone, Copy, Debug, Default)]
pub struct SpCoord {
    pub idx: i32,
    pub i: i32,
    pub j: i32,
    pub k: i32,
    pub m: i32,
    pub prob: f32,
}

#[derive(Clone, Copy, Debug, Default)]
struct SpFast {
    i: i32,
    j: i32,
    k: i32,
    m: i32,
    lsq: i32,
    lhmm: i32,
    d1: i32,
    d2: i32,
    uid: u32,
}

#[derive(Debug, Default)]
pub struct SpEnsemble {
    pub nsamples: i32,
    pub sp: Vec<SpCoord>,
    fast: Vec<SpFast>,
    workspace: Vec<usize>,
    pub assignment: Vec<i32>,
    pub nc: usize,
    epc: Vec<i32>,
    pub sigc: Vec<SpCoord>,
    uid_map: Vec<(u64, u32)>,
    seen_uid: Vec<bool>,
    cl_off: Vec<usize>,
    cl_mem: Vec<usize>,
}

const MIN_OVERLAP: f32 = 0.8;
const OF_SMALLER: bool = true;
const MAX_DIAGDIFF: i32 = 4;
const MIN_POSTERIOR: f32 = 0.25;
const MIN_ENDPOINTP: f32 = 0.02;

#[inline(always)]
fn link_fast(h1: &SpFast, h2: &SpFast) -> bool {
    if (h1.d1 - h2.d1).abs() > MAX_DIAGDIFF && (h1.d2 - h2.d2).abs() > MAX_DIAGDIFF {
        return false;
    }
    let nov = h1.j.min(h2.j) - h1.i.max(h2.i) + 1;
    if nov <= 0 {
        return false;
    }
    let n = if OF_SMALLER { h1.lsq.min(h2.lsq) } else { h1.lsq.max(h2.lsq) };
    if nov * 5 < n * 4 || (nov as f32) / (n as f32) < MIN_OVERLAP {
        return false;
    }
    let nov2 = h1.m.min(h2.m) - h1.k.max(h2.k);
    if nov2 <= 0 {
        return false;
    }
    let n2 = if OF_SMALLER { h1.lhmm.min(h2.lhmm) } else { h1.lhmm.max(h2.lhmm) };
    if nov2 * 5 < n2 * 4 || (nov2 as f32) / (n2 as f32) < MIN_OVERLAP {
        return false;
    }
    true
}

/// esl_vec_IArgMax()
fn iargmax(v: &[i32]) -> usize {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    best
}

impl SpEnsemble {
    pub fn reuse(&mut self) {
        self.nsamples = 0;
        self.sp.clear();
        self.nc = 0;
        self.sigc.clear();
    }

    /// p7_spensemble_Add()
    pub fn add(&mut self, sampleidx: i32, i: i32, j: i32, k: i32, m: i32) {
        if sampleidx > self.nsamples {
            panic!("seg pair's <sampleidx> is out of order");
        } else if sampleidx == self.nsamples {
            self.nsamples += 1;
        }
        self.sp.push(SpCoord { idx: sampleidx, i, j, k, m, prob: 0.0 });
    }

    /// esl_cluster_SingleLinkage() over the sampled segment pairs.
    /// Exact duplicate `(i,j,k,m)` skipping preserves `assignment[]` and `nc` bit-for-bit:
    /// once any node with a given coord scans `a`, every remaining neighbor of that coord has
    /// already been moved out of `a`, so subsequent copies of the same coord have zero links in `a`.
    fn single_linkage(&mut self) {
        let n = self.sp.len();
        self.fast.clear();
        self.fast.reserve(n);
        let cap = (n.next_power_of_two() * 2).max(64);
        let mask = cap - 1;
        self.uid_map.clear();
        self.uid_map.resize(cap, (u64::MAX, 0));
        let mut n_uid = 0u32;
        for s in &self.sp {
            let key = ((s.i as u64 & 0xffff) << 48)
                | ((s.j as u64 & 0xffff) << 32)
                | ((s.k as u64 & 0xffff) << 16)
                | (s.m as u64 & 0xffff);
            // Only deduplicate when coordinates fit in 16 bits (always true for L <= 65535, M <= 65535)
            let fits = (s.i | s.j | s.k | s.m) >= 0 && (s.i | s.j | s.k | s.m) <= 0xffff;
            let uid = if fits {
                let mut h = (key.wrapping_mul(0x9e3779b97f4a7c15) >> 32) as usize & mask;
                loop {
                    let entry = unsafe { *self.uid_map.get_unchecked(h) };
                    if entry.0 == key {
                        break entry.1;
                    }
                    if entry.0 == u64::MAX {
                        let id = n_uid;
                        n_uid += 1;
                        unsafe { *self.uid_map.get_unchecked_mut(h) = (key, id) };
                        break id;
                    }
                    h = (h + 1) & mask;
                }
            } else {
                let id = n_uid;
                n_uid += 1;
                id
            };
            self.fast.push(SpFast {
                i: s.i,
                j: s.j,
                k: s.k,
                m: s.m,
                lsq: s.j - s.i + 1,
                lhmm: s.m - s.k + 1,
                d1: s.i - s.k,
                d2: s.j - s.m,
                uid,
            });
        }
        self.seen_uid.clear();
        self.seen_uid.resize(n_uid as usize, false);

        self.workspace.clear();
        self.workspace.resize(2 * n, 0);
        self.assignment.clear();
        self.assignment.resize(n, 0);
        let (a, b) = self.workspace.split_at_mut(n);
        for v in 0..n {
            a[v] = n - v - 1;
        }
        let mut na = n;
        let mut nb = 0usize;
        let mut nc = 0i32;
        let fast = &self.fast;
        while na > 0 {
            let v = a[na - 1];
            na -= 1;
            b[nb] = v;
            nb += 1;
            while nb > 0 {
                let v = b[nb - 1];
                nb -= 1;
                self.assignment[v] = nc;
                let hv = unsafe { *fast.get_unchecked(v) };
                let u = hv.uid as usize;
                if unsafe { *self.seen_uid.get_unchecked(u) } {
                    continue;
                }
                unsafe { *self.seen_uid.get_unchecked_mut(u) = true };
                let mut ii = na;
                while ii > 0 {
                    let i = ii - 1;
                    let w = unsafe { *a.get_unchecked(i) };
                    if link_fast(&hv, unsafe { fast.get_unchecked(w) }) {
                        unsafe { *a.get_unchecked_mut(i) = *a.get_unchecked(na - 1) };
                        na -= 1;
                        unsafe { *b.get_unchecked_mut(nb) = w };
                        nb += 1;
                    }
                    ii -= 1;
                }
            }
            nc += 1;
        }
        self.nc = nc as usize;
    }

    /// p7_spensemble_Cluster(); returns the number of significant clusters (sigc).
    pub fn cluster(&mut self) -> usize {
        self.single_linkage();
        self.sigc.clear();
        let n = self.sp.len();
        let nc = self.nc;
        if nc == 0 {
            return 0;
        }
        // Group indices by cluster in one O(n) pass (preserving ascending h order per cluster).
        self.cl_off.clear();
        self.cl_off.resize(nc + 1, 0);
        for &c in &self.assignment[..n] {
            self.cl_off[c as usize + 1] += 1;
        }
        for c in 0..nc {
            self.cl_off[c + 1] += self.cl_off[c];
        }
        self.cl_mem.clear();
        self.cl_mem.resize(n, 0);
        let mut cur = self.cl_off[..nc].to_vec();
        for h in 0..n {
            let c = self.assignment[h] as usize;
            let pos = cur[c];
            self.cl_mem[pos] = h;
            cur[c] = pos + 1;
        }
        let mut epc = std::mem::take(&mut self.epc);
        for c in 0..nc {
            let mem = &self.cl_mem[self.cl_off[c]..self.cl_off[c + 1]];
            let mut idx_of_last = -1;
            let mut ninc = 0i32;
            for &h in mem {
                let s = &self.sp[h];
                if s.idx != idx_of_last {
                    ninc += 1;
                }
                idx_of_last = s.idx;
            }
            if (ninc as f32) / (self.nsamples as f32) < MIN_POSTERIOR {
                continue;
            }
            let s0 = self.sp[mem[0]];
            let (mut imin, mut imax) = (s0.i, s0.i);
            let (mut jmin, mut jmax) = (s0.j, s0.j);
            let (mut kmin, mut kmax) = (s0.k, s0.k);
            let (mut mmin, mut mmax) = (s0.m, s0.m);
            for &h in &mem[1..] {
                let s = self.sp[h];
                imin = imin.min(s.i);
                imax = imax.max(s.i);
                jmin = jmin.min(s.j);
                jmax = jmax.max(s.j);
                kmin = kmin.min(s.k);
                kmax = kmax.max(s.k);
                mmin = mmin.min(s.m);
                mmax = mmax.max(s.m);
            }
            let epc_threshold = ((ninc as f32) * MIN_ENDPOINTP).ceil() as i32;

            epc.clear();
            epc.resize((imax - imin + 1) as usize, 0);
            for &h in mem {
                epc[(self.sp[h].i - imin) as usize] += 1;
            }
            let mut best_i = imin;
            while best_i <= imax && epc[(best_i - imin) as usize] < epc_threshold {
                best_i += 1;
            }
            if best_i > imax {
                best_i = imin + iargmax(&epc) as i32;
            }

            epc.clear();
            epc.resize((kmax - kmin + 1) as usize, 0);
            for &h in mem {
                epc[(self.sp[h].k - kmin) as usize] += 1;
            }
            let mut best_k = kmin;
            while best_k <= kmax && epc[(best_k - kmin) as usize] < epc_threshold {
                best_k += 1;
            }
            if best_k > kmax {
                best_k = kmin + iargmax(&epc) as i32;
            }

            epc.clear();
            epc.resize((jmax - jmin + 1) as usize, 0);
            for &h in mem {
                epc[(self.sp[h].j - jmin) as usize] += 1;
            }
            let mut best_j = jmax;
            while best_j >= jmin && epc[(best_j - jmin) as usize] < epc_threshold {
                best_j -= 1;
            }
            if best_j < jmin {
                best_j = jmin + iargmax(&epc) as i32;
            }

            epc.clear();
            epc.resize((mmax - mmin + 1) as usize, 0);
            for &h in mem {
                epc[(self.sp[h].m - mmin) as usize] += 1;
            }
            let mut best_m = mmax;
            while best_m >= mmin && epc[(best_m - mmin) as usize] < epc_threshold {
                best_m -= 1;
            }
            if best_m < mmin {
                best_m = mmin + iargmax(&epc) as i32;
            }

            if best_i > best_j || best_k > best_m {
                continue;
            }
            self.sigc.push(SpCoord {
                idx: c as i32,
                i: best_i,
                j: best_j,
                k: best_k,
                m: best_m,
                prob: (ninc as f32) / (self.nsamples as f32),
            });
        }
        self.epc = epc;
        // glibc qsort (mergesort for small arrays) is stable; so is sort_by_key.
        self.sigc.sort_by_key(|s| s.i);
        self.sigc.len()
    }
}

// ---------------------------------------------------------------- domain definition

const RT1: f32 = 0.25;
const RT2: f32 = 0.10;
const RT3: f32 = 0.20;
pub const NSAMPLES: usize = 200;

/// is_multidomain_region() on the domain-decoding arrays.
fn is_multidomain(btot: &[f32], etot: &[f32], i: usize, j: usize) -> bool {
    let mut max = -1.0f32;
    for z in i..=j {
        let a = etot[z] - etot[i - 1];
        let b = btot[j] - btot[z - 1];
        let expected_n = if a < b { a } else { b };
        max = if max > expected_n { max } else { expected_n };
    }
    max >= RT3
}

/// The regions p7_domaindef_ByPosteriorHeuristics() visits, in order: (i, j, multidomain).
/// They depend only on the decoding arrays btot/etot/mocc[0..=l].
pub fn region_list(btot: &[f32], etot: &[f32], mocc: &[f32], l: usize) -> Vec<(usize, usize, bool)> {
    let mut out = Vec::new();
    let mut i: isize = -1;
    let mut triggered = false;
    for j in 1..=l {
        if !triggered {
            if mocc[j] - (btot[j] - btot[j - 1]) < RT2 {
                i = j as isize;
            } else if i == -1 {
                i = j as isize;
            }
            if mocc[j] >= RT1 {
                triggered = true;
            }
        } else if mocc[j] - (etot[j] - etot[j - 1]) < RT2 {
            let iu = i as usize;
            out.push((iu, j, is_multidomain(btot, etot, iu, j)));
            i = -1;
            triggered = false;
        }
    }
    out
}

/// A region trace ensemble computed elsewhere (GPU): per-residue null2 sums over the 200
/// traces (n2[p-1] for region residue p), and the sampled domains (trace, i, j, k, m) with
/// i, j relative to the region, in sampling order.
#[derive(Clone, Copy)]
pub struct Ensemble<'a> {
    pub ireg: usize,
    pub jreg: usize,
    pub n2: &'a [f32],
    pub sp: &'a [[u16; 5]],
}

const N2_CACHE_SLOTS: usize = 32;

#[derive(Debug, Default)]
struct N2CacheEntry {
    gen: u32,
    hash: u64,
    ld: usize,
    pairs: Vec<(u16, u16)>,
    null2: [f32; KP],
}

/// P7_DOMAINDEF: reusable working memory and per-sequence results.
#[derive(Debug)]
pub struct DomainDef {
    pub mocc: Vec<f32>,
    pub btot: Vec<f32>,
    pub etot: Vec<f32>,
    pub n2sc: Vec<f32>,
    pub rng: Randomness,
    pub do_reseeding: bool,
    pub sp: SpEnsemble,
    pub tr: Trace,
    pub fwd: Omx,
    pub bck: Omx,
    pub null2: [f32; KP],
    pub dcl: Vec<Domain>,
    pub nexpected: f32,
    pub nregions: i32,
    pub nclustered: i32,
    pub noverlaps: i32,
    pub nenvelopes: i32,
    ecache: ECache,
    sto_doms: Vec<SampledDom>,
    sto_pairs: Vec<(u16, u16)>,
    n2_slots: Vec<F4>,
    n2_bits: Vec<u64>,
    n2_cache: Vec<N2CacheEntry>,
    n2_gen: u32,
}

impl DomainDef {
    pub fn new(seed: u32) -> Self {
        DomainDef {
            mocc: Vec::new(),
            btot: Vec::new(),
            etot: Vec::new(),
            n2sc: Vec::new(),
            rng: Randomness::new_fast(seed),
            do_reseeding: true,
            sp: SpEnsemble::default(),
            tr: Trace::default(),
            fwd: Omx::default(),
            bck: Omx::default(),
            null2: [0.0; KP],
            dcl: Vec::new(),
            nexpected: 0.0,
            nregions: 0,
            nclustered: 0,
            noverlaps: 0,
            nenvelopes: 0,
            ecache: ECache::default(),
            sto_doms: Vec::new(),
            sto_pairs: Vec::new(),
            n2_slots: Vec::new(),
            n2_bits: Vec::new(),
            n2_cache: (0..N2_CACHE_SLOTS).map(|_| N2CacheEntry::default()).collect(),
            n2_gen: 0,
        }
    }

    /// p7_domaindef_Reuse()
    pub fn reuse(&mut self) {
        self.dcl.clear();
        self.nexpected = 0.0;
        self.nregions = 0;
        self.nclustered = 0;
        self.noverlaps = 0;
        self.nenvelopes = 0;
        self.sp.reuse();
        self.tr.reuse();
    }

    fn grow_to(&mut self, l: usize) {
        if self.mocc.len() < l + 1 {
            self.mocc.resize(l + 1, 0.0);
            self.btot.resize(l + 1, 0.0);
            self.etot.resize(l + 1, 0.0);
            self.n2sc.resize(l + 1, 0.0);
        }
    }

    /// region_trace_ensemble(): `self.fwd` holds a full multihit Forward matrix of dsq[ireg..=jreg].
    /// Returns the number of non-dominated clusters left in `self.sp.sigc`.
    fn region_trace_ensemble(&mut self, om: &FbProfile, dsq: &[u8], ireg: usize, jreg: usize) -> usize {
        self.sample_traces(om, dsq, ireg, jreg);
        self.finish_ensemble(ireg, jreg)
    }

    /// CPU reference for the GPU ensembles (gpucheck): Forward of the region with `om`
    /// (multihit, full target length), then the 200 traces; returns the null2 sums of the
    /// region residues and the sampled domains (trace, i, j relative to the region, k, m).
    pub fn sample_region(&mut self, om: &FbProfile, dsq: &[u8], ireg: usize, jreg: usize) -> (Vec<f32>, Vec<[i32; 5]>) {
        self.grow_to(jreg);
        self.sp.reuse();
        self.tr.reuse();
        forward(true, &dsq[ireg - 1..], jreg - ireg + 1, om, &mut self.fwd);
        self.sample_traces(om, dsq, ireg, jreg);
        let n2 = self.n2sc[ireg..=jreg].to_vec();
        let o = ireg as i32 - 1;
        let sp = self.sp.sp.iter().map(|c| [c.idx, c.i - o, c.j - o, c.k, c.m]).collect();
        self.sp.reuse();
        (n2, sp)
    }

    /// The sampling part of region_trace_ensemble(): n2sc[ireg..=jreg] gets the sums over the
    /// traces, self.sp the sampled domains.
    fn sample_traces(&mut self, om: &FbProfile, dsq: &[u8], ireg: usize, jreg: usize) {
        let lr = jreg - ireg + 1;
        let reg_dsq = &dsq[ireg..=jreg];
        let has_degen = reg_dsq.iter().any(|&x| (x as usize) >= K);
        for v in &mut self.n2sc[ireg..ireg + lr] {
            *v = 0.0;
        }
        if self.do_reseeding {
            self.rng.reseed();
        }
        self.ecache.reset(lr);
        if self.n2_slots.len() < om.q {
            self.n2_slots.resize(om.q, F4::ZERO);
        }
        let nwords = om.q.div_ceil(64);
        if self.n2_bits.len() < nwords {
            self.n2_bits.resize(nwords, 0);
        }
        self.n2_gen = self.n2_gen.wrapping_add(1);
        if self.n2_gen == 0 {
            for e in &mut self.n2_cache {
                e.gen = 0;
            }
            self.n2_gen = 1;
        }
        let gen = self.n2_gen;
        let ireg_m1 = ireg as i32 - 1;
        let n2sc = &mut self.n2sc;
        let n2_slots = &mut self.n2_slots;
        let n2_bits = &mut self.n2_bits;
        let n2_cache = &mut self.n2_cache;
        let prof_on = crate::prof::enabled();
        for t in 0..NSAMPLES {
            let tt = if prof_on { Some(std::time::Instant::now()) } else { None };
            let mut n2_ns = 0u64;
            let mut n2_cnt = 0u64;
            stochastic_trace_onthefly(
                &mut self.rng,
                lr,
                om,
                &self.fwd,
                &mut self.ecache,
                &mut self.sto_doms,
                &mut self.sto_pairs,
                |dom, pairs, ld, hash| {
                    let tn = if prof_on { Some(std::time::Instant::now()) } else { None };
                    let slot = (hash as usize) & (N2_CACHE_SLOTS - 1);
                    let entry = unsafe { n2_cache.get_unchecked_mut(slot) };
                    let n2_vec = if entry.gen == gen && entry.hash == hash && entry.ld == ld && entry.pairs.as_slice() == pairs {
                        &entry.null2
                    } else {
                        null2_by_domain_counts(om, pairs, ld, has_degen, n2_slots, n2_bits, &mut entry.null2);
                        entry.gen = gen;
                        entry.hash = hash;
                        entry.ld = ld;
                        entry.pairs.clear();
                        entry.pairs.extend_from_slice(pairs);
                        &entry.null2
                    };
                    if let Some(tn) = tn {
                        n2_ns += tn.elapsed().as_nanos() as u64;
                        n2_cnt += 1;
                    }
                    let p0 = (dom.sqfrom + 1).max(1) as usize;
                    let p1 = dom.sqto as usize;
                    for p in p0..=p1 {
                        let idx = ireg + p - 1;
                        unsafe {
                            let x = *dsq.get_unchecked(idx) as usize;
                            *n2sc.get_unchecked_mut(idx) += *n2_vec.get_unchecked(x);
                        }
                    }
                },
            );
            if let Some(tt) = tt {
                let tot = tt.elapsed().as_nanos() as u64;
                crate::prof::add_ns(crate::prof::STO_TR, tot.saturating_sub(n2_ns), 1);
                crate::prof::add_ns(crate::prof::STO_N2, n2_ns, n2_cnt);
            }
            let mut pos = 1usize;
            for dom in self.sto_doms.iter().rev() {
                self.sp.add(
                    t as i32,
                    dom.sqfrom + ireg_m1,
                    dom.sqto + ireg_m1,
                    dom.hmmfrom,
                    dom.hmmto,
                );
                while pos as i32 <= dom.sqfrom {
                    unsafe { *n2sc.get_unchecked_mut(ireg + pos - 1) += 1.0 };
                    pos += 1;
                }
                if (pos as i32) <= dom.sqto {
                    pos = dom.sqto as usize + 1;
                }
            }
            while pos <= lr {
                unsafe { *n2sc.get_unchecked_mut(ireg + pos - 1) += 1.0 };
                pos += 1;
            }
        }
    }

    /// The same result as region_trace_ensemble() from an ensemble sampled elsewhere.
    fn load_ensemble(&mut self, e: &Ensemble, ireg: usize, jreg: usize) -> usize {
        let lr = jreg - ireg + 1;
        assert!(e.ireg == ireg && e.jreg == jreg && e.n2.len() == lr, "precomputed region ensemble does not match");
        self.n2sc[ireg..=jreg].copy_from_slice(e.n2);
        for r in e.sp {
            self.sp.add(r[0] as i32, r[1] as i32 + ireg as i32 - 1, r[2] as i32 + ireg as i32 - 1, r[3] as i32, r[4] as i32);
        }
        self.finish_ensemble(ireg, jreg)
    }

    /// Tail of region_trace_ensemble(): per-residue null2 scores, clustering, dominance filter.
    fn finish_ensemble(&mut self, ireg: usize, jreg: usize) -> usize {
        for pos in ireg..=jreg {
            self.n2sc[pos] = (self.n2sc[pos] / NSAMPLES as f32).ln();
        }

        let t = crate::prof::start();
        let nc = self.sp.cluster();
        crate::prof::add(crate::prof::STO_CL, t, 1);
        let sigc = &self.sp.sigc;
        let mut dominated = vec![false; nc];
        for d in 0..nc {
            for d2 in (d + 1)..nc {
                let nov = sigc[d].j.min(sigc[d2].j) - sigc[d].i.max(sigc[d2].i) + 1;
                if nov == 0 {
                    break;
                }
                let n = (sigc[d].j - sigc[d].i + 1).min(sigc[d2].j - sigc[d2].i + 1);
                if ((nov as f32) / (n as f32)) as f64 >= 0.8 {
                    if sigc[d].prob > sigc[d2].prob {
                        dominated[d2] = true;
                    } else {
                        dominated[d] = true;
                    }
                }
            }
        }
        let mut d = 0;
        for d2 in 0..nc {
            if dominated[d2] {
                continue;
            }
            if d != d2 {
                self.sp.sigc[d] = self.sp.sigc[d2];
            }
            d += 1;
        }
        self.sp.sigc.truncate(d);
        d
    }

    /// rescore_isolated_domain() (non-long-target path). Returns true if a domain was added.
    fn rescore_isolated_domain(
        &mut self,
        om: &FbProfile,
        gm: &Profile,
        sq: &SeqInfo,
        i: usize,
        j: usize,
        null2_is_done: bool,
    ) -> bool {
        let ld = j - i + 1;
        let _pass = crate::engine::dp_admit(ld, om.q);
        let _tr = crate::prof::Timer::new(crate::prof::RESC);
        let sub = &sq.dsq[i - 1..];
        let t = crate::prof::start();
        let envsc = forward(true, sub, ld, om, &mut self.fwd);
        backward(true, sub, ld, om, &self.fwd, &mut self.bck);
        crate::prof::add(crate::prof::RESC_FB, t, 1);
        let t = crate::prof::start();
        if decoding(om, &self.fwd, &mut self.bck).is_err() {
            self.tr.reuse();
            return false;
        }
        crate::prof::add(crate::prof::RESC_DEC, t, 1);
        let t = crate::prof::start();
        let oasc = optimal_accuracy(om, &self.bck, &mut self.fwd);
        oa_trace(om, &self.bck, &self.fwd, &mut self.tr);
        crate::prof::add(crate::prof::RESC_OA, t, 1);
        let t_ali = crate::prof::Timer::new(crate::prof::RESC_ALI);
        for z in 0..self.tr.n() {
            if self.tr.i[z] > 0 {
                self.tr.i[z] += i as i32 - 1;
            }
        }
        let ad = alidisplay_create(&self.tr, om, gm, sq);

        if !null2_is_done {
            null2_by_expectation(om, &mut self.bck, &mut self.null2);
            for pos in i..=j {
                self.n2sc[pos] = self.null2[sq.dsq[pos] as usize].ln();
            }
        }
        drop(t_ali);
        let mut domcorrection = 0.0f32;
        for pos in i..=j {
            domcorrection += self.n2sc[pos];
        }
        self.dcl.push(Domain {
            ienv: i as i64,
            jenv: j as i64,
            iali: ad.sqfrom,
            jali: ad.sqto,
            envsc,
            domcorrection,
            dombias: 0.0,
            oasc,
            bitscore: 0.0,
            lnp: 0.0,
            is_reported: false,
            is_included: false,
            ad: Some(ad),
        });
        self.tr.reuse();
        true
    }

    /// p7_domaindef_ByPosteriorHeuristics() (non-long-target). `oxf`/`oxb` are the parser
    /// Forward/Backward matrices of the whole sequence. `om` is restored before returning.
    pub fn by_posterior_heuristics(&mut self, sq: &SeqInfo, om: &mut FbProfile, gm: &Profile, oxf: &Omx, oxb: &Omx) {
        self.reuse();
        self.grow_to(sq.l);
        let td = crate::prof::start();
        if domain_decoding(om, oxf, oxb, &mut self.btot, &mut self.etot, &mut self.mocc).is_err() {
            panic!("domain definition workflow failure: domain decoding overflow");
        }
        crate::prof::add(crate::prof::DDEC, td, 1);
        self.define_regions(sq, om, gm, &[]);
    }

    /// Same as `by_posterior_heuristics`, with p7_DomainDecoding() already done elsewhere (GPU):
    /// `dd` holds btot[0..=L], etot[0..=L], mocc[0..=L].
    /// `ens`: precomputed trace ensembles of (some of) the multidomain regions, in region order.
    pub fn by_posterior_heuristics_decoded(&mut self, sq: &SeqInfo, om: &mut FbProfile, gm: &Profile, dd: &[f32], ens: &[Ensemble]) {
        let n = sq.l + 1;
        assert_eq!(dd.len(), 3 * n, "decoding arrays do not match the sequence length");
        self.reuse();
        self.grow_to(sq.l);
        self.btot[..n].copy_from_slice(&dd[..n]);
        self.etot[..n].copy_from_slice(&dd[n..2 * n]);
        self.mocc[..n].copy_from_slice(&dd[2 * n..]);
        self.define_regions(sq, om, gm, ens);
    }

    fn define_regions(&mut self, sq: &SeqInfo, om: &mut FbProfile, gm: &Profile, ens: &[Ensemble]) {
        let l = sq.l;
        let save_l = om.l;
        let save_multi = om.multihit;
        for v in &mut self.n2sc[..=l] {
            *v = 0.0;
        }
        self.nexpected = self.btot[l];

        om.reconfig_unihit(save_l);
        let mut ens = ens.iter().peekable();
        for (iu, j, multi) in region_list(&self.btot, &self.etot, &self.mocc, l) {
            self.nregions += 1;
            if multi {
                self.nclustered += 1;
                let ts = crate::prof::start();
                let nc = match ens.peek() {
                    Some(e) if e.ireg == iu && e.jreg == j => {
                        let e = *ens.next().unwrap();
                        self.load_ensemble(&e, iu, j)
                    }
                    _ => {
                        let _pass = crate::engine::dp_admit(j - iu + 1, om.q);
                        om.reconfig_multihit(save_l);
                        forward(true, &sq.dsq[iu - 1..], j - iu + 1, om, &mut self.fwd);
                        crate::prof::add(crate::prof::STO_FWD, ts, 1);
                        let nc = self.region_trace_ensemble(om, sq.dsq, iu, j);
                        om.reconfig_unihit(save_l);
                        nc
                    }
                };
                crate::prof::add(crate::prof::STO, ts, 1);

                let mut last_j2 = 0i32;
                for d in 0..nc {
                    let i2 = self.sp.sigc[d].i;
                    let j2 = self.sp.sigc[d].j;
                    if i2 <= last_j2 {
                        self.noverlaps += 1;
                    }
                    self.nenvelopes += 1;
                    if self.rescore_isolated_domain(om, gm, sq, i2 as usize, j2 as usize, true) {
                        last_j2 = j2;
                    }
                }
                self.sp.reuse();
                self.tr.reuse();
            } else {
                self.nenvelopes += 1;
                self.rescore_isolated_domain(om, gm, sq, iu, j, false);
            }
        }
        assert!(ens.next().is_none(), "precomputed region ensembles left over");
        if save_multi {
            om.reconfig_multihit(save_l);
        } else {
            om.reconfig_unihit(save_l);
        }
    }
}
