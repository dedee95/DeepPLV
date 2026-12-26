//! Orchestration: single-genome training + gene finding and metagenomic mode,
//! parallel across contigs and across the 50 metagenomic models.

use crate::dprog::*;
use crate::gene::*;
use crate::node::*;
use crate::sequence::*;
use crate::training::*;

pub const VERSION: &str = "2.6.3";
pub const DATE: &str = "February, 2016";
pub const MIN_SINGLE_GENOME: usize = 20000;
pub const IDEAL_SINGLE_GENOME: usize = 100000;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Device {
    Auto,
    Cpu,
    Cuda,
}

#[derive(Clone)]
pub struct Options {
    pub closed: bool,
    pub do_mask: bool,
    pub force_nonsd: bool,
    pub is_meta: bool,
    pub quiet: bool,
    pub output: i32,
    pub threads: usize,
    pub device: Device,
}

/// Per-sequence output blobs.
#[derive(Default)]
pub struct SeqOut {
    pub out: Vec<u8>,
    pub start: Vec<u8>,
    pub trans: Vec<u8>,
    pub nuc: Vec<u8>,
}

pub struct Sinks {
    pub want_start: bool,
    pub want_trans: bool,
    pub want_nuc: bool,
}

/// Single-genome training (main.c training phase). Returns the trained model.
pub fn train_single(ts: &TrainingSeq, tinf: &mut Training, opt: &Options) {
    use crate::pool::prof::t;
    let enc = &ts.enc;
    let mut nodes = Vec::new();
    {
        let _t = t("train: add+sort nodes");
        add_nodes_par(enc, opt.closed, &ts.masks, tinf.trans_table, &mut nodes, opt.threads);
    }
    if !opt.quiet {
        eprint!("{} nodes\n", nodes.len());
        eprint!("Looking for GC bias in different frames...");
    }
    {
        let _t = t("train: gc frame+bias");
        let gc_frame = calc_most_gc_frame(&enc.seq, enc.slen);
        record_gc_bias(&gc_frame, &mut nodes, tinf);
    }
    if !opt.quiet {
        eprint!(
            "frame bias scores: {} {} {}\n",
            crate::cfmt::f(2, tinf.bias[0]),
            crate::cfmt::f(2, tinf.bias[1]),
            crate::cfmt::f(2, tinf.bias[2])
        );
        eprint!("Building initial set of genes to train from...");
    }
    let ipath = {
        let _t = t("train: dprog0");
        record_overlapping_starts(&mut nodes, tinf, 0);
        dprog(&mut nodes, tinf, 0)
    };
    if !opt.quiet {
        eprint!("done!\n");
        eprint!("Creating coding model and scoring nodes...");
    }
    {
        let _t = t("train: dicodon+coding");
        calc_dicodon_gene(tinf, enc, &nodes, ipath);
        let lf = LenFactor::new(tinf);
        raw_coding_score(enc, &mut nodes, tinf, &lf);
    }
    if !opt.quiet {
        eprint!("done!\n");
        eprint!("Examining upstream regions and training starts...");
    }
    {
        let _t = t("train: rbs_score");
        let tt: &Training = tinf;
        crate::pool::par_chunks_mut(&mut nodes, opt.threads, 8192, |c| rbs_score(enc, c, tt));
    }
    {
        let _t = t("train: starts_sd");
        train_starts_sd(enc, &nodes, tinf);
    }
    determine_sd_usage(tinf);
    if opt.force_nonsd {
        tinf.uses_sd = 0;
    }
    if tinf.uses_sd == 0 {
        let _t = t("train: starts_nonsd");
        train_starts_nonsd(enc, &mut nodes, tinf, opt.threads);
    }
    if !opt.quiet {
        eprint!("done!\n");
    }
}

/// Score all nodes of one sequence; parallel over node chunks when large.
pub fn score_nodes_par(
    enc: &EncSeq,
    nod: &mut [Node],
    tinf: &Training,
    lf: &LenFactor,
    closed: bool,
    is_meta: bool,
    threads: usize,
) {
    if threads <= 1 || nod.len() < 50_000 {
        score_nodes(enc, nod, tinf, lf, closed, is_meta);
        return;
    }
    calc_orf_gc(enc, nod);
    raw_coding_score(enc, nod, tinf, lf);
    if tinf.uses_sd == 1 {
        crate::pool::par_chunks_mut(nod, threads, 8192, |c| rbs_score(enc, c, tinf));
    } else {
        crate::pool::par_chunks_mut(nod, threads, 8192, |c| {
            for n in c.iter_mut() {
                if n.ntype == STOP || n.edge == 1 {
                    continue;
                }
                find_best_upstream_motif(tinf, enc, n, 2);
            }
        });
    }
    for i in 0..nod.len() {
        score_start_node(enc, nod, i, tinf, closed, is_meta, None);
    }
}

/// Gene finding for one sequence in single-genome mode.
pub fn find_single(
    rec: &Record,
    enc: &EncSeq,
    tinf: &Training,
    lf: &LenFactor,
    opt: &Options,
    sinks: &Sinks,
    threads: usize,
) -> SeqOut {
    use crate::pool::prof::t;
    let mut nodes = Vec::new();
    {
        let _t = t("find: add+sort");
        add_nodes_par(enc, opt.closed, &rec.masks, tinf.trans_table, &mut nodes, threads);
    }
    {
        let _t = t("find: score_nodes");
        score_nodes_par(enc, &mut nodes, tinf, lf, opt.closed, false, threads);
    }
    let mut so = SeqOut::default();
    if sinks.want_start {
        write_start_file(&mut so.start, &nodes, tinf, rec.num, enc.slen, false, "", VERSION, &rec.header);
    }
    let ipath = {
        let _t = t("find: dprog");
        record_overlapping_starts(&mut nodes, tinf, 1);
        dprog(&mut nodes, tinf, 1)
    };
    let _t = t("find: genes+output");
    let genes = finish_genes(&mut nodes, ipath, tinf, rec.num);
    let short = short_header(&rec.header, rec.num);
    print_genes(&mut so.out, &genes, &nodes, enc.slen, opt.output, rec.num, false, "", tinf, &rec.header, &short, VERSION);
    if sinks.want_trans {
        write_translations(&mut so.trans, &genes, &nodes, enc, tinf, &short);
    }
    if sinks.want_nuc {
        write_nucleotide_seqs(&mut so.nuc, &genes, &nodes, enc, &short);
    }
    so
}

pub struct MetaModels {
    pub bins: &'static [MetaBin],
    pub lf: Vec<LenFactor>,
    pub rank: Vec<[u8; 28]>,
    /// all gene_dc tables back to back (SIMD lanes gather from this)
    pub dc_all: Vec<f64>,
}

impl MetaModels {
    pub fn load() -> Self {
        let bins = meta_bins();
        let lf = bins.iter().map(|b| LenFactor::new(&b.tinf)).collect();
        let rank = bins.iter().map(|b| rbs_rank(&b.tinf.rbs_wt)).collect();
        let mut dc_all = Vec::with_capacity(bins.len() * 4096);
        for b in bins.iter() {
            dc_all.extend_from_slice(&b.tinf.gene_dc[..4096]);
        }
        MetaModels { bins, lf, rank, dc_all }
    }
}

/// Which models upstream scores for a sequence of this GC, and whether the
/// shared node array had already been scored once in its translation-table
/// group (upstream reuses the node array across consecutive same-table bins,
/// and score_nodes permanently converts contig-boundary starts to edge nodes).
pub fn meta_plan(gc: f64, mm: &MetaModels) -> Vec<(usize, bool)> {
    let mut low = 0.88495 * gc - 0.0102337;
    if low > 0.65 {
        low = 0.65;
    }
    let mut high = 0.86596 * gc + 0.1131991;
    if high < 0.35 {
        high = 0.35;
    }
    let mut plan = Vec::new();
    let mut scored = false;
    for i in 0..NUM_META {
        let t = &mm.bins[i].tinf;
        if i == 0 || t.trans_table != mm.bins[i - 1].tinf.trans_table {
            scored = false;
        }
        if t.gc < low || t.gc > high {
            continue;
        }
        plan.push((i, scored));
        scored = true;
    }
    plan
}

pub fn convert_edges(nodes: &mut [Node], slen: i32, closed: bool) {
    if closed {
        return;
    }
    for n in nodes.iter_mut() {
        if n.ntype == STOP {
            continue;
        }
        if ((n.ndx <= 2 && n.strand == 1) || (n.ndx >= slen - 3 && n.strand == -1)) && n.edge == 0 {
            n.edge = 1;
        }
    }
}

/// Model-independent per-sequence, per-translation-table state shared by all
/// metagenomic models, computed once instead of once per model:
/// * sorted nodes with gc_cont (calc_orf_gc is model-independent),
/// * hexamer indices along both strands (raw_coding_score),
/// * RBS candidate masks of every start (rbs_score; the model only ranks them),
/// * upstream-motif candidate slots (find_best_upstream_motif),
/// * upstream-composition term indices (score_upstream_composition),
/// * "edge start with the same stop nearby" flags for both edge states.
pub struct Group {
    pub nodes: Vec<Node>,
    mask_off: Vec<u32>,
    masks: Vec<(u32, u32)>,
    mot_off: Vec<u32>,
    mot: Vec<(u16, u8)>,
    /// node ids of full-length (32-term) upstream scores, SIMD block layout
    ups_ids: Vec<u32>,
    ups_idx: Vec<u8>,
    /// node ids with a partial upstream window (near the sequence start)
    ups_part: Vec<(u32, u8, [u8; 32])>,
    sib: [Vec<bool>; 2],
    pub plan: crate::dpfast::DpPlan,
    pub chains: CodingChains,
    pub lite: Vec<crate::mscore::Lite>,
    pub frames: crate::mscore::FrameLists,
    pub slen: i32,
}

fn ups_terms(seq: &[u8], start: i32) -> (u8, [u8; 32]) {
    let mut t = [0u8; 32];
    let mut count = 0usize;
    for i in 1..45 {
        if i > 2 && i < 15 {
            continue;
        }
        if start - i < 0 {
            continue;
        }
        t[count] = (count * 4) as u8 + seq[(start - i) as usize];
        count += 1;
    }
    (count as u8, t)
}

/// The edge-sibling scan of score_start_node for both fresh (edge == 1) and
/// boundary-converted edge states, without cloning the node array.
fn edge_siblings_pair(nodes: &[Node], slen: i32, closed: bool) -> [Vec<bool>; 2] {
    let nn = nodes.len();
    let is_bound = |n: &Node| -> bool {
        n.ntype != STOP && !closed && ((n.ndx <= 2 && n.strand == 1) || (n.ndx >= slen - 3 && n.strand == -1))
    };
    let is_edge1 = |n: &Node| -> bool { n.edge == 1 || is_bound(n) };
    let fwd_lim = nn.min(500);
    let rev_lo = nn.saturating_sub(501);
    let fwd_edges0: Vec<usize> = (0..fwd_lim).filter(|&j| is_edge1(&nodes[j])).collect();
    let rev_edges0: Vec<usize> = (rev_lo..nn).filter(|&j| nodes[j].edge == 1).collect();
    let mut sib0 = vec![false; nn];
    for i in 0..fwd_lim {
        let n = &nodes[i];
        if n.ntype != STOP && n.strand == 1 {
            sib0[i] = fwd_edges0.iter().any(|&j| j < i && nodes[j].stop_val == n.stop_val);
        }
    }
    let rev_start = nn.saturating_sub(500);
    for i in rev_start..nn {
        let n = &nodes[i];
        if n.ntype != STOP && n.strand == -1 && !(i < 500 && n.strand == 1) {
            sib0[i] = rev_edges0.iter().any(|&j| j > i && nodes[j].stop_val == n.stop_val);
        }
    }
    if closed {
        return [sib0.clone(), sib0];
    }
    let rev_edges1: Vec<usize> = (rev_lo..nn).filter(|&j| is_edge1(&nodes[j])).collect();
    let mut sib1 = sib0.clone();
    for i in rev_start..nn {
        let n = &nodes[i];
        if n.ntype != STOP && n.strand == -1 {
            sib1[i] = rev_edges1.iter().any(|&j| j > i && nodes[j].stop_val == n.stop_val);
        }
    }
    [sib0, sib1]
}

fn lite_nodes(nodes: &[Node], enc: &EncSeq, tt: i32, closed: bool, sib0: &[bool], sib1: &[bool]) -> Vec<crate::mscore::Lite> {
    use crate::mscore::*;
    let slen = enc.slen as i32;
    let st = tables(tt);
    nodes
        .iter()
        .enumerate()
        .map(|(k, n)| {
            let mut f = 0u8;
            if n.strand == 1 {
                f |= F_FWD;
            }
            if n.ntype == STOP {
                f |= F_STOP;
            }
            if n.edge == 1 {
                f |= F_EDGE;
            }
            if n.ntype != STOP {
                let not_stop = if n.strand == 1 {
                    !st.stop[codon(&enc.seq, n.stop_val as usize)]
                } else {
                    !st.stop[codon(&enc.rseq, (slen - 1 - n.stop_val) as usize)]
                };
                if not_stop {
                    f |= F_NOTSTOP;
                }
                if (n.ndx <= 2 && n.strand == 1) || (n.ndx >= slen - 3 && n.strand == -1) {
                    f |= F_BOUND;
                }
            }
            if sib0[k] {
                f |= F_SIB0;
            }
            if sib1[k] {
                f |= F_SIB1;
            }
            let _ = closed;
            Lite { ndx: n.ndx, stop_val: n.stop_val, flags: f, ntype: if n.ntype == STOP { 0 } else { n.ntype as u8 }, _pad: [0; 2] }
        })
        .collect()
}

impl Group {
    pub fn build(enc: &EncSeq, rec: &Record, tt: i32, closed: bool, need_mot: bool) -> Group {
        let mut nodes = Vec::new();
        {
            let _a = crate::pool::prof::a(0);
            add_nodes(enc, closed, &rec.masks, tt, &mut nodes);
            calc_orf_gc(enc, &mut nodes);
        }
        let _a = crate::pool::prof::a(7);
        let slen = enc.slen as i32;
        let sl = enc.slen;
        let _p = crate::pool::prof::a(10);
        let mut hexf = vec![0u16; sl];
        let mut hexr = vec![0u16; sl];
        if sl > 0 {
            let mut hf = mer6(&enc.seq, 0);
            hexf[0] = hf as u16;
            for j in 1..sl {
                hf = (hf >> 2) | ((enc.seq[j + 5] as usize) << 10);
                hexf[j] = hf as u16;
            }
            let mut hr = mer6(&enc.rseq, 0);
            hexr[sl - 1] = hr as u16;
            for p in 1..sl {
                hr = (hr >> 2) | ((enc.rseq[p + 5] as usize) << 10);
                hexr[sl - 1 - p] = hr as u16;
            }
        }
        drop(_p);
        let _p = crate::pool::prof::a(10);
        let mut mask_off = Vec::with_capacity(nodes.len() + 1);
        let mut masks = Vec::new();
        let mut mot_off = Vec::new();
        let mut mot = Vec::new();
        let mut ups_ids = Vec::new();
        let mut ups_rows: Vec<[u8; 32]> = Vec::new();
        let mut ups_part = Vec::new();
        for (k, n) in nodes.iter().enumerate() {
            mask_off.push(masks.len() as u32);
            mot_off.push(mot.len() as u32);
            if n.ntype == STOP || n.edge != 0 {
                continue;
            }
            rbs_masks(enc, n, &mut masks);
            let (wseq, start) = if n.strand == 1 { (&enc.seq, n.ndx) } else { (&enc.rseq, slen - 1 - n.ndx) };
            // mer6 of the working strand at position p (p >= 0)
            let hex6 = |p: i32| -> usize {
                if n.strand == 1 { hexf[p as usize] as usize } else { hexr[(slen - 1 - p) as usize] as usize }
            };
            if need_mot {
                let mut i = 3i32;
                while i >= 0 {
                    for off in 0..=12 {
                        let j = start - 18 - i + off;
                        if j < 0 {
                            continue;
                        }
                        let spacendx = if off <= 2 {
                            3
                        } else if off <= 4 {
                            2
                        } else if off >= 11 {
                            1
                        } else {
                            0
                        };
                        let index = (hex6(j) & ((1usize << (2 * (i + 3))) - 1)) as usize;
                        mot.push((mot_idx(i as usize, spacendx, index) as u16, (i * 16 + off) as u8));
                    }
                    i -= 1;
                }
            }
            let (cnt, t) = ups_terms(wseq, start);
            if cnt == 32 {
                ups_ids.push(k as u32);
                ups_rows.push(t);
            } else {
                ups_part.push((k as u32, cnt, t));
            }
        }
        mask_off.push(masks.len() as u32);
        mot_off.push(mot.len() as u32);
        drop(_p);
        let _p = crate::pool::prof::a(11);
        // transpose into 8-lane blocks (padding lanes use index 0)
        let nblk = ups_rows.len().div_ceil(8);
        let mut ups_idx = vec![0u8; nblk * 256];
        for (r, row) in ups_rows.iter().enumerate() {
            let (b, l) = (r / 8, r % 8);
            for c in 0..32 {
                ups_idx[b * 256 + c * 8 + l] = row[c];
            }
        }
        drop(_p);
        let _p = crate::pool::prof::a(12);
        let sib = edge_siblings_pair(&nodes, slen, closed);
        let plan = crate::dpfast::DpPlan::new(&nodes);
        let chains = CodingChains::new(&nodes, &hexf, &hexr);
        let lite = lite_nodes(&nodes, enc, tt, closed, &sib[0], &sib[1]);
        let frames = crate::mscore::FrameLists::new(&lite);
        Group {
            chains,
            nodes,
            mask_off,
            masks,
            mot_off,
            mot,
            ups_ids,
            ups_idx,
            ups_part,
            sib,
            plan,
            lite,
            frames,
            slen,
        }
    }

    /// Append this group's per-node scoring data in the flat GPU layout
    /// (global offsets; masks counted in pairs; ups rows of 33 bytes).
    pub fn export_scoring(
        &self,
        mask_off: &mut Vec<u64>,
        masks: &mut Vec<u32>,
        mot_off: &mut Vec<u64>,
        mot: &mut Vec<u32>,
        ups: &mut Vec<u8>,
    ) {
        let nn = self.lite.len();
        let base_rows = ups.len();
        ups.resize(base_rows + nn * 33, 0);
        // group-local offsets, nn+1 entries (the device adds the group base)
        mask_off.extend(self.mask_off.iter().map(|&x| x as u64));
        for &(a, b) in &self.masks {
            masks.push(a);
            masks.push(b);
        }
        mot_off.extend(self.mot_off.iter().map(|&x| x as u64));
        mot.extend(self.mot.iter().map(|&(idx, slot)| idx as u32 | (slot as u32) << 16));
        for (r, &k) in self.ups_ids.iter().enumerate() {
            let row = &mut ups[base_rows + k as usize * 33..base_rows + k as usize * 33 + 33];
            row[0] = 32;
            let (b, l) = (r / 8, r % 8);
            for c in 0..32 {
                row[1 + c] = self.ups_idx[b * 256 + c * 8 + l];
            }
        }
        for &(k, cnt, ref t) in &self.ups_part {
            let row = &mut ups[base_rows + k as usize * 33..base_rows + k as usize * 33 + 33];
            row[0] = cnt;
            row[1..33].copy_from_slice(t);
        }
    }

    /// Upstream-composition scores of every eligible start for one model,
    /// reusing caller-owned `ups` and `blk` scratch buffers.
    fn ups_scores_into(&self, tinf: &Training, nn: usize, ups: &mut Vec<f64>, blk: &mut Vec<f64>) {
        let mut w = [0.0f64; 128];
        for c in 0..32 {
            for b in 0..4 {
                w[c * 4 + b] = 0.4 * tinf.st_wt * tinf.ups_comp[c][b];
            }
        }
        if ups.len() < nn {
            ups.resize(nn, 0.0);
        }
        let nblk_out = self.ups_idx.len() / 32;
        if blk.len() < nblk_out {
            blk.resize(nblk_out, 0.0);
        }
        crate::simd::ups_sum(&self.ups_idx, &w, &mut blk[..nblk_out]);
        for (r, &k) in self.ups_ids.iter().enumerate() {
            ups[k as usize] = blk[r];
        }
        for &(k, cnt, ref t) in &self.ups_part {
            let mut u = 0.0f64;
            for &x in &t[..cnt as usize] {
                u += w[x as usize];
            }
            ups[k as usize] = u;
        }
    }

    /// Upstream-composition scores of every eligible start for one model.
    fn ups_scores(&self, tinf: &Training, nn: usize) -> Vec<f64> {
        let mut ups = Vec::new();
        let mut blk = Vec::new();
        self.ups_scores_into(tinf, nn, &mut ups, &mut blk);
        ups
    }

    /// score_nodes for one model on compact arrays (see mscore.rs), reusing scratch buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn score_lite_scratch(
        &self,
        conv: bool,
        tinf: &Training,
        lf: &LenFactor,
        closed: bool,
        rank: &[u8; 28],
        raw: Option<&[f64]>,
        out: &mut crate::mscore::Scores,
        ups: &mut Vec<f64>,
        blk: &mut Vec<f64>,
    ) {
        use crate::mscore::*;
        use crate::pool::prof::a;
        let nn = self.lite.len();
        out.resize(nn);
        {
            let _a = a(1);
            match raw {
                Some(r) => out.cscore.copy_from_slice(&r[..nn]),
                None => self.chains.run(&mut out.cscore, &tinf.gene_dc),
            }
            drop(_a);
            let _a = a(9);
            finish_coding_lite(&self.lite, &self.frames, &mut out.cscore, lf);
        }
        {
            let _a = a(2);
            for k in 0..nn {
                let l = &self.lite[k];
                let edge = (l.flags & F_EDGE != 0) || (conv && l.flags & F_BOUND != 0 && !closed);
                if l.flags & F_STOP != 0 || edge {
                    continue;
                }
                if tinf.uses_sd == 1 {
                    let m = &self.masks[self.mask_off[k] as usize..self.mask_off[k + 1] as usize];
                    out.rbs[k] = rbs_from_masks(m, rank);
                } else {
                    out.mot[k] = self.motif_of(k, tinf);
                }
            }
        }
        let _a = a(3);
        self.ups_scores_into(tinf, nn, ups, blk);
        let Scores { cscore, sscore, rscore, uscore, tscore, rbs, mot, edge } = out;
        for k in 0..nn {
            start_node_lite(
                &self.lite[k],
                conv,
                tinf,
                closed,
                self.slen,
                ups[k],
                rbs[k],
                mot[k].score,
                &mut cscore[k],
                (&mut sscore[k], &mut rscore[k], &mut uscore[k], &mut tscore[k], &mut edge[k]),
            );
        }
    }

    /// score_nodes for one model on compact arrays (see mscore.rs).
    #[allow(clippy::too_many_arguments)]
    pub fn score_lite(
        &self,
        conv: bool,
        tinf: &Training,
        lf: &LenFactor,
        closed: bool,
        rank: &[u8; 28],
        raw: Option<&[f64]>,
        out: &mut crate::mscore::Scores,
    ) {
        let mut ups = Vec::new();
        let mut blk = Vec::new();
        self.score_lite_scratch(conv, tinf, lf, closed, rank, raw, out, &mut ups, &mut blk);
    }

    fn motif(&self, k: usize, tinf: &Training, n: &mut Node) {
        n.mot = self.motif_of(k, tinf);
    }

    fn motif_of(&self, k: usize, tinf: &Training) -> Motif {
        let mut max_sc = -100.0f64;
        let mut best: Option<(u16, u8)> = None;
        for &(idx, slot) in &self.mot[self.mot_off[k] as usize..self.mot_off[k + 1] as usize] {
            let score = tinf.mot_wt[idx as usize];
            if score > max_sc {
                max_sc = score;
                best = Some((idx, slot));
            }
        }
        if max_sc == -4.0 || max_sc < tinf.no_mot + 0.69 {
            Motif { ndx: 0, len: 0, spacendx: 0, spacer: 0, score: tinf.no_mot }
        } else {
            let (idx, slot) = best.unwrap_or((0, 0));
            let (i, off) = ((slot / 16) as i32, (slot % 16) as i32);
            let spacendx = ((idx as i32) / 4096) % 4;
            Motif { ndx: (idx as i32) % 4096, len: i + 3, spacendx, spacer: 15 - off, score: max_sc }
        }
    }

    /// score_nodes for this group's nodes (gc_cont already present).
    #[allow(clippy::too_many_arguments)]
    pub fn score(
        &self,
        enc: &EncSeq,
        nodes: &mut [Node],
        converted: bool,
        tinf: &Training,
        lf: &LenFactor,
        closed: bool,
        rank: &[u8; 28],
    ) {
        use crate::pool::prof::a;
        {
            let _a = a(1);
            let mut cs = vec![0.0f64; nodes.len()];
            self.chains.run(&mut cs, &tinf.gene_dc);
            for (n, &c) in nodes.iter_mut().zip(cs.iter()) {
                n.cscore = c;
            }
            finish_coding_score(nodes, lf);
        }
        {
            let _a = a(2);
            if tinf.uses_sd == 1 {
                for (k, n) in nodes.iter_mut().enumerate() {
                    if n.ntype == STOP || n.edge == 1 {
                        continue;
                    }
                    let m = &self.masks[self.mask_off[k] as usize..self.mask_off[k + 1] as usize];
                    n.rbs = rbs_from_masks(m, rank);
                }
            } else {
                for k in 0..nodes.len() {
                    let n = &mut nodes[k];
                    if n.ntype == STOP || n.edge == 1 {
                        continue;
                    }
                    self.motif(k, tinf, n);
                }
            }
        }
        let _a = a(3);
        let ups = self.ups_scores(tinf, nodes.len());
        let sib = &self.sib[converted as usize];
        for i in 0..nodes.len() {
            score_start_node(enc, nodes, i, tinf, closed, true, Some((sib[i], ups[i])));
        }
    }
}

/// Reusable scratch state hoisted across metagenomic models and contigs.
#[derive(Default)]
pub struct EvalScratch {
    pub sc: crate::mscore::Scores,
    pub nodes: Vec<Node>,
    pub ups: Vec<f64>,
    pub blk: Vec<f64>,
    pub raw: Vec<f64>,
    pub dp: crate::dpfast::DpScratch,
}

#[inline]
fn check_lite() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var_os("PF_CHECK_LITE").is_some())
}

/// Raw coding sums (raw_coding_score pass 1) of up to 8 models at once, into `out`.
pub fn raw_multi_into(grp: &Group, mm: &MetaModels, mids: &[i32], out: &mut Vec<f64>) {
    let nn = grp.nodes.len();
    let need = nn * mids.len();
    if out.len() < need {
        out.resize(need, 0.0);
    }
    let _a = crate::pool::prof::a(1);
    grp.chains.run_multi(&mm.dc_all, mids, &mut out[..need], nn);
}

/// Raw coding sums (raw_coding_score pass 1) of up to 8 models at once.
pub fn raw_multi(grp: &Group, mm: &MetaModels, mids: &[i32]) -> Vec<f64> {
    let mut out = Vec::new();
    raw_multi_into(grp, mm, mids, &mut out);
    out
}

/// Evaluate only the path score for one metagenomic model, using compact
/// struct-of-arrays DP state (avoids copying/resetting 176-byte Nodes).
#[allow(clippy::too_many_arguments)]
pub fn meta_eval_score(
    enc: &EncSeq,
    grp: &Group,
    converted: bool,
    tinf: &Training,
    lf: &LenFactor,
    rank: &[u8; 28],
    closed: bool,
    raw: Option<&[f64]>,
    scratch: &mut EvalScratch,
) -> f64 {
    use crate::pool::prof::a;
    grp.score_lite_scratch(converted, tinf, lf, closed, rank, raw, &mut scratch.sc, &mut scratch.ups, &mut scratch.blk);
    let score = {
        let _a = a(4);
        let nn = grp.lite.len();
        scratch.dp.star_ptr.clear();
        scratch.dp.star_ptr.resize(nn, [-1; 3]);
        crate::dpfast::record_overlapping_starts_lite(&grp.lite, &scratch.sc, tinf.st_wt, &mut scratch.dp.star_ptr);
        drop(_a);
        let _b = a(8);
        crate::dpfast::dprog_lite_score(&grp.lite, &scratch.sc, tinf.st_wt, &grp.plan, &mut scratch.dp)
    };
    if check_lite() {
        let mut nodes = grp.nodes.clone();
        reset_node_scores(&mut nodes);
        scratch.sc.apply(&mut nodes);
        record_overlapping_starts(&mut nodes, tinf, 1);
        let ipath = crate::dpfast::dprog_with(&mut nodes, tinf, 1, &grp.plan);
        let ref_sc = if ipath >= 0 { nodes[ipath as usize].score } else { 0.0 };
        assert!(score.to_bits() == ref_sc.to_bits(), "dp_lite mismatch: {score} vs {ref_sc}");
        let mut n2 = grp.nodes.clone();
        if converted {
            convert_edges(&mut n2, enc.slen as i32, closed);
        }
        reset_node_scores(&mut n2);
        grp.score(enc, &mut n2, converted, tinf, lf, closed, rank);
        for k in 0..n2.len() {
            if n2[k].ntype != STOP {
                assert!(n2[k].cscore.to_bits() == scratch.sc.cscore[k].to_bits(), "lite cscore mismatch at node {k}");
            }
        }
    }
    score
}

/// Run one metagenomic model reusing `scratch`; leaves the evaluated node state in `scratch.nodes`.
#[allow(clippy::too_many_arguments)]
pub fn meta_eval_into(
    enc: &EncSeq,
    grp: &Group,
    converted: bool,
    tinf: &Training,
    lf: &LenFactor,
    rank: &[u8; 28],
    closed: bool,
    raw: Option<&[f64]>,
    scratch: &mut EvalScratch,
) -> (f64, i32) {
    use crate::pool::prof::a;
    grp.score_lite_scratch(converted, tinf, lf, closed, rank, raw, &mut scratch.sc, &mut scratch.ups, &mut scratch.blk);
    {
        let _a = a(6);
        scratch.nodes.clear();
        scratch.nodes.extend_from_slice(&grp.nodes);
        reset_node_scores(&mut scratch.nodes);
        scratch.sc.apply(&mut scratch.nodes);
    }
    if check_lite() {
        let mut n2 = grp.nodes.clone();
        if converted {
            convert_edges(&mut n2, enc.slen as i32, closed);
        }
        reset_node_scores(&mut n2);
        grp.score(enc, &mut n2, converted, tinf, lf, closed, rank);
        for k in 0..n2.len() {
            assert!(n2[k] == scratch.nodes[k], "lite mismatch at node {k}: {:?} vs {:?}", n2[k], scratch.nodes[k]);
        }
    }
    let ipath = {
        let _a = a(4);
        record_overlapping_starts(&mut scratch.nodes, tinf, 1);
        drop(_a);
        let _b = a(8);
        crate::dpfast::dprog_with_scratch(&mut scratch.nodes, tinf, 1, &grp.plan, &mut scratch.dp)
    };
    // upstream reads nodes[ipath].score; for ipath == -1 that is nodes[-1],
    // which aliases the prev_size word of glibc's mmapped chunk header (0).
    let sc = if ipath >= 0 { scratch.nodes[ipath as usize].score } else { 0.0 };
    (sc, ipath)
}

/// Run one metagenomic model on a sequence: returns (path score, ipath, nodes).
#[allow(clippy::too_many_arguments)]
pub fn meta_eval(
    enc: &EncSeq,
    grp: &Group,
    converted: bool,
    tinf: &Training,
    lf: &LenFactor,
    rank: &[u8; 28],
    closed: bool,
    raw: Option<&[f64]>,
) -> (f64, i32, Vec<Node>) {
    let mut scratch = EvalScratch::default();
    let (sc, ipath) = meta_eval_into(enc, grp, converted, tinf, lf, rank, closed, raw, &mut scratch);
    (sc, ipath, scratch.nodes)
}

/// Finish a metagenomic sequence given the winning model.
#[allow(clippy::too_many_arguments)]
pub fn meta_finish(
    rec: &Record,
    enc: &EncSeq,
    mm: &MetaModels,
    winner: usize,
    grp: &Group,
    win_nodes: &mut [Node],
    win_ipath: i32,
    opt: &Options,
    sinks: &Sinks,
) -> SeqOut {
    let _a = crate::pool::prof::a(5);
    let bin = &mm.bins[winner];
    let tinf = &bin.tinf;
    let genes = finish_genes(win_nodes, win_ipath, tinf, rec.num);
    // recover nodes for the best run (fresh + one score_nodes, no reset)
    let mut nodes = grp.nodes.clone();
    grp.score(enc, &mut nodes, false, tinf, &mm.lf[winner], opt.closed, &mm.rank[winner]);
    let mut so = SeqOut::default();
    if sinks.want_start {
        write_start_file(&mut so.start, &nodes, tinf, rec.num, enc.slen, true, &bin.desc, VERSION, &rec.header);
    }
    let short = short_header(&rec.header, rec.num);
    print_genes(&mut so.out, &genes, &nodes, enc.slen, opt.output, rec.num, true, &bin.desc, tinf, &rec.header, &short, VERSION);
    if sinks.want_trans {
        write_translations(&mut so.trans, &genes, &nodes, enc, tinf, &short);
    }
    if sinks.want_nuc {
        write_nucleotide_seqs(&mut so.nuc, &genes, &nodes, enc, &short);
    }
    so
}
