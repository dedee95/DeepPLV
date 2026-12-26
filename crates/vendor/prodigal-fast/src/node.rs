//! Node creation, scoring and start training (port of node.c).

use crate::sequence::*;
use crate::training::{mot_idx, Training, MOT_LEN};

pub const STT_NOD: usize = 100_000;
pub const MIN_GENE: i32 = 90;
pub const MIN_EDGE_GENE: i32 = 60;
pub const MAX_SAM_OVLP: i32 = 60;
pub const ST_WINDOW: i32 = 60;
pub const OPER_DIST: i32 = 60;
pub const EDGE_BONUS: f64 = 0.74;
pub const EDGE_UPS: f64 = -1.00;
pub const META_PEN: f64 = 7.5;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Motif {
    pub ndx: i32,
    pub len: i32,
    pub spacer: i32,
    pub spacendx: i32,
    pub score: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Node {
    pub ntype: i32,
    pub edge: i32,
    pub ndx: i32,
    pub strand: i32,
    pub stop_val: i32,
    pub star_ptr: [i32; 3],
    pub gc_bias: i32,
    pub gc_score: [f64; 3],
    pub cscore: f64,
    pub gc_cont: f64,
    pub rbs: [i32; 2],
    pub mot: Motif,
    pub uscore: f64,
    pub tscore: f64,
    pub rscore: f64,
    pub sscore: f64,
    pub traceb: i32,
    pub tracef: i32,
    pub ov_mark: i32,
    pub score: f64,
    pub elim: i32,
}

#[inline(always)]
pub fn dmax(x: f64, y: f64) -> f64 {
    if x > y { x } else { y }
}
#[inline(always)]
pub fn dmin(x: f64, y: f64) -> f64 {
    if x < y { x } else { y }
}

#[inline]
pub fn cross_mask(x: i32, y: i32, masks: &[Mask]) -> bool {
    for m in masks {
        if y < m.begin || x > m.end {
            continue;
        }
        return true;
    }
    false
}

/// add_nodes + qsort(compare_nodes) port: the node list sorted by (ndx asc,
/// strand desc); keys are unique, so the order of generation does not
/// matter. The scan is independent per (strand, frame) and runs on compact
/// candidates (in parallel with `threads` > 1); the large Node array is
/// written once, already sorted.
pub fn add_nodes(enc: &EncSeq, closed: bool, masks: &[Mask], tt: i32, nodes: &mut Vec<Node>) {
    add_nodes_par(enc, closed, masks, tt, nodes, 1);
}

#[derive(Clone, Copy)]
struct Cand {
    key: u64,
    stop_val: i32,
    ntype: i8,
    edge: i8,
}

fn cand(ndx: i32, strand: i32, stop_val: i32, ntype: i32, edge: i32) -> Cand {
    let key = (((ndx as i64 + (1 << 31)) as u64) << 1) | (strand != 1) as u64;
    Cand { key, stop_val, ntype: ntype as i8, edge: edge as i8 }
}

pub fn add_nodes_par(enc: &EncSeq, closed: bool, masks: &[Mask], tt: i32, nodes: &mut Vec<Node>, threads: usize) {
    let mut c: Vec<Cand> = if threads <= 1 {
        let mut v = Vec::new();
        for job in 0..6 {
            scan_nodes(enc, closed, masks, tt, job, &mut v);
        }
        v
    } else {
        let parts = crate::pool::par_map(6, threads.min(6), |job| {
            let mut v = Vec::new();
            scan_nodes(enc, closed, masks, tt, job, &mut v);
            v
        });
        parts.concat()
    };
    c.sort_unstable_by_key(|x| x.key);
    nodes.clear();
    nodes.extend(c.iter().map(|x| Node {
        ntype: x.ntype as i32,
        edge: x.edge as i32,
        ndx: ((x.key >> 1) as i64 - (1 << 31)) as i32,
        strand: if x.key & 1 == 0 { 1 } else { -1 },
        stop_val: x.stop_val,
        ..Node::default()
    }));
}

/// One (strand, frame) of the upstream add_nodes loop: job = strand_index*3 + frame.
fn scan_nodes(enc: &EncSeq, closed: bool, masks: &[Mask], tt: i32, job: usize, nodes: &mut Vec<Cand>) {
    let slen = enc.slen as i32;
    let tab = tables(tt);
    let (strand, s): (i32, &[u8]) = if job < 3 { (1, &enc.seq) } else { (-1, &enc.rseq) };
    let fsel = (job % 3) as i32;
    let mut last = [0i32; 3];
    let mut saw_start = [false; 3];
    let mut min_dist = [MIN_EDGE_GENE; 3];
    let slmod = slen % 3;
    for i in 0..3 {
        let k = ((i + slmod) % 3) as usize;
        last[k] = slen + i;
        saw_start[(i % 3) as usize] = false;
        min_dist[(i % 3) as usize] = MIN_EDGE_GENE;
        if !closed {
            while last[k] + 2 > slen - 1 {
                last[k] -= 3;
            }
        }
    }
    let is_stop_at = |p: i32| -> bool { tab.stop[codon(s, p as usize)] };
    let f = fsel as usize;
    let mut i = slen - 3;
    if i >= 0 {
        i -= (i - fsel).rem_euclid(3);
    }
    while i >= 0 {
        let cd = codon(s, i as usize);
        if tab.stop[cd] {
            if saw_start[f] {
                let edge = !is_stop_at(last[f]) as i32;
                if strand == 1 {
                    nodes.push(cand(last[f], strand, i, STOP, edge));
                } else {
                    nodes.push(cand(slen - last[f] - 1, strand, slen - i - 1, STOP, edge));
                }
            }
            min_dist[f] = MIN_GENE;
            last[f] = i;
            saw_start[f] = false;
            i -= 3;
            continue;
        }
        if last[f] >= slen {
            i -= 3;
            continue;
        }
        let (cx, cy) = if strand == 1 { (i, last[f]) } else { (slen - last[f] - 1, slen - i - 1) };
        let mut ty = -1;
        if tab.start[cd] && (last[f] - i + 3) >= min_dist[f] && !cross_mask(cx, cy, masks) {
            // is_atg / is_gtg / is_ttg order
            if cd == 0b01_11_00 {
                ty = ATG;
            } else if cd == 0b01_11_01 {
                ty = GTG;
            } else if cd == 0b01_11_11 {
                ty = TTG;
            }
        }
        if ty >= 0 {
            if strand == 1 {
                nodes.push(cand(i, strand, last[f], ty, 0));
            } else {
                nodes.push(cand(slen - i - 1, strand, slen - last[f] - 1, ty, 0));
            }
            saw_start[f] = true;
        } else if i <= 2 && !closed && (last[f] - i) > MIN_EDGE_GENE && !cross_mask(cx, cy, masks) {
            if strand == 1 {
                nodes.push(cand(i, strand, last[f], ATG, 1));
            } else {
                nodes.push(cand(slen - i - 1, strand, slen - last[f] - 1, ATG, 1));
            }
            saw_start[f] = true;
        }
        i -= 3;
    }
    let i = fsel;
    if saw_start[f] {
        let edge = !is_stop_at(last[f]) as i32;
        if strand == 1 {
            nodes.push(cand(last[f], strand, i - 6, STOP, edge));
        } else {
            nodes.push(cand(slen - last[f] - 1, strand, slen - i + 5, STOP, edge));
        }
    }
}

pub fn reset_node_scores(nod: &mut [Node]) {
    for n in nod.iter_mut() {
        n.star_ptr = [0; 3];
        n.gc_score = [0.0; 3];
        n.rbs = [0; 2];
        n.score = 0.0;
        n.cscore = 0.0;
        n.sscore = 0.0;
        n.rscore = 0.0;
        n.tscore = 0.0;
        n.uscore = 0.0;
        n.traceb = -1;
        n.tracef = -1;
        n.ov_mark = -1;
        n.elim = 0;
        n.gc_bias = 0;
        n.mot = Motif::default();
    }
}

#[inline]
pub fn intergenic_mod(n1: &Node, n2: &Node, st_wt: f64) -> f64 {
    let mut rval = 0.0f64;
    let mut ovlp = 0.0f64;
    if (n1.strand == 1 && n2.strand == 1 && (n1.ndx + 2 == n2.ndx || n1.ndx - 1 == n2.ndx))
        || (n1.strand == -1 && n2.strand == -1 && (n1.ndx + 2 == n2.ndx || n1.ndx - 1 == n2.ndx))
    {
        if n1.strand == 1 && n2.rscore < 0.0 {
            rval -= n2.rscore;
        }
        if n1.strand == -1 && n1.rscore < 0.0 {
            rval -= n1.rscore;
        }
        if n1.strand == 1 && n2.uscore < 0.0 {
            rval -= n2.uscore;
        }
        if n1.strand == -1 && n1.uscore < 0.0 {
            rval -= n1.uscore;
        }
    }
    let dist = (n1.ndx - n2.ndx).abs();
    if n1.strand == 1 && n2.strand == 1 && n1.ndx + 2 >= n2.ndx {
        ovlp = 1.0;
    } else if n1.strand == -1 && n2.strand == -1 && n1.ndx >= n2.ndx + 2 {
        ovlp = 1.0;
    }
    if dist > 3 * OPER_DIST || n1.strand != n2.strand {
        rval -= 0.15 * st_wt;
    } else if (dist <= OPER_DIST && ovlp == 0.0) || (dist as f64) < 0.25 * OPER_DIST as f64 {
        rval += (2.0 - (dist as f64) / OPER_DIST as f64) * 0.15 * st_wt;
    }
    rval
}

pub fn record_overlapping_starts(nod: &mut [Node], tinf: &Training, flag: i32) {
    let nn = nod.len() as i32;
    let st_wt = tinf.st_wt;
    for i in 0..nn as usize {
        nod[i].star_ptr = [-1; 3];
        if nod[i].ntype != STOP || nod[i].edge == 1 {
            continue;
        }
        let ni_ndx = nod[i].ndx;
        let ni_strand = nod[i].strand;
        if ni_strand == 1 {
            let mut max_sc = -100.0f64;
            let mut sp = [-1i32; 3];
            let mut j = i as i32 + 3;
            while j >= 0 {
                let ju = j as usize;
                if j >= nn || nod[ju].ndx > ni_ndx + 2 {
                    j -= 1;
                    continue;
                }
                if nod[ju].ndx + MAX_SAM_OVLP < ni_ndx {
                    break;
                }
                if nod[ju].strand == 1 && nod[ju].ntype != STOP {
                    if nod[ju].stop_val <= ni_ndx {
                        j -= 1;
                        continue;
                    }
                    let fr = (nod[ju].ndx % 3) as usize;
                    if flag == 0 && sp[fr] == -1 {
                        sp[fr] = j;
                    } else if flag == 1 {
                        let v = nod[ju].cscore + nod[ju].sscore + intergenic_mod(&nod[i], &nod[ju], st_wt);
                        if v > max_sc {
                            sp[fr] = j;
                            max_sc = v;
                        }
                    }
                }
                j -= 1;
            }
            nod[i].star_ptr = sp;
        } else {
            let mut max_sc = -100.0f64;
            let mut sp = [-1i32; 3];
            let mut j = i as i32 - 3;
            while j < nn {
                if j < 0 || nod[j as usize].ndx < ni_ndx - 2 {
                    j += 1;
                    continue;
                }
                let ju = j as usize;
                if nod[ju].ndx - MAX_SAM_OVLP > ni_ndx {
                    break;
                }
                if nod[ju].strand == -1 && nod[ju].ntype != STOP {
                    if nod[ju].stop_val >= ni_ndx {
                        j += 1;
                        continue;
                    }
                    let fr = (nod[ju].ndx % 3) as usize;
                    if flag == 0 && sp[fr] == -1 {
                        sp[fr] = j;
                    } else if flag == 1 {
                        let v = nod[ju].cscore + nod[ju].sscore + intergenic_mod(&nod[ju], &nod[i], st_wt);
                        if v > max_sc {
                            sp[fr] = j;
                            max_sc = v;
                        }
                    }
                }
                j += 1;
            }
            nod[i].star_ptr = sp;
        }
    }
}

pub fn record_gc_bias(gc: &[i32], nod: &mut [Node], tinf: &mut Training) {
    let nn = nod.len();
    if nn == 0 {
        return;
    }
    let mut ctr = [[0i32; 3]; 3];
    let mut last = [0i32; 3];
    for i in (0..nn).rev() {
        let fr = (nod[i].ndx % 3) as usize;
        let frmod = 3 - fr as i32;
        if nod[i].strand == 1 && nod[i].ntype == STOP {
            ctr[fr] = [0; 3];
            last[fr] = nod[i].ndx;
            ctr[fr][((gc[nod[i].ndx as usize] + frmod) % 3) as usize] = 1;
        } else if nod[i].strand == 1 {
            let mut j = last[fr] - 3;
            while j >= nod[i].ndx {
                ctr[fr][((gc[j as usize] + frmod) % 3) as usize] += 1;
                j -= 3;
            }
            let mfr = max_fr(ctr[fr][0], ctr[fr][1], ctr[fr][2]);
            nod[i].gc_bias = mfr;
            for j in 0..3 {
                nod[i].gc_score[j] = 3.0 * ctr[fr][j] as f64;
                nod[i].gc_score[j] /= 1.0 * (nod[i].stop_val - nod[i].ndx + 3) as f64;
            }
            last[fr] = nod[i].ndx;
        }
    }
    for i in 0..nn {
        let fr = (nod[i].ndx % 3) as usize;
        let frmod = fr as i32;
        if nod[i].strand == -1 && nod[i].ntype == STOP {
            ctr[fr] = [0; 3];
            last[fr] = nod[i].ndx;
            ctr[fr][(((3 - gc[nod[i].ndx as usize]) + frmod) % 3) as usize] = 1;
        } else if nod[i].strand == -1 {
            let mut j = last[fr] + 3;
            while j <= nod[i].ndx {
                ctr[fr][(((3 - gc[j as usize]) + frmod) % 3) as usize] += 1;
                j += 3;
            }
            let mfr = max_fr(ctr[fr][0], ctr[fr][1], ctr[fr][2]);
            nod[i].gc_bias = mfr;
            for j in 0..3 {
                nod[i].gc_score[j] = 3.0 * ctr[fr][j] as f64;
                nod[i].gc_score[j] /= 1.0 * (nod[i].ndx - nod[i].stop_val + 3) as f64;
            }
            last[fr] = nod[i].ndx;
        }
    }
    tinf.bias = [0.0; 3];
    for n in nod.iter() {
        if n.ntype != STOP {
            let len = (n.stop_val - n.ndx).abs() + 1;
            tinf.bias[n.gc_bias as usize] += (n.gc_score[n.gc_bias as usize] * len as f64) / 1000.0;
        }
    }
    let tot = tinf.bias[0] + tinf.bias[1] + tinf.bias[2];
    for i in 0..3 {
        tinf.bias[i] *= 3.0 / tot;
    }
}

pub fn calc_dicodon_gene(tinf: &mut Training, enc: &EncSeq, nod: &[Node], dbeg: i32) {
    let slen = enc.slen as i32;
    let mut counts = vec![0i32; 4096];
    let mut glob: i32 = 0;
    let mut bg = [0.0f64; 4096];
    calc_mer_bg6(&enc.seq, &enc.rseq, enc.slen, &mut bg);
    let mut left = -1i32;
    let mut right = -1i32;
    let mut path = dbeg;
    let mut in_gene = 0;
    let _ = left;
    while path != -1 {
        let p = &nod[path as usize];
        if p.strand == -1 && p.ntype != STOP {
            in_gene = -1;
            left = slen - p.ndx - 1;
        }
        if p.strand == 1 && p.ntype == STOP {
            in_gene = 1;
            right = p.ndx + 2;
        }
        if in_gene == -1 && p.strand == -1 && p.ntype == STOP {
            right = slen - p.ndx + 1;
            let mut i = left;
            while i < right - 5 {
                counts[mer6(&enc.rseq, i as usize)] += 1;
                glob += 1;
                i += 3;
            }
            in_gene = 0;
        }
        if in_gene == 1 && p.strand == 1 && p.ntype != STOP {
            left = p.ndx;
            let mut i = left;
            while i < right - 5 {
                counts[mer6(&enc.seq, i as usize)] += 1;
                glob += 1;
                i += 3;
            }
            in_gene = 0;
        }
        path = p.traceb;
    }
    for i in 0..4096 {
        let prob = (counts[i] as f64 * 1.0) / (glob as f64 * 1.0);
        if prob == 0.0 && bg[i] != 0.0 {
            tinf.gene_dc[i] = -5.0;
        } else if bg[i] == 0.0 {
            tinf.gene_dc[i] = 0.0;
        } else {
            tinf.gene_dc[i] = (prob / bg[i]).ln();
        }
        if tinf.gene_dc[i] > 5.0 {
            tinf.gene_dc[i] = 5.0;
        }
        if tinf.gene_dc[i] < -5.0 {
            tinf.gene_dc[i] = -5.0;
        }
    }
}

/// Exact memo of the length factor used in raw_coding_score. All values are
/// produced by the very same libm calls (log/pow) upstream performs, so the
/// table is bit-identical to recomputing them per node.
pub struct LenFactor {
    pub key: (u64, i32),
    /// tab[g] for integral gsize g in 0..=1000
    pub tab: Vec<f64>,
    /// value for gsize > 1000 before the (gsize-80)/920 scaling
    pub big: f64,
    pub no_stop: f64,
    pub base80: f64,
}

pub fn no_stop_prob(tinf: &Training) -> f64 {
    let gc = tinf.gc;
    let mut no_stop;
    if tinf.trans_table != 11 {
        no_stop = ((1.0 - gc) * (1.0 - gc) * gc) / 8.0;
        no_stop += ((1.0 - gc) * (1.0 - gc) * (1.0 - gc)) / 8.0;
        no_stop = 1.0 - no_stop;
    } else {
        no_stop = ((1.0 - gc) * (1.0 - gc) * gc) / 4.0;
        no_stop += ((1.0 - gc) * (1.0 - gc) * (1.0 - gc)) / 8.0;
        no_stop = 1.0 - no_stop;
    }
    no_stop
}

impl LenFactor {
    pub fn new(tinf: &Training) -> LenFactor {
        let ns = no_stop_prob(tinf);
        let p80 = ns.powf(80.0);
        let base80 = ((1.0 - p80) / p80).ln();
        let mut tab = vec![0.0f64; 1001];
        for (g, slot) in tab.iter_mut().enumerate() {
            let gs = g as f64;
            let pg = ns.powf(gs);
            let mut l = ((1.0 - pg) / pg).ln();
            l -= base80;
            *slot = l;
        }
        let p1000 = ns.powf(1000.0);
        let mut big = ((1.0 - p1000) / p1000).ln();
        big -= base80;
        LenFactor { key: (tinf.gc.to_bits(), tinf.trans_table), tab, big, no_stop: ns, base80 }
    }

    #[inline(always)]
    pub fn lfac(&self, gsize: f64) -> f64 {
        if gsize > 1000.0 {
            let mut l = self.big;
            l *= (gsize - 80.0) / 920.0;
            l
        } else {
            let gi = gsize as usize;
            if gi as f64 == gsize {
                self.tab[gi]
            } else {
                let pg = self.no_stop.powf(gsize);
                let mut l = ((1.0 - pg) / pg).ln();
                l -= self.base80;
                l
            }
        }
    }
}

/// calc_orf_gc port.
pub fn calc_orf_gc(enc: &EncSeq, nod: &mut [Node]) {
    let seq = &enc.seq;
    let nn = nod.len();
    let mut gc = [0.0f64; 3];
    let mut last = [0i32; 3];
    for i in (0..nn).rev() {
        let fr = (nod[i].ndx % 3) as usize;
        if nod[i].strand == 1 && nod[i].ntype == STOP {
            last[fr] = nod[i].ndx;
            let x = nod[i].ndx as usize;
            gc[fr] = (is_gc(seq, x) + is_gc(seq, x + 1) + is_gc(seq, x + 2)) as f64;
        } else if nod[i].strand == 1 {
            let mut j = last[fr] - 3;
            while j >= nod[i].ndx {
                let ju = j as usize;
                gc[fr] += (is_gc(seq, ju) + is_gc(seq, ju + 1) + is_gc(seq, ju + 2)) as f64;
                j -= 3;
            }
            let gsize = (((nod[i].stop_val - nod[i].ndx).abs() as f64) + 3.0) as f32 as f64;
            nod[i].gc_cont = gc[fr] / gsize;
            last[fr] = nod[i].ndx;
        }
    }
    gc = [0.0; 3];
    for i in 0..nn {
        let fr = (nod[i].ndx % 3) as usize;
        if nod[i].strand == -1 && nod[i].ntype == STOP {
            last[fr] = nod[i].ndx;
            let x = nod[i].ndx;
            gc[fr] = (is_gc(seq, x as usize) + is_gc(seq, (x - 1) as usize) + is_gc(seq, (x - 2) as usize)) as f64;
        } else if nod[i].strand == -1 {
            let mut j = last[fr] + 3;
            while j <= nod[i].ndx {
                let ju = j as usize;
                gc[fr] += (is_gc(seq, ju) + is_gc(seq, ju + 1) + is_gc(seq, ju + 2)) as f64;
                j += 3;
            }
            let gsize = (((nod[i].stop_val - nod[i].ndx).abs() as f64) + 3.0) as f32 as f64;
            nod[i].gc_cont = gc[fr] / gsize;
            last[fr] = nod[i].ndx;
        }
    }
}

/// Pass 1 of raw_coding_score with precomputed hexamer indices
/// (hexf[j] = mer6(seq, j), hexr[j] = mer6(rseq, slen-1-j)).
pub fn raw_coding_sums(nod: &mut [Node], dc: &[f64], hexf: &[u16], hexr: &[u16]) {
    let nn = nod.len();
    let mut score = [0.0f64; 3];
    let mut last = [0i32; 3];
    for i in (0..nn).rev() {
        let fr = (nod[i].ndx % 3) as usize;
        if nod[i].strand == 1 && nod[i].ntype == STOP {
            last[fr] = nod[i].ndx;
            score[fr] = 0.0;
        } else if nod[i].strand == 1 {
            let mut j = last[fr] - 3;
            let mut s = score[fr];
            while j >= nod[i].ndx {
                s += dc[hexf[j as usize] as usize];
                j -= 3;
            }
            score[fr] = s;
            nod[i].cscore = s;
            last[fr] = nod[i].ndx;
        }
    }
    score = [0.0; 3];
    for i in 0..nn {
        let fr = (nod[i].ndx % 3) as usize;
        if nod[i].strand == -1 && nod[i].ntype == STOP {
            last[fr] = nod[i].ndx;
            score[fr] = 0.0;
        } else if nod[i].strand == -1 {
            let mut j = last[fr] + 3;
            let mut s = score[fr];
            while j <= nod[i].ndx {
                s += dc[hexr[j as usize] as usize];
                j += 3;
            }
            score[fr] = s;
            nod[i].cscore = s;
            last[fr] = nod[i].ndx;
        }
    }
}

/// raw_coding_score pass 1 flattened into its six independent addition
/// chains (2 strands x 3 frames). Each chain is a sequence of events:
/// reset (s = 0) or "add terms[k..end] in order, then cscore[node] = s".
/// The per-chain order of additions is exactly upstream's.
pub struct CodingChains {
    terms: [Vec<u16>; 6],
    /// (end offset into terms, node id or u32::MAX for reset)
    events: [Vec<[u32; 2]>; 6],
}

impl CodingChains {
    pub fn new(nod: &[Node], hexf: &[u16], hexr: &[u16]) -> CodingChains {
        let mut terms: [Vec<u16>; 6] = Default::default();
        let mut events: [Vec<[u32; 2]>; 6] = Default::default();
        let nn = nod.len();
        let mut last = [0i32; 3];
        for i in (0..nn).rev() {
            let fr = (nod[i].ndx % 3) as usize;
            if nod[i].strand == 1 && nod[i].ntype == STOP {
                last[fr] = nod[i].ndx;
                events[fr].push([terms[fr].len() as u32, u32::MAX]);
            } else if nod[i].strand == 1 {
                let mut j = last[fr] - 3;
                while j >= nod[i].ndx {
                    terms[fr].push(hexf[j as usize]);
                    j -= 3;
                }
                events[fr].push([terms[fr].len() as u32, i as u32]);
                last[fr] = nod[i].ndx;
            }
        }
        for i in 0..nn {
            let fr = (nod[i].ndx % 3) as usize;
            let c = 3 + fr;
            if nod[i].strand == -1 && nod[i].ntype == STOP {
                last[fr] = nod[i].ndx;
                events[c].push([terms[c].len() as u32, u32::MAX]);
            } else if nod[i].strand == -1 {
                let mut j = last[fr] + 3;
                while j <= nod[i].ndx {
                    terms[c].push(hexr[j as usize]);
                    j += 3;
                }
                events[c].push([terms[c].len() as u32, i as u32]);
                last[fr] = nod[i].ndx;
            }
        }
        CodingChains { terms, events }
    }

    /// Terms and events of chain c (0..3 fwd frames, 3..6 rev frames).
    pub fn chain(&self, c: usize) -> (&[u16], &[[u32; 2]]) {
        (&self.terms[c], &self.events[c])
    }

    /// Raw sums for up to 8 models at once (SIMD lanes = models).
    pub fn run_multi(&self, dc_all: &[f64], mids: &[i32], out: &mut [f64], nn: usize) {
        for c in 0..6 {
            crate::simd::chain_multi(&self.terms[c], &self.events[c], dc_all, mids, out, nn);
        }
    }

    /// Run all six chains interleaved (independent additions overlap in the
    /// pipeline; each chain's own order is untouched).
    pub fn run(&self, cs: &mut [f64], dc: &[f64]) {
        let dc = &dc[..4096];
        let mut s = [0.0f64; 6];
        let mut k = [0usize; 6]; // term cursor
        let mut e = [0usize; 6]; // event cursor
        let mut live: Vec<usize> = (0..6).filter(|&c| !self.events[c].is_empty()).collect();
        while !live.is_empty() {
            // handle zero-length remainders / resets; compute common run length
            let mut m = usize::MAX;
            let mut idx = 0;
            while idx < live.len() {
                let c = live[idx];
                loop {
                    if e[c] >= self.events[c].len() {
                        break;
                    }
                    let [end, node] = self.events[c][e[c]];
                    if k[c] < end as usize {
                        break;
                    }
                    if node == u32::MAX {
                        s[c] = 0.0;
                    } else {
                        cs[node as usize] = s[c];
                    }
                    e[c] += 1;
                }
                if e[c] >= self.events[c].len() {
                    live.swap_remove(idx);
                    continue;
                }
                m = m.min(self.events[c][e[c]][0] as usize - k[c]);
                idx += 1;
            }
            if live.is_empty() {
                break;
            }
            match live.len() {
                6 => {
                    let t: [&[u16]; 6] = std::array::from_fn(|q| &self.terms[live[q]][k[live[q]]..k[live[q]] + m]);
                    let mut a: [f64; 6] = std::array::from_fn(|q| s[live[q]]);
                    for x in 0..m {
                        a[0] += dc[t[0][x] as usize];
                        a[1] += dc[t[1][x] as usize];
                        a[2] += dc[t[2][x] as usize];
                        a[3] += dc[t[3][x] as usize];
                        a[4] += dc[t[4][x] as usize];
                        a[5] += dc[t[5][x] as usize];
                    }
                    for q in 0..6 {
                        s[live[q]] = a[q];
                        k[live[q]] += m;
                    }
                }
                _ => {
                    for &c in &live {
                        let mut a = s[c];
                        for &h in &self.terms[c][k[c]..k[c] + m] {
                            a += dc[h as usize];
                        }
                        s[c] = a;
                        k[c] += m;
                    }
                }
            }
        }
    }
}

/// raw_coding_score port.
pub fn raw_coding_score(enc: &EncSeq, nod: &mut [Node], tinf: &Training, lf: &LenFactor) {
    let seq = &enc.seq;
    let rseq = &enc.rseq;
    let slen = enc.slen as i32;
    let nn = nod.len();
    let dc = &tinf.gene_dc;
    let mut score = [0.0f64; 3];
    let mut last = [0i32; 3];
    for i in (0..nn).rev() {
        let fr = (nod[i].ndx % 3) as usize;
        if nod[i].strand == 1 && nod[i].ntype == STOP {
            last[fr] = nod[i].ndx;
            score[fr] = 0.0;
        } else if nod[i].strand == 1 {
            let mut j = last[fr] - 3;
            let mut s = score[fr];
            while j >= nod[i].ndx {
                s += dc[mer6(seq, j as usize)];
                j -= 3;
            }
            score[fr] = s;
            nod[i].cscore = s;
            last[fr] = nod[i].ndx;
        }
    }
    score = [0.0; 3];
    for i in 0..nn {
        let fr = (nod[i].ndx % 3) as usize;
        if nod[i].strand == -1 && nod[i].ntype == STOP {
            last[fr] = nod[i].ndx;
            score[fr] = 0.0;
        } else if nod[i].strand == -1 {
            let mut j = last[fr] + 3;
            let mut s = score[fr];
            while j <= nod[i].ndx {
                s += dc[mer6(rseq, (slen - j - 1) as usize)];
                j += 3;
            }
            score[fr] = s;
            nod[i].cscore = s;
            last[fr] = nod[i].ndx;
        }
    }
    finish_coding_score(nod, lf);
}

/// Passes 2 and 3 of raw_coding_score (run after the raw sums are in cscore).
pub fn finish_coding_score(nod: &mut [Node], lf: &LenFactor) {
    let nn = nod.len();
    let mut score = [-10000.0f64; 3];
    for i in 0..nn {
        let fr = (nod[i].ndx % 3) as usize;
        if nod[i].strand == 1 && nod[i].ntype == STOP {
            score[fr] = -10000.0;
        } else if nod[i].strand == 1 {
            if nod[i].cscore > score[fr] {
                score[fr] = nod[i].cscore;
            } else {
                nod[i].cscore -= score[fr] - nod[i].cscore;
            }
        }
    }
    score = [-10000.0; 3];
    for i in (0..nn).rev() {
        let fr = (nod[i].ndx % 3) as usize;
        if nod[i].strand == -1 && nod[i].ntype == STOP {
            score[fr] = -10000.0;
        } else if nod[i].strand == -1 {
            if nod[i].cscore > score[fr] {
                score[fr] = nod[i].cscore;
            } else {
                nod[i].cscore -= score[fr] - nod[i].cscore;
            }
        }
    }
    for i in 0..nn {
        let fr = (nod[i].ndx % 3) as usize;
        if nod[i].strand == 1 && nod[i].ntype == STOP {
            score[fr] = -10000.0;
        } else if nod[i].strand == 1 {
            let gsize = ((((nod[i].stop_val - nod[i].ndx).abs() as f64) + 3.0) as f32 as f64) / 3.0;
            let mut lfac = lf.lfac(gsize);
            if lfac > score[fr] {
                score[fr] = lfac;
            } else {
                lfac -= dmax(dmin(score[fr] - lfac, lfac), 0.0);
            }
            if lfac > 3.0 && nod[i].cscore < 0.5 * lfac {
                nod[i].cscore = 0.5 * lfac;
            }
            nod[i].cscore += lfac;
        }
    }
    for i in (0..nn).rev() {
        let fr = (nod[i].ndx % 3) as usize;
        if nod[i].strand == -1 && nod[i].ntype == STOP {
            score[fr] = -10000.0;
        } else if nod[i].strand == -1 {
            let gsize = ((((nod[i].stop_val - nod[i].ndx).abs() as f64) + 3.0) as f32 as f64) / 3.0;
            let mut lfac = lf.lfac(gsize);
            if lfac > score[fr] {
                score[fr] = lfac;
            } else {
                lfac -= dmax(dmin(score[fr] - lfac, lfac), 0.0);
            }
            if lfac > 3.0 && nod[i].cscore < 0.5 * lfac {
                nod[i].cscore = 0.5 * lfac;
            }
            nod[i].cscore += lfac;
        }
    }
}

pub fn determine_sd_usage(tinf: &mut Training) {
    tinf.uses_sd = 1;
    if tinf.rbs_wt[0] >= 0.0 {
        tinf.uses_sd = 0;
    }
    if tinf.rbs_wt[16] < 1.0
        && tinf.rbs_wt[13] < 1.0
        && tinf.rbs_wt[15] < 1.0
        && (tinf.rbs_wt[0] >= -0.5 || (tinf.rbs_wt[22] < 2.0 && tinf.rbs_wt[24] < 2.0 && tinf.rbs_wt[27] < 2.0))
    {
        tinf.uses_sd = 0;
    }
}

/// RBS scores for one start node (rbs_score inner body).
#[inline]
pub fn rbs_one(enc: &EncSeq, n: &Node, rwt: &[f64; 28]) -> [i32; 2] {
    let slen = enc.slen as i32;
    let mut r = [0i32; 2];
    if n.strand == 1 {
        let mut j = n.ndx - 20;
        while j <= n.ndx - 6 {
            if j >= 0 {
                let a = shine_dalgarno_exact(&enc.seq, j, n.ndx, rwt);
                let b = shine_dalgarno_mm(&enc.seq, j, n.ndx, rwt);
                if a > r[0] {
                    r[0] = a;
                }
                if b > r[1] {
                    r[1] = b;
                }
            }
            j += 1;
        }
    } else if n.strand == -1 {
        let mut j = slen - n.ndx - 21;
        while j <= slen - n.ndx - 7 {
            if j <= slen - 1 {
                let st = slen - 1 - n.ndx;
                let a = shine_dalgarno_exact(&enc.rseq, j, st, rwt);
                let b = shine_dalgarno_mm(&enc.rseq, j, st, rwt);
                if a > r[0] {
                    r[0] = a;
                }
                if b > r[1] {
                    r[1] = b;
                }
            }
            j += 1;
        }
    }
    r
}

/// Model-independent RBS candidate masks for one start node: for each scanned
/// upstream position, (exact mask, mismatch mask). Zero masks are dropped
/// (they can only yield 0, which never raises the running maximum).
pub fn rbs_masks(enc: &EncSeq, n: &Node, out: &mut Vec<(u32, u32)>) {
    let slen = enc.slen as i32;
    let lut = sd_lut();
    let mut push = |seq: &[u8], j: i32, st: i32| {
        let (a, b) = if j >= 0 {
            // mask = F(start - pos, which of the 6 bases match AGGAGG)
            let p = j as usize;
            let mut pat = 0usize;
            for i in 0..6 {
                let want = if i % 3 == 0 { A } else { G };
                pat |= ((seq[p + i] == want) as usize) << i;
            }
            lut[((st - j - 6) as usize) * 64 + pat]
        } else {
            (shine_dalgarno_exact_mask(seq, j, st), shine_dalgarno_mm_mask(seq, j, st))
        };
        if (a | b) & !1 != 0 {
            out.push((a, b));
        }
    };
    if n.strand == 1 {
        let mut j = n.ndx - 20;
        while j <= n.ndx - 6 {
            if j >= 0 {
                push(&enc.seq, j, n.ndx);
            }
            j += 1;
        }
    } else if n.strand == -1 {
        let st = slen - 1 - n.ndx;
        let mut j = slen - n.ndx - 21;
        while j <= slen - n.ndx - 7 {
            if j <= slen - 1 {
                push(&enc.rseq, j, st);
            }
            j += 1;
        }
    }
}

/// Exhaustive table of the SD candidate masks: for pos >= 0 both mask
/// functions depend only on d = start - pos (6..=20) and the 6-bit pattern of
/// positions matching AGGAGG, so they are tabulated by running the literal
/// functions on synthetic sequences.
fn sd_lut() -> &'static [(u32, u32)] {
    static L: std::sync::OnceLock<Vec<(u32, u32)>> = std::sync::OnceLock::new();
    L.get_or_init(|| {
        let mut v = Vec::with_capacity(15 * 64);
        for d in 6..=20i32 {
            for pat in 0..64usize {
                let mut seq = [C; 32];
                for i in 0..6 {
                    if pat >> i & 1 == 1 {
                        seq[i] = if i % 3 == 0 { A } else { G };
                    }
                }
                v.push((shine_dalgarno_exact_mask(&seq, 0, d), shine_dalgarno_mm_mask(&seq, 0, d)));
            }
        }
        v
    })
}

/// rbs values of a node from its precomputed masks and the model's ranks.
#[inline]
pub fn rbs_from_masks(masks: &[(u32, u32)], rank: &[u8; 28]) -> [i32; 2] {
    let mut r = [0i32; 2];
    for &(a, b) in masks {
        if a & !1 != 0 {
            let x = rbs_pick(a, rank);
            if x > r[0] {
                r[0] = x;
            }
        }
        if b & !1 != 0 {
            let y = rbs_pick(b, rank);
            if y > r[1] {
                r[1] = y;
            }
        }
    }
    r
}

#[inline]
fn rbs_one_lut(enc: &EncSeq, n: &Node, rank: &[u8; 28], lut: &[(u32, u32)]) -> [i32; 2] {
    let slen = enc.slen as i32;
    let mut r = [0i32; 2];
    let mut scan = |seq: &[u8], j: i32, st: i32| {
        let (a, b) = if j >= 0 {
            let p = j as usize;
            let pat = ((seq[p] == A) as usize)
                | (((seq[p + 1] == G) as usize) << 1)
                | (((seq[p + 2] == G) as usize) << 2)
                | (((seq[p + 3] == A) as usize) << 3)
                | (((seq[p + 4] == G) as usize) << 4)
                | (((seq[p + 5] == G) as usize) << 5);
            lut[((st - j - 6) as usize) * 64 + pat]
        } else {
            (shine_dalgarno_exact_mask(seq, j, st), shine_dalgarno_mm_mask(seq, j, st))
        };
        if a & !1 != 0 {
            let x = rbs_pick(a, rank);
            if x > r[0] {
                r[0] = x;
            }
        }
        if b & !1 != 0 {
            let y = rbs_pick(b, rank);
            if y > r[1] {
                r[1] = y;
            }
        }
    };
    if n.strand == 1 {
        let mut j = n.ndx - 20;
        while j <= n.ndx - 6 {
            if j >= 0 {
                scan(&enc.seq, j, n.ndx);
            }
            j += 1;
        }
    } else if n.strand == -1 {
        let st = slen - 1 - n.ndx;
        let mut j = slen - n.ndx - 21;
        while j <= slen - n.ndx - 7 {
            if j < slen {
                scan(&enc.rseq, j, st);
            }
            j += 1;
        }
    }
    r
}

pub fn rbs_score(enc: &EncSeq, nod: &mut [Node], tinf: &Training) {
    let rank = rbs_rank(&tinf.rbs_wt);
    let lut = sd_lut();
    for n in nod.iter_mut() {
        if n.ntype == STOP || n.edge == 1 {
            continue;
        }
        n.rbs = rbs_one_lut(enc, n, &rank, lut);
    }
}

#[inline(always)]
fn max_rb_of(tinf: &Training, n: &Node) -> i32 {
    if tinf.rbs_wt[n.rbs[0] as usize] > tinf.rbs_wt[n.rbs[1] as usize] + 1.0 || n.rbs[1] == 0 {
        n.rbs[0]
    } else if tinf.rbs_wt[n.rbs[0] as usize] < tinf.rbs_wt[n.rbs[1] as usize] - 1.0 || n.rbs[0] == 0 {
        n.rbs[1]
    } else {
        dmax(n.rbs[0] as f64, n.rbs[1] as f64) as i32
    }
}

fn finalize_ups_comp(tinf: &mut Training) {
    for i in 0..32 {
        let mut sum = 0.0f64;
        for j in 0..4 {
            sum += tinf.ups_comp[i][j];
        }
        if sum == 0.0 {
            for j in 0..4 {
                tinf.ups_comp[i][j] = 0.0;
            }
        } else {
            for j in 0..4 {
                tinf.ups_comp[i][j] /= sum;
                let u = tinf.ups_comp[i][j];
                let gc = tinf.gc;
                tinf.ups_comp[i][j] = if gc > 0.1 && gc < 0.9 {
                    if j == 0 || j == 3 { (u * 2.0 / (1.0 - gc)).ln() } else { (u * 2.0 / gc).ln() }
                } else if gc <= 0.1 {
                    if j == 0 || j == 3 { (u * 2.0 / 0.90).ln() } else { (u * 2.0 / 0.10).ln() }
                } else if j == 0 || j == 3 {
                    (u * 2.0 / 0.10).ln()
                } else {
                    (u * 2.0 / 0.90).ln()
                };
                if tinf.ups_comp[i][j] > 4.0 {
                    tinf.ups_comp[i][j] = 4.0;
                }
                if tinf.ups_comp[i][j] < -4.0 {
                    tinf.ups_comp[i][j] = -4.0;
                }
            }
        }
    }
}

pub fn train_starts_sd(enc: &EncSeq, nod: &[Node], tinf: &mut Training) {
    let nn = nod.len();
    let slen = enc.slen as i32;
    let mut sthresh = 35.0f64;
    let wt = tinf.st_wt;
    tinf.type_wt = [0.0; 3];
    tinf.rbs_wt = [0.0; 28];
    tinf.ups_comp = [[0.0; 4]; 32];
    let mut tbg = [0.0f64; 3];
    for n in nod {
        if n.ntype == STOP {
            continue;
        }
        tbg[n.ntype as usize] += 1.0;
    }
    let mut sum = 0.0;
    for x in tbg {
        sum += x;
    }
    for x in tbg.iter_mut() {
        *x /= sum;
    }
    for i in 0..10 {
        let mut rbg = [0.0f64; 28];
        for n in nod {
            if n.ntype == STOP || n.edge == 1 {
                continue;
            }
            rbg[max_rb_of(tinf, n) as usize] += 1.0;
        }
        sum = 0.0;
        for x in rbg {
            sum += x;
        }
        for x in rbg.iter_mut() {
            *x /= sum;
        }
        let mut rreal = [0.0f64; 28];
        let mut treal = [0.0f64; 3];
        for pass in 0..2 {
            let mut best = [0.0f64; 3];
            let mut bndx = [-1i32; 3];
            let mut rbs = [0i32; 3];
            let mut ty = [0i32; 3];
            let strand: i32 = if pass == 0 { 1 } else { -1 };
            let mut step = |j: usize| {
                let n = &nod[j];
                if n.ntype != STOP && n.edge == 1 {
                    return;
                }
                let fr = (n.ndx % 3) as usize;
                if n.ntype == STOP && n.strand == strand {
                    if best[fr] >= sthresh && nod[bndx[fr] as usize].ndx % 3 == fr as i32 {
                        rreal[rbs[fr] as usize] += 1.0;
                        treal[ty[fr] as usize] += 1.0;
                        if i == 9 {
                            let s = if strand == 1 { &enc.seq } else { &enc.rseq };
                            count_upstream_composition(s, slen, strand, nod[bndx[fr] as usize].ndx, tinf);
                        }
                    }
                    best[fr] = 0.0;
                    bndx[fr] = -1;
                    rbs[fr] = 0;
                    ty[fr] = 0;
                } else if n.strand == strand {
                    let max_rb = max_rb_of(tinf, n);
                    let w_rbs = wt * tinf.rbs_wt[max_rb as usize];
                    let w_ty = wt * tinf.type_wt[n.ntype as usize];
                    if n.cscore + w_rbs + w_ty >= best[fr] {
                        best[fr] = n.cscore + w_rbs;
                        best[fr] += w_ty;
                        bndx[fr] = j as i32;
                        ty[fr] = n.ntype;
                        rbs[fr] = max_rb;
                    }
                }
            };
            if pass == 0 {
                for j in 0..nn {
                    step(j);
                }
            } else {
                for j in (0..nn).rev() {
                    step(j);
                }
            }
        }
        sum = 0.0;
        for x in rreal {
            sum += x;
        }
        if sum == 0.0 {
            tinf.rbs_wt = [0.0; 28];
        } else {
            for j in 0..28 {
                rreal[j] /= sum;
                if rbg[j] != 0.0 {
                    tinf.rbs_wt[j] = (rreal[j] / rbg[j]).ln();
                } else {
                    tinf.rbs_wt[j] = -4.0;
                }
                if tinf.rbs_wt[j] > 4.0 {
                    tinf.rbs_wt[j] = 4.0;
                }
                if tinf.rbs_wt[j] < -4.0 {
                    tinf.rbs_wt[j] = -4.0;
                }
            }
        }
        sum = 0.0;
        for x in treal {
            sum += x;
        }
        if sum == 0.0 {
            tinf.type_wt = [0.0; 3];
        } else {
            for j in 0..3 {
                treal[j] /= sum;
                if tbg[j] != 0.0 {
                    tinf.type_wt[j] = (treal[j] / tbg[j]).ln();
                } else {
                    tinf.type_wt[j] = -4.0;
                }
                if tinf.type_wt[j] > 4.0 {
                    tinf.type_wt[j] = 4.0;
                }
                if tinf.type_wt[j] < -4.0 {
                    tinf.type_wt[j] = -4.0;
                }
            }
        }
        if sum <= nn as f64 / 2000.0 {
            sthresh /= 2.0;
        }
    }
    finalize_ups_comp(tinf);
}

pub fn count_upstream_composition(seq: &[u8], slen: i32, strand: i32, pos: i32, tinf: &mut Training) {
    let start = if strand == 1 { pos } else { slen - 1 - pos };
    let mut count = 0usize;
    for i in 1..45 {
        if i > 2 && i < 15 {
            continue;
        }
        if start - i >= 0 {
            tinf.ups_comp[count][seq[(start - i) as usize] as usize] += 1.0;
        }
        count += 1;
    }
}

#[inline]
pub fn score_upstream_composition(seq: &[u8], slen: i32, n: &mut Node, tinf: &Training) {
    let start = if n.strand == 1 { n.ndx } else { slen - 1 - n.ndx };
    n.uscore = 0.0;
    let mut count = 0usize;
    for i in 1..45 {
        if i > 2 && i < 15 {
            continue;
        }
        if start - i < 0 {
            continue;
        }
        n.uscore += 0.4 * tinf.st_wt * tinf.ups_comp[count][seq[(start - i) as usize] as usize];
        count += 1;
    }
}

/// find_best_upstream_motif port.
#[inline]
pub fn find_best_upstream_motif(tinf: &Training, enc: &EncSeq, n: &mut Node, stage: i32) {
    if n.ntype == STOP || n.edge == 1 {
        return;
    }
    let slen = enc.slen as i32;
    let (wseq, start) = if n.strand == 1 { (&enc.seq, n.ndx) } else { (&enc.rseq, slen - 1 - n.ndx) };
    let mut max_sc = -100.0f64;
    let (mut max_spacer, mut max_spacendx, mut max_len, mut max_ndx) = (0, 0, 0, 0);
    let mut i = 3i32;
    while i >= 0 {
        let mut j = start - 18 - i;
        while j <= start - 6 - i {
            if j < 0 {
                j += 1;
                continue;
            }
            let spacer = start - j - i - 3;
            let spacendx = if j <= start - 16 - i {
                3
            } else if j <= start - 14 - i {
                2
            } else if j >= start - 7 - i {
                1
            } else {
                0
            };
            let index = mer_ndx((i + 3) as usize, wseq, j as usize);
            let score = tinf.mot_wt[mot_idx(i as usize, spacendx as usize, index)];
            if score > max_sc {
                max_sc = score;
                max_spacendx = spacendx;
                max_spacer = spacer;
                max_ndx = index as i32;
                max_len = i + 3;
            }
            j += 1;
        }
        i -= 1;
    }
    if stage == 2 && (max_sc == -4.0 || max_sc < tinf.no_mot + 0.69) {
        n.mot = Motif { ndx: 0, len: 0, spacendx: 0, spacer: 0, score: tinf.no_mot };
    } else {
        n.mot = Motif { ndx: max_ndx, len: max_len, spacendx: max_spacendx, spacer: max_spacer, score: max_sc };
    }
}

fn update_motif_counts(mcnt: &mut [f64], zero: &mut f64, enc: &EncSeq, n: &Node, stage: i32) {
    if n.ntype == STOP || n.edge == 1 {
        return;
    }
    let mot = &n.mot;
    if mot.len == 0 {
        *zero += 1.0;
        return;
    }
    let slen = enc.slen as i32;
    let (wseq, start) = if n.strand == 1 { (&enc.seq, n.ndx) } else { (&enc.rseq, slen - 1 - n.ndx) };
    if stage == 0 {
        let mut i = 3i32;
        while i >= 0 {
            let mut j = start - 18 - i;
            while j <= start - 6 - i {
                if j >= 0 {
                    let m = mer_ndx((i + 3) as usize, wseq, j as usize);
                    for k in 0..4 {
                        mcnt[mot_idx(i as usize, k, m)] += 1.0;
                    }
                }
                j += 1;
            }
            i -= 1;
        }
    } else if stage == 1 {
        mcnt[mot_idx((mot.len - 3) as usize, mot.spacendx as usize, mot.ndx as usize)] += 1.0;
        for i in 0..(mot.len - 3) {
            let mut j = start - mot.spacer - mot.len;
            while j <= start - mot.spacer - (i + 3) {
                if j >= 0 {
                    let spacendx = if j <= start - 16 - i {
                        3
                    } else if j <= start - 14 - i {
                        2
                    } else if j >= start - 7 - i {
                        1
                    } else {
                        0
                    };
                    mcnt[mot_idx(i as usize, spacendx, mer_ndx((i + 3) as usize, wseq, j as usize))] += 1.0;
                }
                j += 1;
            }
        }
    } else if stage == 2 {
        mcnt[mot_idx((mot.len - 3) as usize, mot.spacendx as usize, mot.ndx as usize)] += 1.0;
    }
}

fn build_coverage_map(real: &[f64], good: &mut [i32], ng: f64, _stage: i32) {
    let thresh = 0.2f64;
    for g in good.iter_mut() {
        *g = 0;
    }
    for i in 0..4 {
        for j in 0..64 {
            if real[mot_idx(0, i, j)] / ng >= thresh {
                for k in 0..4 {
                    good[mot_idx(0, k, j)] = 1;
                }
            }
        }
    }
    for i in 0..4 {
        for j in 0..256usize {
            let d0 = (j & 252) >> 2;
            let d1 = j & 63;
            if good[mot_idx(0, i, d0)] == 0 || good[mot_idx(0, i, d1)] == 0 {
                continue;
            }
            good[mot_idx(1, i, j)] = 1;
        }
    }
    for i in 0..4 {
        for j in 0..1024usize {
            let d0 = (j & 1008) >> 4;
            let d1 = (j & 252) >> 2;
            let d2 = j & 63;
            if good[mot_idx(0, i, d0)] == 0 || good[mot_idx(0, i, d1)] == 0 || good[mot_idx(0, i, d2)] == 0 {
                continue;
            }
            good[mot_idx(2, i, j)] = 1;
            let mut tmp = j;
            let mut k = 0;
            while k <= 16 {
                tmp ^= k;
                let mut l = 0;
                while l <= 32 {
                    tmp ^= l;
                    if good[mot_idx(2, i, tmp)] == 0 {
                        good[mot_idx(2, i, tmp)] = 2;
                    }
                    l += 32;
                }
                k += 16;
            }
        }
    }
    for i in 0..4 {
        for j in 0..4096usize {
            let d0 = (j & 4092) >> 2;
            let d1 = j & 1023;
            if good[mot_idx(2, i, d0)] == 0 || good[mot_idx(2, i, d1)] == 0 {
                continue;
            }
            if good[mot_idx(2, i, d0)] == 1 && good[mot_idx(2, i, d1)] == 1 {
                good[mot_idx(3, i, j)] = 1;
            } else {
                good[mot_idx(3, i, j)] = 2;
            }
        }
    }
}

pub fn train_starts_nonsd(enc: &EncSeq, nod: &mut [Node], tinf: &mut Training, threads: usize) {
    let nn = nod.len();
    let slen = enc.slen as i32;
    let wt = tinf.st_wt;
    let mut sthresh = 35.0f64;
    tinf.ups_comp = [[0.0; 4]; 32];
    tinf.type_wt = [0.0; 3];
    let mut tbg = [0.0f64; 3];
    for n in nod.iter() {
        if n.ntype == STOP {
            continue;
        }
        tbg[n.ntype as usize] += 1.0;
    }
    let mut sum = 0.0;
    for x in tbg {
        sum += x;
    }
    for x in tbg.iter_mut() {
        *x /= sum;
    }
    let mut mgood = vec![0i32; MOT_LEN];
    let mut mbg = vec![0.0f64; MOT_LEN];
    let mut mreal = vec![0.0f64; MOT_LEN];
    for i in 0..20 {
        let stage = if i < 4 { 0 } else if i < 12 { 1 } else { 2 };
        for x in mbg.iter_mut() {
            *x = 0.0;
        }
        let mut zbg = 0.0f64;
        // motif search is independent per node (reads tinf only)
        {
            let t: &Training = tinf;
            crate::pool::par_chunks_mut(nod, threads, 4096, |chunk| {
                for n in chunk.iter_mut() {
                    if n.ntype == STOP || n.edge == 1 {
                        continue;
                    }
                    find_best_upstream_motif(t, enc, n, stage);
                }
            });
        }
        // counts are sums of 1.0 (exact integers) so order is irrelevant,
        // but keep the sequential order anyway.
        for n in nod.iter() {
            if n.ntype == STOP || n.edge == 1 {
                continue;
            }
            update_motif_counts(&mut mbg, &mut zbg, enc, n, stage);
        }
        sum = 0.0;
        for &x in mbg.iter() {
            sum += x;
        }
        sum += zbg;
        for x in mbg.iter_mut() {
            *x /= sum;
        }
        zbg /= sum;

        for x in mreal.iter_mut() {
            *x = 0.0;
        }
        let mut zreal = 0.0f64;
        let mut treal = [0.0f64; 3];
        let mut ngenes = 0.0f64;
        for pass in 0..2 {
            let strand = if pass == 0 { 1 } else { -1 };
            let mut best = [0.0f64; 3];
            let mut bndx = [-1i32; 3];
            let order: Box<dyn Iterator<Item = usize>> = if pass == 0 { Box::new(0..nn) } else { Box::new((0..nn).rev()) };
            for j in order {
                let n = nod[j];
                if n.ntype != STOP && n.edge == 1 {
                    continue;
                }
                let fr = (n.ndx % 3) as usize;
                if n.ntype == STOP && n.strand == strand {
                    if best[fr] >= sthresh {
                        ngenes += 1.0;
                        let b = nod[bndx[fr] as usize];
                        treal[b.ntype as usize] += 1.0;
                        update_motif_counts(&mut mreal, &mut zreal, enc, &b, stage);
                        if i == 19 {
                            let s = if strand == 1 { &enc.seq } else { &enc.rseq };
                            count_upstream_composition(s, slen, strand, b.ndx, tinf);
                        }
                    }
                    best[fr] = 0.0;
                    bndx[fr] = -1;
                } else if n.strand == strand {
                    if n.cscore + wt * n.mot.score + wt * tinf.type_wt[n.ntype as usize] >= best[fr] {
                        best[fr] = n.cscore + wt * n.mot.score;
                        best[fr] += wt * tinf.type_wt[n.ntype as usize];
                        bndx[fr] = j as i32;
                    }
                }
            }
        }
        if stage < 2 {
            build_coverage_map(&mreal, &mut mgood, ngenes, stage);
        }
        sum = 0.0;
        for &x in mreal.iter() {
            sum += x;
        }
        sum += zreal;
        if sum == 0.0 {
            for x in tinf.mot_wt.iter_mut() {
                *x = 0.0;
            }
            tinf.no_mot = 0.0;
        } else {
            for idx in 0..MOT_LEN {
                if mgood[idx] == 0 {
                    zreal += mreal[idx];
                    zbg += mreal[idx];
                    mreal[idx] = 0.0;
                    mbg[idx] = 0.0;
                }
                mreal[idx] /= sum;
                if mbg[idx] != 0.0 {
                    tinf.mot_wt[idx] = (mreal[idx] / mbg[idx]).ln();
                } else {
                    tinf.mot_wt[idx] = -4.0;
                }
                if tinf.mot_wt[idx] > 4.0 {
                    tinf.mot_wt[idx] = 4.0;
                }
                if tinf.mot_wt[idx] < -4.0 {
                    tinf.mot_wt[idx] = -4.0;
                }
            }
        }
        zreal /= sum;
        if zbg != 0.0 {
            tinf.no_mot = (zreal / zbg).ln();
        } else {
            tinf.no_mot = -4.0;
        }
        if tinf.no_mot > 4.0 {
            tinf.no_mot = 4.0;
        }
        if tinf.no_mot < -4.0 {
            tinf.no_mot = -4.0;
        }
        sum = 0.0;
        for x in treal {
            sum += x;
        }
        if sum == 0.0 {
            tinf.type_wt = [0.0; 3];
        } else {
            for j in 0..3 {
                treal[j] /= sum;
                if tbg[j] != 0.0 {
                    tinf.type_wt[j] = (treal[j] / tbg[j]).ln();
                } else {
                    tinf.type_wt[j] = -4.0;
                }
                if tinf.type_wt[j] > 4.0 {
                    tinf.type_wt[j] = 4.0;
                }
                if tinf.type_wt[j] < -4.0 {
                    tinf.type_wt[j] = -4.0;
                }
            }
        }
        if sum <= nn as f64 / 2000.0 {
            sthresh /= 2.0;
        }
    }
    finalize_ups_comp(tinf);
}

/// Step 3 of score_nodes for node i (all inputs already computed).
#[inline]
pub fn score_start_node(
    enc: &EncSeq,
    nod: &mut [Node],
    i: usize,
    tinf: &Training,
    closed: bool,
    is_meta: bool,
    pre: Option<(bool, f64)>,
) {
    let slen = enc.slen as i32;
    let nn = nod.len();
    if nod[i].ntype == STOP {
        return;
    }
    let mut edge_gene = 0.0f64;
    if nod[i].edge == 1 {
        edge_gene += 1.0;
    }
    {
        let n = &nod[i];
        let st = tables(tinf.trans_table);
        let not_stop = if n.strand == 1 {
            !st.stop[codon(&enc.seq, n.stop_val as usize)]
        } else {
            !st.stop[codon(&enc.rseq, (slen - 1 - n.stop_val) as usize)]
        };
        if not_stop {
            edge_gene += 1.0;
        }
    }
    if nod[i].edge == 1 {
        nod[i].tscore = EDGE_BONUS * tinf.st_wt / edge_gene;
        nod[i].uscore = 0.0;
        nod[i].rscore = 0.0;
    } else {
        nod[i].tscore = tinf.type_wt[nod[i].ntype as usize] * tinf.st_wt;
        let rbs1 = tinf.rbs_wt[nod[i].rbs[0] as usize];
        let rbs2 = tinf.rbs_wt[nod[i].rbs[1] as usize];
        let sd_score = dmax(rbs1, rbs2) * tinf.st_wt;
        if tinf.uses_sd == 1 {
            nod[i].rscore = sd_score;
        } else {
            nod[i].rscore = tinf.st_wt * nod[i].mot.score;
            if nod[i].rscore < sd_score && tinf.no_mot > -0.5 {
                nod[i].rscore = sd_score;
            }
        }
        if let Some((_, u)) = pre {
            nod[i].uscore = u;
        } else {
            let n = &mut nod[i];
            if n.strand == 1 {
                score_upstream_composition(&enc.seq, slen, n, tinf);
            } else {
                score_upstream_composition(&enc.rseq, slen, n, tinf);
            }
        }
        let (ndx, strand, sv) = (nod[i].ndx, nod[i].strand, nod[i].stop_val);
        if !closed && ndx <= 2 && strand == 1 {
            nod[i].uscore += EDGE_UPS * tinf.st_wt;
        } else if !closed && ndx >= slen - 3 && strand == -1 {
            nod[i].uscore += EDGE_UPS * tinf.st_wt;
        } else if let (Some((sib, _)), true) = (pre, (i < 500 && strand == 1) || ((i as i64) >= nn as i64 - 500 && strand == -1)) {
            if sib {
                nod[i].uscore += EDGE_UPS * tinf.st_wt;
            }
        } else if i < 500 && strand == 1 {
            let mut j = i as i64 - 1;
            while j >= 0 {
                let nj = &nod[j as usize];
                if nj.edge == 1 && sv == nj.stop_val {
                    nod[i].uscore += EDGE_UPS * tinf.st_wt;
                    break;
                }
                j -= 1;
            }
        } else if (i as i64) >= nn as i64 - 500 && strand == -1 {
            for j in i + 1..nn {
                if nod[j].edge == 1 && sv == nod[j].stop_val {
                    nod[i].uscore += EDGE_UPS * tinf.st_wt;
                    break;
                }
            }
        }
    }
    let n = &mut nod[i];
    if ((n.ndx <= 2 && n.strand == 1) || (n.ndx >= slen - 3 && n.strand == -1)) && n.edge == 0 && !closed {
        edge_gene += 1.0;
        n.edge = 1;
        n.tscore = 0.0;
        n.uscore = EDGE_BONUS * tinf.st_wt / edge_gene;
        n.rscore = 0.0;
    }
    if n.edge == 0 && edge_gene == 1.0 {
        n.uscore -= 0.5 * EDGE_BONUS * tinf.st_wt;
    }
    let alen = (n.ndx - n.stop_val).abs();
    if edge_gene == 0.0 && alen < 250 {
        let negf = 250.0 / (alen as f32) as f64;
        let posf = (alen as f32) as f64 / 250.0;
        if n.rscore < 0.0 {
            n.rscore *= negf;
        }
        if n.uscore < 0.0 {
            n.uscore *= negf;
        }
        if n.tscore < 0.0 {
            n.tscore *= negf;
        }
        if n.rscore > 0.0 {
            n.rscore *= posf;
        }
        if n.uscore > 0.0 {
            n.uscore *= posf;
        }
        if n.tscore > 0.0 {
            n.tscore *= posf;
        }
    }
    if is_meta && slen < 3000 && edge_gene == 0.0 && (n.cscore < 5.0 || alen < 120) {
        n.cscore -= META_PEN * dmax(0.0, (3000 - slen) as f64 / 2700.0);
    }
    n.sscore = n.tscore + n.rscore + n.uscore;
    if n.cscore < 0.0 {
        if edge_gene > 0.0 && n.edge == 0 {
            if !is_meta || slen > 1500 {
                n.sscore -= tinf.st_wt;
            } else {
                n.sscore -= 10.31 - 0.004 * slen as f64;
            }
        } else if is_meta && slen < 3000 && n.edge == 1 {
            let min_meta_len = (slen as f64).sqrt() * 5.0;
            if alen as f64 >= min_meta_len {
                if n.cscore >= 0.0 {
                    n.cscore = -1.0;
                }
                n.sscore = 0.0;
                n.uscore = 0.0;
            }
        } else {
            n.sscore -= 0.5;
        }
    } else if n.cscore < 5.0 && is_meta && alen < 120 && n.sscore < 0.0 {
        n.sscore -= tinf.st_wt;
    }
}

/// score_nodes port.
pub fn score_nodes(
    enc: &EncSeq,
    nod: &mut [Node],
    tinf: &Training,
    lf: &LenFactor,
    closed: bool,
    is_meta: bool,
) {
    calc_orf_gc(enc, nod);
    raw_coding_score(enc, nod, tinf, lf);
    if tinf.uses_sd == 1 {
        rbs_score(enc, nod, tinf);
    } else {
        for n in nod.iter_mut() {
            if n.ntype == STOP || n.edge == 1 {
                continue;
            }
            find_best_upstream_motif(tinf, enc, n, 2);
        }
    }
    for i in 0..nod.len() {
        score_start_node(enc, nod, i, tinf, closed, is_meta, None);
    }
}
