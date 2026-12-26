//! Compact (struct-of-arrays) per-model node scoring for metagenomic mode.
//!
//! `score_nodes` for one model, rewritten over the model-independent data of a
//! `Group` (see pipeline.rs) and small per-node arrays instead of the 176-byte
//! upstream node records. Every floating-point expression is evaluated in the
//! same order as upstream (see node.rs, the literal port), so results are
//! bit-identical; the CUDA backend (cuda/prodigal_cuda.cu) mirrors this file.

use crate::node::*;
use crate::training::Training;

/// Per-node model-independent facts.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct Lite {
    pub ndx: i32,
    pub stop_val: i32,
    /// bit0 fwd strand, bit1 stop node, bit2 edge (fresh), bit3 stop codon at
    /// stop_val is *not* a stop in this table, bit4/5 edge sibling (fresh /
    /// converted), bit6 boundary start (becomes edge when converted / scored)
    pub flags: u8,
    /// start codon type (ATG/GTG/TTG = 0/1/2)
    pub ntype: u8,
    pub _pad: [u8; 2],
}

pub const F_FWD: u8 = 1;
pub const F_STOP: u8 = 2;
pub const F_EDGE: u8 = 4;
pub const F_NOTSTOP: u8 = 8;
pub const F_SIB0: u8 = 16;
pub const F_SIB1: u8 = 32;
pub const F_BOUND: u8 = 64;

/// Per-model node scores (outputs of score_nodes that later stages read).
#[derive(Default)]
pub struct Scores {
    pub cscore: Vec<f64>,
    pub sscore: Vec<f64>,
    pub rscore: Vec<f64>,
    pub uscore: Vec<f64>,
    pub tscore: Vec<f64>,
    pub rbs: Vec<[i32; 2]>,
    pub mot: Vec<Motif>,
    pub edge: Vec<u8>,
}

impl Scores {
    pub fn resize(&mut self, nn: usize) {
        self.cscore.clear();
        self.cscore.resize(nn, 0.0);
        for v in [&mut self.sscore, &mut self.rscore, &mut self.uscore, &mut self.tscore] {
            v.clear();
            v.resize(nn, 0.0);
        }
        self.rbs.clear();
        self.rbs.resize(nn, [0, 0]);
        self.mot.clear();
        self.mot.resize(nn, Motif::default());
        self.edge.clear();
        self.edge.resize(nn, 0);
    }

    /// Copy into nodes that were cloned from the group and reset.
    pub fn apply(&self, nodes: &mut [Node]) {
        for (k, n) in nodes.iter_mut().enumerate() {
            n.cscore = self.cscore[k];
            n.sscore = self.sscore[k];
            n.rscore = self.rscore[k];
            n.uscore = self.uscore[k];
            n.tscore = self.tscore[k];
            n.rbs = self.rbs[k];
            n.mot = self.mot[k];
            n.edge = self.edge[k] as i32;
        }
    }
}

/// gsize of finish_coding_score for a node: ((|sv-ndx|+3) as f32) / 3.
#[inline(always)]
pub fn gsize_of(l: &Lite) -> f64 {
    ((((l.stop_val - l.ndx).abs() as f64) + 3.0) as f32 as f64) / 3.0
}

/// Per-frame node orders for passes 2/3 of raw_coding_score.
pub struct FrameLists {
    /// fwd non-... all fwd nodes of frame f in ascending order
    pub fwd: [Vec<u32>; 3],
    /// all rev nodes of frame f in descending order
    pub rev: [Vec<u32>; 3],
}

impl FrameLists {
    pub fn new(lite: &[Lite]) -> FrameLists {
        let mut fwd: [Vec<u32>; 3] = Default::default();
        let mut rev: [Vec<u32>; 3] = Default::default();
        for (i, l) in lite.iter().enumerate() {
            let f = (l.ndx % 3) as usize;
            if l.flags & F_FWD != 0 {
                fwd[f].push(i as u32);
            }
        }
        for (i, l) in lite.iter().enumerate().rev() {
            let f = (l.ndx % 3) as usize;
            if l.flags & F_FWD == 0 {
                rev[f].push(i as u32);
            }
        }
        FrameLists { fwd, rev }
    }
}

/// Passes 2 and 3 of raw_coding_score. Frames never interact, and within a
/// frame upstream's four passes form one chain (the running max is not reset
/// between pass 2 rev, pass 3 fwd and pass 3 rev).
pub fn finish_coding_lite(lite: &[Lite], fl: &FrameLists, cs: &mut [f64], lf: &LenFactor) {
    for f in 0..3 {
        let mut score = -10000.0f64;
        for &i in &fl.fwd[f] {
            let i = i as usize;
            if lite[i].flags & F_STOP != 0 {
                score = -10000.0;
            } else if cs[i] > score {
                score = cs[i];
            } else {
                cs[i] -= score - cs[i];
            }
        }
        score = -10000.0;
        for &i in &fl.rev[f] {
            let i = i as usize;
            if lite[i].flags & F_STOP != 0 {
                score = -10000.0;
            } else if cs[i] > score {
                score = cs[i];
            } else {
                cs[i] -= score - cs[i];
            }
        }
        for list in [&fl.fwd[f], &fl.rev[f]] {
            for &i in list.iter() {
                let i = i as usize;
                if lite[i].flags & F_STOP != 0 {
                    score = -10000.0;
                    continue;
                }
                let mut lfac = lf.lfac(gsize_of(&lite[i]));
                if lfac > score {
                    score = lfac;
                } else {
                    lfac -= dmax(dmin(score - lfac, lfac), 0.0);
                }
                if lfac > 3.0 && cs[i] < 0.5 * lfac {
                    cs[i] = 0.5 * lfac;
                }
                cs[i] += lfac;
            }
        }
    }
}

/// Step 3 of score_nodes (score_start_node) on compact data. `ups` is the
/// upstream-composition score, `rbs`/`mot` already set for non-edge starts.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn start_node_lite(
    l: &Lite,
    conv: bool,
    tinf: &Training,
    closed: bool,
    slen: i32,
    ups: f64,
    rbs: [i32; 2],
    mot_score: f64,
    cscore: &mut f64,
    out: (&mut f64, &mut f64, &mut f64, &mut f64, &mut u8),
) {
    let (sscore, rscore, uscore, tscore, edge_out) = out;
    let fwd = l.flags & F_FWD != 0;
    let bound = l.flags & F_BOUND != 0;
    let mut edge = (l.flags & F_EDGE != 0) || (conv && bound && !closed);
    *edge_out = edge as u8;
    if l.flags & F_STOP != 0 {
        return;
    }
    let (ndx, sv) = (l.ndx, l.stop_val);
    let st_wt = tinf.st_wt;
    let mut edge_gene = 0.0f64;
    if edge {
        edge_gene += 1.0;
    }
    if l.flags & F_NOTSTOP != 0 {
        edge_gene += 1.0;
    }
    let (mut ts, mut rs, mut us);
    if edge {
        ts = EDGE_BONUS * st_wt / edge_gene;
        us = 0.0;
        rs = 0.0;
    } else {
        ts = tinf.type_wt[l.ntype as usize] * st_wt;
        let rbs1 = tinf.rbs_wt[rbs[0] as usize];
        let rbs2 = tinf.rbs_wt[rbs[1] as usize];
        let sd_score = dmax(rbs1, rbs2) * st_wt;
        if tinf.uses_sd == 1 {
            rs = sd_score;
        } else {
            rs = st_wt * mot_score;
            if rs < sd_score && tinf.no_mot > -0.5 {
                rs = sd_score;
            }
        }
        us = ups;
        let sib = l.flags & (if conv { F_SIB1 } else { F_SIB0 }) != 0;
        if !closed && ndx <= 2 && fwd {
            us += EDGE_UPS * st_wt;
        } else if !closed && ndx >= slen - 3 && !fwd {
            us += EDGE_UPS * st_wt;
        } else if sib {
            // sib is only ever set for the i<500 fwd / i>=nn-500 rev scans
            us += EDGE_UPS * st_wt;
        }
    }
    if ((ndx <= 2 && fwd) || (ndx >= slen - 3 && !fwd)) && !edge && !closed {
        edge_gene += 1.0;
        edge = true;
        ts = 0.0;
        us = EDGE_BONUS * st_wt / edge_gene;
        rs = 0.0;
    }
    if !edge && edge_gene == 1.0 {
        us -= 0.5 * EDGE_BONUS * st_wt;
    }
    let alen = (ndx - sv).abs();
    if edge_gene == 0.0 && alen < 250 {
        let negf = 250.0 / (alen as f32) as f64;
        let posf = (alen as f32) as f64 / 250.0;
        if rs < 0.0 {
            rs *= negf;
        }
        if us < 0.0 {
            us *= negf;
        }
        if ts < 0.0 {
            ts *= negf;
        }
        if rs > 0.0 {
            rs *= posf;
        }
        if us > 0.0 {
            us *= posf;
        }
        if ts > 0.0 {
            ts *= posf;
        }
    }
    let mut cs = *cscore;
    if slen < 3000 && edge_gene == 0.0 && (cs < 5.0 || alen < 120) {
        cs -= META_PEN * dmax(0.0, (3000 - slen) as f64 / 2700.0);
    }
    let mut ss = ts + rs + us;
    if cs < 0.0 {
        if edge_gene > 0.0 && !edge {
            if slen > 1500 {
                ss -= st_wt;
            } else {
                ss -= 10.31 - 0.004 * slen as f64;
            }
        } else if slen < 3000 && edge {
            let min_meta_len = (slen as f64).sqrt() * 5.0;
            if alen as f64 >= min_meta_len {
                if cs >= 0.0 {
                    cs = -1.0;
                }
                ss = 0.0;
                us = 0.0;
            }
        } else {
            ss -= 0.5;
        }
    } else if cs < 5.0 && alen < 120 && ss < 0.0 {
        ss -= st_wt;
    }
    *cscore = cs;
    *sscore = ss;
    *rscore = rs;
    *uscore = us;
    *tscore = ts;
    *edge_out = edge as u8;
}

