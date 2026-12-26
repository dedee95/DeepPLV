//! Fast, result-identical gene-calling DP.
//!
//! Upstream updates node i from each predecessor j in increasing order with
//! `if (v_j >= score_i) take j`, starting from score_i = 0. The final state is
//! therefore the maximum v_j (if >= 0) attained at the *largest* j - an
//! order-independent argmax. This lets us:
//!   * visit only predecessor kinds that can form a valid connection
//!     (per-kind candidate lists instead of every node in the window);
//!   * evaluate the dominant intergenic connections (3'fwd->5'fwd,
//!     5'rev->5'fwd, 5'rev->3'rev and far 3'fwd->3'rev) from compact
//!     struct-of-arrays with a precomputed distance table, using the very
//!     same floating-point expressions as upstream;
//!   * fall back to the literal connection logic for all remaining cases.
//! `dprog_ref` (the literal port) is kept and cross-checked in tests.

use crate::dprog::{dprog_finish, window_start, MAX_OPP_OVLP};
use crate::node::*;
use crate::sequence::STOP;
use crate::training::Training;

const FS: u8 = 0; // 5' fwd (start, strand 1)
const FT: u8 = 1; // 3' fwd (stop, strand 1)
const RS: u8 = 2; // 5' rev (start, strand -1)
const RT: u8 = 3; // 3' rev (stop, strand -1)

#[inline(always)]
fn kind_of(n: &Node) -> u8 {
    match (n.strand == 1, n.ntype == STOP) {
        (true, false) => FS,
        (true, true) => FT,
        (false, false) => RS,
        (false, true) => RT,
    }
}

#[inline(always)]
fn bias_score(t: &Training, n: &Node) -> f64 {
    t.bias[0] * n.gc_score[0] + t.bias[1] * n.gc_score[1] + t.bias[2] * n.gc_score[2]
}

/// Literal score_connection logic without mutation: returns the candidate
/// value n1.score + score and maxfr, or None for an invalid connection.
#[inline]
pub fn conn(nod: &[Node], p1: usize, p2: usize, tinf: &Training, flag: i32) -> Option<(f64, i32)> {
    let n1 = &nod[p1];
    let n2 = &nod[p2];
    let mut left = n1.ndx;
    let mut right = n2.ndx;
    let mut ovlp: i32 = 0;
    let mut maxfr: i32 = -1;
    let mut score = 0.0f64;
    let mut scr_mod = 0.0f64;
    let st = tinf.st_wt;

    if n1.ntype != STOP && n2.ntype != STOP && n1.strand == n2.strand {
        return None;
    } else if n1.strand == 1 && n1.ntype != STOP && n2.strand == -1 {
        return None;
    } else if n1.strand == -1 && n1.ntype == STOP && n2.strand == 1 {
        return None;
    } else if n1.strand == -1 && n1.ntype != STOP && n2.strand == 1 && n2.ntype == STOP {
        return None;
    }
    if n1.traceb == -1 && n1.strand == 1 && n1.ntype == STOP {
        return None;
    }
    if n1.traceb == -1 && n1.strand == -1 && n1.ntype != STOP {
        return None;
    } else if n1.strand == n2.strand && n1.strand == 1 && n1.ntype != STOP && n2.ntype == STOP {
        if n2.stop_val >= n1.ndx {
            return None;
        }
        if n1.ndx % 3 != n2.ndx % 3 {
            return None;
        }
        right += 2;
        if flag == 0 {
            scr_mod = bias_score(tinf, n1);
        } else if flag == 1 {
            score = n1.cscore + n1.sscore;
        }
    } else if n1.strand == n2.strand && n1.strand == -1 && n1.ntype == STOP && n2.ntype != STOP {
        if n1.stop_val <= n2.ndx {
            return None;
        }
        if n1.ndx % 3 != n2.ndx % 3 {
            return None;
        }
        left -= 2;
        if flag == 0 {
            scr_mod = bias_score(tinf, n2);
        } else if flag == 1 {
            score = n2.cscore + n2.sscore;
        }
    } else if n1.strand == 1 && n1.ntype == STOP && n2.strand == 1 && n2.ntype != STOP {
        left += 2;
        if left >= right {
            return None;
        }
        if flag == 1 {
            score = intergenic_mod(n1, n2, st);
        }
    } else if n1.strand == 1 && n1.ntype == STOP && n2.strand == -1 && n2.ntype == STOP {
        left += 2;
        right -= 2;
        if left >= right {
            return None;
        }
        maxfr = -1;
        let mut maxval = 0.0f64;
        for i in 0..3 {
            if n2.star_ptr[i] == -1 {
                continue;
            }
            let n3 = &nod[n2.star_ptr[i] as usize];
            ovlp = left - n3.stop_val + 3;
            if ovlp <= 0 || ovlp >= MAX_OPP_OVLP {
                continue;
            }
            if ovlp >= n3.ndx - left {
                continue;
            }
            if n1.traceb == -1 {
                continue;
            }
            if ovlp >= n3.stop_val - nod[n1.traceb as usize].ndx - 2 {
                continue;
            }
            if (flag == 1 && n3.cscore + n3.sscore + intergenic_mod(n3, n2, st) > maxval)
                || (flag == 0 && bias_score(tinf, n3) > maxval)
            {
                maxfr = i as i32;
                maxval = n3.cscore + n3.sscore + intergenic_mod(n3, n2, st);
            }
        }
        if maxfr != -1 {
            let n3 = &nod[n2.star_ptr[maxfr as usize] as usize];
            if flag == 0 {
                scr_mod = bias_score(tinf, n3);
            } else if flag == 1 {
                score = n3.cscore + n3.sscore + intergenic_mod(n3, n2, st);
            }
        } else if flag == 1 {
            score = intergenic_mod(n1, n2, st);
        }
    } else if n1.strand == -1 && n1.ntype != STOP && n2.strand == -1 && n2.ntype == STOP {
        right -= 2;
        if left >= right {
            return None;
        }
        if flag == 1 {
            score = intergenic_mod(n1, n2, st);
        }
    } else if n1.strand == -1 && n1.ntype != STOP && n2.strand == 1 && n2.ntype != STOP {
        if left >= right {
            return None;
        }
        if flag == 1 {
            score = intergenic_mod(n1, n2, st);
        }
    } else if n1.strand == 1 && n2.strand == 1 && n1.ntype == STOP && n2.ntype == STOP {
        if n2.stop_val >= n1.ndx {
            return None;
        }
        if n1.star_ptr[(n2.ndx % 3) as usize] == -1 {
            return None;
        }
        let n3 = &nod[n1.star_ptr[(n2.ndx % 3) as usize] as usize];
        left = n3.ndx;
        right += 2;
        if flag == 0 {
            scr_mod = bias_score(tinf, n3);
        } else if flag == 1 {
            score = n3.cscore + n3.sscore + intergenic_mod(n1, n3, st);
        }
    } else if n1.strand == -1 && n1.ntype == STOP && n2.strand == -1 && n2.ntype == STOP {
        if n1.stop_val <= n2.ndx {
            return None;
        }
        if n2.star_ptr[(n1.ndx % 3) as usize] == -1 {
            return None;
        }
        let n3 = &nod[n2.star_ptr[(n1.ndx % 3) as usize] as usize];
        left -= 2;
        right = n3.ndx;
        if flag == 0 {
            scr_mod = bias_score(tinf, n3);
        } else if flag == 1 {
            score = n3.cscore + n3.sscore + intergenic_mod(n3, n2, st);
        }
    } else if n1.strand == 1 && n1.ntype == STOP && n2.strand == -1 && n2.ntype != STOP {
        if n2.stop_val - 2 >= n1.ndx + 2 {
            return None;
        }
        ovlp = (n1.ndx + 2) - (n2.stop_val - 2) + 1;
        if ovlp >= MAX_OPP_OVLP {
            return None;
        }
        if (n1.ndx + 2 - n2.stop_val - 2 + 1) >= (n2.ndx - n1.ndx + 3 + 1) {
            return None;
        }
        let bnd = if n1.traceb == -1 { 0 } else { nod[n1.traceb as usize].ndx };
        if (n1.ndx + 2 - n2.stop_val - 2 + 1) >= (n2.stop_val - 3 - bnd + 1) {
            return None;
        }
        left = n2.stop_val - 2;
        if flag == 0 {
            scr_mod = bias_score(tinf, n2);
        } else if flag == 1 {
            score = n2.cscore + n2.sscore - 0.15 * st;
        }
    }
    if flag == 0 {
        score = ((right - left + 1 - (ovlp * 2)) as f64) * scr_mod;
    }
    Some((n1.score + score, maxfr))
}

/// intergenic_mod for same-strand, non-adjacent, non-overlapping pairs
/// (3'fwd->5'fwd with left<right, 5'rev->3'rev): depends only on distance.
#[inline]
fn dist_table(st: f64, flag: i32) -> ([f64; 181], f64) {
    let mut t = [0.0f64; 181];
    if flag != 1 {
        return (t, 0.0);
    }
    for (d, slot) in t.iter_mut().enumerate() {
        let dist = d as i32;
        let mut rval = 0.0f64;
        if dist > 3 * OPER_DIST {
            rval -= 0.15 * st;
        } else if dist <= OPER_DIST || (dist as f64) < 0.25 * OPER_DIST as f64 {
            rval += (2.0 - (dist as f64) / OPER_DIST as f64) * 0.15 * st;
        }
        *slot = rval;
    }
    let mut far = 0.0f64;
    far -= 0.15 * st;
    (t, far)
}

/// Best-candidate accumulator implementing upstream's sequential `>=` rule.
#[derive(Clone, Copy)]
struct Best {
    v: f64,
    j: i64,
    mf: i32,
}

impl Best {
    #[inline(always)]
    fn offer(&mut self, v: f64, j: usize, mf: i32) {
        let j = j as i64;
        if v > self.v || (v == self.v && j > self.j) {
            self.v = v;
            self.j = j;
            self.mf = mf;
        }
    }
}

#[inline]
fn range_in(list: &[u32], lo: usize, hi: usize) -> (usize, usize) {
    let a = list.partition_point(|&x| (x as usize) < lo);
    let b = list.partition_point(|&x| (x as usize) < hi);
    (a, b)
}

/// Sliding-window argmax of fl(s_j + c) with "largest j wins ties".
/// Elements are inserted in increasing j; an element dominated by a later one
/// with s >= its s can never be the answer and is dropped.
struct MaxDeque {
    buf: Vec<(f64, u32)>,
    head: usize,
}

impl MaxDeque {
    fn new() -> Self {
        MaxDeque { buf: Vec::new(), head: 0 }
    }
    #[inline(always)]
    fn clear(&mut self) {
        self.buf.clear();
        self.head = 0;
    }
    #[inline(always)]
    fn push(&mut self, s: f64, j: u32) {
        if s.is_nan() {
            return;
        }
        while self.buf.len() > self.head && self.buf[self.buf.len() - 1].0 <= s {
            self.buf.pop();
        }
        self.buf.push((s, j));
    }
    #[inline(always)]
    fn evict(&mut self, min: usize) {
        while self.head < self.buf.len() && (self.buf[self.head].1 as usize) < min {
            self.head += 1;
        }
        if self.head > 4096 && self.head * 2 > self.buf.len() {
            self.buf.drain(..self.head);
            self.head = 0;
        }
    }
    /// Returns (v, j, position-in-walk-chain-end) of the best fl(s+c).
    #[inline(always)]
    fn query(&self, c: f64) -> Option<(f64, u32)> {
        if self.head >= self.buf.len() {
            return None;
        }
        let v = self.buf[self.head].0 + c;
        let mut k = self.head;
        while k + 1 < self.buf.len() && self.buf[k + 1].0 + c == v {
            k += 1;
        }
        Some((v, self.buf[k].1))
    }
}

/// Model-independent DP structure of a node list: node kinds, per-kind
/// candidate lists and, for every node, the index ranges of the predecessor
/// lists it must examine. Depends only on ndx/stop_val/strand/type, so one
/// plan serves every model evaluated on the same nodes.
pub struct DpPlan {
    kind: Vec<u8>,
    pos_in_list: Vec<u32>,
    min: Vec<u32>,
    ft: Vec<u32>,
    rs: Vec<u32>,
    rt: Vec<u32>,
    fs3: [Vec<u32>; 3],
    rt3: [Vec<u32>; 3],
    ft_ndx: Vec<i32>,
    rs_ndx: Vec<i32>,
    rt_sv: Vec<i32>,
    /// per node: up to three (lo, hi) ranges into kind-specific lists
    r: Vec<[(u32, u32); 3]>,
}

impl DpPlan {
    pub fn new(nod: &[Node]) -> DpPlan {
        let nn = nod.len();
        let mut kind = vec![0u8; nn];
        let mut lists: [Vec<u32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut fs3: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut rt3: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for i in 0..nn {
            let k = kind_of(&nod[i]);
            kind[i] = k;
            lists[k as usize].push(i as u32);
            let f = (nod[i].ndx % 3) as usize;
            if k == FS {
                fs3[f].push(i as u32);
            } else if k == RT {
                rt3[f].push(i as u32);
            }
        }
        let mut pos_in_list = vec![0u32; nn];
        for l in lists.iter() {
            for (p, &j) in l.iter().enumerate() {
                pos_in_list[j as usize] = p as u32;
            }
        }
        let [_, ft, rs, rt] = lists;
        let ft_ndx: Vec<i32> = ft.iter().map(|&j| nod[j as usize].ndx).collect();
        let rs_ndx: Vec<i32> = rs.iter().map(|&j| nod[j as usize].ndx).collect();
        let rt_sv: Vec<i32> = rt.iter().map(|&j| nod[j as usize].stop_val).collect();
        let ndx_all: Vec<i32> = nod.iter().map(|n| n.ndx).collect();
        let mut min = vec![0u32; nn];
        let mut r = vec![[(0u32, 0u32); 3]; nn];
        let rng = |l: &[u32], lo: usize, hi: usize| -> (u32, u32) {
            let (a, b) = range_in(l, lo, hi);
            (a as u32, b as u32)
        };
        for i in 0..nn {
            let m = window_start(nod, i);
            min[i] = m as u32;
            let ndx_i = nod[i].ndx;
            let f = (ndx_i % 3) as usize;
            r[i] = match kind[i] {
                FS => [rng(&ft, m, i), (0, 0), (0, 0)],
                RT => [rng(&ft, m, i), rng(&rs, m, i), rng(&rt, m, i)],
                FT => {
                    let lb = ndx_all[..i].partition_point(|&x| x < nod[i].stop_val - 3);
                    let lo = m.max(lb);
                    [rng(&fs3[f], lo, i), rng(&ft, lo, i), (0, 0)]
                }
                _ => {
                    // RS <- same-frame RT, or FT with sv-3 <= ndx < sv+195
                    // (score_connection rejects every other FT; see conn)
                    let sv = nod[i].stop_val;
                    let lb = ndx_all[..i].partition_point(|&x| x < sv - 3);
                    let lo = m.max(lb);
                    let (a, b) = range_in(&ft, lo, i);
                    let a2 = a + ft_ndx[a..b].partition_point(|&x| x < sv - 3);
                    let b2 = a + ft_ndx[a..b].partition_point(|&x| x < sv + MAX_OPP_OVLP - 5);
                    [rng(&rt3[f], lo, i), (a2 as u32, b2.max(a2) as u32), (0, 0)]
                }
            };
        }
        DpPlan { kind, pos_in_list, min, ft, rs, rt, fs3, rt3, ft_ndx, rs_ndx, rt_sv, r }
    }
}

impl DpPlan {
    /// Append in the flat GPU layout (see cuda/prodigal_cuda.cu PfBatch):
    /// per node kind/min/ranges/position; 9 lists (ft, rs, rt, fs3[3],
    /// rt3[3]) with per-element values (ft/rs ndx, rt stop_val).
    #[allow(clippy::too_many_arguments)]
    pub fn export(
        &self,
        kind: &mut Vec<u8>,
        min: &mut Vec<u32>,
        r: &mut Vec<u32>,
        pos: &mut Vec<u32>,
        loff: &mut Vec<u64>,
        list: &mut Vec<u32>,
        lval: &mut Vec<i32>,
    ) {
        kind.extend_from_slice(&self.kind);
        min.extend_from_slice(&self.min);
        for rr in &self.r {
            for &(a, b) in rr {
                r.push(a);
                r.push(b);
            }
        }
        pos.extend_from_slice(&self.pos_in_list);
        let lists: [(&Vec<u32>, Option<&Vec<i32>>); 9] = [
            (&self.ft, Some(&self.ft_ndx)),
            (&self.rs, Some(&self.rs_ndx)),
            (&self.rt, Some(&self.rt_sv)),
            (&self.fs3[0], None),
            (&self.fs3[1], None),
            (&self.fs3[2], None),
            (&self.rt3[0], None),
            (&self.rt3[1], None),
            (&self.rt3[2], None),
        ];
        for (l, v) in lists {
            list.extend_from_slice(l);
            match v {
                Some(v) => lval.extend_from_slice(v),
                None => lval.resize(lval.len() + l.len(), 0),
            }
            loff.push(list.len() as u64);
        }
    }

    /// |ft| + |rs| (per-pair list scratch of the GPU DP).
    pub fn list_scratch(&self) -> usize {
        self.ft.len() + self.rs.len()
    }
}

/// Reusable heap scratch for `dprog_with_scratch` and `dprog_lite_score`.
pub struct DpScratch {
    ft_sc: Vec<f64>,
    rs_sc: Vec<f64>,
    cs_ss: Vec<f64>,
    d_fs_ft: MaxDeque,
    d_fs_rs: MaxDeque,
    d_rt_rs: MaxDeque,
    d_rt_ft: MaxDeque,
    pub star_ptr: Vec<[i32; 3]>,
    pub score: Vec<f64>,
    pub traceb: Vec<i32>,
}

impl Default for DpScratch {
    fn default() -> Self {
        DpScratch {
            ft_sc: Vec::new(),
            rs_sc: Vec::new(),
            cs_ss: Vec::new(),
            d_fs_ft: MaxDeque::new(),
            d_fs_rs: MaxDeque::new(),
            d_rt_rs: MaxDeque::new(),
            d_rt_ft: MaxDeque::new(),
            star_ptr: Vec::new(),
            score: Vec::new(),
            traceb: Vec::new(),
        }
    }
}

pub fn dprog(nod: &mut [Node], tinf: &Training, flag: i32) -> i32 {
    let plan = DpPlan::new(nod);
    let mut sc = DpScratch::default();
    dprog_with_scratch(nod, tinf, flag, &plan, &mut sc)
}

pub fn dprog_with(nod: &mut [Node], tinf: &Training, flag: i32, plan: &DpPlan) -> i32 {
    let mut sc = DpScratch::default();
    dprog_with_scratch(nod, tinf, flag, plan, &mut sc)
}

#[inline]
fn check_deque() -> bool {
    static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var_os("PF_CHECK_DEQUE").is_some())
}

pub fn dprog_with_scratch(nod: &mut [Node], tinf: &Training, flag: i32, plan: &DpPlan, sc: &mut DpScratch) -> i32 {
    let nn = nod.len();
    if nn == 0 {
        return -1;
    }
    for n in nod.iter_mut() {
        n.score = 0.0;
        n.traceb = -1;
        n.tracef = -1;
    }
    let st = tinf.st_wt;
    let (tab, far) = dist_table(st, flag);
    let kind = &plan.kind;
    let (ft, rs, rt) = (&plan.ft, &plan.rs, &plan.rt);
    let (ft_ndx, rs_ndx, rt_sv) = (&plan.ft_ndx, &plan.rs_ndx, &plan.rt_sv);
    let pos_in_list = &plan.pos_in_list;
    // score of finalized node, -inf when it cannot be a predecessor (traceb==-1)
    sc.ft_sc.clear();
    sc.ft_sc.resize(ft.len(), f64::NEG_INFINITY);
    sc.rs_sc.clear();
    sc.rs_sc.resize(rs.len(), f64::NEG_INFINITY);
    // deques: FS<-FT far, FS<-RS all, RT<-RS far, RT<-FT (constant part)
    sc.d_fs_ft.clear();
    sc.d_fs_rs.clear();
    sc.d_rt_rs.clear();
    sc.d_rt_ft.clear();
    let ft_sc = &mut sc.ft_sc;
    let rs_sc = &mut sc.rs_sc;
    let d_fs_ft = &mut sc.d_fs_ft;
    let d_fs_rs = &mut sc.d_fs_rs;
    let d_rt_rs = &mut sc.d_rt_rs;
    let d_rt_ft = &mut sc.d_rt_ft;
    let (mut p_fs_ft, mut p_fs_rs, mut p_rt_rs, mut p_rt_ft) = (0usize, 0usize, 0usize, 0usize);
    let check = check_deque();

    for i in 0..nn {
        let min = plan.min[i] as usize;
        let rr = plan.r[i];
        let mut best = Best { v: 0.0, j: -1, mf: nod[i].ov_mark };
        let ki = kind[i];
        let ndx_i = nod[i].ndx;
        match ki {
            FS => {
                // far 3'fwd (d > 180): v = s + far ; near: v = s + T[d]
                while p_fs_ft < ft.len() && (ft[p_fs_ft] as usize) < i && ft_ndx[p_fs_ft] < ndx_i - 180 {
                    if ft_sc[p_fs_ft] > f64::NEG_INFINITY {
                        d_fs_ft.push(ft_sc[p_fs_ft], ft[p_fs_ft]);
                    }
                    p_fs_ft += 1;
                }
                d_fs_ft.evict(min);
                if let Some((v, j)) = d_fs_ft.query(far) {
                    best.offer(v, j as usize, -1);
                }
                let (a, b) = (rr[0].0 as usize, rr[0].1 as usize);
                let a = a.max(p_fs_ft);
                for p in a..b {
                    let nj = ft_ndx[p];
                    if nj + 2 >= ndx_i {
                        continue;
                    }
                    let s = ft_sc[p];
                    if s == f64::NEG_INFINITY {
                        continue;
                    }
                    let d = (ndx_i - nj) as usize;
                    let sc = if d > 180 { far } else { tab[d] };
                    best.offer(s + sc, ft[p] as usize, -1);
                }
                // 5'rev -> 5'fwd: v = s + far for every finalized rev start
                while p_fs_rs < rs.len() && (rs[p_fs_rs] as usize) < i {
                    if rs_sc[p_fs_rs] > f64::NEG_INFINITY && rs_ndx[p_fs_rs] < ndx_i {
                        d_fs_rs.push(rs_sc[p_fs_rs], rs[p_fs_rs]);
                    }
                    p_fs_rs += 1;
                }
                d_fs_rs.evict(min);
                if let Some((v, j)) = d_fs_rs.query(far) {
                    best.offer(v, j as usize, -1);
                }
            }
            RT => {
                let star_ptr = nod[i].star_ptr;
                let mut svs = [i32::MIN; 3];
                for k in 0..3 {
                    if star_ptr[k] != -1 {
                        svs[k] = nod[star_ptr[k] as usize].stop_val;
                    }
                }
                let right = ndx_i - 2;
                let is_near = |nj: i32| -> bool {
                    let left = nj + 2;
                    svs.iter().any(|&sv| sv != i32::MIN && {
                        let ov = left - sv + 3;
                        ov > 0 && ov < MAX_OPP_OVLP
                    })
                };
                // 3'fwd -> 3'rev, constant part via deque, near-star via literal logic
                while p_rt_ft < ft.len() && (ft[p_rt_ft] as usize) < i && ft_ndx[p_rt_ft] + 2 < right {
                    if ft_sc[p_rt_ft] > f64::NEG_INFINITY {
                        d_rt_ft.push(ft_sc[p_rt_ft], ft[p_rt_ft]);
                    }
                    p_rt_ft += 1;
                }
                d_rt_ft.evict(min);
                let mut fallback = false;
                if let Some((v, j)) = d_rt_ft.query(far) {
                    if is_near(nod[j as usize].ndx) {
                        fallback = true;
                    } else {
                        best.offer(v, j as usize, -1);
                    }
                }
                let (a, b) = (rr[0].0 as usize, rr[0].1 as usize);
                if fallback {
                    for p in a..b {
                        let s = ft_sc[p];
                        if s == f64::NEG_INFINITY {
                            continue;
                        }
                        let nj = ft_ndx[p];
                        if nj + 2 >= right {
                            continue;
                        }
                        let j = ft[p] as usize;
                        if is_near(nj) {
                            if let Some((v, mf)) = conn(nod, j, i, tinf, flag) {
                                best.offer(v, j, mf);
                            }
                        } else {
                            best.offer(s + far, j, -1);
                        }
                    }
                } else {
                    for &sv in svs.iter() {
                        if sv == i32::MIN {
                            continue;
                        }
                        // near-star window: sv-5 < nj < sv+195
                        let lo_ndx = sv - 4;
                        let hi_ndx = sv + 195;
                        let pa = a + ft_ndx[a..b].partition_point(|&x| x < lo_ndx);
                        let pb = a + ft_ndx[a..b].partition_point(|&x| x < hi_ndx);
                        for p in pa..pb {
                            let nj = ft_ndx[p];
                            if nj + 2 >= right || ft_sc[p] == f64::NEG_INFINITY {
                                continue;
                            }
                            // evaluate each near node once even if star windows overlap
                            let first_sv = svs.iter().position(|&s2| s2 != i32::MIN && {
                                let ov = nj + 2 - s2 + 3;
                                ov > 0 && ov < MAX_OPP_OVLP
                            });
                            if svs[first_sv.unwrap()] != sv {
                                continue;
                            }
                            let j = ft[p] as usize;
                            if let Some((v, mf)) = conn(nod, j, i, tinf, flag) {
                                best.offer(v, j, mf);
                            }
                        }
                    }
                }
                // 5'rev -> 3'rev: far part via deque, near (d<=180) by table
                while p_rt_rs < rs.len() && (rs[p_rt_rs] as usize) < i && rs_ndx[p_rt_rs] < ndx_i - 180 {
                    if rs_sc[p_rt_rs] > f64::NEG_INFINITY {
                        d_rt_rs.push(rs_sc[p_rt_rs], rs[p_rt_rs]);
                    }
                    p_rt_rs += 1;
                }
                d_rt_rs.evict(min);
                if let Some((v, j)) = d_rt_rs.query(far) {
                    best.offer(v, j as usize, -1);
                }
                let (a, b) = (rr[1].0 as usize, rr[1].1 as usize);
                let a = a.max(p_rt_rs);
                for p in a..b {
                    let nj = rs_ndx[p];
                    if nj >= right {
                        continue;
                    }
                    let s = rs_sc[p];
                    if s == f64::NEG_INFINITY {
                        continue;
                    }
                    let d = (ndx_i - nj) as usize;
                    let sc = if d > 180 { far } else { tab[d] };
                    best.offer(s + sc, rs[p] as usize, -1);
                }
                // 3'rev -> 3'rev operons
                let (a, b) = range_in(rt, min, i);
                for p in a..b {
                    if rt_sv[p] <= ndx_i {
                        continue;
                    }
                    let j = rt[p] as usize;
                    if let Some((v, mf)) = conn(nod, j, i, tinf, flag) {
                        best.offer(v, j, mf);
                    }
                }
            }
            _ => {
                // FT <- same-frame FS (the ORF's starts) or FT;
                // RS <- same-frame RT or FT in the overlap band.
                let f = (ndx_i % 3) as usize;
                let l0: &[u32] = if ki == FT { &plan.fs3[f] } else { &plan.rt3[f] };
                for (l, (a, b)) in [(l0, rr[0]), (ft.as_slice(), rr[1])] {
                    for &j in &l[a as usize..b as usize] {
                        let j = j as usize;
                        if let Some((v, mf)) = conn(nod, j, i, tinf, flag) {
                            best.offer(v, j, mf);
                        }
                    }
                }
            }
        }
        if check {
            let mut b2 = Best { v: 0.0, j: -1, mf: nod[i].ov_mark };
            for j in min..i {
                if let Some((v, mf)) = conn(nod, j, i, tinf, flag) {
                    b2.offer(v, j, mf);
                }
            }
            assert!(b2.j == best.j && b2.mf == best.mf && (b2.v == best.v || (b2.j == -1)), "dp mismatch at {i}");
        }
        if best.j >= 0 {
            let n = &mut nod[i];
            n.score = best.v;
            n.traceb = best.j as i32;
            n.ov_mark = best.mf;
        }
        let p = pos_in_list[i] as usize;
        let ok_sc = if nod[i].traceb != -1 { nod[i].score } else { f64::NEG_INFINITY };
        match ki {
            FT => ft_sc[p] = ok_sc,
            RS => rs_sc[p] = ok_sc,
            _ => {}
        }
    }
    dprog_finish(nod)
}

#[inline(always)]
fn igm_lite(l1: &crate::mscore::Lite, l2: &crate::mscore::Lite, sc: &crate::mscore::Scores, p1: usize, p2: usize, st_wt: f64) -> f64 {
    use crate::mscore::F_FWD;
    let f1 = l1.flags & F_FWD != 0;
    let f2 = l2.flags & F_FWD != 0;
    let mut rval = 0.0f64;
    let mut ovlp = 0.0f64;
    if (f1 == f2) && (l1.ndx + 2 == l2.ndx || l1.ndx - 1 == l2.ndx) {
        if f1 {
            if sc.rscore[p2] < 0.0 { rval -= sc.rscore[p2]; }
            if sc.uscore[p2] < 0.0 { rval -= sc.uscore[p2]; }
        } else {
            if sc.rscore[p1] < 0.0 { rval -= sc.rscore[p1]; }
            if sc.uscore[p1] < 0.0 { rval -= sc.uscore[p1]; }
        }
    }
    let dist = (l1.ndx - l2.ndx).abs();
    if f1 && f2 && l1.ndx + 2 >= l2.ndx {
        ovlp = 1.0;
    } else if !f1 && !f2 && l1.ndx >= l2.ndx + 2 {
        ovlp = 1.0;
    }
    if dist > 3 * OPER_DIST || f1 != f2 {
        rval -= 0.15 * st_wt;
    } else if (dist <= OPER_DIST && ovlp == 0.0) || (dist as f64) < 0.25 * OPER_DIST as f64 {
        rval += (2.0 - (dist as f64) / OPER_DIST as f64) * 0.15 * st_wt;
    }
    rval
}

/// Compact flag==1 `record_overlapping_starts` over `Lite` + `Scores`.
pub fn record_overlapping_starts_lite(
    lite: &[crate::mscore::Lite],
    sc: &crate::mscore::Scores,
    st_wt: f64,
    star_ptr: &mut [[i32; 3]],
) {
    use crate::mscore::{F_FWD, F_STOP};
    let nn = lite.len() as i32;
    for i in 0..nn as usize {
        let li = &lite[i];
        if (li.flags & F_STOP == 0) || sc.edge[i] == 1 {
            continue;
        }
        let ni_ndx = li.ndx;
        let mut sp = [-1i32; 3];
        if li.flags & F_FWD != 0 {
            let mut max_sc = -100.0f64;
            let mut j = i as i32 + 3;
            while j >= 0 {
                let ju = j as usize;
                if j >= nn || lite[ju].ndx > ni_ndx + 2 {
                    j -= 1;
                    continue;
                }
                if lite[ju].ndx + MAX_SAM_OVLP < ni_ndx {
                    break;
                }
                let lj = &lite[ju];
                if (lj.flags & F_FWD != 0) && (lj.flags & F_STOP == 0) {
                    if lj.stop_val <= ni_ndx {
                        j -= 1;
                        continue;
                    }
                    let fr = (lj.ndx % 3) as usize;
                    let v = sc.cscore[ju] + sc.sscore[ju] + igm_lite(li, lj, sc, i, ju, st_wt);
                    if v > max_sc {
                        sp[fr] = j;
                        max_sc = v;
                    }
                }
                j -= 1;
            }
        } else {
            let mut max_sc = -100.0f64;
            let mut j = i as i32 - 3;
            while j < nn {
                if j < 0 || lite[j as usize].ndx < ni_ndx - 2 {
                    j += 1;
                    continue;
                }
                let ju = j as usize;
                if lite[ju].ndx - MAX_SAM_OVLP > ni_ndx {
                    break;
                }
                let lj = &lite[ju];
                if (lj.flags & F_FWD == 0) && (lj.flags & F_STOP == 0) {
                    if lj.stop_val >= ni_ndx {
                        j += 1;
                        continue;
                    }
                    let fr = (lj.ndx % 3) as usize;
                    let v = sc.cscore[ju] + sc.sscore[ju] + igm_lite(lj, li, sc, ju, i, st_wt);
                    if v > max_sc {
                        sp[fr] = j;
                        max_sc = v;
                    }
                }
                j += 1;
            }
        }
        star_ptr[i] = sp;
    }
}

/// Compact flag==1 DP scoring returning only the best path score (matches `meta_eval` bit-for-bit).
pub fn dprog_lite_score(
    lite: &[crate::mscore::Lite],
    sc: &crate::mscore::Scores,
    st: f64,
    plan: &DpPlan,
    dp: &mut DpScratch,
) -> f64 {
    let nn = lite.len();
    if nn == 0 {
        return 0.0;
    }
    dp.score.clear();
    dp.score.resize(nn, 0.0);
    dp.traceb.clear();
    dp.traceb.resize(nn, -1);
    if dp.cs_ss.len() < nn {
        dp.cs_ss.resize(nn, 0.0);
    }
    let cs_ss = &mut dp.cs_ss[..nn];
    let cscore = &sc.cscore[..nn];
    let sscore = &sc.sscore[..nn];
    for i in 0..nn {
        cs_ss[i] = cscore[i] + sscore[i];
    }
    let dp_score = &mut dp.score[..nn];
    let dp_tb = &mut dp.traceb[..nn];
    let star_ptr = &dp.star_ptr[..nn];
    let (tab, far) = dist_table(st, 1);
    let kind = &plan.kind[..nn];
    let (ft, rs, rt) = (plan.ft.as_slice(), plan.rs.as_slice(), plan.rt.as_slice());
    let (ft_ndx, rs_ndx, rt_sv) = (plan.ft_ndx.as_slice(), plan.rs_ndx.as_slice(), plan.rt_sv.as_slice());
    let pos_in_list = &plan.pos_in_list[..nn];
    dp.ft_sc.clear();
    dp.ft_sc.resize(ft.len(), f64::NEG_INFINITY);
    dp.rs_sc.clear();
    dp.rs_sc.resize(rs.len(), f64::NEG_INFINITY);
    let ft_sc = &mut dp.ft_sc[..ft.len()];
    let rs_sc = &mut dp.rs_sc[..rs.len()];
    dp.d_fs_ft.clear();
    dp.d_fs_rs.clear();
    dp.d_rt_rs.clear();
    dp.d_rt_ft.clear();
    let d_fs_ft = &mut dp.d_fs_ft;
    let d_fs_rs = &mut dp.d_fs_rs;
    let d_rt_rs = &mut dp.d_rt_rs;
    let d_rt_ft = &mut dp.d_rt_ft;
    let (mut p_fs_ft, mut p_fs_rs, mut p_rt_rs, mut p_rt_ft) = (0usize, 0usize, 0usize, 0usize);

    for i in 0..nn {
        let min = plan.min[i] as usize;
        let rr = plan.r[i];
        let mut best_v = 0.0f64;
        let mut best_j = -1i64;
        let ki = kind[i];
        let ndx_i = lite[i].ndx;
        match ki {
            FS => {
                while p_fs_ft < ft.len() && (ft[p_fs_ft] as usize) < i && ft_ndx[p_fs_ft] < ndx_i - 180 {
                    let s = ft_sc[p_fs_ft];
                    if s > f64::NEG_INFINITY {
                        d_fs_ft.push(s, ft[p_fs_ft]);
                    }
                    p_fs_ft += 1;
                }
                d_fs_ft.evict(min);
                if let Some((v, j)) = d_fs_ft.query(far) {
                    let jj = j as i64;
                    if v > best_v || (v == best_v && jj > best_j) { best_v = v; best_j = jj; }
                }
                let a = (rr[0].0 as usize).max(p_fs_ft);
                let b = rr[0].1 as usize;
                for p in a..b {
                    let nj = ft_ndx[p];
                    if nj + 2 >= ndx_i { continue; }
                    let s = ft_sc[p];
                    if s == f64::NEG_INFINITY { continue; }
                    let d = (ndx_i - nj) as usize;
                    let v = s + if d > 180 { far } else { tab[d] };
                    let jj = ft[p] as i64;
                    if v > best_v || (v == best_v && jj > best_j) { best_v = v; best_j = jj; }
                }
                while p_fs_rs < rs.len() && (rs[p_fs_rs] as usize) < i {
                    let s = rs_sc[p_fs_rs];
                    if s > f64::NEG_INFINITY && rs_ndx[p_fs_rs] < ndx_i {
                        d_fs_rs.push(s, rs[p_fs_rs]);
                    }
                    p_fs_rs += 1;
                }
                d_fs_rs.evict(min);
                if let Some((v, j)) = d_fs_rs.query(far) {
                    let jj = j as i64;
                    if v > best_v || (v == best_v && jj > best_j) { best_v = v; best_j = jj; }
                }
            }
            RT => {
                let sp = star_ptr[i];
                let mut svs = [i32::MIN; 3];
                for k in 0..3 {
                    if sp[k] != -1 { svs[k] = lite[sp[k] as usize].stop_val; }
                }
                let right = ndx_i - 2;
                let is_near = |nj: i32| -> bool {
                    let left = nj + 2;
                    svs.iter().any(|&sv| sv != i32::MIN && {
                        let ov = left - sv + 3;
                        ov > 0 && ov < MAX_OPP_OVLP
                    })
                };
                while p_rt_ft < ft.len() && (ft[p_rt_ft] as usize) < i && ft_ndx[p_rt_ft] + 2 < right {
                    let s = ft_sc[p_rt_ft];
                    if s > f64::NEG_INFINITY {
                        d_rt_ft.push(s, ft[p_rt_ft]);
                    }
                    p_rt_ft += 1;
                }
                d_rt_ft.evict(min);
                let mut fallback = false;
                if let Some((v, j)) = d_rt_ft.query(far) {
                    if is_near(lite[j as usize].ndx) {
                        fallback = true;
                    } else {
                        let jj = j as i64;
                        if v > best_v || (v == best_v && jj > best_j) { best_v = v; best_j = jj; }
                    }
                }
                let (a, b) = (rr[0].0 as usize, rr[0].1 as usize);
                if fallback {
                    for p in a..b {
                        let s = ft_sc[p];
                        if s == f64::NEG_INFINITY { continue; }
                        let nj = ft_ndx[p];
                        if nj + 2 >= right { continue; }
                        let j = ft[p] as usize;
                        if is_near(nj) {
                            let left = nj + 2;
                            let mut maxfr: i32 = -1;
                            let mut maxval = 0.0f64;
                            let tbj = dp_tb[j];
                            if tbj != -1 {
                                let bnd = lite[tbj as usize].ndx;
                                for (k, &p3i) in sp.iter().enumerate() {
                                    if p3i == -1 { continue; }
                                    let p3 = p3i as usize;
                                    let n3 = &lite[p3];
                                    let ovlp = left - n3.stop_val + 3;
                                    if ovlp <= 0 || ovlp >= MAX_OPP_OVLP || ovlp >= n3.ndx - left || ovlp >= n3.stop_val - bnd - 2 {
                                        continue;
                                    }
                                    let v3 = cs_ss[p3] + igm_lite(n3, &lite[i], sc, p3, i, st);
                                    if v3 > maxval {
                                        maxfr = k as i32;
                                        maxval = v3;
                                    }
                                }
                            }
                            let c = if maxfr != -1 {
                                let p3 = sp[maxfr as usize] as usize;
                                cs_ss[p3] + igm_lite(&lite[p3], &lite[i], sc, p3, i, st)
                            } else {
                                igm_lite(&lite[j], &lite[i], sc, j, i, st)
                            };
                            let v = s + c;
                            let jj = j as i64;
                            if v > best_v || (v == best_v && jj > best_j) { best_v = v; best_j = jj; }
                        } else {
                            let v = s + far;
                            let jj = j as i64;
                            if v > best_v || (v == best_v && jj > best_j) { best_v = v; best_j = jj; }
                        }
                    }
                } else {
                    let small = b - a <= 32;
                    for &sv in &svs {
                        if sv == i32::MIN { continue; }
                        let lo_ndx = sv - 4;
                        let hi_ndx = sv + 195;
                        let (pa, pb) = if small {
                            (a, b)
                        } else {
                            (a + ft_ndx[a..b].partition_point(|&x| x < lo_ndx), a + ft_ndx[a..b].partition_point(|&x| x < hi_ndx))
                        };
                        for p in pa..pb {
                            let nj = ft_ndx[p];
                            if nj < lo_ndx || nj >= hi_ndx || nj + 2 >= right || ft_sc[p] == f64::NEG_INFINITY {
                                continue;
                            }
                            let first_sv = svs.iter().position(|&s2| s2 != i32::MIN && {
                                let ov = nj + 2 - s2 + 3;
                                ov > 0 && ov < MAX_OPP_OVLP
                            });
                            if svs[first_sv.unwrap()] != sv { continue; }
                            let j = ft[p] as usize;
                            let left = nj + 2;
                            let mut maxfr: i32 = -1;
                            let mut maxval = 0.0f64;
                            let tbj = dp_tb[j];
                            if tbj != -1 {
                                let bnd = lite[tbj as usize].ndx;
                                for (k, &p3i) in sp.iter().enumerate() {
                                    if p3i == -1 { continue; }
                                    let p3 = p3i as usize;
                                    let n3 = &lite[p3];
                                    let ovlp = left - n3.stop_val + 3;
                                    if ovlp <= 0 || ovlp >= MAX_OPP_OVLP || ovlp >= n3.ndx - left || ovlp >= n3.stop_val - bnd - 2 {
                                        continue;
                                    }
                                    let v3 = cs_ss[p3] + igm_lite(n3, &lite[i], sc, p3, i, st);
                                    if v3 > maxval {
                                        maxfr = k as i32;
                                        maxval = v3;
                                    }
                                }
                            }
                            let c = if maxfr != -1 {
                                let p3 = sp[maxfr as usize] as usize;
                                cs_ss[p3] + igm_lite(&lite[p3], &lite[i], sc, p3, i, st)
                            } else {
                                igm_lite(&lite[j], &lite[i], sc, j, i, st)
                            };
                            let v = ft_sc[p] + c;
                            let jj = j as i64;
                            if v > best_v || (v == best_v && jj > best_j) { best_v = v; best_j = jj; }
                        }
                    }
                }
                while p_rt_rs < rs.len() && (rs[p_rt_rs] as usize) < i && rs_ndx[p_rt_rs] < ndx_i - 180 {
                    let s = rs_sc[p_rt_rs];
                    if s > f64::NEG_INFINITY {
                        d_rt_rs.push(s, rs[p_rt_rs]);
                    }
                    p_rt_rs += 1;
                }
                d_rt_rs.evict(min);
                if let Some((v, j)) = d_rt_rs.query(far) {
                    let jj = j as i64;
                    if v > best_v || (v == best_v && jj > best_j) { best_v = v; best_j = jj; }
                }
                let a = (rr[1].0 as usize).max(p_rt_rs);
                let b = rr[1].1 as usize;
                for p in a..b {
                    let nj = rs_ndx[p];
                    if nj >= right { continue; }
                    let s = rs_sc[p];
                    if s == f64::NEG_INFINITY { continue; }
                    let d = (ndx_i - nj) as usize;
                    let v = s + if d > 180 { far } else { tab[d] };
                    let jj = rs[p] as i64;
                    if v > best_v || (v == best_v && jj > best_j) { best_v = v; best_j = jj; }
                }
                let (a, b) = (rr[2].0 as usize, rr[2].1 as usize);
                if a < b {
                    let mut c3 = [0.0f64; 3];
                    for (k, slot) in c3.iter_mut().enumerate() {
                        let p3i = sp[k];
                        if p3i != -1 {
                            let p3 = p3i as usize;
                            *slot = cs_ss[p3] + igm_lite(&lite[p3], &lite[i], sc, p3, i, st);
                        }
                    }
                    for p in a..b {
                        if rt_sv[p] <= ndx_i { continue; }
                        let j = rt[p] as usize;
                        let fr_j = (lite[j].ndx % 3) as usize;
                        if sp[fr_j] == -1 { continue; }
                        let v = dp_score[j] + c3[fr_j];
                        let jj = j as i64;
                        if v > best_v || (v == best_v && jj > best_j) { best_v = v; best_j = jj; }
                    }
                }
            }
            FT => {
                let sv_i = lite[i].stop_val;
                let fr_i = (ndx_i % 3) as usize;
                let l0 = &plan.fs3[fr_i];
                for &j in &l0[rr[0].0 as usize..rr[0].1 as usize] {
                    let j = j as usize;
                    if sv_i >= lite[j].ndx { continue; }
                    let v = dp_score[j] + cs_ss[j];
                    let jj = j as i64;
                    if v > best_v || (v == best_v && jj > best_j) { best_v = v; best_j = jj; }
                }
                for p in rr[1].0 as usize..rr[1].1 as usize {
                    let j = ft[p] as usize;
                    if dp_tb[j] == -1 || sv_i >= ft_ndx[p] { continue; }
                    let p3i = star_ptr[j][fr_i];
                    if p3i == -1 { continue; }
                    let p3 = p3i as usize;
                    let v = dp_score[j] + (cs_ss[p3] + igm_lite(&lite[j], &lite[p3], sc, j, p3, st));
                    let jj = j as i64;
                    if v > best_v || (v == best_v && jj > best_j) { best_v = v; best_j = jj; }
                }
            }
            _ => {
                // RS
                let sv_i = lite[i].stop_val;
                let fr_i = (ndx_i % 3) as usize;
                let c_i = cs_ss[i];
                let l0 = &plan.rt3[fr_i];
                let mut best_rt_sc = f64::NEG_INFINITY;
                let mut best_rt_j = -1i64;
                for &j in &l0[rr[0].0 as usize..rr[0].1 as usize] {
                    let j = j as usize;
                    if lite[j].stop_val <= ndx_i { continue; }
                    let s = dp_score[j];
                    let jj = j as i64;
                    if s > best_rt_sc || (s == best_rt_sc && jj > best_rt_j) {
                        best_rt_sc = s;
                        best_rt_j = jj;
                    }
                }
                if best_rt_j >= 0 {
                    let v = best_rt_sc + c_i;
                    if v > best_v || (v == best_v && best_rt_j > best_j) { best_v = v; best_j = best_rt_j; }
                }
                let c_ft = c_i - 0.15 * st;
                for p in rr[1].0 as usize..rr[1].1 as usize {
                    let j = ft[p] as usize;
                    let tbj = dp_tb[j];
                    if tbj == -1 { continue; }
                    let nj = ft_ndx[p];
                    if sv_i - 2 >= nj + 2 { continue; }
                    let ovlp = (nj + 2) - (sv_i - 2) + 1;
                    if ovlp >= MAX_OPP_OVLP { continue; }
                    let lhs = nj + 2 - sv_i - 2 + 1;
                    if lhs > ndx_i - nj + 3 { continue; }
                    let bnd = lite[tbj as usize].ndx;
                    if lhs > sv_i - 3 - bnd { continue; }
                    let v = dp_score[j] + c_ft;
                    let jj = j as i64;
                    if v > best_v || (v == best_v && jj > best_j) { best_v = v; best_j = jj; }
                }
            }
        }
        if best_j >= 0 {
            dp_score[i] = best_v;
            dp_tb[i] = best_j as i32;
        }
        let p = pos_in_list[i] as usize;
        let ok_sc = if dp_tb[i] != -1 { dp_score[i] } else { f64::NEG_INFINITY };
        match ki {
            FT => ft_sc[p] = ok_sc,
            RS => rs_sc[p] = ok_sc,
            _ => {}
        }
    }
    let mut max_sc = -1.0f64;
    let mut max_ndx: i32 = -1;
    for i in (0..nn).rev() {
        let k = kind[i];
        if k == FS || k == RT {
            continue;
        }
        if dp_score[i] > max_sc {
            max_sc = dp_score[i];
            max_ndx = i as i32;
        }
    }
    if max_ndx >= 0 && dp_tb[max_ndx as usize] != -1 {
        dp_score[max_ndx as usize]
    } else {
        0.0
    }
}
