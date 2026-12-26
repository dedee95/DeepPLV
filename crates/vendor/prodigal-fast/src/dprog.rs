//! Gene-calling dynamic programming (port of dprog.c).
//!
//! `dprog` keeps upstream's exact semantics. The inner connection loop is an
//! argmax over predecessors with "last j wins on ties" (`>=` update), so the
//! candidate set may be pruned to nodes that can produce a valid connection
//! without changing any result: for a 5'rev start or a 3'fwd stop whose ORF
//! exceeds the 1000-node window upstream rescans *every* earlier node, but only
//! nodes with `ndx >= stop_val - 3` can connect to it (all others hit an early
//! `return` in score_connection). That turns an O(n^2) corner into O(window).

use crate::node::*;
use crate::sequence::STOP;
use crate::training::Training;

pub const MAX_OPP_OVLP: i32 = 200;
pub const MAX_NODE_DIST: usize = 500;

#[inline(always)]
fn bias_score(t: &Training, n: &Node) -> f64 {
    t.bias[0] * n.gc_score[0] + t.bias[1] * n.gc_score[1] + t.bias[2] * n.gc_score[2]
}

/// score_connection port; operates on node indices.
#[inline]
pub fn score_connection(nod: &mut [Node], p1: usize, p2: usize, tinf: &Training, flag: i32) {
    let n1 = nod[p1];
    let n2 = nod[p2];
    let mut left = n1.ndx;
    let mut right = n2.ndx;
    let mut ovlp: i32 = 0;
    let mut maxfr: i32 = -1;
    let mut score = 0.0f64;
    let mut scr_mod = 0.0f64;
    let st = tinf.st_wt;

    if n1.ntype != STOP && n2.ntype != STOP && n1.strand == n2.strand {
        return;
    } else if n1.strand == 1 && n1.ntype != STOP && n2.strand == -1 {
        return;
    } else if n1.strand == -1 && n1.ntype == STOP && n2.strand == 1 {
        return;
    } else if n1.strand == -1 && n1.ntype != STOP && n2.strand == 1 && n2.ntype == STOP {
        return;
    }

    if n1.traceb == -1 && n1.strand == 1 && n1.ntype == STOP {
        return;
    }
    if n1.traceb == -1 && n1.strand == -1 && n1.ntype != STOP {
        return;
    } else if n1.strand == n2.strand && n1.strand == 1 && n1.ntype != STOP && n2.ntype == STOP {
        // 5'fwd->3'fwd
        if n2.stop_val >= n1.ndx {
            return;
        }
        if n1.ndx % 3 != n2.ndx % 3 {
            return;
        }
        right += 2;
        if flag == 0 {
            scr_mod = bias_score(tinf, &n1);
        } else if flag == 1 {
            score = n1.cscore + n1.sscore;
        }
    } else if n1.strand == n2.strand && n1.strand == -1 && n1.ntype == STOP && n2.ntype != STOP {
        // 3'rev->5'rev
        if n1.stop_val <= n2.ndx {
            return;
        }
        if n1.ndx % 3 != n2.ndx % 3 {
            return;
        }
        left -= 2;
        if flag == 0 {
            scr_mod = bias_score(tinf, &n2);
        } else if flag == 1 {
            score = n2.cscore + n2.sscore;
        }
    } else if n1.strand == 1 && n1.ntype == STOP && n2.strand == 1 && n2.ntype != STOP {
        // 3'fwd->5'fwd
        left += 2;
        if left >= right {
            return;
        }
        if flag == 1 {
            score = intergenic_mod(&n1, &n2, st);
        }
    } else if n1.strand == 1 && n1.ntype == STOP && n2.strand == -1 && n2.ntype == STOP {
        // 3'fwd->3'rev
        left += 2;
        right -= 2;
        if left >= right {
            return;
        }
        maxfr = -1;
        let mut maxval = 0.0f64;
        for i in 0..3 {
            if n2.star_ptr[i] == -1 {
                continue;
            }
            let n3 = nod[n2.star_ptr[i] as usize];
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
            if (flag == 1 && n3.cscore + n3.sscore + intergenic_mod(&n3, &n2, st) > maxval)
                || (flag == 0 && bias_score(tinf, &n3) > maxval)
            {
                maxfr = i as i32;
                maxval = n3.cscore + n3.sscore + intergenic_mod(&n3, &n2, st);
            }
        }
        if maxfr != -1 {
            let n3 = nod[n2.star_ptr[maxfr as usize] as usize];
            if flag == 0 {
                scr_mod = bias_score(tinf, &n3);
            } else if flag == 1 {
                score = n3.cscore + n3.sscore + intergenic_mod(&n3, &n2, st);
            }
        } else if flag == 1 {
            score = intergenic_mod(&n1, &n2, st);
        }
    } else if n1.strand == -1 && n1.ntype != STOP && n2.strand == -1 && n2.ntype == STOP {
        // 5'rev->3'rev
        right -= 2;
        if left >= right {
            return;
        }
        if flag == 1 {
            score = intergenic_mod(&n1, &n2, st);
        }
    } else if n1.strand == -1 && n1.ntype != STOP && n2.strand == 1 && n2.ntype != STOP {
        // 5'rev->5'fwd
        if left >= right {
            return;
        }
        if flag == 1 {
            score = intergenic_mod(&n1, &n2, st);
        }
    } else if n1.strand == 1 && n2.strand == 1 && n1.ntype == STOP && n2.ntype == STOP {
        // 3'fwd->3'fwd
        if n2.stop_val >= n1.ndx {
            return;
        }
        if n1.star_ptr[(n2.ndx % 3) as usize] == -1 {
            return;
        }
        let n3 = nod[n1.star_ptr[(n2.ndx % 3) as usize] as usize];
        left = n3.ndx;
        right += 2;
        if flag == 0 {
            scr_mod = bias_score(tinf, &n3);
        } else if flag == 1 {
            score = n3.cscore + n3.sscore + intergenic_mod(&n1, &n3, st);
        }
    } else if n1.strand == -1 && n1.ntype == STOP && n2.strand == -1 && n2.ntype == STOP {
        // 3'rev->3'rev
        if n1.stop_val <= n2.ndx {
            return;
        }
        if n2.star_ptr[(n1.ndx % 3) as usize] == -1 {
            return;
        }
        let n3 = nod[n2.star_ptr[(n1.ndx % 3) as usize] as usize];
        left -= 2;
        right = n3.ndx;
        if flag == 0 {
            scr_mod = bias_score(tinf, &n3);
        } else if flag == 1 {
            score = n3.cscore + n3.sscore + intergenic_mod(&n3, &n2, st);
        }
    } else if n1.strand == 1 && n1.ntype == STOP && n2.strand == -1 && n2.ntype != STOP {
        // 3'fwd->5'rev
        if n2.stop_val - 2 >= n1.ndx + 2 {
            return;
        }
        ovlp = (n1.ndx + 2) - (n2.stop_val - 2) + 1;
        if ovlp >= MAX_OPP_OVLP {
            return;
        }
        if (n1.ndx + 2 - n2.stop_val - 2 + 1) >= (n2.ndx - n1.ndx + 3 + 1) {
            return;
        }
        let bnd = if n1.traceb == -1 { 0 } else { nod[n1.traceb as usize].ndx };
        if (n1.ndx + 2 - n2.stop_val - 2 + 1) >= (n2.stop_val - 3 - bnd + 1) {
            return;
        }
        left = n2.stop_val - 2;
        if flag == 0 {
            scr_mod = bias_score(tinf, &n2);
        } else if flag == 1 {
            score = n2.cscore + n2.sscore - 0.15 * st;
        }
    }

    if flag == 0 {
        score = ((right - left + 1 - (ovlp * 2)) as f64) * scr_mod;
    }
    let v = n1.score + score;
    let t = &mut nod[p2];
    if v >= t.score {
        t.score = v;
        t.traceb = p1 as i32;
        t.ov_mark = maxfr;
    }
}

/// Lower bound: first index with nod[k].ndx >= x.
#[inline]
fn lower_bound_ndx(nod: &[Node], hi: usize, x: i32) -> usize {
    let (mut lo, mut hi) = (0usize, hi);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if nod[mid].ndx < x {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Window start for node i, identical in effect to upstream's computation.
#[inline]
pub fn window_start(nod: &[Node], i: usize) -> usize {
    let mut min: i64 = if i < MAX_NODE_DIST { 0 } else { (i - MAX_NODE_DIST) as i64 };
    let ni = &nod[i];
    let giant = (ni.strand == -1 && ni.ntype != STOP && nod[min as usize].ndx >= ni.stop_val)
        || (ni.strand == 1 && ni.ntype == STOP && nod[min as usize].ndx >= ni.stop_val);
    if giant {
        // upstream: min -> -1 -> 0, scanning every earlier node; only nodes with
        // ndx >= stop_val - 3 can form a valid connection (see module docs).
        return lower_bound_ndx(nod, i, ni.stop_val - 3);
    }
    if min < MAX_NODE_DIST as i64 {
        min = 0;
    } else {
        min -= MAX_NODE_DIST as i64;
    }
    min as usize
}

/// Reference (literal) port of dprog, used to validate `dprog`.
pub fn dprog_ref(nod: &mut [Node], tinf: &Training, flag: i32) -> i32 {
    let nn = nod.len();
    if nn == 0 {
        return -1;
    }
    for n in nod.iter_mut() {
        n.score = 0.0;
        n.traceb = -1;
        n.tracef = -1;
    }
    for i in 0..nn {
        let min = window_start(nod, i);
        for j in min..i {
            score_connection(nod, j, i, tinf, flag);
        }
    }
    dprog_finish(nod)
}

pub use crate::dpfast::dprog;

/// Traceback / untangling part of dprog.
pub fn dprog_finish(nod: &mut [Node]) -> i32 {
    let nn = nod.len();
    let mut max_sc = -1.0f64;
    let mut max_ndx: i32 = -1;
    for i in (0..nn).rev() {
        if nod[i].strand == 1 && nod[i].ntype != STOP {
            continue;
        }
        if nod[i].strand == -1 && nod[i].ntype == STOP {
            continue;
        }
        if nod[i].score > max_sc {
            max_sc = nod[i].score;
            max_ndx = i as i32;
        }
    }
    if max_ndx < 0 {
        // upstream would index nod[-1]; this can only happen with no candidate
        // end nodes, in which case there is no path.
        return -1;
    }
    let mut path = max_ndx as usize;
    while nod[path].traceb != -1 {
        let nxt = nod[path].traceb as usize;
        if nod[path].strand == -1
            && nod[path].ntype == STOP
            && nod[nxt].strand == 1
            && nod[nxt].ntype == STOP
            && nod[path].ov_mark != -1
            && nod[path].ndx > nod[nxt].ndx
        {
            let tmp = nod[path].star_ptr[nod[path].ov_mark as usize] as usize;
            let mut i = tmp;
            while nod[i].ndx != nod[tmp].stop_val {
                i -= 1;
            }
            nod[path].traceb = tmp as i32;
            nod[tmp].traceb = i as i32;
            nod[i].ov_mark = -1;
            nod[i].traceb = nxt as i32;
        }
        path = nod[path].traceb as usize;
    }
    path = max_ndx as usize;
    while nod[path].traceb != -1 {
        let nxt = nod[path].traceb as usize;
        if nod[path].strand == -1 && nod[path].ntype != STOP && nod[nxt].strand == 1 && nod[nxt].ntype == STOP {
            let mut i = path;
            while nod[i].ndx != nod[path].stop_val {
                i -= 1;
            }
            nod[path].traceb = i as i32;
            nod[i].traceb = nxt as i32;
        }
        if nod[path].strand == 1 && nod[path].ntype == STOP && nod[nxt].strand == 1 && nod[nxt].ntype == STOP {
            nod[path].traceb = nod[nxt].star_ptr[(nod[path].ndx % 3) as usize];
            let tb = nod[path].traceb as usize;
            nod[tb].traceb = nxt as i32;
        }
        if nod[path].strand == -1 && nod[path].ntype == STOP && nod[nxt].strand == -1 && nod[nxt].ntype == STOP {
            nod[path].traceb = nod[path].star_ptr[(nod[nxt].ndx % 3) as usize];
            let tb = nod[path].traceb as usize;
            nod[tb].traceb = nxt as i32;
        }
        path = nod[path].traceb as usize;
    }
    path = max_ndx as usize;
    while nod[path].traceb != -1 {
        let tb = nod[path].traceb as usize;
        nod[tb].tracef = path as i32;
        path = tb;
    }
    if nod[max_ndx as usize].traceb == -1 {
        -1
    } else {
        max_ndx
    }
}

pub fn eliminate_bad_genes(nod: &mut [Node], dbeg: i32, tinf: &Training) {
    if dbeg == -1 {
        return;
    }
    let st = tinf.st_wt;
    let mut path = dbeg as usize;
    while nod[path].traceb != -1 {
        path = nod[path].traceb as usize;
    }
    while nod[path].tracef != -1 {
        let tf = nod[path].tracef as usize;
        if nod[path].strand == 1 && nod[path].ntype == STOP {
            let m = intergenic_mod(&nod[path], &nod[tf], st);
            nod[tf].sscore += m;
        }
        if nod[path].strand == -1 && nod[path].ntype != STOP {
            let m = intergenic_mod(&nod[path], &nod[tf], st);
            nod[path].sscore += m;
        }
        path = tf;
    }
    path = dbeg as usize;
    while nod[path].traceb != -1 {
        path = nod[path].traceb as usize;
    }
    while nod[path].tracef != -1 {
        let tf = nod[path].tracef as usize;
        if nod[path].strand == 1 && nod[path].ntype != STOP && nod[path].cscore + nod[path].sscore < 0.0 {
            nod[path].elim = 1;
            nod[tf].elim = 1;
        }
        if nod[path].strand == -1 && nod[path].ntype == STOP && nod[tf].cscore + nod[tf].sscore < 0.0 {
            nod[path].elim = 1;
            nod[tf].elim = 1;
        }
        path = tf;
    }
}
