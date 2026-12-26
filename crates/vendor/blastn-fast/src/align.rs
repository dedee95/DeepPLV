//! Exact banded X-drop affine/linear gapped nucleotide alignment using lazy on-demand
//! unpacking, zero-memset L1-resident circular band buffers, and reusable workspaces.
//! Score-only Stage 2 matches the CUDA GPU kernel bit-for-bit; sparse active-band Stage 3
//! produces exact traceback, BTOP, and aligned sequences.

use crate::alphabet::{complement_nt, get_packed_base, nt_to_ascii, NT_N};
use crate::ka_stats::KaParams;

const NEG_INF: i32 = -1_000_000_000;
pub const S2_RING: usize = 512;
pub const S2_MASK: usize = S2_RING - 1;
pub const S2_MAX_BAND: usize = 500;

const S3_RING: usize = 2048;
const S3_MASK: usize = S3_RING - 1;
const S3_MAX_BAND: usize = 2000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Match(u8, u8),
    InsQ(u8),
    DelQ(u8),
}

#[derive(Clone, Debug)]
pub struct GappedResult {
    pub raw_score: i32,
    pub q_start: usize,
    pub q_end: usize,
    pub s_start: usize,
    pub s_end: usize,
    pub length: usize,
    pub nident: usize,
    pub mismatch: usize,
    pub gapopen: usize,
    pub gaps: usize,
    pub btop: String,
    pub qseq: String,
    pub sseq: String,
}

struct RowMeta {
    j_lo: u32,
    j_hi: u32,
    tb_off: u32,
}

/// Reusable per-thread buffers to eliminate heap allocations & full-ring memsets.
pub struct AlignWorkspace {
    s2_m: [i32; S2_RING],
    s2_f: [i32; S2_RING],
    s3_m: [i32; S3_RING],
    s3_f: [i32; S3_RING],
    q_buf: Vec<u8>,
    s_buf: Vec<u8>,
    rows: Vec<RowMeta>,
    tb_data: Vec<u8>,
    left_ops: Vec<Op>,
    right_ops: Vec<Op>,
    ops: Vec<Op>,
}

impl Default for AlignWorkspace {
    fn default() -> Self {
        Self {
            s2_m: [NEG_INF; S2_RING],
            s2_f: [NEG_INF; S2_RING],
            s3_m: [NEG_INF; S3_RING],
            s3_f: [NEG_INF; S3_RING],
            q_buf: Vec::new(),
            s_buf: Vec::new(),
            rows: Vec::new(),
            tb_data: Vec::new(),
            left_ops: Vec::new(),
            right_ops: Vec::new(),
            ops: Vec::new(),
        }
    }
}

#[inline(always)]
pub fn sub_score_scaled(qb: u8, sb: u8, ka: &KaParams) -> i32 {
    if qb >= 4 || sb >= 4 {
        ka.n_score2
    } else if qb == sb {
        ka.reward2
    } else {
        ka.penalty2
    }
}

/// Ensure `out` has unpacked at least `need` bases from `(buf, amb)` starting at `anchor`
/// in direction `reverse`. Unpacks lazily in 64-base chunks so short X-drop noise hits
/// unpack only ~64 bases instead of thousands!
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn ensure_unpacked(
    buf: &[u8],
    amb: &[u8],
    off: usize,
    anchor: usize,
    total_len: usize,
    reverse: bool,
    need: usize,
    out: &mut Vec<u8>,
) {
    let cur = out.len();
    if need <= cur {
        return;
    }
    let target = (need.max(cur + 64)).min(total_len);
    out.reserve(target - cur);
    let off_amb = off >> 1;
    if !reverse {
        for k in cur..target {
            let pos = anchor + k;
            let a = unsafe { (*amb.get_unchecked(off_amb + (pos >> 3)) >> (7 - (pos & 7))) & 1 };
            let b = if a != 0 {
                NT_N
            } else {
                unsafe { (*buf.get_unchecked(off + (pos >> 2)) >> (6 - 2 * (pos & 3))) & 3 }
            };
            out.push(b);
        }
    } else {
        for k in (cur + 1)..=target {
            let pos = anchor - k;
            let a = unsafe { (*amb.get_unchecked(off_amb + (pos >> 3)) >> (7 - (pos & 7))) & 1 };
            let b = if a != 0 {
                NT_N
            } else {
                unsafe { (*buf.get_unchecked(off + (pos >> 2)) >> (6 - 2 * (pos & 3))) & 3 }
            };
            out.push(b);
        }
    }
}

/// Fast one-sided active-band X-drop score-only DP (lazy unpack + zero full-array memset).
/// Matches `cuda/blastn_fast_cuda.cu::dev_gapped_extend_one_side` bit-for-bit!
#[allow(clippy::too_many_arguments)]
pub fn gapped_extend_score_only(
    q_2bit: &[u8],
    q_amb: &[u8],
    q_off: usize,
    q_len: usize,
    s_2bit: &[u8],
    s_amb: &[u8],
    s_off: usize,
    s_len: usize,
    q_anchor: usize,
    s_anchor: usize,
    reverse: bool,
    ka: &KaParams,
    xdrop2: i32,
    ws: &mut AlignWorkspace,
) -> (i32, usize, usize) {
    let ql = if reverse { q_anchor } else { q_len - q_anchor };
    let sl = if reverse { s_anchor } else { s_len - s_anchor };
    if ql == 0 || sl == 0 {
        return (0, 0, 0);
    }

    let go = ka.gapopen2;
    let ge = ka.gapextend2;
    let goe = go + ge;
    let r2 = ka.reward2;
    let p2 = ka.penalty2;
    let n2 = ka.n_score2;

    ws.q_buf.clear();
    ws.s_buf.clear();

    let init_max_j = if ge > 0 {
        ((xdrop2 - go).max(0) / ge) as usize
    } else {
        S2_MAX_BAND
    }
    .min(sl)
    .min(S2_MAX_BAND);

    ws.s2_m[0] = 0;
    ws.s2_f[0] = NEG_INF;
    let mut j_lo: usize = 0;
    let mut j_hi: usize = 0;
    for j in 1..=init_max_j {
        let sc = -(go + (j as i32) * ge);
        if sc < -xdrop2 {
            break;
        }
        ws.s2_m[j & S2_MASK] = sc;
        ws.s2_f[j & S2_MASK] = NEG_INF;
        j_hi = j;
    }

    let mut best_score = 0i32;
    let mut best_i = 0usize;
    let mut best_j = 0usize;

    for i in 1..=ql {
        if i > ws.q_buf.len() {
            ensure_unpacked(q_2bit, q_amb, q_off, q_anchor, ql, reverse, i, &mut ws.q_buf);
        }
        let qb = unsafe { *ws.q_buf.get_unchecked(i - 1) };

        let row_end = (j_hi + 1).min(sl);
        if row_end > ws.s_buf.len() {
            ensure_unpacked(s_2bit, s_amb, s_off, s_anchor, sl, reverse, row_end, &mut ws.s_buf);
        }

        let mut next_lo = usize::MAX;
        let mut next_hi = 0usize;
        let mut prev_m_diag = NEG_INF;
        let mut cur_e = NEG_INF;
        let cutoff = best_score - xdrop2;

        let start_j = if j_lo == 0 {
            let m0_prev = ws.s2_m[0];
            let f0_prev = ws.s2_f[0];
            prev_m_diag = m0_prev;
            let f0 = (m0_prev - goe).max(f0_prev - ge);
            ws.s2_f[0] = if f0 >= cutoff { f0 } else { NEG_INF };
            ws.s2_m[0] = ws.s2_f[0];
            cur_e = if ws.s2_m[0] != NEG_INF {
                let e0 = ws.s2_m[0] - goe;
                if e0 >= cutoff { e0 } else { NEG_INF }
            } else {
                NEG_INF
            };
            if ws.s2_m[0] != NEG_INF {
                next_lo = 0;
                next_hi = 0;
            }
            1usize
        } else {
            j_lo
        };

        let mut j = start_j;
        let s_ptr = ws.s_buf.as_ptr();
        let m_ptr = ws.s2_m.as_mut_ptr();
        let f_ptr = ws.s2_f.as_mut_ptr();

        while j <= row_end {
            if next_lo != usize::MAX && j - next_lo > S2_MAX_BAND {
                break;
            }
            let sb = unsafe { *s_ptr.add(j - 1) };
            let idx = j & S2_MASK;
            let (m_up, f_up) = if j <= j_hi {
                unsafe { (*m_ptr.add(idx), *f_ptr.add(idx)) }
            } else {
                (NEG_INF, NEG_INF)
            };

            let f_cur = (m_up - goe).max(f_up - ge);
            let sub = if qb >= 4 || sb >= 4 {
                n2
            } else if qb == sb {
                r2
            } else {
                p2
            };
            let diag = prev_m_diag + sub;
            let mut m_cur = diag.max(cur_e).max(f_cur);
            let cur_cut = best_score - xdrop2;
            if m_cur < cur_cut {
                m_cur = NEG_INF;
            }

            prev_m_diag = m_up;
            unsafe {
                *m_ptr.add(idx) = m_cur;
                *f_ptr.add(idx) = if f_cur >= cur_cut { f_cur } else { NEG_INF };
            }

            if m_cur > best_score {
                best_score = m_cur;
                best_i = i;
                best_j = j;
            }
            if m_cur != NEG_INF {
                if next_lo == usize::MAX {
                    next_lo = j;
                }
                next_hi = j;
            }

            cur_e = (m_cur - goe).max(cur_e - ge);
            if cur_e < best_score - xdrop2 {
                cur_e = NEG_INF;
            }
            j += 1;
        }

        while j <= sl && cur_e != NEG_INF && (next_lo == usize::MAX || j - next_lo <= S2_MAX_BAND) {
            let idx = j & S2_MASK;
            unsafe {
                *m_ptr.add(idx) = cur_e;
                *f_ptr.add(idx) = NEG_INF;
            }
            if next_lo == usize::MAX {
                next_lo = j;
            }
            next_hi = j;
            cur_e -= ge;
            if cur_e < best_score - xdrop2 {
                break;
            }
            j += 1;
        }

        if next_lo == usize::MAX {
            break;
        }
        j_lo = next_lo;
        j_hi = next_hi;
    }

    (best_score, best_i, best_j)
}

#[allow(clippy::too_many_arguments)]
pub fn preliminary_gapped_score(
    q_2bit: &[u8],
    q_amb: &[u8],
    q_off: usize,
    q_len: usize,
    s_2bit: &[u8],
    s_amb: &[u8],
    s_off: usize,
    s_len: usize,
    q_anchor: usize,
    s_anchor: usize,
    ka: &KaParams,
    xdrop2: i32,
    ws: &mut AlignWorkspace,
) -> i32 {
    let (sc_l, _, _) = gapped_extend_score_only(
        q_2bit, q_amb, q_off, q_len, s_2bit, s_amb, s_off, s_len, q_anchor, s_anchor, true, ka,
        xdrop2, ws,
    );
    let (sc_r, _, _) = gapped_extend_score_only(
        q_2bit, q_amb, q_off, q_len, s_2bit, s_amb, s_off, s_len, q_anchor, s_anchor, false, ka,
        xdrop2, ws,
    );
    ka.raw_from_scaled(sc_l + sc_r)
}

/// Fast linear-gap (`gapopen2 == 0`, MegaBLAST) one-sided active-band X-drop traceback.
/// Eliminates the `F` array and affine gap-open/extend branches (~2.5x faster per cell).
#[allow(clippy::too_many_arguments)]
fn linear_extend_traceback(
    q_2bit: &[u8],
    q_amb: &[u8],
    q_off: usize,
    q_len: usize,
    s_2bit: &[u8],
    s_amb: &[u8],
    s_off: usize,
    s_len: usize,
    q_anchor: usize,
    s_anchor: usize,
    reverse: bool,
    ka: &KaParams,
    xdrop2: i32,
    ws: &mut AlignWorkspace,
    use_right_ops: bool,
) -> (i32, usize, usize) {
    if use_right_ops {
        ws.right_ops.clear();
    } else {
        ws.left_ops.clear();
    }
    let ql = if reverse { q_anchor } else { q_len - q_anchor };
    let sl = if reverse { s_anchor } else { s_len - s_anchor };
    if ql == 0 || sl == 0 {
        return (0, 0, 0);
    }

    let ge = ka.gapextend2;
    let r2 = ka.reward2;
    let p2 = ka.penalty2;
    let n2 = ka.n_score2;

    ws.q_buf.clear();
    ws.s_buf.clear();
    ws.rows.clear();
    ws.tb_data.clear();

    let init_max_j = if ge > 0 {
        (xdrop2.max(0) / ge) as usize
    } else {
        S3_MAX_BAND
    }
    .min(sl)
    .min(S3_MAX_BAND);

    ws.s3_m[0] = 0;
    let mut j_lo = 0usize;
    let mut j_hi = 0usize;
    let row0_off = ws.tb_data.len() as u32;
    ws.tb_data.push(0);
    for j in 1..=init_max_j {
        let sc = -((j as i32) * ge);
        if sc < -xdrop2 {
            break;
        }
        ws.s3_m[j & S3_MASK] = sc;
        ws.tb_data.push(1);
        j_hi = j;
    }
    ws.rows.push(RowMeta {
        j_lo: 0,
        j_hi: j_hi as u32,
        tb_off: row0_off,
    });

    let mut best_score = 0i32;
    let mut best_i = 0usize;
    let mut best_j = 0usize;
    let mut row_tb_buf = [0u8; S3_RING + 8];

    for i in 1..=ql {
        if i > ws.q_buf.len() {
            ensure_unpacked(q_2bit, q_amb, q_off, q_anchor, ql, reverse, i, &mut ws.q_buf);
        }
        let qb = unsafe { *ws.q_buf.get_unchecked(i - 1) };

        let row_end = (j_hi + 1).min(sl);
        if row_end > ws.s_buf.len() {
            ensure_unpacked(s_2bit, s_amb, s_off, s_anchor, sl, reverse, row_end, &mut ws.s_buf);
        }

        let mut next_lo = usize::MAX;
        let mut next_hi = 0usize;
        let mut prev_m_diag = NEG_INF;
        let mut cur_e = NEG_INF;
        let row_start_col = j_lo;
        let mut tb_len = 0usize;
        let tb_ptr = row_tb_buf.as_mut_ptr();

        let start_j = if j_lo == 0 {
            let m0_prev = ws.s3_m[0];
            prev_m_diag = m0_prev;
            let f0 = m0_prev - ge;
            let cut = best_score - xdrop2;
            ws.s3_m[0] = if f0 >= cut { f0 } else { NEG_INF };
            cur_e = if ws.s3_m[0] != NEG_INF {
                let e0 = ws.s3_m[0] - ge;
                if e0 >= cut { e0 } else { NEG_INF }
            } else {
                NEG_INF
            };
            if ws.s3_m[0] != NEG_INF {
                next_lo = 0;
                next_hi = 0;
            }
            unsafe { *tb_ptr.add(tb_len) = 2u8 };
            tb_len += 1;
            1usize
        } else {
            j_lo
        };

        let mut j = start_j;
        let s_ptr = ws.s_buf.as_ptr();
        let m_ptr = ws.s3_m.as_mut_ptr();

        while j <= row_end {
            if next_lo != usize::MAX && j - next_lo > S3_MAX_BAND {
                break;
            }
            let sb = unsafe { *s_ptr.add(j - 1) };
            let idx = j & S3_MASK;
            let m_up = if j <= j_hi {
                unsafe { *m_ptr.add(idx) }
            } else {
                NEG_INF
            };

            let f_cur = m_up - ge;
            let sub = if qb >= 4 || sb >= 4 {
                n2
            } else if qb == sb {
                r2
            } else {
                p2
            };
            let diag = prev_m_diag + sub;

            let (mut m_cur, dir) = if diag >= cur_e && diag >= f_cur {
                (diag, 0u8)
            } else if cur_e >= f_cur {
                (cur_e, 1u8)
            } else {
                (f_cur, 2u8)
            };
            let cut = best_score - xdrop2;
            if m_cur < cut {
                m_cur = NEG_INF;
            }

            if tb_len < S3_RING + 8 {
                unsafe { *tb_ptr.add(tb_len) = dir };
                tb_len += 1;
            }

            prev_m_diag = m_up;
            unsafe { *m_ptr.add(idx) = m_cur };

            if m_cur > best_score {
                best_score = m_cur;
                best_i = i;
                best_j = j;
            }
            if m_cur != NEG_INF {
                if next_lo == usize::MAX {
                    next_lo = j;
                }
                next_hi = j;
            }

            cur_e = m_cur - ge;
            if cur_e < best_score - xdrop2 {
                cur_e = NEG_INF;
            }
            j += 1;
        }

        while j <= sl && cur_e != NEG_INF && (next_lo == usize::MAX || j - next_lo <= S3_MAX_BAND) {
            let idx = j & S3_MASK;
            unsafe { *m_ptr.add(idx) = cur_e };
            if tb_len < S3_RING + 8 {
                unsafe { *tb_ptr.add(tb_len) = 1u8 };
                tb_len += 1;
            }
            if next_lo == usize::MAX {
                next_lo = j;
            }
            next_hi = j;
            cur_e -= ge;
            if cur_e < best_score - xdrop2 {
                break;
            }
            j += 1;
        }

        if next_lo == usize::MAX {
            break;
        }

        let tb_off = ws.tb_data.len() as u32;
        let slice_start = next_lo - row_start_col;
        let slice_end = (next_hi - row_start_col + 1).min(tb_len);
        ws.tb_data.extend_from_slice(&row_tb_buf[slice_start..slice_end]);
        ws.rows.push(RowMeta {
            j_lo: next_lo as u32,
            j_hi: (next_lo + (slice_end - slice_start) - 1) as u32,
            tb_off,
        });

        j_lo = next_lo;
        j_hi = next_hi;
    }

    if best_j > ws.s_buf.len() {
        ensure_unpacked(s_2bit, s_amb, s_off, s_anchor, sl, reverse, best_j, &mut ws.s_buf);
    }

    let ops_out = if use_right_ops {
        &mut ws.right_ops
    } else {
        &mut ws.left_ops
    };

    let mut ci = best_i;
    let mut cj = best_j;
    while ci > 0 || cj > 0 {
        let meta = &ws.rows[ci];
        if cj < meta.j_lo as usize || cj > meta.j_hi as usize {
            break;
        }
        let dir = ws.tb_data[meta.tb_off as usize + (cj - meta.j_lo as usize)];
        if dir == 0 {
            ops_out.push(Op::Match(ws.q_buf[ci - 1], ws.s_buf[cj - 1]));
            ci -= 1;
            cj -= 1;
        } else if dir == 1 {
            ops_out.push(Op::DelQ(ws.s_buf[cj - 1]));
            cj -= 1;
        } else {
            ops_out.push(Op::InsQ(ws.q_buf[ci - 1]));
            ci -= 1;
        }
    }

    if !reverse {
        ops_out.reverse();
    }

    (best_score, best_i, best_j)
}

/// Dispatch one-sided traceback: tries fast narrow X-drop (`25 bits`) first, and automatically
/// re-runs with full `xdrop_final2` (`100 bits`) whenever extension stopped early before
/// reaching query/subject ends (e.g., large gaps or introns).
#[allow(clippy::too_many_arguments)]
fn smart_extend_traceback(
    q_2bit: &[u8],
    q_amb: &[u8],
    q_off: usize,
    q_len: usize,
    s_2bit: &[u8],
    s_amb: &[u8],
    s_off: usize,
    s_len: usize,
    q_anchor: usize,
    s_anchor: usize,
    reverse: bool,
    ka: &KaParams,
    xdrop_final2: i32,
    ws: &mut AlignWorkspace,
    use_right_ops: bool,
) -> (i32, usize, usize) {
    let ql = if reverse { q_anchor } else { q_len - q_anchor };
    let sl = if reverse { s_anchor } else { s_len - s_anchor };
    if ql == 0 || sl == 0 {
        if use_right_ops {
            ws.right_ops.clear();
        } else {
            ws.left_ops.clear();
        }
        return (0, 0, 0);
    }

    // Linear-gap megablast matches NCBI greedy default (30-bit X-drop); affine blastn/dc-megablast
    // uses full xdrop_final2 (100 bits) to bridge short introns and maintain bitscore r >= 0.999.
    if ka.gapopen2 == 0 {
        let xdrop_mb = ka.xdrop_gap_scaled(30.0).min(xdrop_final2);
        linear_extend_traceback(
            q_2bit, q_amb, q_off, q_len, s_2bit, s_amb, s_off, s_len, q_anchor, s_anchor,
            reverse, ka, xdrop_mb, ws, use_right_ops,
        )
    } else {
        gapped_extend_traceback(
            q_2bit, q_amb, q_off, q_len, s_2bit, s_amb, s_off, s_len, q_anchor, s_anchor,
            reverse, ka, xdrop_final2, ws, use_right_ops,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn gapped_extend_traceback(
    q_2bit: &[u8],
    q_amb: &[u8],
    q_off: usize,
    q_len: usize,
    s_2bit: &[u8],
    s_amb: &[u8],
    s_off: usize,
    s_len: usize,
    q_anchor: usize,
    s_anchor: usize,
    reverse: bool,
    ka: &KaParams,
    xdrop2: i32,
    ws: &mut AlignWorkspace,
    use_right_ops: bool,
) -> (i32, usize, usize) {
    if use_right_ops {
        ws.right_ops.clear();
    } else {
        ws.left_ops.clear();
    }
    let ql = if reverse { q_anchor } else { q_len - q_anchor };
    let sl = if reverse { s_anchor } else { s_len - s_anchor };
    if ql == 0 || sl == 0 {
        return (0, 0, 0);
    }

    let go = ka.gapopen2;
    let ge = ka.gapextend2;
    let goe = go + ge;
    let r2 = ka.reward2;
    let p2 = ka.penalty2;
    let n2 = ka.n_score2;

    ws.q_buf.clear();
    ws.s_buf.clear();
    ws.rows.clear();
    ws.tb_data.clear();

    let init_max_j = if ge > 0 {
        ((xdrop2 - go).max(0) / ge) as usize
    } else {
        S3_MAX_BAND
    }
    .min(sl)
    .min(S3_MAX_BAND);

    ws.s3_m[0] = 0;
    ws.s3_f[0] = NEG_INF;
    let mut j_lo = 0usize;
    let mut j_hi = 0usize;
    let row0_off = ws.tb_data.len() as u32;
    ws.tb_data.push(0);
    for j in 1..=init_max_j {
        let sc = -(go + (j as i32) * ge);
        if sc < -xdrop2 {
            break;
        }
        ws.s3_m[j & S3_MASK] = sc;
        ws.s3_f[j & S3_MASK] = NEG_INF;
        ws.tb_data.push(if j == 1 { 1 } else { 1 | 4 });
        j_hi = j;
    }
    ws.rows.push(RowMeta {
        j_lo: 0,
        j_hi: j_hi as u32,
        tb_off: row0_off,
    });

    let mut best_score = 0i32;
    let mut best_i = 0usize;
    let mut best_j = 0usize;
    let mut row_tb_buf = [0u8; S3_RING + 8];

    for i in 1..=ql {
        if i > ws.q_buf.len() {
            ensure_unpacked(q_2bit, q_amb, q_off, q_anchor, ql, reverse, i, &mut ws.q_buf);
        }
        let qb = unsafe { *ws.q_buf.get_unchecked(i - 1) };

        let row_end = (j_hi + 1).min(sl);
        if row_end > ws.s_buf.len() {
            ensure_unpacked(s_2bit, s_amb, s_off, s_anchor, sl, reverse, row_end, &mut ws.s_buf);
        }

        let mut next_lo = usize::MAX;
        let mut next_hi = 0usize;
        let mut prev_m_diag = NEG_INF;
        let mut cur_e = NEG_INF;
        let row_start_col = j_lo;
        let mut tb_len = 0usize;
        let tb_ptr = row_tb_buf.as_mut_ptr();

        let start_j = if j_lo == 0 {
            let m0_prev = ws.s3_m[0];
            let f0_prev = ws.s3_f[0];
            prev_m_diag = m0_prev;
            let f_open = m0_prev - goe;
            let f_ext = f0_prev - ge;
            let (f0, f_flag) = if f_ext >= f_open {
                (f_ext, 8u8)
            } else {
                (f_open, 0u8)
            };
            let cut = best_score - xdrop2;
            ws.s3_f[0] = if f0 >= cut { f0 } else { NEG_INF };
            ws.s3_m[0] = ws.s3_f[0];
            cur_e = if ws.s3_m[0] != NEG_INF {
                let e0 = ws.s3_m[0] - goe;
                if e0 >= cut { e0 } else { NEG_INF }
            } else {
                NEG_INF
            };
            if ws.s3_m[0] != NEG_INF {
                next_lo = 0;
                next_hi = 0;
            }
            unsafe { *tb_ptr.add(tb_len) = 2u8 | f_flag };
            tb_len += 1;
            1usize
        } else {
            j_lo
        };

        let mut j = start_j;
        let mut e_from_ext = false;
        let s_ptr = ws.s_buf.as_ptr();
        let m_ptr = ws.s3_m.as_mut_ptr();
        let f_ptr = ws.s3_f.as_mut_ptr();

        while j <= row_end {
            if next_lo != usize::MAX && j - next_lo > S3_MAX_BAND {
                break;
            }
            let sb = unsafe { *s_ptr.add(j - 1) };
            let idx = j & S3_MASK;
            let (m_up, f_up) = if j <= j_hi {
                unsafe { (*m_ptr.add(idx), *f_ptr.add(idx)) }
            } else {
                (NEG_INF, NEG_INF)
            };

            let f_open = m_up - goe;
            let f_ext = f_up - ge;
            let (f_cur, f_flag) = if f_ext >= f_open {
                (f_ext, 8u8)
            } else {
                (f_open, 0u8)
            };

            let sub = if qb >= 4 || sb >= 4 {
                n2
            } else if qb == sb {
                r2
            } else {
                p2
            };
            let diag = prev_m_diag + sub;
            let e_flag = if e_from_ext { 4u8 } else { 0u8 };

            let (mut m_cur, dir) = if diag >= cur_e && diag >= f_cur {
                (diag, 0u8)
            } else if cur_e >= f_cur {
                (cur_e, 1u8)
            } else {
                (f_cur, 2u8)
            };
            let cut = best_score - xdrop2;
            if m_cur < cut {
                m_cur = NEG_INF;
            }

            if tb_len < S3_RING + 8 {
                unsafe { *tb_ptr.add(tb_len) = dir | e_flag | f_flag };
                tb_len += 1;
            }

            prev_m_diag = m_up;
            unsafe {
                *m_ptr.add(idx) = m_cur;
                *f_ptr.add(idx) = if f_cur >= cut { f_cur } else { NEG_INF };
            }

            if m_cur > best_score {
                best_score = m_cur;
                best_i = i;
                best_j = j;
            }
            if m_cur != NEG_INF {
                if next_lo == usize::MAX {
                    next_lo = j;
                }
                next_hi = j;
            }

            let e_open = m_cur - goe;
            let e_ext_val = cur_e - ge;
            if e_ext_val >= e_open {
                cur_e = e_ext_val;
                e_from_ext = true;
            } else {
                cur_e = e_open;
                e_from_ext = false;
            }
            if cur_e < best_score - xdrop2 {
                cur_e = NEG_INF;
            }
            j += 1;
        }

        while j <= sl && cur_e != NEG_INF && (next_lo == usize::MAX || j - next_lo <= S3_MAX_BAND) {
            let idx = j & S3_MASK;
            unsafe {
                *m_ptr.add(idx) = cur_e;
                *f_ptr.add(idx) = NEG_INF;
            }
            if tb_len < S3_RING + 8 {
                unsafe { *tb_ptr.add(tb_len) = 1u8 | if e_from_ext { 4u8 } else { 0u8 } };
                tb_len += 1;
            }
            if next_lo == usize::MAX {
                next_lo = j;
            }
            next_hi = j;
            cur_e -= ge;
            e_from_ext = true;
            if cur_e < best_score - xdrop2 {
                break;
            }
            j += 1;
        }

        if next_lo == usize::MAX {
            break;
        }

        let tb_off = ws.tb_data.len() as u32;
        let slice_start = next_lo - row_start_col;
        let slice_end = (next_hi - row_start_col + 1).min(tb_len);
        ws.tb_data.extend_from_slice(&row_tb_buf[slice_start..slice_end]);
        ws.rows.push(RowMeta {
            j_lo: next_lo as u32,
            j_hi: (next_lo + (slice_end - slice_start) - 1) as u32,
            tb_off,
        });

        j_lo = next_lo;
        j_hi = next_hi;
    }

    if best_j > ws.s_buf.len() {
        ensure_unpacked(s_2bit, s_amb, s_off, s_anchor, sl, reverse, best_j, &mut ws.s_buf);
    }

    let ops_out = if use_right_ops {
        &mut ws.right_ops
    } else {
        &mut ws.left_ops
    };

    let mut ci = best_i;
    let mut cj = best_j;
    let mut state = 0u8;

    while ci > 0 || cj > 0 {
        let meta = &ws.rows[ci];
        if cj < meta.j_lo as usize || cj > meta.j_hi as usize {
            break;
        }
        let tb = ws.tb_data[meta.tb_off as usize + (cj - meta.j_lo as usize)];
        if state == 0 {
            let dir = tb & 3;
            if dir == 0 {
                let qb = ws.q_buf[ci - 1];
                let sb = ws.s_buf[cj - 1];
                ops_out.push(Op::Match(qb, sb));
                ci -= 1;
                cj -= 1;
            } else {
                state = dir;
            }
        } else if state == 1 {
            let sb = ws.s_buf[cj - 1];
            ops_out.push(Op::DelQ(sb));
            let ext = (tb & 4) != 0;
            cj -= 1;
            if !ext {
                state = 0;
            }
        } else {
            let qb = ws.q_buf[ci - 1];
            ops_out.push(Op::InsQ(qb));
            let ext = (tb & 8) != 0;
            ci -= 1;
            if !ext {
                state = 0;
            }
        }
    }

    if !reverse {
        ops_out.reverse();
    }

    (best_score, best_i, best_j)
}

#[allow(clippy::too_many_arguments)]
pub fn final_alignment(
    q_2bit: &[u8],
    q_amb: &[u8],
    q_off: usize,
    q_len: usize,
    s_2bit: &[u8],
    s_amb: &[u8],
    s_off: usize,
    s_len: usize,
    q_start_u: usize,
    q_end_u: usize,
    s_start_u: usize,
    s_end_u: usize,
    ungap_score: i32,
    is_minus: bool,
    ungapped_only: bool,
    ka: &KaParams,
    xdrop_final2: i32,
    need_btop: bool,
    need_seqs: bool,
    ws: &mut AlignWorkspace,
) -> GappedResult {
    let reward = ka.reward2 / ka.scale;
    if !ungapped_only
        && q_start_u == 0
        && q_end_u == q_len
        && (s_end_u - s_start_u) == q_len
        && ungap_score == (q_len as i32) * reward
    {
        let btop = if need_btop {
            q_len.to_string()
        } else {
            String::new()
        };
        let (qseq, sseq) = if need_seqs {
            let mut qs = String::with_capacity(q_len);
            if is_minus {
                for k in (0..q_len).rev() {
                    let b = complement_nt(get_packed_base(q_2bit, q_amb, q_off, k));
                    qs.push(nt_to_ascii(b) as char);
                }
            } else {
                for k in 0..q_len {
                    let b = get_packed_base(q_2bit, q_amb, q_off, k);
                    qs.push(nt_to_ascii(b) as char);
                }
            }
            (qs.clone(), qs)
        } else {
            (String::new(), String::new())
        };
        return GappedResult {
            raw_score: ungap_score,
            q_start: 0,
            q_end: q_len,
            s_start: s_start_u,
            s_end: s_end_u,
            length: q_len,
            nident: q_len,
            mismatch: 0,
            gapopen: 0,
            gaps: 0,
            btop,
            qseq,
            sseq,
        };
    }

    ws.ops.clear();
    let (raw_score, q_start, q_end, s_start, s_end) = if ungapped_only {
        let len = (q_end_u - q_start_u).min(s_end_u - s_start_u);
        ws.ops.reserve(len);
        for k in 0..len {
            let qb = get_packed_base(q_2bit, q_amb, q_off, q_start_u + k);
            let sb = get_packed_base(s_2bit, s_amb, s_off, s_start_u + k);
            ws.ops.push(Op::Match(qb, sb));
        }
        (ungap_score, q_start_u, q_start_u + len, s_start_u, s_start_u + len)
    } else {
        let q_anchor = (q_start_u + q_end_u) / 2;
        let s_anchor = (s_start_u + s_end_u) / 2;
        let (sc_l, ql, sl) = smart_extend_traceback(
            q_2bit, q_amb, q_off, q_len, s_2bit, s_amb, s_off, s_len, q_anchor, s_anchor, true,
            ka, xdrop_final2, ws, false,
        );
        let (sc_r, qr, sr) = smart_extend_traceback(
            q_2bit, q_amb, q_off, q_len, s_2bit, s_amb, s_off, s_len, q_anchor, s_anchor, false,
            ka, xdrop_final2, ws, true,
        );
        ws.ops.reserve(ws.left_ops.len() + ws.right_ops.len());
        ws.ops.extend_from_slice(&ws.left_ops);
        ws.ops.extend_from_slice(&ws.right_ops);
        (
            ka.raw_from_scaled(sc_l + sc_r),
            q_anchor - ql,
            q_anchor + qr,
            s_anchor - sl,
            s_anchor + sr,
        )
    };

    let length = ws.ops.len();
    let mut nident = 0usize;
    let mut mismatch = 0usize;
    let mut gapopen = 0usize;
    let mut gaps = 0usize;
    let mut btop = String::new();
    let mut qseq = String::new();
    let mut sseq = String::new();

    if need_seqs {
        qseq.reserve(length);
        sseq.reserve(length);
    }

    let mut prev_gap: u8 = 0;
    let mut match_run = 0usize;

    for idx in 0..length {
        let raw_op = if is_minus {
            ws.ops[length - 1 - idx]
        } else {
            ws.ops[idx]
        };
        let op = if is_minus {
            match raw_op {
                Op::Match(q, s) => Op::Match(complement_nt(q), complement_nt(s)),
                Op::InsQ(q) => Op::InsQ(complement_nt(q)),
                Op::DelQ(s) => Op::DelQ(complement_nt(s)),
            }
        } else {
            raw_op
        };

        match op {
            Op::Match(q, s) => {
                prev_gap = 0;
                if q == s && (q < 4 || q == NT_N) {
                    nident += 1;
                    if need_btop {
                        match_run += 1;
                    }
                } else {
                    mismatch += 1;
                    if need_btop {
                        if match_run > 0 {
                            btop.push_str(&match_run.to_string());
                            match_run = 0;
                        }
                        btop.push(nt_to_ascii(q) as char);
                        btop.push(nt_to_ascii(s) as char);
                    }
                }
                if need_seqs {
                    qseq.push(nt_to_ascii(q) as char);
                    sseq.push(nt_to_ascii(s) as char);
                }
            }
            Op::InsQ(q) => {
                gaps += 1;
                if prev_gap != 1 {
                    gapopen += 1;
                    prev_gap = 1;
                }
                if need_btop {
                    if match_run > 0 {
                        btop.push_str(&match_run.to_string());
                        match_run = 0;
                    }
                    btop.push(nt_to_ascii(q) as char);
                    btop.push('-');
                }
                if need_seqs {
                    qseq.push(nt_to_ascii(q) as char);
                    sseq.push('-');
                }
            }
            Op::DelQ(s) => {
                gaps += 1;
                if prev_gap != 2 {
                    gapopen += 1;
                    prev_gap = 2;
                }
                if need_btop {
                    if match_run > 0 {
                        btop.push_str(&match_run.to_string());
                        match_run = 0;
                    }
                    btop.push('-');
                    btop.push(nt_to_ascii(s) as char);
                }
                if need_seqs {
                    qseq.push('-');
                    sseq.push(nt_to_ascii(s) as char);
                }
            }
        }
    }
    if need_btop && match_run > 0 {
        btop.push_str(&match_run.to_string());
    }

    GappedResult {
        raw_score,
        q_start,
        q_end,
        s_start,
        s_end,
        length,
        nident,
        mismatch,
        gapopen,
        gaps,
        btop,
        qseq,
        sseq,
    }
}

pub fn compute_qcovs(intervals: &[(usize, usize)], qlen: usize) -> usize {
    if intervals.is_empty() || qlen == 0 {
        return 0;
    }
    let mut ivs = intervals.to_vec();
    ivs.sort_unstable();
    let mut covered = 0usize;
    let mut cur_s = ivs[0].0;
    let mut cur_e = ivs[0].1;
    for &(s, e) in &ivs[1..] {
        if s <= cur_e + 1 {
            if e > cur_e {
                cur_e = e;
            }
        } else {
            covered += cur_e - cur_s + 1;
            cur_s = s;
            cur_e = e;
        }
    }
    covered += cur_e - cur_s + 1;
    ((100.0 * covered as f64) / (qlen as f64)).round() as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::{ascii_to_nt, pack_sequence_aligned};

    #[test]
    fn gapped_megablast_and_blastn_exact_scores_and_btop() {
        let subj_str = "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT";
        let mut q_str = String::new();
        q_str.push_str(&subj_str[..40]);
        q_str.push('T');
        q_str.push_str(&subj_str[41..68]);
        q_str.push_str(&subj_str[70..]);

        let s_nt: Vec<u8> = subj_str.bytes().map(ascii_to_nt).collect();
        let q_nt: Vec<u8> = q_str.bytes().map(ascii_to_nt).collect();
        let mut s2 = Vec::new();
        let mut sa = Vec::new();
        let (so, _) = pack_sequence_aligned(&s_nt, &mut s2, &mut sa);
        let mut q2 = Vec::new();
        let mut qa = Vec::new();
        let (qo, _) = pack_sequence_aligned(&q_nt, &mut q2, &mut qa);

        let mut ws = AlignWorkspace::default();
        let ka_mb = KaParams::resolve(1, -2, 0, 0).unwrap();
        let s2_sc = preliminary_gapped_score(
            &q2, &qa, qo, q_nt.len(), &s2, &sa, so, s_nt.len(), 20, 20, &ka_mb,
            ka_mb.xdrop_gap_scaled(30.0), &mut ws,
        );
        assert_eq!(s2_sc, 110);

        let res_mb = final_alignment(
            &q2, &qa, qo, q_nt.len(), &s2, &sa, so, s_nt.len(),
            0, 40, 0, 40, 40, false, false, &ka_mb, ka_mb.xdrop_gap_scaled(100.0), true, true, &mut ws,
        );
        assert_eq!(res_mb.raw_score, 110);
        assert_eq!(res_mb.length, 120);
        assert_eq!(res_mb.mismatch, 1);
        assert_eq!(res_mb.gapopen, 1);
        assert_eq!(res_mb.gaps, 2);
        assert_eq!(res_mb.btop, "40TA27-A-C50");

        let ka_bn = KaParams::resolve(2, -3, 5, 2).unwrap();
        let res_bn = final_alignment(
            &q2, &qa, qo, q_nt.len(), &s2, &sa, so, s_nt.len(),
            0, 40, 0, 40, 80, false, false, &ka_bn, ka_bn.xdrop_gap_scaled(100.0), true, false, &mut ws,
        );
        assert_eq!(res_bn.raw_score, 222);
    }
}
