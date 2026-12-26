//! Multi-query preliminary search on the CPU: one subject scan serves a whole group of queries.
//!
//! blastp concatenates the queries of a batch and scans every subject once against the
//! combined lookup table. This module does the same for groups of queries small enough that
//! the combined diagonal array stays in L1: the group's lookup cells are the members' cells
//! back to back (each member's entries keep their order), and the concatenated diagonal array
//! is shared. Per member the sequence of word-finder operations is exactly the per-query one
//! (`ungapped::aa_word_finder`, two-hit mode):
//!
//! * a member sees its own hits in the same order (subject offset, then cell order);
//! * on a concatenated diagonal, hits of member B come after hits of the member A before it,
//!   so a last hit that lies outside the member means "no hit yet on this diagonal" and the
//!   hit starts fresh, like blastp's own context check in s_BlastAaWordFinder_TwoHit;
//! * extensions are bounded by the member's own sequence, so a right extension never marks
//!   diagonal positions of the next member.
//!
//! Initial hits then go through the unchanged per-query gapped stage.

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::db::SubjectSource;
use crate::lookup::{Matrix32, PV_ARRAY_BTS};
use crate::prelim::{PrelimCollector, PrelimSearcher, SharedCollectors, Workspace, MAX_DBSEQ_LEN};
use crate::simd::{
    bp_two_hit_group_d16_dispatch, bp_two_hit_group_dispatch, try_pack_matrix32_i8, BpGroupView, BpRawHit, BpSmallCell,
};
use crate::types::{InitHsp, UngappedData};
use crate::ungapped::{init_hitlist_sort_by_score, UngappedCutoffs};

const INT4_MAX: i32 = i32::MAX;
/// Largest concatenated group length (members plus one separator each) such that the
/// compact 16-bit diagonal array (next power of two >= length + window) is 16384 entries (32 KB,
/// keeping an entire 10k-residue default query batch in a single DB scan) for window 40.
const DEFAULT_GROUP_RESIDUES: usize = 16344;
const SUBJECT_CHUNK: usize = 512;

/// The combined lookup table of a group of queries.
pub struct QueryGroup {
    /// Indices into the searcher slice.
    pub members: Vec<usize>,
    /// Concatenated offset of each member's first residue.
    pub(crate) qstart: Vec<i32>,
    /// Member (local index) of every concatenated position.
    pub(crate) member_of: Vec<u32>,
    pub(crate) member_of_u16: Vec<u16>,
    pub(crate) pv: Vec<u32>,
    pub(crate) start: Vec<u32>,
    pub(crate) entries: Vec<u32>,
    pub(crate) entries_u16: Vec<u16>,
    pub(crate) smallbone: Vec<BpSmallCell>,
    pub(crate) overflow_u16: Vec<u16>,
    pub(crate) diag_len: usize,
    pub(crate) diag_mask: i32,
}

/// Whether the group scanner reproduces `PrelimSearcher::search_subject` for these searchers.
pub fn supported(searchers: &[PrelimSearcher]) -> bool {
    let Some(first) = searchers.first() else { return false };
    searchers.iter().all(|s| {
        s.window_size > 0
            && s.lookup.word_length == first.lookup.word_length
            && s.lookup.charsize == first.lookup.charsize
            && s.lookup.mask == first.lookup.mask
            && s.lookup.start.len() == first.lookup.start.len()
            && s.window_size == first.window_size
            && *s.lookup.matrix == *first.lookup.matrix
    })
}

fn group_residues() -> usize {
    std::env::var("BLASTP_FAST_GROUP_RESIDUES")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .filter(|&v: &usize| v >= 64)
        .unwrap_or(DEFAULT_GROUP_RESIDUES)
}

/// Splits the searchers (in order) into groups of at most `group_residues()` concatenated
/// residues; a longer query forms a group of its own.
pub fn build_groups(searchers: &[PrelimSearcher]) -> Vec<QueryGroup> {
    build_groups_cap(searchers, group_residues())
}

/// `build_groups` with an explicit cap on the concatenated length.
pub fn build_groups_cap(searchers: &[PrelimSearcher], cap: usize) -> Vec<QueryGroup> {
    let mut groups = Vec::new();
    let mut cur: Vec<usize> = Vec::new();
    let mut len = 0usize;
    for (i, s) in searchers.iter().enumerate() {
        let l = s.query.len() + 1;
        if !cur.is_empty() && len + l > cap {
            groups.push(QueryGroup::new(searchers, std::mem::take(&mut cur)));
            len = 0;
        }
        cur.push(i);
        len += l;
    }
    if !cur.is_empty() {
        groups.push(QueryGroup::new(searchers, cur));
    }
    groups
}

impl QueryGroup {
    fn new(searchers: &[PrelimSearcher], members: Vec<usize>) -> QueryGroup {
        let first = &searchers[members[0]].lookup;
        let nbackbone = first.start.len() - 1;
        // Padded to every masked index so the scan needs no bounds checks.
        let ncell = first.mask as usize + 1;
        let mut qstart = Vec::with_capacity(members.len());
        let mut member_of = Vec::new();
        let mut total = 0usize;
        for (k, &m) in members.iter().enumerate() {
            qstart.push(total as i32);
            let l = searchers[m].query.len() + 1;
            member_of.resize(member_of.len() + l, k as u32);
            total += l;
        }
        let mut start = Vec::with_capacity(ncell + 1);
        let mut entries = Vec::new();
        let mut pv = vec![0u32; (ncell >> PV_ARRAY_BTS).max(first.pv.len())];
        for cell in 0..ncell {
            start.push(entries.len() as u32);
            if cell >= nbackbone {
                continue;
            }
            for (k, &m) in members.iter().enumerate() {
                let lk = &searchers[m].lookup;
                let base = qstart[k] as u32;
                entries.extend(lk.cell(cell as u32).iter().map(|&q| base + q));
            }
        }
        start.push(entries.len() as u32);
        for &m in &members {
            for (d, &w) in pv.iter_mut().zip(&searchers[m].lookup.pv) {
                *d |= w;
            }
        }
        let window = searchers[members[0]].window_size as usize;
        let mut diag_len = 1usize;
        while diag_len < total + window {
            diag_len <<= 1;
        }
        let entries_u16: Vec<u16> = if total <= u16::MAX as usize {
            entries.iter().map(|&e| e as u16).collect()
        } else {
            Vec::new()
        };
        let (smallbone, overflow_u16) = if !entries_u16.is_empty() {
            let mut sb = vec![BpSmallCell::default(); ncell];
            let mut ovf = Vec::new();
            for cell in 0..ncell {
                let a = start[cell] as usize;
                let b = start[cell + 1] as usize;
                let cnt = b - a;
                if cnt == 0 {
                    continue;
                }
                if cnt <= 3 {
                    let mut inline_qc = [0u16; 3];
                    inline_qc[..cnt].copy_from_slice(&entries_u16[a..a + cnt]);
                    sb[cell] = BpSmallCell { count: cnt as u16, inline_qc };
                } else {
                    let off = ovf.len() as u32;
                    ovf.extend_from_slice(&entries_u16[a..b]);
                    sb[cell] = BpSmallCell {
                        count: cnt as u16,
                        inline_qc: [(off & 0xFFFF) as u16, (off >> 16) as u16, 0],
                    };
                }
            }
            (sb, ovf)
        } else {
            (Vec::new(), Vec::new())
        };
        let member_of_u16: Vec<u16> = member_of.iter().map(|&m| m as u16).collect();
        QueryGroup {
            members,
            qstart,
            member_of,
            member_of_u16,
            pv,
            start,
            entries,
            entries_u16,
            smallbone,
            overflow_u16,
            diag_len,
            diag_mask: diag_len as i32 - 1,
        }
    }
}

/// Per-thread state for one group.
struct GroupScratch {
    /// Compact 16-bit concatenated diagonal array (`(flag << 15) | last_hit_abs`), 2x smaller in L1d.
    diag16: Vec<u16>,
    offset16: i32,
    /// Fallback 32-bit diagonal array (lazily allocated only for subjects >= ~32k aa).
    diag: Vec<i32>,
    offset: i32,
    hits: Vec<Vec<InitHsp>>,
    touched: Vec<u32>,
    ws: Vec<Option<Workspace>>,
    qseqs: Vec<*const u8>,
    qlens: Vec<i32>,
    x_dropoffs: Vec<i32>,
    cutoff_scores: Vec<i32>,
    all_fixed: bool,
}

impl GroupScratch {
    fn new(g: &QueryGroup, searchers: &[PrelimSearcher], fixed: &[Option<UngappedCutoffs>], window: i32) -> GroupScratch {
        let n = g.members.len();
        let qseqs = g.members.iter().map(|&m| searchers[m].query.as_ptr()).collect();
        let qlens = g.members.iter().map(|&m| searchers[m].query.len() as i32).collect();
        let mut x_dropoffs = Vec::with_capacity(n);
        let mut cutoff_scores = Vec::with_capacity(n);
        let all_fixed = g.members.iter().all(|&m| fixed[m].is_some());
        if all_fixed {
            for &m in &g.members {
                let cut = fixed[m].unwrap();
                x_dropoffs.push(cut.x_dropoff);
                cutoff_scores.push(cut.cutoff_score);
            }
        }
        GroupScratch {
            diag16: vec![0; g.diag_len],
            offset16: window,
            diag: Vec::new(),
            offset: window,
            hits: vec![Vec::new(); n],
            touched: Vec::new(),
            ws: (0..n).map(|_| None).collect(),
            qseqs,
            qlens,
            x_dropoffs,
            cutoff_scores,
            all_fixed,
        }
    }

    /// Port of Blast_ExtendWordExit / s_BlastDiagClear on the 32-bit fallback table.
    fn exit32(&mut self, subject_length: i32, window: i32) {
        if self.offset >= INT4_MAX / 4 {
            self.offset = window;
            self.diag.fill((-window) << 1);
        } else {
            self.offset += subject_length + window;
        }
    }
}

unsafe extern "C" fn emit_raw_hit(ctx: *mut c_void, h: BpRawHit) {
    let sc = &mut *(ctx as *mut GroupScratch);
    let m = h.member as usize;
    let hits = sc.hits.get_unchecked_mut(m);
    if hits.is_empty() {
        sc.touched.push(m as u32);
    }
    hits.push(InitHsp {
        q_off: h.q_off,
        s_off: h.s_off,
        ungapped: Some(UngappedData {
            q_start: h.q_start,
            s_start: h.s_start,
            length: h.length,
            score: h.score,
        }),
    });
}

/// s_BlastAaWordFinder_TwoHit for every member of `g` against one subject (dispatched to
/// C11 AVX-512 / AVX2 / scalar kernel).
fn two_hit_group(
    g: &QueryGroup,
    searchers: &[PrelimSearcher],
    matrix8: Option<&[[i8; 32]; 32]>,
    matrix: &Matrix32,
    subject: &[u8],
    sc: &mut GroupScratch,
) {
    let lk0 = &searchers[g.members[0]].lookup;
    let w = lk0.word_length;
    let window = searchers[g.members[0]].window_size;
    let slen = subject.len() as i32;
    if subject.len() < w {
        return;
    }
    assert!(
        sc.diag16.len() == g.diag_mask as usize + 1
            && g.start.len() == lk0.mask as usize + 2
            && g.pv.len() << PV_ARRAY_BTS > lk0.mask as usize
    );
    let use_u16 = !g.entries_u16.is_empty();
    let use_d16 = slen + 2 * window < 32700;
    if use_d16 && sc.offset16 + slen + window >= 32700 {
        sc.diag16.fill(0);
        sc.offset16 = window;
    }
    let diag_offset = if use_d16 {
        sc.offset16
    } else {
        if sc.diag.is_empty() {
            sc.diag.resize(g.diag_len, 0);
            sc.offset = window;
        }
        sc.offset
    };
    let view = BpGroupView {
        pv: g.pv.as_ptr(),
        start: g.start.as_ptr(),
        entries_u16: if use_u16 { g.entries_u16.as_ptr() } else { std::ptr::null() },
        entries_u32: g.entries.as_ptr(),
        smallbone: if !g.smallbone.is_empty() { g.smallbone.as_ptr() } else { std::ptr::null() },
        overflow_u16: if !g.overflow_u16.is_empty() { g.overflow_u16.as_ptr() } else { std::ptr::null() },
        member_of: g.member_of_u16.as_ptr(),
        qstart: g.qstart.as_ptr(),
        qseqs: sc.qseqs.as_ptr(),
        qlens: sc.qlens.as_ptr(),
        x_dropoffs: sc.x_dropoffs.as_ptr(),
        cutoff_scores: sc.cutoff_scores.as_ptr(),
        matrix8: matrix8.map_or(std::ptr::null(), |m| m.as_ptr() as *const i8),
        matrix32: matrix.as_ptr() as *const i32,
        word_length: w as i32,
        charsize: lk0.charsize as i32,
        mask: lk0.mask,
        window,
        diag_mask: g.diag_mask,
        diag_offset,
        use_u16: use_u16 as i32,
    };
    if use_d16 {
        let diag_ptr = sc.diag16.as_mut_ptr();
        unsafe {
            bp_two_hit_group_d16_dispatch(
                &view,
                subject.as_ptr(),
                slen,
                diag_ptr,
                emit_raw_hit,
                sc as *mut GroupScratch as *mut c_void,
            );
        }
        sc.offset16 += slen + window;
    } else {
        let diag_ptr = sc.diag.as_mut_ptr();
        unsafe {
            bp_two_hit_group_dispatch(
                &view,
                subject.as_ptr(),
                slen,
                diag_ptr,
                emit_raw_hit,
                sc as *mut GroupScratch as *mut c_void,
            );
        }
        sc.exit32(slen, window);
    }
}

/// Preliminary search for every query of a batch on CPU threads, one subject scan per group.
/// Requires `supported(searchers)`.
pub fn prelim_groups(searchers: &[PrelimSearcher], subjects: &(dyn SubjectSource + Sync), threads: usize) -> Vec<PrelimCollector> {
    let groups = build_groups(searchers);
    let n = subjects.num_seqs();
    let chunks = n.div_ceil(SUBJECT_CHUNK);
    let total = chunks * groups.len();
    let next = AtomicUsize::new(0);
    let fixed: Vec<Option<UngappedCutoffs>> = searchers
        .iter()
        .map(|s| s.fixed_word_cutoffs().map(|(x_dropoff, cutoff_score)| UngappedCutoffs { x_dropoff, cutoff_score }))
        .collect();
    let matrix: &Matrix32 = &searchers[0].lookup.matrix;
    let matrix8 = try_pack_matrix32_i8(matrix);
    let window = searchers[0].window_size;
    let shared = SharedCollectors::new(searchers);
    let worker = || {
        let mut scratch: Vec<Option<GroupScratch>> = (0..groups.len()).map(|_| None).collect();
        let mut cols = shared.local();
        loop {
            let item = next.fetch_add(1, Ordering::Relaxed);
            if item >= total {
                break;
            }
            let gi = item / chunks;
            let c = item % chunks;
            let g = &groups[gi];
            let sc = scratch[gi].get_or_insert_with(|| GroupScratch::new(g, searchers, &fixed, window));
            for oid in c * SUBJECT_CHUNK..((c + 1) * SUBJECT_CHUNK).min(n) {
                let subject = subjects.seq(oid as u32);
                assert!(subject.len() <= MAX_DBSEQ_LEN, "subject longer than MAX_DBSEQ_LEN needs chunking, which is not ported");
                if !sc.all_fixed {
                    sc.x_dropoffs.clear();
                    sc.cutoff_scores.clear();
                    for &m in &g.members {
                        let cut = fixed[m].unwrap_or_else(|| searchers[m].word_cutoffs(subject.len()));
                        sc.x_dropoffs.push(cut.x_dropoff);
                        sc.cutoff_scores.push(cut.cutoff_score);
                    }
                }
                two_hit_group(g, searchers, matrix8.as_ref(), matrix, subject, sc);
                let touched = std::mem::take(&mut sc.touched);
                for &k in &touched {
                    let k = k as usize;
                    let m = g.members[k];
                    let srch = &searchers[m];
                    let mut hits = std::mem::take(&mut sc.hits[k]);
                    init_hitlist_sort_by_score(&mut hits);
                    let ws = sc.ws[k].get_or_insert_with(|| srch.new_workspace());
                    if let Some(list) = srch.search_subject_from_hits_ref(ws, oid as u32, subject, &hits) {
                        cols.add(m, list);
                    }
                    hits.clear();
                    sc.hits[k] = hits;
                }
                sc.touched = touched;
                sc.touched.clear();
            }
        }
    };
    if threads <= 1 {
        worker();
    } else {
        std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(worker);
            }
        });
    }
    shared.into_inner()
}
