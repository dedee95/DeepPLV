//! CUDA backend, loaded at runtime with dlopen (the binary itself never links
//! CUDA). Library search order: `$PF_CUDA_LIB`, then next to the executable
//! (`.`, `../lib`, `../lib/prodigal-fast`): `libprodigal_fast_cuda13.so`
//! (CUDA 13: sm_75..sm_120 + compute_120 PTX), then
//! `libprodigal_fast_cuda12.so` (CUDA 12: sm_75..sm_90 + compute_90 PTX).
//! Any failure (no library, no driver, no visible device) means CPU.
//!
//! The GPU scores (sequence, model) pairs of metagenomic mode (see
//! cuda/prodigal_cuda.cu and src/mscore.rs); results are bit-identical to the
//! CPU path, which remains the reference.

use crate::pipeline::{Device, Group, MetaModels};
use std::ffi::{c_char, c_int, c_void, CString};

#[repr(C)]
struct PfModels {
    nm: i32,
    dc: *const f64,
    mot_wt: *const f64,
    rbs_wt: *const f64,
    rank: *const u8,
    upsw: *const f64,
    type_wt: *const f64,
    st_wt: *const f64,
    no_mot: *const f64,
    uses_sd: *const i32,
    lf_tab: *const f64,
    lf_big: *const f64,
}

#[repr(C)]
struct PfBatch {
    ng: i32,
    closed: i32,
    nnodes: u64,
    g_slen: *const i32,
    g_node: *const u64,
    lite: *const crate::mscore::Lite,
    ch_term: *const u64,
    terms: *const u16,
    ch_ev: *const u64,
    events: *const u32,
    fl_off: *const u64,
    fl: *const u32,
    mask_off: *const u64,
    masks: *const u32,
    mot_off: *const u64,
    mot: *const u32,
    ups: *const u8,
    npair: i32,
    pair_g: *const i32,
    pair_m: *const i32,
    pair_conv: *const u8,
    pair_out: *const u64,
    nout: u64,
    dp_kind: *const u8,
    dp_min: *const u32,
    dp_r: *const u32,
    dp_pos: *const u32,
    dp_loff: *const u64,
    dp_list: *const u32,
    dp_lval: *const i32,
    pair_lsc: *const u64,
    nlsc: u64,
    g_mbase: *const u64,
    g_obase: *const u64,
}

type InitFn = unsafe extern "C" fn(c_int, *const PfModels, *mut c_char, c_int) -> *mut c_void;
type LoadFn = unsafe extern "C" fn(*mut c_void, *const PfBatch) -> c_int;
type RunFn = unsafe extern "C" fn(*mut c_void, *const PfBatch, *mut f64, *mut f64, *mut f64, *mut f64, *mut f64) -> c_int;
type MemFn = unsafe extern "C" fn(*mut c_void) -> usize;

pub struct Gpu {
    ctx: *mut c_void,
    load: LoadFn,
    run: RunFn,
    mem: MemFn,
    pub info: String,
    pub lib: String,
    lock: std::sync::Mutex<()>,
}

// The context is only used under `lock`.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

fn candidates() -> Vec<std::path::PathBuf> {
    let mut v = Vec::new();
    if let Some(p) = std::env::var_os("PF_CUDA_LIB") {
        v.push(std::path::PathBuf::from(p));
        return v;
    }
    let names = ["libprodigal_fast_cuda13.so", "libprodigal_fast_cuda12.so"];
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let exe = std::fs::canonicalize(&exe).unwrap_or(exe);
        if let Some(d) = exe.parent() {
            dirs.extend([d.to_path_buf(), d.join("../lib"), d.join("../lib/prodigal-fast")]);
        }
    }
    // when embedded through libprodigal_fast.so: next to that library
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    if unsafe { libc::dladdr(candidates as *const c_void, &mut info) } != 0 && !info.dli_fname.is_null() {
        let p = std::path::PathBuf::from(unsafe { std::ffi::CStr::from_ptr(info.dli_fname) }.to_string_lossy().into_owned());
        let p = std::fs::canonicalize(&p).unwrap_or(p);
        if let Some(d) = p.parent() {
            if !dirs.iter().any(|x| x == d) {
                dirs.push(d.to_path_buf());
            }
        }
    }
    for d in dirs {
        for n in names {
            v.push(d.join(n));
        }
    }
    v
}

unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Option<T> {
    let c = CString::new(name).ok()?;
    let p = libc::dlsym(h, c.as_ptr());
    if p.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy::<*mut c_void, T>(&p))
    }
}

/// Owned host copies of the model tables (kept alive across init only).
fn model_tables(mm: &MetaModels) -> (Vec<f64>, Vec<f64>, Vec<u8>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<i32>, Vec<f64>, Vec<f64>) {
    let nm = mm.bins.len();
    let mut mot = Vec::with_capacity(nm * 65536);
    let mut rbs = Vec::with_capacity(nm * 28);
    let mut rank = Vec::with_capacity(nm * 28);
    let mut upsw = Vec::with_capacity(nm * 128);
    let mut tw = Vec::with_capacity(nm * 3);
    let (mut st, mut nmot, mut usd, mut big) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut tab = Vec::with_capacity(nm * 1001);
    for (m, b) in mm.bins.iter().enumerate() {
        let t = &b.tinf;
        mot.extend_from_slice(&t.mot_wt[..65536]);
        rbs.extend_from_slice(&t.rbs_wt);
        rank.extend_from_slice(&mm.rank[m]);
        for c in 0..32 {
            for k in 0..4 {
                upsw.push(0.4 * t.st_wt * t.ups_comp[c][k]);
            }
        }
        tw.extend_from_slice(&t.type_wt);
        st.push(t.st_wt);
        nmot.push(t.no_mot);
        usd.push(t.uses_sd);
        tab.extend_from_slice(&mm.lf[m].tab);
        big.push(mm.lf[m].big);
    }
    (mot, rbs, rank, upsw, tw, st, nmot, usd, tab, big)
}

pub fn init(dev: Device, quiet: bool, mm: Option<&MetaModels>) -> Option<Gpu> {
    if dev == Device::Cpu {
        return None;
    }
    let mm = mm?; // the GPU accelerates metagenomic mode only
    let (mot, rbs, rank, upsw, tw, st, nmot, usd, tab, big) = model_tables(mm);
    let hm = PfModels {
        nm: mm.bins.len() as i32,
        dc: mm.dc_all.as_ptr(),
        mot_wt: mot.as_ptr(),
        rbs_wt: rbs.as_ptr(),
        rank: rank.as_ptr(),
        upsw: upsw.as_ptr(),
        type_wt: tw.as_ptr(),
        st_wt: st.as_ptr(),
        no_mot: nmot.as_ptr(),
        uses_sd: usd.as_ptr(),
        lf_tab: tab.as_ptr(),
        lf_big: big.as_ptr(),
    };
    for path in candidates() {
        let Ok(cp) = CString::new(path.to_string_lossy().as_bytes()) else { continue };
        let h = unsafe { libc::dlopen(cp.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if h.is_null() {
            continue;
        }
        let f = unsafe {
            (
                sym::<InitFn>(h, "pf_cuda_init"),
                sym::<LoadFn>(h, "pf_cuda_load"),
                sym::<RunFn>(h, "pf_cuda_run"),
                sym::<MemFn>(h, "pf_cuda_mem_used"),
            )
        };
        let (Some(fi), Some(fl), Some(fr), Some(fm)) = f else {
            unsafe { libc::dlclose(h) };
            continue;
        };
        let mut buf = vec![0 as c_char; 512];
        let ctx = unsafe { fi(0, &hm, buf.as_mut_ptr(), buf.len() as c_int) };
        if ctx.is_null() {
            // keep the library mapped: a CUDA runtime may not be unloadable
            continue;
        }
        let info = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned();
        return Some(Gpu { ctx, load: fl, run: fr, mem: fm, info, lib: path.display().to_string(), lock: std::sync::Mutex::new(()) });
    }
    if dev == Device::Cuda && !quiet {
        eprint!("Warning: --device cuda requested but no usable CUDA device/library; using the CPU.\n");
    }
    None
}

impl Gpu {
    pub fn mem_used(&self) -> usize {
        unsafe { (self.mem)(self.ctx) }
    }
}

/// Whether a group can be scored on the GPU: all length factors tabulated
/// (integral gsize) and small enough for one GPU thread's sequential DP.
pub fn eligible(grp: &Group) -> bool {
    grp.lite.len() <= MAX_GPU_NODES
        && grp.lite.iter().all(|l| {
            if l.flags & crate::mscore::F_STOP != 0 {
                return true;
            }
            let g = crate::mscore::gsize_of(l);
            g > 1000.0 || (g as usize) as f64 == g
        })
}

/// Sequences with more nodes than this run on the CPU (concurrently).
pub const MAX_GPU_NODES: usize = 60_000;

/// Group data of a batch in the flat device layout.
#[derive(Default)]
pub struct Flat {
    ng: usize,
    g_slen: Vec<i32>,
    g_node: Vec<u64>,
    lite: Vec<crate::mscore::Lite>,
    ch_term: Vec<u64>,
    terms: Vec<u16>,
    ch_ev: Vec<u64>,
    events: Vec<u32>,
    fl_off: Vec<u64>,
    fl: Vec<u32>,
    mask_off: Vec<u64>,
    masks: Vec<u32>,
    mot_off: Vec<u64>,
    mot: Vec<u32>,
    ups: Vec<u8>,
    dp_kind: Vec<u8>,
    dp_min: Vec<u32>,
    dp_r: Vec<u32>,
    dp_pos: Vec<u32>,
    dp_loff: Vec<u64>,
    dp_list: Vec<u32>,
    dp_lval: Vec<i32>,
    /// per group: base of its masks (pairs) / motif entries
    g_mbase: Vec<u64>,
    g_obase: Vec<u64>,
    /// per group: node count and DP list scratch
    pub nn: Vec<usize>,
    pub nl: Vec<usize>,
}

impl Flat {
    pub fn new() -> Flat {
        Flat { g_node: vec![0], ch_term: vec![0], ch_ev: vec![0], fl_off: vec![0], dp_loff: vec![0], ..Default::default() }
    }

    /// Append a group; returns its index.
    pub fn push(&mut self, g: &Group) -> usize {
        self.g_slen.push(g.slen);
        self.g_mbase.push(self.masks.len() as u64 / 2);
        self.g_obase.push(self.mot.len() as u64);
        self.lite.extend_from_slice(&g.lite);
        self.g_node.push(self.lite.len() as u64);
        for c in 0..6 {
            let (t, e) = g.chains.chain(c);
            self.terms.extend_from_slice(t);
            self.ch_term.push(self.terms.len() as u64);
            for &[end, node] in e {
                self.events.push(end);
                self.events.push(node);
            }
            self.ch_ev.push((self.events.len() / 2) as u64);
        }
        for f in 0..3 {
            self.fl.extend_from_slice(&g.frames.fwd[f]);
            self.fl_off.push(self.fl.len() as u64);
        }
        for f in 0..3 {
            self.fl.extend_from_slice(&g.frames.rev[f]);
            self.fl_off.push(self.fl.len() as u64);
        }
        g.export_scoring(&mut self.mask_off, &mut self.masks, &mut self.mot_off, &mut self.mot, &mut self.ups);
        g.plan.export(
            &mut self.dp_kind,
            &mut self.dp_min,
            &mut self.dp_r,
            &mut self.dp_pos,
            &mut self.dp_loff,
            &mut self.dp_list,
            &mut self.dp_lval,
        );
        self.nn.push(g.lite.len());
        self.nl.push(g.plan.list_scratch());
        self.ng += 1;
        self.ng - 1
    }

    fn batch(&self, closed: bool) -> PfBatch {
        PfBatch {
            ng: self.ng as i32,
            closed: closed as i32,
            nnodes: self.lite.len() as u64,
            g_slen: self.g_slen.as_ptr(),
            g_node: self.g_node.as_ptr(),
            lite: self.lite.as_ptr(),
            ch_term: self.ch_term.as_ptr(),
            terms: self.terms.as_ptr(),
            ch_ev: self.ch_ev.as_ptr(),
            events: self.events.as_ptr(),
            fl_off: self.fl_off.as_ptr(),
            fl: self.fl.as_ptr(),
            mask_off: self.mask_off.as_ptr(),
            masks: self.masks.as_ptr(),
            mot_off: self.mot_off.as_ptr(),
            mot: self.mot.as_ptr(),
            ups: self.ups.as_ptr(),
            npair: 0,
            pair_g: std::ptr::null(),
            pair_m: std::ptr::null(),
            pair_conv: std::ptr::null(),
            pair_out: std::ptr::null(),
            nout: 0,
            dp_kind: self.dp_kind.as_ptr(),
            dp_min: self.dp_min.as_ptr(),
            dp_r: self.dp_r.as_ptr(),
            dp_pos: self.dp_pos.as_ptr(),
            dp_loff: self.dp_loff.as_ptr(),
            dp_list: self.dp_list.as_ptr(),
            dp_lval: self.dp_lval.as_ptr(),
            pair_lsc: std::ptr::null(),
            nlsc: 0,
            g_mbase: self.g_mbase.as_ptr(),
            g_obase: self.g_obase.as_ptr(),
        }
    }

    /// Concatenate Flats built independently (per sequence, in parallel).
    /// Per-node offsets are group-local, so the bulk arrays are plain copies
    /// (done in parallel into disjoint ranges); only the small per-group
    /// prefix arrays are rebased.
    pub fn merge(parts: &[Flat], threads: usize) -> Flat {
        let mut f = Flat::new();
        let rebase = |dst: &mut Vec<u64>, get: &dyn Fn(&Flat) -> &[u64]| {
            for p in parts {
                let src = get(p);
                let b = *dst.last().unwrap();
                dst.extend(src[1..].iter().map(|&x| x + b));
            }
        };
        rebase(&mut f.g_node, &|p| &p.g_node);
        rebase(&mut f.ch_term, &|p| &p.ch_term);
        rebase(&mut f.ch_ev, &|p| &p.ch_ev);
        rebase(&mut f.fl_off, &|p| &p.fl_off);
        rebase(&mut f.dp_loff, &|p| &p.dp_loff);
        let (mut mb, mut ob) = (0u64, 0u64);
        for p in parts {
            f.g_slen.extend_from_slice(&p.g_slen);
            f.g_mbase.extend(p.g_mbase.iter().map(|&x| x + mb));
            f.g_obase.extend(p.g_obase.iter().map(|&x| x + ob));
            mb += p.masks.len() as u64 / 2;
            ob += p.mot.len() as u64;
            f.nn.extend_from_slice(&p.nn);
            f.nl.extend_from_slice(&p.nl);
            f.ng += p.ng;
        }
        fn cat<T: Copy + Send + Sync>(parts: &[Flat], threads: usize, get: impl Fn(&Flat) -> &Vec<T> + Sync) -> Vec<T> {
            let mut off = Vec::with_capacity(parts.len() + 1);
            off.push(0usize);
            for p in parts {
                off.push(off.last().unwrap() + get(p).len());
            }
            let n = *off.last().unwrap();
            let mut v: Vec<T> = Vec::with_capacity(n);
            struct P<T>(*mut T);
            unsafe impl<T> Sync for P<T> {}
            unsafe impl<T> Send for P<T> {}
            let dst = P(v.as_mut_ptr());
            let dst = &dst;
            crate::pool::par_map(parts.len(), threads, |k| {
                let src = get(&parts[k]);
                // disjoint ranges of the reserved buffer
                unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.0.add(off[k]), src.len()) };
            });
            unsafe { v.set_len(n) };
            v
        }
        f.lite = cat(parts, threads, |p| &p.lite);
        f.terms = cat(parts, threads, |p| &p.terms);
        f.events = cat(parts, threads, |p| &p.events);
        f.fl = cat(parts, threads, |p| &p.fl);
        f.mask_off = cat(parts, threads, |p| &p.mask_off);
        f.masks = cat(parts, threads, |p| &p.masks);
        f.mot_off = cat(parts, threads, |p| &p.mot_off);
        f.mot = cat(parts, threads, |p| &p.mot);
        f.ups = cat(parts, threads, |p| &p.ups);
        f.dp_kind = cat(parts, threads, |p| &p.dp_kind);
        f.dp_min = cat(parts, threads, |p| &p.dp_min);
        f.dp_r = cat(parts, threads, |p| &p.dp_r);
        f.dp_pos = cat(parts, threads, |p| &p.dp_pos);
        f.dp_list = cat(parts, threads, |p| &p.dp_list);
        f.dp_lval = cat(parts, threads, |p| &p.dp_lval);
        f
    }

    /// Move out everything the device holds after a load (only the
    /// per-group counts are needed to run pairs).
    pub fn take_bulk(&mut self) -> Flat {
        let keep = Flat { ng: self.ng, nn: std::mem::take(&mut self.nn), nl: std::mem::take(&mut self.nl), ..Default::default() };
        std::mem::replace(self, keep)
    }

    pub fn ngroups(&self) -> usize {
        self.ng
    }

}

/// Node scores of the pairs of one run (verification mode).
pub struct NodeScores {
    pub c: Vec<f64>,
    pub s: Vec<f64>,
    pub r: Vec<f64>,
    pub u: Vec<f64>,
}

impl Gpu {
    /// Upload a batch's groups (resident until the next load).
    pub fn load(&self, flat: &Flat, closed: bool) -> bool {
        let b = flat.batch(closed);
        let _g = self.lock.lock().unwrap();
        unsafe { (self.load)(self.ctx, &b) == 0 }
    }

    /// Path scores of (group, model, converted) pairs of the loaded batch.
    /// With `want_nodes`, also the per-node scores (pairs concatenated).
    pub fn run(&self, flat: &Flat, pairs: &[(usize, usize, bool)], want_nodes: bool) -> Option<(Vec<f64>, Option<NodeScores>)> {
        let mut pg = Vec::with_capacity(pairs.len());
        let mut pm = Vec::with_capacity(pairs.len());
        let mut pc = Vec::with_capacity(pairs.len());
        let mut po = Vec::with_capacity(pairs.len());
        let mut pl = Vec::with_capacity(pairs.len());
        let (mut nout, mut nlsc) = (0u64, 0u64);
        for &(g, m, conv) in pairs {
            pg.push(g as i32);
            pm.push(m as i32);
            pc.push(conv as u8);
            po.push(nout);
            pl.push(nlsc);
            nout += flat.nn[g] as u64;
            nlsc += flat.nl[g] as u64;
        }
        let mut b = flat.batch(false);
        b.npair = pairs.len() as i32;
        b.pair_g = pg.as_ptr();
        b.pair_m = pm.as_ptr();
        b.pair_conv = pc.as_ptr();
        b.pair_out = po.as_ptr();
        b.pair_lsc = pl.as_ptr();
        b.nout = nout;
        b.nlsc = nlsc;
        let mut path = vec![0.0f64; pairs.len()];
        let mut ns = if want_nodes {
            let n = nout as usize;
            Some(NodeScores { c: vec![0.0; n], s: vec![0.0; n], r: vec![0.0; n], u: vec![0.0; n] })
        } else {
            None
        };
        let rc = {
            let _g = self.lock.lock().unwrap();
            let _t = crate::pool::prof::a(14);
            let null = std::ptr::null_mut();
            match ns.as_mut() {
                Some(n) => unsafe {
                    (self.run)(self.ctx, &b, path.as_mut_ptr(), n.c.as_mut_ptr(), n.s.as_mut_ptr(), n.r.as_mut_ptr(), n.u.as_mut_ptr())
                },
                None => unsafe { (self.run)(self.ctx, &b, path.as_mut_ptr(), null, null, null, null) },
            }
        };
        if rc != 0 {
            return None;
        }
        Some((path, ns))
    }
}
