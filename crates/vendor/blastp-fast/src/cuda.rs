//! Runtime-loaded CUDA backend (dlopen; no link-time CUDA dependency).
//!
//! Looks in `$BLASTP_FAST_CUDA_DIR`, next to the executable, and in `../lib` relative to it
//! (in that order), trying `libblastp_fast_cuda.so` (CUDA 13) then
//! `libblastp_fast_cuda_cu12.so` (CUDA 12) in each directory.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
const RTLD_NOW: c_int = 2;
const RTLD_LOCAL: c_int = 0;

const ABI: c_int = 5;

/// Mirrors `QueryDesc` in cuda/blastp_fast_cuda.cu.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct QueryDesc {
    pub qlen: i32,
    pub query_off: i32,
    pub lookup_off: i32,
    pub diag_mask: i32,
    pub window: i32,
    pub word_size: i32,
    pub x_dropoff: i32,
    pub cutoff_score: i32,
    pub matrix_off: i32,
    pub pad: i32,
}

/// Mirrors `GroupDesc` in cuda/blastp_fast_cuda.cu (offsets in i32 words of the lookup blob).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GroupDesc {
    pub pv_off: i32,
    pub start_off: i32,
    pub entries_off: i32,
    pub qc2m_off: i32,
    pub minfo_off: i32,
    pub diag_mask: i32,
    pub nmem: i32,
    pub use_u16: i32,
}

/// Mirrors `InitHit` in cuda/blastp_fast_cuda.cu.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InitHit {
    pub query: i32,
    pub oid: i32,
    pub seq: i32,
    pub q_off: i32,
    pub s_off: i32,
    pub q_start: i32,
    pub s_start: i32,
    pub length: i32,
    pub score: i32,
}

/// Mirrors `ExtTask` in cuda/blastp_fast_cuda.cu.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ExtTask {
    pub query: i32,
    pub oid: i32,
    pub q_off: i32,
    pub s_off: i32,
    pub q_start: i32,
    pub s_start: i32,
    pub length: i32,
    pub restricted: i32,
}

/// Mirrors `ExtResult` in cuda/blastp_fast_cuda.cu.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExtResult {
    pub score: i32,
    pub q_start: i32,
    pub s_start: i32,
    pub q_stop: i32,
    pub s_stop: i32,
    pub q_off: i32,
    pub s_off: i32,
    pub ok: i32,
}

/// Mirrors `ExtQuery` in cuda/blastp_fast_cuda.cu.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ExtQuery {
    pub qlen: i32,
    pub query_off: i32,
    pub gap_open: i32,
    pub gap_extend: i32,
    pub x_dropoff: i32,
    pub pad: i32,
}

type FnAbi = unsafe extern "C" fn() -> c_int;
type FnErr = unsafe extern "C" fn() -> *const c_char;
type FnOpen = unsafe extern "C" fn(c_int, *mut c_char, c_int, *mut c_int, *mut usize) -> c_int;
type FnClose = unsafe extern "C" fn();
type FnMem = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
type FnUpload = unsafe extern "C" fn(*const u8, usize, *const i64, *const i32, c_int) -> c_int;
type FnUploadQueries = unsafe extern "C" fn(
    *const QueryDesc,
    c_int,
    *const i32,
    usize,
    *const GroupDesc,
    c_int,
    *const i32,
    usize,
) -> c_int;
type FnWordHits = unsafe extern "C" fn(c_int, c_int, c_int, c_int, *mut InitHit, c_int, *mut c_int) -> c_int;
type FnGapped = unsafe extern "C" fn(*const ExtTask, c_int, *const ExtQuery, c_int, *const u8, usize, *const i32, *mut ExtResult) -> c_int;

pub struct Gpu {
    gapped: FnGapped,
    peak: Option<unsafe extern "C" fn() -> usize>,
    err: FnErr,
    close: FnClose,
    mem: FnMem,
    upload: FnUpload,
    upload_queries: FnUploadQueries,
    word_hits: FnWordHits,
    pub name: String,
    pub sm_count: i32,
    pub total_mem: usize,
    pub lib: String,
    pub skipped: Vec<String>,
}

// The backend keeps one global context and is driven from one thread at a time.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

fn candidate_dirs() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(d) = std::env::var("BLASTP_FAST_CUDA_DIR") {
        v.push(PathBuf::from(d));
    }
    if let Ok(exe) = std::fs::read_link("/proc/self/exe") {
        if let Some(dir) = exe.parent() {
            v.push(dir.to_path_buf());
            v.push(dir.join("../lib"));
        }
    }
    v
}

unsafe fn sym<T: Copy>(h: *mut c_void, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = dlsym(h, c.as_ptr());
    if p.is_null() {
        return Err(format!("symbol {name} missing"));
    }
    Ok(std::mem::transmute_copy::<*mut c_void, T>(&p))
}

/// True when the environment hides every GPU (CUDA_VISIBLE_DEVICES set to empty or -1).
pub fn gpus_hidden() -> bool {
    match std::env::var("CUDA_VISIBLE_DEVICES") {
        Ok(v) => {
            let v = v.trim();
            v.is_empty() || v == "-1"
        }
        Err(_) => false,
    }
}

impl Gpu {
    pub fn load(device: i32) -> Result<Gpu, String> {
        if gpus_hidden() {
            return Err("CUDA_VISIBLE_DEVICES hides all GPUs".into());
        }
        let mut why = Vec::new();
        for dir in candidate_dirs() {
            for lib in ["libblastp_fast_cuda.so", "libblastp_fast_cuda_cu12.so"] {
                let path = dir.join(lib);
                if !path.exists() {
                    continue;
                }
                match unsafe { Self::try_open(&path, device) } {
                    Ok(mut g) => {
                        g.skipped = why;
                        return Ok(g);
                    }
                    Err(e) => why.push(format!("{}: {}", path.display(), e)),
                }
            }
        }
        if why.is_empty() {
            why.push("no libblastp_fast_cuda*.so next to the executable or in $BLASTP_FAST_CUDA_DIR".into());
        }
        Err(why.join("; "))
    }

    unsafe fn try_open(path: &Path, device: i32) -> Result<Gpu, String> {
        let c = CString::new(path.to_string_lossy().as_bytes()).unwrap();
        let h = dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL);
        if h.is_null() {
            let e = dlerror();
            return Err(if e.is_null() { "dlopen failed".into() } else { CStr::from_ptr(e).to_string_lossy().into_owned() });
        }
        let abi: FnAbi = sym(h, "bp_cuda_abi_version")?;
        if abi() != ABI {
            return Err(format!("ABI version {} != {ABI}", abi()));
        }
        let err: FnErr = sym(h, "bp_cuda_last_error")?;
        let open: FnOpen = sym(h, "bp_cuda_open")?;
        let close: FnClose = sym(h, "bp_cuda_close")?;
        let mem: FnMem = sym(h, "bp_cuda_mem_info")?;
        let upload: FnUpload = sym(h, "bp_cuda_upload_subjects")?;
        let upload_queries: FnUploadQueries = sym(h, "bp_cuda_upload_queries")?;
        let word_hits: FnWordHits = sym(h, "bp_cuda_word_hits")?;
        let gapped: FnGapped = sym(h, "bp_cuda_gapped")?;
        let peak = sym::<unsafe extern "C" fn() -> usize>(h, "bp_cuda_peak_bytes").ok();
        let mut name = vec![0 as c_char; 256];
        let mut sm = 0;
        let mut total = 0usize;
        if open(device, name.as_mut_ptr(), 256, &mut sm, &mut total) != 0 {
            return Err(CStr::from_ptr(err()).to_string_lossy().into_owned());
        }
        let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
        Ok(Gpu {
            gapped,
            peak,
            err,
            close,
            mem,
            upload,
            upload_queries,
            word_hits,
            name,
            sm_count: sm,
            total_mem: total,
            lib: path.display().to_string(),
            skipped: Vec::new(),
        })
    }

    fn last_error(&self) -> String {
        unsafe { CStr::from_ptr((self.err)()).to_string_lossy().into_owned() }
    }

    /// Peak bytes of device allocations made by the backend (None for older backends).
    pub fn peak_bytes(&self) -> Option<usize> {
        self.peak.map(|f| unsafe { f() })
    }

    pub fn free_mem(&self) -> Result<usize, String> {
        let (mut f, mut t) = (0usize, 0usize);
        if unsafe { (self.mem)(&mut f, &mut t) } != 0 {
            return Err(self.last_error());
        }
        Ok(f)
    }

    /// Upload a block of subjects (`starts[i]..starts[i]+lens[i]` inside `residues`).
    pub fn upload_subjects(&self, residues: &[u8], starts: &[i64], lens: &[i32]) -> Result<(), String> {
        assert_eq!(starts.len(), lens.len());
        let rc = unsafe { (self.upload)(residues.as_ptr(), residues.len(), starts.as_ptr(), lens.as_ptr(), lens.len() as c_int) };
        if rc != 0 {
            return Err(self.last_error());
        }
        Ok(())
    }

    /// Upload query & lookup blobs once per batch.
    pub fn upload_queries(&self, qd: &[QueryDesc], qblob: &[i32], gd: &[GroupDesc], lblob: &[i32]) -> Result<(), String> {
        let rc = unsafe {
            (self.upload_queries)(
                qd.as_ptr(),
                qd.len() as c_int,
                qblob.as_ptr(),
                qblob.len(),
                gd.as_ptr(),
                gd.len() as c_int,
                lblob.as_ptr(),
                lblob.len(),
            )
        };
        if rc != 0 {
            return Err(self.last_error());
        }
        Ok(())
    }

    /// Stage 1 for query groups `[g_lo, g_hi)` against uploaded subjects `[oid_lo, oid_hi)`:
    /// `Ok(Ok(n))` hits in `out`, `Ok(Err(need))` when `out` overflowed `cap`.
    pub fn word_hits(
        &self,
        g_lo: usize,
        g_hi: usize,
        oid_lo: usize,
        oid_hi: usize,
        out: &mut Vec<InitHit>,
        cap: usize,
    ) -> Result<Result<usize, usize>, String> {
        out.clear();
        out.resize(cap, InitHit::default());
        let mut n: c_int = 0;
        let rc = unsafe {
            (self.word_hits)(
                g_lo as c_int,
                g_hi as c_int,
                oid_lo as c_int,
                oid_hi as c_int,
                out.as_mut_ptr(),
                cap as c_int,
                &mut n,
            )
        };
        match rc {
            0 => {
                out.truncate(n as usize);
                Ok(Ok(n as usize))
            }
            1 => {
                out.clear();
                Ok(Err(n as usize))
            }
            _ => Err(self.last_error()),
        }
    }

    /// Score-only gapped extensions; results with `ok == 0` must be recomputed on the host.
    pub fn gapped(&self, tasks: &[ExtTask], eq: &[ExtQuery], qbytes: &[u8], matrix: &[i32; 28 * 28], out: &mut Vec<ExtResult>) -> Result<(), String> {
        out.clear();
        out.resize(tasks.len(), ExtResult::default());
        if tasks.is_empty() {
            return Ok(());
        }
        let rc = unsafe {
            (self.gapped)(
                tasks.as_ptr(),
                tasks.len() as c_int,
                eq.as_ptr(),
                eq.len() as c_int,
                qbytes.as_ptr(),
                qbytes.len(),
                matrix.as_ptr(),
                out.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(self.last_error());
        }
        Ok(())
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe { (self.close)() }
    }
}
