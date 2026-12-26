//! Dynamic `dlopen` loader for dual CUDA 13 (`libblastn_fast_cuda.so`) and
//! CUDA 12 (`libblastn_fast_cuda_cu12.so`) GPU backends with automatic CPU fallback.
//! Never loaded in default pure-CPU mode (`--device cpu`, 0 MiB VRAM).

use std::ffi::{c_void, CStr, CString};
use std::os::raw::c_char;
use std::path::PathBuf;

use crate::lookup::SeedEntry;
use crate::simd::RawHit;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CudaGapTask {
    pub q_unit: u32,
    pub subj_oid: u32,
    pub q_anchor: u32,
    pub s_anchor: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CudaTile {
    pub subj_oid: u32,
    pub s_begin: u32,
    pub s_end: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CudaScanCfg {
    pub key_len: u32,
    pub span: u32,
    pub exact_word_size: u32,
    pub scan_stride: u32,
    pub template_mask: u32,
    pub reward: i32,
    pub penalty: i32,
    pub n_score: i32,
    pub x_drop_ungap: i32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CudaGapCfg {
    pub reward2: i32,
    pub penalty2: i32,
    pub n_score2: i32,
    pub gapopen2: i32,
    pub gapextend2: i32,
    pub scale: i32,
    pub xdrop2: i32,
    pub _pad: i32,
}

extern "C" {
    fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}

const RTLD_NOW: i32 = 2;
const RTLD_LOCAL: i32 = 0;

type FnAbiVersion = unsafe extern "C" fn() -> i32;
type FnDeviceCount = unsafe extern "C" fn() -> i32;
type FnDeviceInfo =
    unsafe extern "C" fn(i32, *mut c_char, i32, *mut i32, *mut i32, *mut u64) -> i32;
type FnCreate = unsafe extern "C" fn(i32) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnUploadSubjects = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    u64,
    *const u8,
    u64,
    *const u64,
    *const u32,
    u32,
) -> i32;
type FnUploadQueries = unsafe extern "C" fn(
    *mut c_void,
    *const u8,
    u64,
    *const u8,
    u64,
    *const u64,
    *const u32,
    *const i32,
    u32,
) -> i32;
type FnUploadLookup = unsafe extern "C" fn(
    *mut c_void,
    *const u32,
    u32,
    *const u32,
    u32,
    *const SeedEntry,
    u32,
) -> i32;
type FnScanTiles = unsafe extern "C" fn(
    *mut c_void,
    *const CudaTile,
    u32,
    *const CudaScanCfg,
    *mut RawHit,
    u32,
    *mut u32,
) -> i32;
type FnGappedScoreBatch = unsafe extern "C" fn(
    *mut c_void,
    *const CudaGapTask,
    u32,
    *const CudaGapCfg,
    *mut i32,
) -> i32;

pub struct CudaBackend {
    handle: *mut c_void,
    ctx: *mut c_void,
    pub lib_path: String,
    pub device_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub vram_bytes: u64,
    fn_destroy: FnDestroy,
    fn_upload_subjects: FnUploadSubjects,
    fn_upload_queries: FnUploadQueries,
    fn_upload_lookup: FnUploadLookup,
    fn_scan_tiles: FnScanTiles,
    fn_gapped_score_batch: FnGappedScoreBatch,
}

unsafe impl Send for CudaBackend {}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { (self.fn_destroy)(self.ctx) };
            self.ctx = std::ptr::null_mut();
        }
        if !self.handle.is_null() {
            unsafe { dlclose(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let cname = CString::new(name).unwrap();
    let ptr = dlsym(handle, cname.as_ptr());
    if ptr.is_null() {
        return Err(format!("missing CUDA symbol '{name}'"));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

fn candidate_lib_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(explicit) = std::env::var("BLASTN_FAST_CUDA_LIB") {
        if !explicit.is_empty() {
            paths.push(PathBuf::from(explicit));
            return paths;
        }
    }
    let names = ["libblastn_fast_cuda.so", "libblastn_fast_cuda_cu12.so"];
    if let Ok(dir) = std::env::var("BLASTN_FAST_CUDA_DIR") {
        if !dir.is_empty() {
            for n in &names {
                paths.push(PathBuf::from(&dir).join(n));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for n in &names {
                paths.push(dir.join(n));
                paths.push(dir.join("..").join("lib").join(n));
            }
        }
    }
    for n in &names {
        paths.push(PathBuf::from(n));
    }
    paths
}

impl CudaBackend {
    pub fn try_load(device_id: i32) -> Result<Self, String> {
        if let Ok(vis) = std::env::var("CUDA_VISIBLE_DEVICES") {
            let trimmed = vis.trim();
            if trimmed.is_empty() || trimmed == "-1" || trimmed == "NoDevFiles" {
                return Err("CUDA_VISIBLE_DEVICES hides all GPUs".into());
            }
        }

        let mut last_err = "no CUDA shared library found".to_string();
        for p in candidate_lib_paths() {
            let p_str = p.to_string_lossy().to_string();
            let cpath = match CString::new(p_str.as_str()) {
                Ok(c) => c,
                Err(_) => continue,
            };
            let handle = unsafe { dlopen(cpath.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
            if handle.is_null() {
                last_err = format!("dlopen failed for {p_str}");
                continue;
            }
            match Self::init_from_handle(handle, p_str, device_id) {
                Ok(b) => return Ok(b),
                Err(e) => {
                    unsafe { dlclose(handle) };
                    last_err = e;
                }
            }
        }
        Err(last_err)
    }

    fn init_from_handle(
        handle: *mut c_void,
        lib_path: String,
        device_id: i32,
    ) -> Result<Self, String> {
        unsafe {
            let fn_abi: FnAbiVersion = load_sym(handle, "blastn_cuda_abi_version")?;
            if fn_abi() != 1 {
                return Err(format!("{lib_path}: incompatible CUDA ABI version (need 1)"));
            }
            let fn_cnt: FnDeviceCount = load_sym(handle, "blastn_cuda_device_count")?;
            let count = fn_cnt();
            if count <= 0 || device_id < 0 || device_id >= count {
                return Err(format!("{lib_path}: no usable CUDA device (count={count})"));
            }
            let fn_info: FnDeviceInfo = load_sym(handle, "blastn_cuda_device_info")?;
            let mut name_buf = [0 as c_char; 128];
            let mut cc_major = 0i32;
            let mut cc_minor = 0i32;
            let mut vram_bytes = 0u64;
            if fn_info(
                device_id,
                name_buf.as_mut_ptr(),
                name_buf.len() as i32,
                &mut cc_major,
                &mut cc_minor,
                &mut vram_bytes,
            ) != 0
            {
                return Err(format!("{lib_path}: cudaGetDeviceProperties failed"));
            }
            let device_name = CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .to_string();

            let fn_create: FnCreate = load_sym(handle, "blastn_cuda_create")?;
            let fn_destroy: FnDestroy = load_sym(handle, "blastn_cuda_destroy")?;
            let fn_upload_subjects: FnUploadSubjects =
                load_sym(handle, "blastn_cuda_upload_subjects")?;
            let fn_upload_queries: FnUploadQueries =
                load_sym(handle, "blastn_cuda_upload_queries")?;
            let fn_upload_lookup: FnUploadLookup =
                load_sym(handle, "blastn_cuda_upload_lookup")?;
            let fn_scan_tiles: FnScanTiles = load_sym(handle, "blastn_cuda_scan_tiles")?;
            let fn_gapped_score_batch: FnGappedScoreBatch =
                load_sym(handle, "blastn_cuda_gapped_score_batch")?;

            let ctx = fn_create(device_id);
            if ctx.is_null() {
                return Err(format!("{lib_path}: blastn_cuda_create failed on device {device_id}"));
            }

            Ok(Self {
                handle,
                ctx,
                lib_path,
                device_name,
                cc_major,
                cc_minor,
                vram_bytes,
                fn_destroy,
                fn_upload_subjects,
                fn_upload_queries,
                fn_upload_lookup,
                fn_scan_tiles,
                fn_gapped_score_batch,
            })
        }
    }

    pub fn upload_subjects(
        &mut self,
        s_2bit: &[u8],
        s_amb: &[u8],
        s_off_2bit: &[u64],
        s_len: &[u32],
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.fn_upload_subjects)(
                self.ctx,
                s_2bit.as_ptr(),
                s_2bit.len() as u64,
                s_amb.as_ptr(),
                s_amb.len() as u64,
                s_off_2bit.as_ptr(),
                s_len.as_ptr(),
                s_len.len() as u32,
            )
        };
        if rc != 0 {
            return Err(format!("CUDA upload_subjects failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn upload_queries(
        &mut self,
        q_2bit: &[u8],
        q_amb: &[u8],
        q_off_2bit: &[u64],
        q_len: &[u32],
        q_ungap_cut: &[i32],
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.fn_upload_queries)(
                self.ctx,
                q_2bit.as_ptr(),
                q_2bit.len() as u64,
                q_amb.as_ptr(),
                q_amb.len() as u64,
                q_off_2bit.as_ptr(),
                q_len.as_ptr(),
                q_ungap_cut.as_ptr(),
                q_len.len() as u32,
            )
        };
        if rc != 0 {
            return Err(format!("CUDA upload_queries failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn upload_lookup(
        &mut self,
        bitset: &[u32],
        offsets: &[u32],
        entries: &[SeedEntry],
    ) -> Result<(), String> {
        let rc = unsafe {
            (self.fn_upload_lookup)(
                self.ctx,
                bitset.as_ptr(),
                bitset.len() as u32,
                offsets.as_ptr(),
                offsets.len() as u32,
                entries.as_ptr(),
                entries.len() as u32,
            )
        };
        if rc != 0 {
            return Err(format!("CUDA upload_lookup failed (rc={rc})"));
        }
        Ok(())
    }

    pub fn scan_tiles(
        &mut self,
        tiles: &[CudaTile],
        cfg: &CudaScanCfg,
        out_hits: &mut Vec<RawHit>,
    ) -> Result<(), String> {
        let mut cap = out_hits.capacity().max(1_048_576);
        out_hits.resize(cap, RawHit::default());
        loop {
            let mut count = 0u32;
            let rc = unsafe {
                (self.fn_scan_tiles)(
                    self.ctx,
                    tiles.as_ptr(),
                    tiles.len() as u32,
                    cfg as *const CudaScanCfg,
                    out_hits.as_mut_ptr(),
                    cap as u32,
                    &mut count,
                )
            };
            if rc != 0 {
                return Err(format!("CUDA scan_tiles failed (rc={rc})"));
            }
            if (count as usize) <= cap {
                out_hits.truncate(count as usize);
                return Ok(());
            }
            cap = (count as usize).next_power_of_two();
            out_hits.resize(cap, RawHit::default());
        }
    }

    pub fn gapped_score_batch(
        &mut self,
        tasks: &[CudaGapTask],
        cfg: &CudaGapCfg,
        out_scores: &mut Vec<i32>,
    ) -> Result<(), String> {
        out_scores.resize(tasks.len(), 0);
        if tasks.is_empty() {
            return Ok(());
        }
        let rc = unsafe {
            (self.fn_gapped_score_batch)(
                self.ctx,
                tasks.as_ptr(),
                tasks.len() as u32,
                cfg as *const CudaGapCfg,
                out_scores.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(format!("CUDA gapped_score_batch failed (rc={rc})"));
        }
        Ok(())
    }
}
