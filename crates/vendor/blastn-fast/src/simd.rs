//! Rust FFI bridge to C11 runtime-dispatched AVX-512 / AVX2 / scalar 2-bit SIMD kernels.

use std::ffi::CStr;
use std::os::raw::c_char;

use crate::lookup::SeedEntry;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RawHit {
    pub q_unit: u32,
    pub subj_oid: u32,
    pub q_start: u32,
    pub q_end: u32,
    pub s_start: u32,
    pub s_end: u32,
    pub score: i32,
    pub _pad: u32,
}

#[repr(C)]
pub struct ScanParamsFFI {
    pub q_2bit: *const u8,
    pub q_amb: *const u8,
    pub q_off_2bit: *const u64,
    pub q_len: *const u32,
    pub q_ungap_cut: *const i32,
    pub num_q_units: u32,
    pub _pad0: u32,

    pub bitset: *const u32,
    pub offsets: *const u32,
    pub entries: *const SeedEntry,

    pub key_len: u32,
    pub span: u32,
    pub exact_word_size: u32,
    pub scan_stride: u32,
    pub template_mask: u32,

    pub reward: i32,
    pub penalty: i32,
    pub n_score: i32,
    pub x_drop_ungap: i32,
    pub _pad1: i32,
}

unsafe impl Sync for ScanParamsFFI {}
unsafe impl Send for ScanParamsFFI {}

extern "C" {
    fn blastn_simd_active_isa() -> i32;
    fn blastn_simd_isa_name() -> *const c_char;
    fn blastn_scan_subject_range(
        p: *const ScanParamsFFI,
        s_2bit: *const u8,
        s_amb: *const u8,
        subj_oid: u32,
        s_off_2bit: u64,
        s_len: u32,
        s_begin: u32,
        s_end: u32,
        out_hits: *mut RawHit,
        out_cap: u32,
    ) -> u32;
}

pub fn active_isa_name() -> &'static str {
    unsafe {
        let p = blastn_simd_isa_name();
        CStr::from_ptr(p).to_str().unwrap_or("scalar")
    }
}

pub fn active_isa_code() -> i32 {
    unsafe { blastn_simd_active_isa() }
}

/// Scan a subject range `[s_begin, s_end)` appending all passing ungapped `RawHit`s to `out`.
/// Automatically grows and retries if the slice produces more hits than the temporary buffer.
#[allow(clippy::too_many_arguments)]
pub fn scan_subject_range(
    p: &ScanParamsFFI,
    s_2bit: &[u8],
    s_amb: &[u8],
    subj_oid: u32,
    s_off_2bit: u64,
    s_len: u32,
    s_begin: u32,
    s_end: u32,
    scratch: &mut Vec<RawHit>,
    out: &mut Vec<RawHit>,
) {
    if scratch.len() < 4096 {
        scratch.resize(4096, RawHit::default());
    }
    loop {
        let cap = scratch.len() as u32;
        let got = unsafe {
            blastn_scan_subject_range(
                p as *const ScanParamsFFI,
                s_2bit.as_ptr(),
                s_amb.as_ptr(),
                subj_oid,
                s_off_2bit,
                s_len,
                s_begin,
                s_end,
                scratch.as_mut_ptr(),
                cap,
            )
        };
        if got <= cap {
            out.extend_from_slice(&scratch[..got as usize]);
            return;
        }
        scratch.resize((got as usize).next_power_of_two(), RawHit::default());
    }
}
