//! FFI bindings to the runtime-dispatched C11 SIMD kernels (`csrc/`).

use std::ffi::{c_char, c_int, c_void, CStr};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BpRawHit {
    pub member: i32,
    pub q_off: i32,
    pub s_off: i32,
    pub q_start: i32,
    pub s_start: i32,
    pub length: i32,
    pub score: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BpGapExt {
    pub score: i32,
    pub a_offset: i32,
    pub b_offset: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BpSmallCell {
    pub count: u16,
    pub inline_qc: [u16; 3],
}

#[repr(C)]
pub struct BpGroupView {
    pub pv: *const u32,
    pub start: *const u32,
    pub entries_u16: *const u16,
    pub entries_u32: *const u32,
    pub smallbone: *const BpSmallCell,
    pub overflow_u16: *const u16,
    pub member_of: *const u16,
    pub qstart: *const i32,
    pub qseqs: *const *const u8,
    pub qlens: *const i32,
    pub x_dropoffs: *const i32,
    pub cutoff_scores: *const i32,
    pub matrix8: *const i8,
    pub matrix32: *const i32,
    pub word_length: i32,
    pub charsize: i32,
    pub mask: u32,
    pub window: i32,
    pub diag_mask: i32,
    pub diag_offset: i32,
    pub use_u16: i32,
}

pub type BpEmitHitFn = unsafe extern "C" fn(*mut c_void, BpRawHit);
pub type BpGrowTbFn = unsafe extern "C" fn(*mut c_void, usize) -> *mut u8;

extern "C" {
    pub fn bp_simd_isa_id() -> c_int;
    pub fn bp_simd_isa_name() -> *const c_char;

    pub fn bp_two_hit_group_dispatch(
        g: *const BpGroupView,
        subject: *const u8,
        slen: i32,
        diag: *mut i32,
        emit: BpEmitHitFn,
        emit_ctx: *mut c_void,
    );

    pub fn bp_two_hit_group_d16_dispatch(
        g: *const BpGroupView,
        subject: *const u8,
        slen: i32,
        diag16: *mut u16,
        emit: BpEmitHitFn,
        emit_ctx: *mut c_void,
    );

    pub fn bp_semi_gapped_dispatch(
        a: *const u8,
        m: i32,
        b: *const u8,
        n: i32,
        reverse_sequence: c_int,
        matrix8: *const i8,
        matrix32: *const i32,
        gap_open: i32,
        gap_extend: i32,
        x_dropoff: i32,
        dp_best: *mut i32,
        dp_gap: *mut i32,
    ) -> BpGapExt;

    pub fn bp_restricted_gapped_dispatch(
        a: *const u8,
        m: i32,
        b: *const u8,
        n: i32,
        reverse_sequence: c_int,
        matrix8: *const i8,
        matrix32: *const i32,
        gap_open: i32,
        gap_extend: i32,
        x_dropoff: i32,
        dp_best: *mut i32,
        dp_gap: *mut i32,
    ) -> BpGapExt;

    pub fn bp_align_ex_dispatch(
        a: *const u8,
        m: i32,
        b: *const u8,
        n: i32,
        reverse_sequence: c_int,
        matrix8: *const i8,
        matrix32: *const i32,
        gap_open: i32,
        gap_extend: i32,
        x_dropoff: i32,
        dp_best: *mut i32,
        dp_gap: *mut i32,
        tb_cells_ptr: *mut *mut u8,
        tb_cells_len: *mut usize,
        tb_cells_cap: *mut usize,
        tb_row_starts: *mut usize,
        tb_row_first_b: *mut i32,
        tb_nrows_out: *mut usize,
        grow_tb: BpGrowTbFn,
        grow_ctx: *mut c_void,
    ) -> BpGapExt;

    pub fn bp_semi_gapped_scalar(
        a: *const u8,
        m: i32,
        b: *const u8,
        n: i32,
        reverse_sequence: c_int,
        matrix8: *const i8,
        matrix32: *const i32,
        gap_open: i32,
        gap_extend: i32,
        x_dropoff: i32,
        dp_best: *mut i32,
        dp_gap: *mut i32,
    ) -> BpGapExt;

    pub fn bp_restricted_gapped_scalar(
        a: *const u8,
        m: i32,
        b: *const u8,
        n: i32,
        reverse_sequence: c_int,
        matrix8: *const i8,
        matrix32: *const i32,
        gap_open: i32,
        gap_extend: i32,
        x_dropoff: i32,
        dp_best: *mut i32,
        dp_gap: *mut i32,
    ) -> BpGapExt;

    pub fn bp_two_hit_group_scalar(
        g: *const BpGroupView,
        subject: *const u8,
        slen: i32,
        diag: *mut i32,
        emit: BpEmitHitFn,
        emit_ctx: *mut c_void,
    );
}

/// Active runtime-dispatched C11 SIMD ISA name ("AVX-512", "AVX2", or "scalar").
pub fn active_isa_name() -> &'static str {
    unsafe {
        let p = bp_simd_isa_name();
        CStr::from_ptr(p).to_str().unwrap_or("scalar")
    }
}

/// Pack a 28x28 i32 score matrix into a 32x32 i32 matrix and, when every residue-pair entry
/// (`1..28 x 1..28`; row/col 0 is the `NULLB` sentinel with `BLAST_SCORE_MIN`) fits in `i8`,
/// a compact 32x32 i8 matrix for vpshufb SIMD score lookups.
pub fn pack_score_matrix(m: &[[i32; 28]; 28]) -> ([[i32; 32]; 32], Option<[[i8; 32]; 32]>) {
    let mut m32 = [[i16::MIN as i32; 32]; 32];
    let mut m8 = [[-127i8; 32]; 32];
    let mut fits_i8 = true;
    for i in 0..28 {
        for j in 0..28 {
            let v = m[i][j];
            m32[i][j] = v;
            if i == 0 || j == 0 {
                continue;
            }
            if (-127..=127).contains(&v) {
                m8[i][j] = v as i8;
            } else {
                fits_i8 = false;
            }
        }
    }
    (m32, fits_i8.then_some(m8))
}

/// Pack a 32x32 i32 matrix into a compact 32x32 i8 matrix when all residue-pair entries
/// (`1..28 x 1..28`) fit in `i8`.
pub fn try_pack_matrix32_i8(m: &[[i32; 32]; 32]) -> Option<[[i8; 32]; 32]> {
    let mut m8 = [[-127i8; 32]; 32];
    for i in 1..28 {
        for j in 1..28 {
            let v = m[i][j];
            if (-127..=127).contains(&v) {
                m8[i][j] = v as i8;
            } else {
                return None;
            }
        }
    }
    Some(m8)
}
