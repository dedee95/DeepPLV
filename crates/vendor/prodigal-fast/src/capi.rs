//! C ABI of `libprodigal_fast.so` (see include/prodigal_fast.h).

use std::ffi::{c_char, c_int, CStr};

/// Version string, e.g. "prodigal-fast 0.1.0 (Prodigal 2.6.3)".
#[no_mangle]
pub extern "C" fn prodigal_fast_version() -> *const c_char {
    concat!("prodigal-fast ", env!("CARGO_PKG_VERSION"), " (Prodigal 2.6.3)\0").as_ptr() as *const c_char
}

/// Run the drop-in command line in-process: `argv[0]` is the program name,
/// the remaining arguments are exactly Prodigal's (plus --threads/--device).
/// Returns the exit status; like Prodigal, fatal input errors terminate the
/// process with Prodigal's exit code.
///
/// # Safety
/// `argv` must point to `argc` valid NUL-terminated strings.
#[no_mangle]
pub unsafe extern "C" fn prodigal_fast_main(argc: c_int, argv: *const *const c_char) -> c_int {
    let mut v = Vec::with_capacity(argc.max(0) as usize);
    for i in 0..argc.max(0) as usize {
        let p = *argv.add(i);
        if p.is_null() {
            break;
        }
        v.push(CStr::from_ptr(p).to_string_lossy().into_owned());
    }
    crate::driver::main_entry(v)
}

/// SIMD level selected by runtime CPUID dispatch: 0 scalar, 1 AVX2, 2 AVX-512.
#[no_mangle]
pub extern "C" fn prodigal_fast_simd_level() -> c_int {
    crate::simd::level()
}
