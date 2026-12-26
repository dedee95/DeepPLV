//! Minimal C ABI of `libhmmer_fast.so`: run hmmsearch / hmmscan / hmmpress in-process with
//! HMMER command-line syntax, e.g. from C, Python ctypes or R.
//!
//! ```c
//! int hmmer_fast_main(int argc, const char **argv);   // argv[0] = "hmmsearch" | "hmmscan" | "hmmpress"
//! const char *hmmer_fast_version(void);
//! ```
//! Fatal errors print HMMER-style messages and exit the process, as the CLI does.

use std::ffi::{c_char, c_int, CStr};

#[no_mangle]
pub extern "C" fn hmmer_fast_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

/// # Safety
/// `argv` must point to `argc` valid NUL-terminated strings.
#[no_mangle]
pub unsafe extern "C" fn hmmer_fast_main(argc: c_int, argv: *const *const c_char) -> c_int {
    crate::simd::hmmer_fp_init();
    if argc < 1 || argv.is_null() {
        return 1;
    }
    let args: Vec<String> = (0..argc as usize).map(|i| CStr::from_ptr(*argv.add(i)).to_string_lossy().into_owned()).collect();
    let prog = std::path::Path::new(&args[0]).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    match prog.as_str() {
        "hmmsearch" | "hmmscan" => crate::cli::run_search_or_scan(&prog, &args[0], &args[1..]),
        "hmmpress" => crate::cli::run_press(&args[1..]),
        _ => {
            eprintln!("hmmer_fast_main: argv[0] must be hmmsearch, hmmscan or hmmpress (got {})", args[0]);
            return 1;
        }
    }
    0
}
