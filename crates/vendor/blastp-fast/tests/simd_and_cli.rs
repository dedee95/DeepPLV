//! Equivalence between runtime-dispatched C11 SIMD kernels and scalar reference kernels,
//! plus malformed-FASTA fail-fast behavior at `-num_threads 4` (zero deadlock).

use blastp_fast::alphabet::encode;
use blastp_fast::cli::{parse, Parsed};
use blastp_fast::engine;
use blastp_fast::matrix::Matrix;
use blastp_fast::simd::{
    active_isa_name, bp_restricted_gapped_dispatch, bp_restricted_gapped_scalar,
    bp_semi_gapped_dispatch, bp_semi_gapped_scalar, pack_score_matrix,
};
use std::time::{Duration, Instant};

#[test]
fn simd_gapped_matches_scalar_blosum62_and_scaled() {
    let m = Matrix::load("BLOSUM62").unwrap();
    let (m32, m8) = pack_score_matrix(&m.s);
    let m8_ptr = m8.as_ref().unwrap().as_ptr() as *const i8;
    let m32_ptr = m32.as_ptr() as *const i32;

    let mut scaled_s = m.s;
    for row in &mut scaled_s {
        for v in row.iter_mut() {
            *v *= 32;
        }
    }
    let (s32, s8) = pack_score_matrix(&scaled_s);
    assert!(s8.is_none());
    let s32_ptr = s32.as_ptr() as *const i32;

    let seqs: [&[u8]; 4] = [
        b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALE",
        b"MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVDDDDDDDDQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKR",
        b"DDDDDDDDDDDDDDDDDDDDDDDYVKDDDDHDDDNEDDDHDDYDDDDDDDDDDDDDDDDDDYDDDDDDDDDDDDDDNDDDDDDDVD",
        b"ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
    ];
    let enc: Vec<Vec<u8>> = seqs.iter().map(|s| encode(s)).collect();

    let mut db1 = vec![0i32; 512];
    let mut dg1 = vec![0i32; 512];
    let mut db2 = vec![0i32; 512];
    let mut dg2 = vec![0i32; 512];

    for a in &enc {
        for b in &enc {
            for rev in [0, 1] {
                for xdrop in [15, 38, 120] {
                    let g_simd = unsafe {
                        bp_semi_gapped_dispatch(
                            a.as_ptr(), a.len() as i32, b.as_ptr(), b.len() as i32,
                            rev, m8_ptr, m32_ptr, 11, 1, xdrop, db1.as_mut_ptr(), dg1.as_mut_ptr(),
                        )
                    };
                    let g_scal = unsafe {
                        bp_semi_gapped_scalar(
                            a.as_ptr(), a.len() as i32, b.as_ptr(), b.len() as i32,
                            rev, m8_ptr, m32_ptr, 11, 1, xdrop, db2.as_mut_ptr(), dg2.as_mut_ptr(),
                        )
                    };
                    assert_eq!(g_simd, g_scal, "semi_gapped i8 mismatch (isa={}, rev={rev}, xdrop={xdrop})", active_isa_name());

                    let r_simd = unsafe {
                        bp_restricted_gapped_dispatch(
                            a.as_ptr(), a.len() as i32, b.as_ptr(), b.len() as i32,
                            rev, m8_ptr, m32_ptr, 11, 1, xdrop, db1.as_mut_ptr(), dg1.as_mut_ptr(),
                        )
                    };
                    let r_scal = unsafe {
                        bp_restricted_gapped_scalar(
                            a.as_ptr(), a.len() as i32, b.as_ptr(), b.len() as i32,
                            rev, m8_ptr, m32_ptr, 11, 1, xdrop, db2.as_mut_ptr(), dg2.as_mut_ptr(),
                        )
                    };
                    assert_eq!(r_simd, r_scal, "restricted_gapped i8 mismatch (isa={}, rev={rev}, xdrop={xdrop})", active_isa_name());

                    let gs_simd = unsafe {
                        bp_semi_gapped_dispatch(
                            a.as_ptr(), a.len() as i32, b.as_ptr(), b.len() as i32,
                            rev, std::ptr::null(), s32_ptr, 11 * 32, 32, xdrop * 32, db1.as_mut_ptr(), dg1.as_mut_ptr(),
                        )
                    };
                    let gs_scal = unsafe {
                        bp_semi_gapped_scalar(
                            a.as_ptr(), a.len() as i32, b.as_ptr(), b.len() as i32,
                            rev, std::ptr::null(), s32_ptr, 11 * 32, 32, xdrop * 32, db2.as_mut_ptr(), dg2.as_mut_ptr(),
                        )
                    };
                    assert_eq!(gs_simd, gs_scal, "semi_gapped i32 mismatch (isa={}, rev={rev}, xdrop={xdrop})", active_isa_name());
                }
            }
        }
    }
}

#[test]
fn malformed_fasta_fails_fast_multithreaded_no_deadlock() {
    let base = std::env::var("CARGO_TARGET_TMPDIR").unwrap_or_else(|_| "/var/tmp".into());
    let dir = std::path::PathBuf::from(base).join(format!("blastp_fast_malformed_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let bad_q = dir.join("bad_query.fa");
    let ok_s = dir.join("ok_subj.fa");
    let out = dir.join("out.tsv");
    std::fs::write(&bad_q, b">q1\n@@@@!!!!12345\n").unwrap();
    std::fs::write(&ok_s, b">s1\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQV\n").unwrap();

    let argv: Vec<String> = [
        "--device", "cpu",
        "-query", bad_q.to_str().unwrap(),
        "-subject", ok_s.to_str().unwrap(),
        "-outfmt", "6",
        "-num_threads", "4",
        "-out", out.to_str().unwrap(),
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();

    let t0 = Instant::now();
    let res = match parse(&argv) {
        Ok(Parsed::Run(a)) => engine::run(&a),
        Ok(Parsed::Exit(_)) => panic!("unexpected exit"),
        Err(e) => Err(e),
    };
    let elapsed = t0.elapsed();
    let _ = std::fs::remove_dir_all(&dir);

    assert!(elapsed < Duration::from_secs(5), "malformed FASTA took too long: {elapsed:?}");
    assert!(res.is_err(), "expected malformed FASTA to return Err, got {res:?}");
}
