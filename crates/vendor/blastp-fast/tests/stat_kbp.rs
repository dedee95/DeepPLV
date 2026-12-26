//! Fixture values were produced by the NCBI 2.9.0 C core (blast_stat.c / blast_setup.c)
//! for the same inputs and are compared bit for bit.
use blastp_fast::alphabet::encode;
use blastp_fast::matrix::Matrix;
use blastp_fast::stat::*;

const Q: &[u8] = b"MKVLAAGIVGLLLAQSAHAETTPAQKLAEALGAKP";

fn bits(k: &KarlinBlk) -> [u64; 4] {
    [k.lambda.to_bits(), k.k.to_bits(), k.log_k.to_bits(), k.h.to_bits()]
}

#[test]
fn ungapped_and_ideal_kbp() {
    let cases: [(&str, [u64; 4], [u64; 4]); 3] = [
        (
            "BLOSUM62",
            [0x3fd401bd75453355, 0x3fc004628d7e39a4, 0xc000a0814557f670, 0x3fd500dab1553578],
            [0x3fd453a7f043dab8, 0x3fc1257995d69058, 0xc00014fa2f06e103, 0x3fd9ad7faf594cd7],
        ),
        (
            "PAM30",
            [0x3fd60d7615998f45, 0x3fd25d77d5007631, 0xbff3f9922f5c9845, 0x3ff99f75516aa4dc],
            [0x3fd5c2f99c7c558a, 0x3fd21a34ad6042f9, 0xbff4349827d0ccf2, 0x3ffc0ea216f26187],
        ),
        (
            "BLOSUM45",
            [0x3fcd265ced6bbee2, 0x3fb6a9d72f91f921, 0xc00365389f1a2d35, 0x3fcacc7fd66c3789],
            [0x3fcd52d72763e952, 0x3fb7b77f57db9eab, 0xc003082e2f60fd8f, 0x3fd0164b9bdc46c6],
        ),
    ];
    for (name, std, ideal) in cases {
        let m = Matrix::load(name).unwrap();
        assert_eq!(bits(&query_ungapped_kbp(&m, &encode(Q)).unwrap()), std, "{}", name);
        assert_eq!(bits(&kbp_ideal(&m)), ideal, "{}", name);
    }
}

#[test]
fn invalid_queries() {
    let m = Matrix::load("BLOSUM62").unwrap();
    assert!(query_ungapped_kbp(&m, &encode(b"XXXXXXXX")).is_none());
    assert!(query_ungapped_kbp(&m, &encode(b"****")).is_none());
}

#[test]
fn gapped_tables() {
    let k = karlin_blk_gapped_calc(11, 1, "BLOSUM62").unwrap();
    assert_eq!((k.lambda, k.k, k.h), (0.267, 0.041, 0.14));
    assert_eq!(k.log_k, 0.041f64.ln());
    let g = gumbel_blk_calc(11, 1, "BLOSUM62").unwrap();
    assert_eq!((g.a, g.alpha, g.sigma, g.a_un, g.alpha_un), (1.9, 42.602800, 43.636200, 0.7916, 4.964660));
    assert_eq!(g.g, 12.0);
    assert_eq!(get_alpha_beta("BLOSUM62", true, 11, 1, &k), (1.9, -30.0));
    assert_eq!(get_alpha_beta("BLOSUM62", false, 11, 1, &k), (0.7916, -3.2));
    let k30 = karlin_blk_gapped_calc(9, 1, "pam30").unwrap();
    assert_eq!((k30.lambda, k30.k, k30.h), (0.294, 0.11, 0.61));
}

#[test]
fn unsupported_messages() {
    let e = karlin_blk_gapped_calc(12, 3, "BLOSUM62").unwrap_err();
    assert_eq!(
        e,
        "Gap existence and extension values of 12 and 3 not supported for BLOSUM62\nsupported values are:\n\
         32767, 32767\n11, 2\n10, 2\n9, 2\n8, 2\n7, 2\n6, 2\n13, 1\n12, 1\n11, 1\n10, 1\n9, 1\n"
    );
    let e = validate_gapped("BLOSUM100", 11, 1).unwrap_err();
    assert_eq!(
        e,
        "BLOSUM100 is not a supported matrix, supported matrices are:\n\
         BLOSUM80 \nBLOSUM62 \nBLOSUM50 \nBLOSUM45 \nPAM250 \nBLOSUM90 \nPAM30 \nPAM70 \nIDENTITY \n"
    );
}

#[test]
fn length_adjustment_and_cutoffs() {
    let k = karlin_blk_gapped_calc(11, 1, "BLOSUM62").unwrap();
    let (la, _) = compute_length_adjustment(k.k, k.log_k, 1.9 / k.lambda, -30.0, 35, 205000000, 575000);
    assert_eq!(la, 9);
    let mut s = 1;
    let mut e = 10.0;
    cutoffs(&mut s, &mut e, &k, 5195450000, false, 0.0);
    assert_eq!(s, karlin_e_to_s_simple(10.0, &k, 5195450000));
    let mut g = gumbel_blk_calc(11, 1, "BLOSUM62").unwrap();
    g.db_length = 205000000;
    assert_eq!(spouge_e_to_s(50.0, &k, &g, 35, 10), 46);
    assert_eq!(spouge_e_to_s(10.0, &k, &g, 35, 10), 51);
}

#[test]
fn erfc_matches_c() {
    // ErfC (boost_erf.c) results from the C core, including x87 long double steps.
    let cases: [(f64, u64); 4] = [
        (0.3, 0x3fe57be3bbf10af8),
        (1.3, 0x3fb0e4dafec811a1),
        (-2.0, 0x3fffecd70a13caf2),
        (6.25, 0x3c31d791bb1324a1),
    ];
    for (z, b) in cases {
        assert_eq!(erfc(z).to_bits(), b, "erfc({})", z);
    }
}

#[test]
fn matrix_defaults() {
    let want = [
        ("BLOSUM45", (14, 2), 14.0, 60),
        ("BLOSUM50", (13, 2), 11.0, 40),
        ("BLOSUM62", (11, 1), 11.0, 40),
        ("BLOSUM80", (10, 1), 12.0, 25),
        ("BLOSUM90", (10, 1), 11.0, 40),
        ("PAM30", (9, 1), 16.0, 15),
        ("PAM70", (10, 1), 14.0, 20),
        ("PAM250", (14, 2), 11.0, 40),
        ("IDENTITY", (15, 2), 27.0, 40),
    ];
    for (m, gap, thr, win) in want {
        assert_eq!(default_gap_costs(m), Some(gap), "{}", m);
        assert_eq!(suggested_threshold(m), thr, "{}", m);
        assert_eq!(suggested_window_size(m), win, "{}", m);
    }
    assert_eq!(default_gap_costs("BLOSUM99"), None);
}
