use blastp_fast::alphabet::{encode_residue, AA_SIZE};
use blastp_fast::matrix::{Matrix, BLAST_SCORE_MIN};

fn sc(m: &Matrix, a: u8, b: u8) -> i32 {
    m.score(encode_residue(a), encode_residue(b))
}

#[test]
fn blosum62_values() {
    let m = Matrix::load("BLOSUM62").unwrap();
    assert_eq!(m.name, "BLOSUM62");
    assert_eq!(sc(&m, b'A', b'A'), 4);
    assert_eq!(sc(&m, b'W', b'W'), 11);
    assert_eq!(sc(&m, b'C', b'C'), 9);
    assert_eq!(sc(&m, b'A', b'R'), -1);
    assert_eq!(sc(&m, b'W', b'D'), -4);
    assert_eq!(sc(&m, b'B', b'D'), 4);
    assert_eq!(sc(&m, b'Z', b'E'), 4);
    assert_eq!(sc(&m, b'J', b'I'), 3);
    assert_eq!(sc(&m, b'J', b'J'), 3);
    assert_eq!(sc(&m, b'X', b'X'), -1);
    assert_eq!(sc(&m, b'X', b'A'), -1);
    assert_eq!(sc(&m, b'*', b'*'), 1);
    assert_eq!(sc(&m, b'*', b'A'), -4);
    // U scores like C, O like X.
    assert_eq!(sc(&m, b'U', b'U'), 9);
    assert_eq!(sc(&m, b'U', b'A'), 0);
    assert_eq!(sc(&m, b'O', b'O'), -1);
    assert_eq!(sc(&m, b'O', b'W'), -1);
    assert_eq!(sc(&m, b'U', b'O'), -1);
    for i in 0..AA_SIZE {
        assert_eq!(m.s[0][i], BLAST_SCORE_MIN);
        assert_eq!(m.s[i][0], BLAST_SCORE_MIN);
    }
    assert_eq!((m.loscore, m.hiscore), (-4, 11));
}

#[test]
fn symmetric_and_ranges() {
    let expect = [
        ("BLOSUM45", -5, 15),
        ("BLOSUM50", -5, 15),
        ("BLOSUM62", -4, 11),
        ("BLOSUM80", -6, 11),
        ("BLOSUM90", -6, 11),
        ("PAM30", -17, 13),
        ("PAM70", -11, 13),
        ("PAM250", -8, 17),
        ("IDENTITY", -5, 9),
    ];
    for (name, lo, hi) in expect {
        let m = Matrix::load(&name.to_ascii_lowercase()).unwrap();
        assert_eq!(m.name, name);
        assert_eq!((m.loscore, m.hiscore), (lo, hi), "{}", name);
        for i in 0..AA_SIZE {
            for j in 0..AA_SIZE {
                assert_eq!(m.s[i][j], m.s[j][i], "{} {} {}", name, i, j);
            }
        }
    }
    let p30 = Matrix::load("PAM30").unwrap();
    assert_eq!(sc(&p30, b'A', b'A'), 6);
    assert_eq!(sc(&p30, b'W', b'W'), 13);
    assert_eq!(sc(&p30, b'*', b'A'), -17);
    let b45 = Matrix::load("BLOSUM45").unwrap();
    assert_eq!(sc(&b45, b'W', b'W'), 15);
    assert_eq!(sc(&b45, b'C', b'C'), 12);
}

#[test]
fn unknown_matrix() {
    assert!(Matrix::load("BLOSUM100").is_err());
    assert!(Matrix::load("PAM40").is_err());
}
