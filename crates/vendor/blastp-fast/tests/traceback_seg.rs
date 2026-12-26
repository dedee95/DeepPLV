//! SEG (kappa subject masking) against outputs of the NCBI C implementation.
//! Set TRACEBACK_SEG_CHECK=<prefix>: reads <prefix>.in (one sequence per line, letters) and
//! <prefix>.out (C SeqBufferSeg ranges "l-r " per line).

use blastp_fast::alphabet::encode;
use blastp_fast::kappa::seg::{seq_buffer_seg, SegParams};

#[test]
fn seg_matches_ncbi() {
    let prefix = match std::env::var("TRACEBACK_SEG_CHECK") {
        Ok(p) => p,
        Err(_) => {
            eprintln!("TRACEBACK_SEG_CHECK unset; skipping");
            return;
        }
    };
    let input = std::fs::read_to_string(format!("{prefix}.in")).unwrap();
    let expected = std::fs::read_to_string(format!("{prefix}.out")).unwrap();
    let mut n = 0;
    let mut bad = 0;
    for (line, exp) in input.lines().zip(expected.lines()) {
        let s = encode(line.as_bytes());
        let got: String = seq_buffer_seg(&s, &SegParams::kappa()).iter().map(|(l, r)| format!("{l}-{r} ")).collect();
        n += 1;
        if got.trim_end() != exp.trim_end() {
            bad += 1;
            if bad < 5 {
                eprintln!("mismatch #{n}: got {got:?} want {exp:?}");
            }
        }
    }
    eprintln!("seg: {n} sequences, {bad} mismatches");
    assert_eq!(bad, 0);
}
