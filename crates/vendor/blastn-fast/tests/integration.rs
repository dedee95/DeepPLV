use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::process::Command;

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_blastn-fast"))
}

fn make_temp_dir(tag: &str) -> PathBuf {
    let base = std::env::var("TMPDIR").unwrap_or_else(|_| "/var/tmp".to_string());
    let dir = PathBuf::from(base).join(format!(
        "blastn_fast_it_{}_{}",
        tag,
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn make_complex_dna(seed: u64, len: usize) -> String {
    let mut x = seed;
    let mut s = String::with_capacity(len);
    const ACGT: [u8; 4] = [b'A', b'C', b'G', b'T'];
    for _ in 0..len {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        s.push(ACGT[((x >> 32) & 3) as usize] as char);
    }
    s
}

fn revcomp_str(s: &str) -> String {
    s.bytes()
        .rev()
        .map(|b| match b {
            b'A' => 'T',
            b'C' => 'G',
            b'G' => 'C',
            b'T' => 'A',
            _ => 'N',
        })
        .collect()
}

/// Minimal stored-block RFC 1952 gzip writer for testing `.fa.gz` without external crates.
fn gzip_stored(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&[0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3]);
    let mut pos = 0;
    while pos < data.len() || (pos == 0 && data.is_empty()) {
        let chunk_len = (data.len() - pos).min(65535);
        let bfinal = if pos + chunk_len >= data.len() { 1u8 } else { 0u8 };
        out.push(bfinal);
        let len16 = chunk_len as u16;
        let nlen16 = !len16;
        out.extend_from_slice(&len16.to_le_bytes());
        out.extend_from_slice(&nlen16.to_le_bytes());
        out.extend_from_slice(&data[pos..pos + chunk_len]);
        pos += chunk_len;
        if data.is_empty() {
            break;
        }
    }
    // Trailer (CRC32 + ISIZE; reader validates length/format)
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out
}

#[test]
fn end_to_end_tasks_strands_filters_and_gzip() {
    let dir = make_temp_dir("e2e");
    let subj_seq = make_complex_dna(0xCAFEBABE, 2000);
    // Plus query: 120bp from [200..320) with 1 mismatch at offset 40 and 2bp deletion at 68..70
    let s_slice = &subj_seq[200..320];
    let mut q_plus = String::new();
    q_plus.push_str(&s_slice[..40]);
    q_plus.push(if s_slice.as_bytes()[40] == b'A' { 'T' } else { 'A' });
    q_plus.push_str(&s_slice[41..68]);
    q_plus.push_str(&s_slice[70..]);

    // Minus query: exact revcomp of [1000..1120)
    let q_minus = revcomp_str(&subj_seq[1000..1120]);

    // Divergent query for dc-megablast & blastn: every 3rd base mutated (85% id, no 28-mer!)
    let mut q_div = String::new();
    for (i, b) in subj_seq[1400..1550].bytes().enumerate() {
        if i % 6 == 2 {
            q_div.push(match b {
                b'A' => 'G',
                b'G' => 'A',
                b'C' => 'T',
                _ => 'C',
            });
        } else {
            q_div.push(b as char);
        }
    }

    // Short oligo query (18bp exact from [600..618)) for blastn-short
    let q_short = &subj_seq[600..618];

    // Low-complexity query for DUST
    let q_dust = "ATATATATATATATATATATATATATATATATATATATATATATATATATAT";
    let subj_with_dust = format!("{}{}", subj_seq, q_dust);

    let subj_fa = dir.join("subj.fa");
    let subj_gz = dir.join("subj.fa.gz");
    let subj_text = format!(">chr_test Synthetic test chromosome\n{subj_with_dust}\n");
    fs::write(&subj_fa, &subj_text).unwrap();
    fs::write(&subj_gz, gzip_stored(subj_text.as_bytes())).unwrap();

    let q_fa = dir.join("queries.fa");
    let mut f = fs::File::create(&q_fa).unwrap();
    writeln!(f, ">q_plus Plus strand with gap\n{q_plus}").unwrap();
    writeln!(f, ">q_minus Minus strand exact\n{q_minus}").unwrap();
    writeln!(f, ">q_div Divergent coding\n{q_div}").unwrap();
    writeln!(f, ">q_short Short primer\n{q_short}").unwrap();
    writeln!(f, ">q_dust Low complexity\n{q_dust}").unwrap();
    drop(f);

    let fmt = "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore score sstrand qlen slen qcovs qcovhsp btop stitle";

    // 1. Megablast (default) plain FASTA vs .fa.gz must be byte-identical
    let out_mb1 = dir.join("mb1.tsv");
    let out_mb_gz = dir.join("mb_gz.tsv");
    let st1 = Command::new(bin())
        .args(["-query", q_fa.to_str().unwrap(), "-subject", subj_fa.to_str().unwrap(),
               "-outfmt", fmt, "-num_threads", "1", "-out", out_mb1.to_str().unwrap()])
        .status().unwrap();
    assert!(st1.success());

    let st2 = Command::new(bin())
        .args(["-query", q_fa.to_str().unwrap(), "-subject", subj_gz.to_str().unwrap(),
               "-outfmt", fmt, "-num_threads", "4", "-out", out_mb_gz.to_str().unwrap()])
        .status().unwrap();
    assert!(st2.success());

    let txt1 = fs::read_to_string(&out_mb1).unwrap();
    let txt_gz = fs::read_to_string(&out_mb_gz).unwrap();
    assert_eq!(txt1, txt_gz, "plain FASTA 1t must match .fa.gz 4t byte-for-byte");

    // Verify q_plus, q_minus coordinates & strands, and DUST filtering of q_dust
    let lines: Vec<&str> = txt1.lines().collect();
    assert!(lines.iter().any(|l| l.starts_with("q_plus\tchr_test\t97.500\t120\t1\t1\t1\t118\t201\t320\t") && l.contains("\t110\tplus\t118\t2052\t100\t100\t")), "q_plus line missing/wrong:\n{txt1}");
    assert!(lines.iter().any(|l| l.starts_with("q_minus\tchr_test\t100.000\t120\t0\t0\t1\t120\t1120\t1001\t") && l.contains("\t120\tminus\t120\t2052\t100\t100\t120\t")), "q_minus line missing/wrong:\n{txt1}");
    assert!(!lines.iter().any(|l| l.starts_with("q_dust\t")), "DUST should filter q_dust in megablast:\n{txt1}");

    // 2. dc-megablast finds q_div (no 28-mer, mutated every 6th base)
    let out_dc = dir.join("dc.tsv");
    let st_dc = Command::new(bin())
        .args(["-task", "dc-megablast", "-query", q_fa.to_str().unwrap(), "-subject", subj_fa.to_str().unwrap(),
               "-evalue", "1e-5", "-outfmt", "6 qseqid sseqid qstart qend sstart send sstrand", "-out", out_dc.to_str().unwrap()])
        .status().unwrap();
    assert!(st_dc.success());
    let txt_dc = fs::read_to_string(&out_dc).unwrap();
    assert!(txt_dc.contains("q_div\tchr_test\t1\t150\t1401\t1550\tplus"), "dc-megablast missed q_div:\n{txt_dc}");

    // 3. blastn-short finds 18bp q_short (and DUST is off by default so q_dust hits)
    let out_sh = dir.join("short.tsv");
    let st_sh = Command::new(bin())
        .args(["-task", "blastn-short", "-query", q_fa.to_str().unwrap(), "-subject", subj_fa.to_str().unwrap(),
               "-evalue", "10", "-outfmt", "6 qseqid sseqid qstart qend sstart send sstrand", "-out", out_sh.to_str().unwrap()])
        .status().unwrap();
    assert!(st_sh.success());
    let txt_sh = fs::read_to_string(&out_sh).unwrap();
    assert!(txt_sh.contains("q_short\tchr_test\t1\t18\t601\t618\tplus"), "blastn-short missed q_short:\n{txt_sh}");
    assert!(txt_sh.contains("q_dust\tchr_test\t"), "blastn-short should have DUST off by default:\n{txt_sh}");

    // 4. Scalar vs AVX2 determinism
    let out_sc = dir.join("bn_sc.tsv");
    let out_v2 = dir.join("bn_v2.tsv");
    assert!(Command::new(bin())
        .env("BLASTN_FAST_SIMD", "scalar")
        .args(["-task", "blastn", "-query", q_fa.to_str().unwrap(), "-subject", subj_fa.to_str().unwrap(),
               "-outfmt", "7", "-out", out_sc.to_str().unwrap()])
        .status().unwrap().success());
    assert!(Command::new(bin())
        .env("BLASTN_FAST_SIMD", "avx2")
        .args(["-task", "blastn", "-query", q_fa.to_str().unwrap(), "-subject", subj_fa.to_str().unwrap(),
               "-outfmt", "7", "-out", out_v2.to_str().unwrap()])
        .status().unwrap().success());
    let t_sc = fs::read_to_string(&out_sc).unwrap();
    let t_v2 = fs::read_to_string(&out_v2).unwrap();
    assert_eq!(t_sc, t_v2, "scalar and avx2 must be 100% byte-identical");
    assert!(t_sc.contains("# BLASTN 2.9.0+") && t_sc.contains("# BLAST processed 5 queries"));

    // 5. -strand plus excludes minus hit; -perc_identity 99 excludes 97.5% q_plus
    let out_flt = dir.join("flt.tsv");
    assert!(Command::new(bin())
        .args(["-query", q_fa.to_str().unwrap(), "-subject", subj_fa.to_str().unwrap(),
               "-strand", "plus", "-perc_identity", "99", "-outfmt", "6", "-out", out_flt.to_str().unwrap()])
        .status().unwrap().success());
    let t_flt = fs::read_to_string(&out_flt).unwrap();
    assert!(t_flt.trim().is_empty(), "expected 0 hits under -strand plus -perc_identity 99, got:\n{t_flt}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fail_closed_on_bad_inputs_and_unsupported_outfmt() {
    let dir = make_temp_dir("fail");
    let bad_fa = dir.join("bad.fa");
    fs::write(&bad_fa, "ACGTACGT\n").unwrap();
    let ok_fa = dir.join("ok.fa");
    fs::write(&ok_fa, ">s1\nACGTACGTACGTACGTACGTACGTACGTACGT\n").unwrap();

    // Unsupported -outfmt 5 (XML)
    let st = Command::new(bin())
        .args(["-query", ok_fa.to_str().unwrap(), "-subject", ok_fa.to_str().unwrap(), "-outfmt", "5"])
        .output().unwrap();
    assert!(!st.status.success());

    // Unsupported -outfmt 8 (ASN.1)
    let st = Command::new(bin())
        .args(["-query", ok_fa.to_str().unwrap(), "-subject", ok_fa.to_str().unwrap(), "-outfmt", "8"])
        .output().unwrap();
    assert!(!st.status.success());

    // Unknown task
    let st = Command::new(bin())
        .args(["-task", "bogus", "-query", ok_fa.to_str().unwrap(), "-subject", ok_fa.to_str().unwrap()])
        .output().unwrap();
    assert!(!st.status.success());

    // Unknown flag
    let st = Command::new(bin())
        .args(["-totally_unknown_flag", "1", "-query", ok_fa.to_str().unwrap(), "-subject", ok_fa.to_str().unwrap()])
        .output().unwrap();
    assert!(!st.status.success());

    // Missing file
    let st = Command::new(bin())
        .args(["-query", "/nonexistent/blastn_fast_missing.fa", "-subject", ok_fa.to_str().unwrap()])
        .output().unwrap();
    assert!(!st.status.success());

    // Malformed FASTA
    let st = Command::new(bin())
        .args(["-query", bad_fa.to_str().unwrap(), "-subject", ok_fa.to_str().unwrap()])
        .output().unwrap();
    assert!(!st.status.success());

    // Mutually exclusive -db and -subject
    let st = Command::new(bin())
        .args(["-query", ok_fa.to_str().unwrap(), "-db", "foo", "-subject", ok_fa.to_str().unwrap()])
        .output().unwrap();
    assert!(!st.status.success());

    let _ = fs::remove_dir_all(&dir);
}
