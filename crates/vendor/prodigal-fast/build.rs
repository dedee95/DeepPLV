//! Build script.
//!
//! 1. Extracts the 50 metagenomic training models from upstream Prodigal's
//!    `training.c` and `metagenomic.c` into a compact blob in `OUT_DIR`.
//!    The model data is never committed to git; it is regenerated from the
//!    upstream source given by `PRODIGAL_UPSTREAM_DIR` (or `third_party/prodigal`,
//!    populated by `scripts/fetch_upstream.sh`).
//!    Every value in upstream is a decimal literal with at most three fractional
//!    digits, so it is stored exactly as an integer number of thousandths;
//!    `milli as f64 / 1000.0` is the correctly rounded double of the literal,
//!    i.e. bit-identical to what gcc parsed.
//! 2. Compiles the portable C SIMD kernels (`csrc/simd.c`) with per-function
//!    target attributes (runtime CPUID dispatch, never `-march=native`).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

const NUM_META: usize = 50;
const VALS_PER_MODEL: usize = 1 + 1 + 1 + 3 + 3 + 1 + 28 + 128 + 65536 + 1 + 4096;

fn upstream_dir() -> PathBuf {
    if let Ok(d) = env::var("PRODIGAL_UPSTREAM_DIR") {
        return PathBuf::from(d);
    }
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    manifest.join("third_party").join("prodigal")
}

fn parse_milli(tok: &str) -> i32 {
    let (neg, body) = match tok.strip_prefix('-') {
        Some(b) => (true, b),
        None => (false, tok),
    };
    let (ip, fp) = match body.split_once('.') {
        Some((a, b)) => (a, b),
        None => (body, ""),
    };
    assert!(fp.len() <= 3, "literal {tok} has more than 3 decimals");
    let mut v: i64 = ip.parse::<i64>().unwrap() * 1000;
    let mut f = fp.to_string();
    while f.len() < 3 {
        f.push('0');
    }
    v += f.parse::<i64>().unwrap();
    if neg {
        v = -v;
    }
    i32::try_from(v).unwrap()
}

fn extract_models(training_c: &str) -> Vec<i32> {
    let mut out = Vec::with_capacity(NUM_META * VALS_PER_MODEL);
    for m in 0..NUM_META {
        let sig = format!("void initialize_metagenome_{m}(struct _training *tptr) {{");
        let start = training_c.find(&sig).unwrap_or_else(|| panic!("model {m} not found"));
        let body = &training_c[start + sig.len()..];
        let open = body.find("struct _training tinf = {").unwrap() + "struct _training tinf = {".len();
        let end = body.find("memcpy(tptr").unwrap();
        let init = &body[open..end];
        let init = &init[..init.rfind("};").unwrap()];
        let mut n = 0usize;
        for tok in init.split(|c: char| c == '{' || c == '}' || c == ',' || c.is_whitespace()) {
            if tok.is_empty() {
                continue;
            }
            out.push(parse_milli(tok));
            n += 1;
        }
        assert_eq!(n, VALS_PER_MODEL, "model {m}: wrong number of initializers");
    }
    out
}

fn extract_descs(meta_c: &str) -> Vec<(String, String, String)> {
    let mut v = Vec::new();
    for m in 0..NUM_META {
        let key = format!("sprintf(meta[{m}].desc, \"%d|%s|%s|%.1f|%d|%d\", {m},");
        let s = meta_c.find(&key).unwrap_or_else(|| panic!("desc {m} not found")) + key.len();
        let rest = &meta_c[s..];
        let end = rest.find("meta[").unwrap();
        let args = &rest[..end];
        let mut q = args.split('"');
        q.next();
        let name = q.next().unwrap().to_string();
        q.next();
        let dom = q.next().unwrap().to_string();
        let tail = q.next().unwrap();
        let gc = tail.trim_start_matches(',').trim().split(',').next().unwrap().trim().to_string();
        v.push((name, dom, gc));
    }
    v
}

fn main() {
    let up = upstream_dir();
    println!("cargo:rerun-if-env-changed=PRODIGAL_UPSTREAM_DIR");
    println!("cargo:rerun-if-changed=csrc/simd.c");
    println!("cargo:rerun-if-changed=build.rs");
    let training = up.join("training.c");
    let metagenomic = up.join("metagenomic.c");
    println!("cargo:rerun-if-changed={}", training.display());
    let tc = fs::read_to_string(&training).unwrap_or_else(|_| {
        panic!(
            "cannot read {} - run scripts/fetch_upstream.sh or set PRODIGAL_UPSTREAM_DIR \
             to an unpacked Prodigal v2.6.3 source tree",
            training.display()
        )
    });
    let mc = fs::read_to_string(&metagenomic).expect("metagenomic.c");
    let vals = extract_models(&tc);
    let descs = extract_descs(&mc);

    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    // values fit in i16 (|v| <= 5000 thousandths, ints <= 11)
    let mut blob = Vec::with_capacity(vals.len() * 2);
    for &v in &vals {
        let s = i16::try_from(v).expect("value out of i16 range");
        blob.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(out.join("meta_models.bin"), &blob).unwrap();
    let mut rs = String::from("pub const META_DESC: [(&str, &str, f64); 50] = [\n");
    for (n, d, g) in &descs {
        rs.push_str(&format!("    ({n:?}, {d:?}, {g}),\n"));
    }
    rs.push_str("];\n");
    fs::write(out.join("meta_desc.rs"), rs).unwrap();

    build_simd(Path::new("csrc/simd.c"));
}

fn build_simd(src: &Path) {
    let target = env::var("TARGET").unwrap_or_default();
    let mut b = cc::Build::new();
    b.file(src).opt_level(3).flag_if_supported("-fno-strict-aliasing");
    // IEEE discipline: never contract a*b+c into FMA (bit-exact parity)
    b.flag_if_supported("-ffp-contract=off");
    if target.starts_with("x86_64") {
        b.define("PF_X86", None);
    }
    b.compile("pfsimd");
}
