//! End-to-end tests on deterministic synthetic genomes and metagenomes.
//!
//! * Self-consistency (always run): every SIMD level, thread count, input
//!   route (file, stdin, gzip) and the internal cross-checks of the fast
//!   paths (PF_CHECK_LITE, PF_CHECK_DEQUE) give byte-identical output.
//! * Upstream parity (run when a Prodigal v2.6.3 binary is available, via
//!   `PRODIGAL_UPSTREAM_BIN` or `third_party/prodigal/prodigal` built by
//!   `scripts/fetch_upstream.sh --build`): every output file, stdout, and the
//!   exit status match upstream byte for byte over a flag matrix.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

const BIN: &str = env!("CARGO_BIN_EXE_prodigal-fast");

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn range(&mut self, a: u64, b: u64) -> u64 {
        a + self.below(b - a)
    }
}

fn revcomp(s: &[u8]) -> Vec<u8> {
    s.iter()
        .rev()
        .map(|&c| match c {
            b'A' => b'T',
            b'T' => b'A',
            b'G' => b'C',
            b'C' => b'G',
            x => x,
        })
        .collect()
}

/// A contig of synthetic genes: RBS + spacer + start + codon-biased body +
/// stop, on both strands, separated by random intergenic DNA.
fn contig(r: &mut Rng, len: usize, gc: u64) -> Vec<u8> {
    let base = |r: &mut Rng| -> u8 {
        if r.below(100) < gc {
            if r.below(2) == 0 { b'G' } else { b'C' }
        } else if r.below(2) == 0 {
            b'A'
        } else {
            b'T'
        }
    };
    // a fixed preferred codon set gives the coding statistics a signal
    let pref: Vec<[u8; 3]> = {
        let mut rr = Rng(0x9E37_79B9_7F4A_7C15);
        let mut v = Vec::new();
        while v.len() < 24 {
            let c = [b"ACGT"[rr.below(4) as usize], b"ACGT"[rr.below(4) as usize], b"ACGT"[rr.below(4) as usize]];
            if !matches!(&c, b"TAA" | b"TAG" | b"TGA") && !v.contains(&c) {
                v.push(c);
            }
        }
        v
    };
    let mut s = Vec::with_capacity(len + 4000);
    while s.len() < len {
        for _ in 0..r.range(20, 260) {
            s.push(base(r));
        }
        let mut g = Vec::new();
        if r.below(10) < 8 {
            g.extend_from_slice([b"AGGAGG".as_slice(), b"GGAGG", b"AGGA", b"GGAG"][r.below(4) as usize]);
        }
        for _ in 0..r.range(4, 11) {
            g.push(base(r));
        }
        g.extend_from_slice([b"ATG", b"ATG", b"ATG", b"GTG", b"TTG"][r.below(5) as usize]);
        for _ in 0..r.range(60, 700) {
            if r.below(100) < 70 {
                g.extend_from_slice(&pref[r.below(pref.len() as u64) as usize]);
            } else {
                loop {
                    let c = [base(r), base(r), base(r)];
                    if !matches!(&c, b"TAA" | b"TAG" | b"TGA") {
                        g.extend_from_slice(&c);
                        break;
                    }
                }
            }
        }
        g.extend_from_slice([b"TAA", b"TAG", b"TGA"][r.below(3) as usize]);
        if r.below(2) == 0 {
            g = revcomp(&g);
        }
        s.extend_from_slice(&g);
    }
    s.truncate(len);
    s
}

fn fasta(recs: &[(String, Vec<u8>, usize)]) -> Vec<u8> {
    let mut o = Vec::new();
    for (h, s, w) in recs {
        o.extend_from_slice(format!(">{h}\n").as_bytes());
        for line in s.chunks(*w) {
            o.extend_from_slice(line);
            o.push(b'\n');
        }
    }
    o
}

struct Data {
    dir: PathBuf,
    genome: PathBuf,
    meta: PathBuf,
    meta_gz: PathBuf,
}

fn data() -> &'static Data {
    static D: OnceLock<Data> = OnceLock::new();
    D.get_or_init(|| {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("parity");
        std::fs::create_dir_all(&dir).unwrap();
        let mut r = Rng(0x5EED_0001);
        // single genome: two replicons (one with a run of Ns for -m, IUPAC
        // codes, lowercase, a 15 kbp line wider than upstream's fgets buffer)
        let mut chrom = contig(&mut r, 420_000, 52);
        for (i, c) in chrom[200_000..200_150].iter_mut().enumerate() {
            *c = if i < 120 { b'N' } else { *c };
        }
        chrom[100_007] = b'R';
        chrom[150_011] = b'Y';
        for c in &mut chrom[300_000..300_500] {
            c.make_ascii_lowercase();
        }
        let plasmid = contig(&mut r, 38_000, 48);
        let genome = dir.join("genome.fna");
        let mut g = fasta(&[("chrom1 synthetic chromosome".into(), chrom, 70), ("plasmid1".into(), plasmid, 80)]);
        let big_line = contig(&mut r, 15_000, 50);
        g.extend_from_slice(b">wide_line\n");
        g.extend_from_slice(&big_line);
        g.push(b'\n');
        std::fs::write(&genome, g).unwrap();
        // metagenome: many contigs over a GC range, incl. tiny and big ones
        let mut recs = Vec::new();
        for i in 0..60 {
            let len = match i {
                0 => 120_000,
                1 => 45,
                2 => 300,
                _ => r.range(800, 22_000) as usize,
            };
            let gc = r.range(30, 72);
            let mut s = contig(&mut r, len, gc);
            if i == 5 && s.len() > 600 {
                for c in &mut s[300..360] {
                    *c = b'N';
                }
            }
            recs.push((format!("ctg{i} len={len} gc={gc}"), s, 60 + (i % 3) * 10));
        }
        let meta = dir.join("meta.fna");
        let m = fasta(&recs);
        std::fs::write(&meta, &m).unwrap();
        let meta_gz = dir.join("meta.fna.gz");
        let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        enc.write_all(&m).unwrap();
        std::fs::write(&meta_gz, enc.finish().unwrap()).unwrap();
        Data { dir, genome, meta, meta_gz }
    })
}

fn upstream() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("PRODIGAL_UPSTREAM_BIN") {
        return Some(PathBuf::from(p));
    }
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("third_party/prodigal/prodigal");
    p.exists().then_some(p)
}

/// Output of one run: exit status, stdout, and the files written (by the
/// option letter that named them).
#[derive(PartialEq, Eq)]
struct Out {
    code: Option<i32>,
    stdout: Vec<u8>,
    files: Vec<(String, Vec<u8>)>,
}

impl std::fmt::Debug for Out {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "exit {:?}, stdout {} B", self.code, self.stdout.len())?;
        for (k, v) in &self.files {
            write!(f, ", {k} {} B", v.len())?;
        }
        Ok(())
    }
}

/// Run `bin` with `args`; `@x` in an argument is replaced with a fresh output
/// path (collected afterwards as file "x").
fn run(bin: &Path, tag: &str, args: &[&str], stdin: Option<&Path>, env: &[(&str, &str)]) -> Out {
    let dir = data().dir.join(tag);
    std::fs::create_dir_all(&dir).unwrap();
    let mut outs = Vec::new();
    let argv: Vec<String> = args
        .iter()
        .map(|a| {
            if let Some(k) = a.strip_prefix('@') {
                let p = dir.join(k);
                let _ = std::fs::remove_file(&p);
                outs.push((k.to_string(), p.clone()));
                p.to_string_lossy().into_owned()
            } else {
                a.to_string()
            }
        })
        .collect();
    let mut c = Command::new(bin);
    c.args(&argv).env("CUDA_VISIBLE_DEVICES", "").stdout(Stdio::piped()).stderr(Stdio::piped());
    for (k, v) in env {
        c.env(k, v);
    }
    c.stdin(match stdin {
        Some(p) => Stdio::from(std::fs::File::open(p).unwrap()),
        None => Stdio::null(),
    });
    let o = c.output().unwrap();
    let files = outs.into_iter().map(|(k, p)| (k, std::fs::read(p).unwrap_or_default())).collect();
    Out { code: o.status.code(), stdout: o.stdout, files }
}

fn ours(tag: &str, args: &[&str]) -> Out {
    run(Path::new(BIN), tag, args, None, &[])
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn outputs_are_nonempty() {
    let d = data();
    let o = ours("ne", &["-i", s(&d.genome), "-o", "@o", "-a", "@a", "-d", "@d", "-s", "@s", "-q"]);
    assert_eq!(o.code, Some(0));
    for (k, v) in &o.files {
        assert!(v.len() > 1000, "{k} too small: {} B", v.len());
    }
    let n = o.files[1].1.iter().filter(|&&c| c == b'>').count();
    assert!(n > 200, "only {n} genes called on the synthetic genome");
}

#[test]
fn threads_simd_and_input_routes_agree() {
    let d = data();
    let args = |i: &str| vec!["-p", "meta", "-i", i, "-f", "gff", "-o", "@o", "-a", "@a", "-d", "@d", "-s", "@s", "-q"].into_iter().map(String::from).collect::<Vec<_>>();
    let a = args(s(&d.meta));
    let a: Vec<&str> = a.iter().map(|x| x.as_str()).collect();
    let base = run(Path::new(BIN), "r1", &[&a[..], &["--threads", "1"]].concat(), None, &[]);
    assert_eq!(base.code, Some(0));
    for (tag, extra, env) in [
        ("r8", vec!["--threads", "8"], vec![]),
        ("rscalar", vec!["--threads", "4"], vec![("PF_SIMD", "scalar")]),
        ("ravx2", vec!["--threads", "4"], vec![("PF_SIMD", "avx2")]),
        ("rlite", vec!["--threads", "4"], vec![("PF_CHECK_LITE", "1")]),
        ("rdeque", vec!["--threads", "4"], vec![("PF_CHECK_DEQUE", "1")]),
    ] {
        let o = run(Path::new(BIN), tag, &[&a[..], &extra[..]].concat(), None, &env);
        assert_eq!(o, base, "{tag} differs from 1 thread");
    }
    let g = args(s(&d.meta_gz));
    let g: Vec<&str> = g.iter().map(|x| x.as_str()).collect();
    assert_eq!(run(Path::new(BIN), "rgz", &g, None, &[]), base, "gzip input differs");
    // stdin, output to stdout
    let o = run(Path::new(BIN), "rstdin", &["-p", "meta", "-f", "gff", "-q"], Some(&d.meta), &[]);
    assert_eq!(o.stdout, base.files[0].1, "stdin/stdout route differs");
}

#[test]
fn single_mode_threads_agree() {
    let d = data();
    let a = ["-i", s(&d.genome), "-o", "@o", "-a", "@a", "-d", "@d", "-s", "@s", "-q"];
    let one = run(Path::new(BIN), "s1", &[&a[..], &["--threads", "1"]].concat(), None, &[]);
    let many = run(Path::new(BIN), "s8", &[&a[..], &["--threads", "8"]].concat(), None, &[("PF_CHECK_DEQUE", "1")]);
    assert_eq!(one, many);
}

/// The flag matrix compared against upstream. `@t` (training file) is
/// written by the -t write case and read back by later cases.
fn matrix() -> Vec<(&'static str, Vec<String>)> {
    let d = data();
    let g = s(&d.genome).to_string();
    let m = s(&d.meta).to_string();
    let v = |x: &[&str]| x.iter().map(|y| y.to_string()).collect::<Vec<_>>();
    vec![
        ("single_gbk", v(&["-i", &g, "-o", "@o", "-a", "@a", "-d", "@d", "-s", "@s"])),
        ("single_gff", v(&["-i", &g, "-f", "gff", "-o", "@o", "-a", "@a", "-d", "@d", "-q"])),
        ("single_sco", v(&["-i", &g, "-f", "sco", "-q"])),
        ("single_c_m", v(&["-i", &g, "-c", "-m", "-f", "gff", "-o", "@o", "-a", "@a", "-q"])),
        ("single_n", v(&["-i", &g, "-n", "-f", "gff", "-o", "@o", "-s", "@s", "-q"])),
        ("single_g4", v(&["-i", &g, "-g", "4", "-f", "gff", "-o", "@o", "-a", "@a", "-q"])),
        ("single_g25", v(&["-i", &g, "-g", "25", "-o", "@o", "-q"])),
        ("meta_gff", v(&["-p", "meta", "-i", &m, "-f", "gff", "-o", "@o", "-a", "@a", "-d", "@d", "-s", "@s"])),
        ("meta_gbk", v(&["-p", "meta", "-i", &m, "-o", "@o", "-q"])),
        ("meta_sco_c", v(&["-p", "meta", "-i", &m, "-f", "sco", "-c", "-q"])),
        ("meta_m", v(&["-p", "meta", "-i", &m, "-m", "-f", "gff", "-o", "@o", "-a", "@a", "-q"])),
        ("meta_on_genome", v(&["-p", "meta", "-i", &g, "-f", "gff", "-o", "@o", "-q"])),
        ("bad_format", v(&["-i", &g, "-f", "xyz", "-q"])),
        ("bad_mode", v(&["-p", "foo", "-i", &g, "-q"])),
        ("missing_input", v(&["-i", "/nonexistent/x.fna", "-q"])),
    ]
}

#[test]
fn upstream_parity() {
    let Some(up) = upstream() else {
        eprintln!("upstream_parity: SKIPPED (set PRODIGAL_UPSTREAM_BIN or run scripts/fetch_upstream.sh --build)");
        return;
    };
    let d = data();
    for (tag, args) in matrix() {
        let a: Vec<&str> = args.iter().map(|x| x.as_str()).collect();
        let u = run(&up, &format!("up_{tag}"), &a, None, &[]);
        let o = run(Path::new(BIN), &format!("pf_{tag}"), &[&a[..], &["--threads", "4"]].concat(), None, &[]);
        assert_eq!(o, u, "{tag}: differs from upstream");
        for (k, v) in &o.files {
            assert!(!v.is_empty() || o.code != Some(0), "{tag}: empty {k}");
        }
    }
    // training file: written identically, and read back identically
    let g = s(&d.genome);
    let u = run(&up, "up_trn", &["-i", g, "-t", "@t", "-q"], None, &[]);
    let o = ours("pf_trn", &["-i", g, "-t", "@t", "-q"]);
    assert_eq!(o, u, "-t write differs");
    let trn = d.dir.join("up_trn/t");
    let t = s(&trn);
    let u = run(&up, "up_trnr", &["-i", s(&d.meta), "-t", t, "-f", "gff", "-o", "@o", "-a", "@a", "-q"], None, &[]);
    let o = ours("pf_trnr", &["-i", s(&d.meta), "-t", t, "-f", "gff", "-o", "@o", "-a", "@a", "-q"]);
    assert_eq!(o, u, "-t read differs");
    // stdin
    let u = run(&up, "up_stdin", &["-p", "meta", "-f", "sco", "-q"], Some(&d.meta), &[]);
    let o = run(Path::new(BIN), "pf_stdin", &["-p", "meta", "-f", "sco", "-q"], Some(&d.meta), &[]);
    assert_eq!(o, u, "stdin differs");
}
