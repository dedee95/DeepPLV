//! Command-line front end: `hmmsearch`, `hmmscan` and `hmmpress` with HMMER 3.4 syntax, plus
//! `--device auto|cuda|cpu`, `--threads`/`-threads` (alias of `--cpu`) and `--info`.

use crate::driver::{self, RunOpts};
use crate::engine::Engine;
use crate::output::OptEcho;
use crate::pipeline::{BitCutoff, Mode, PliConfig};
use std::io::{BufWriter, Write};

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("\nError: {msg}");
    std::process::exit(1);
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Device {
    Auto,
    Cuda,
    Cpu,
}

fn usage(prog: &str) -> String {
    match prog {
        "hmmscan" => "Usage: hmmscan [-options] <hmmdb> <seqfile>".into(),
        "hmmpress" => "Usage: hmmpress [-options] <hmmfile>".into(),
        _ => "Usage: hmmsearch [options] <hmmfile> <seqdb>".into(),
    }
}

fn help(prog: &str) -> String {
    format!(
        "# {prog} :: hmmer-fast {VERSION} (HMMER 3.4 compatible; clean-room Rust/SIMD/CUDA)\n\
{u}\n\n\
Basic options:\n  -h : show brief help on version and usage\n\n\
Options directing output:\n  -o <f>           : direct output to file <f>, not stdout\n  --tblout <f>     : save parseable table of per-sequence hits to file <f>\n  --domtblout <f>  : save parseable table of per-domain hits to file <f>\n  --acc            : prefer accessions over names in output\n  --noali          : don't output alignments, so output is smaller\n  --notextw        : unlimit ASCII text output line width\n  --textw <n>      : set max width of ASCII text output lines  [120]  (n>=120)\n\n\
Options controlling reporting thresholds:\n  -E <x>     : report sequences <= this E-value threshold in output  [10.0]  (x>0)\n  -T <x>     : report sequences >= this score threshold in output\n  --domE <x> : report domains <= this E-value threshold in output  [10.0]  (x>0)\n  --domT <x> : report domains >= this score cutoff in output\n\n\
Options controlling inclusion (significance) thresholds:\n  --incE <x>    : consider sequences <= this E-value threshold as significant\n  --incT <x>    : consider sequences >= this score threshold as significant\n  --incdomE <x> : consider domains <= this E-value threshold as significant\n  --incdomT <x> : consider domains >= this score threshold as significant\n\n\
Options for model-specific thresholding:\n  --cut_ga : use profile's GA gathering cutoffs to set all thresholding\n  --cut_nc : use profile's NC noise cutoffs to set all thresholding\n  --cut_tc : use profile's TC trusted cutoffs to set all thresholding\n\n\
Options controlling acceleration heuristics:\n  --max    : Turn off all filters (stages 1-3)\n  --F1 <x> : Stage 1 (MSV) threshold: promote hits w/ P <= F1  [0.02]\n  --F2 <x> : Stage 2 (Vit) threshold: promote hits w/ P <= F2  [1e-3]\n  --F3 <x> : Stage 3 (Fwd) threshold: promote hits w/ P <= F3  [1e-5]\n  --nobias : turn off composition bias filter\n\n\
Other expert options:\n  --nonull2     : turn off biased composition score corrections\n  -Z <x>        : set # of comparisons done, for E-value calculation\n  --domZ <x>    : set # of significant seqs, for domain E-value calculation\n  --seed <n>    : set RNG seed to <n> (if 0: one-time arbitrary seed)  [42]\n  --cpu <n>     : number of worker threads (alias --threads, -threads)  [all available]\n\n\
hmmer-fast options:\n  --device <s>  : auto|cuda|cpu  [auto]\n  --info        : print build, CPU ISA and GPU information and exit\n",
        u = usage(prog)
    )
}

fn real_arg(opt: &str, v: &str, positive: bool) -> f64 {
    let x: f64 = v.trim().parse().unwrap_or_else(|_| die(format!("Option {opt} takes real number arg; got {v}")));
    if positive && !(x > 0.0) {
        die(format!("Option {opt} takes real number arg; got {v}, which is not x>0"));
    }
    x
}

fn int_arg(opt: &str, v: &str, min: i64) -> i64 {
    let x: i64 = v.trim().parse().unwrap_or_else(|_| die(format!("Option {opt} takes integer arg; got {v}")));
    if x < min {
        die(format!("Option {opt} takes integer arg; got {v}, which is not n>={min}"));
    }
    x
}

pub struct Parsed {
    pub opts: OptEcho,
    pub pli: PliConfig,
    pub threads: usize,
    pub device: Device,
    pub info: bool,
}

/// Parse hmmsearch/hmmscan options. `args` excludes the program name.
pub fn parse(prog: &str, argv0: &str, args: &[String]) -> Parsed {
    let mode = if prog == "hmmscan" { Mode::Scan } else { Mode::Search };
    let mut o = OptEcho { argv0: argv0.to_string(), ..Default::default() };
    let mut device = Device::Auto;
    let mut info = false;
    let mut threads: Option<usize> = None;
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-" || !a.starts_with('-') || a.len() == 1 {
            o.args.push(a.clone());
            i += 1;
            continue;
        }
        if a == "--" {
            o.args.extend(args[i + 1..].iter().cloned());
            break;
        }
        let (name, inline) = match a.split_once('=') {
            Some((n, v)) if a.starts_with("--") => (n.to_string(), Some(v.to_string())),
            _ => (a.clone(), None),
        };
        let val = |i: &mut usize| -> String {
            if let Some(v) = &inline {
                return v.clone();
            }
            *i += 1;
            args.get(*i).cloned().unwrap_or_else(|| die(format!("Option {name} requires an argument\n\n{}", usage(prog))))
        };
        match name.as_str() {
            "-h" | "--help" => {
                print!("{}", help(prog));
                std::process::exit(0);
            }
            "--version" => {
                println!("hmmer-fast {VERSION} (HMMER 3.4 compatible)");
                std::process::exit(0);
            }
            "--info" => info = true,
            "-o" => o.o = Some(val(&mut i)),
            "--tblout" => o.tblout = Some(val(&mut i)),
            "--domtblout" | "--domtbl" => o.domtblout = Some(val(&mut i)),
            "--acc" => o.acc = true,
            "--noali" => o.noali = true,
            "--notextw" => o.notextw = true,
            "--textw" => {
                let v = val(&mut i);
                int_arg("--textw", &v, 120);
                o.textw = Some(v);
            }
            "-E" => {
                let v = val(&mut i);
                real_arg("-E", &v, true);
                o.e = Some(v);
            }
            "-T" => {
                let v = val(&mut i);
                real_arg("-T", &v, false);
                o.t = Some(v);
            }
            "--domE" => {
                let v = val(&mut i);
                real_arg("--domE", &v, true);
                o.dom_e = Some(v);
            }
            "--domT" => {
                let v = val(&mut i);
                real_arg("--domT", &v, false);
                o.dom_t = Some(v);
            }
            "--incE" => {
                let v = val(&mut i);
                real_arg("--incE", &v, true);
                o.inc_e = Some(v);
            }
            "--incT" => {
                let v = val(&mut i);
                real_arg("--incT", &v, false);
                o.inc_t = Some(v);
            }
            "--incdomE" => {
                let v = val(&mut i);
                real_arg("--incdomE", &v, true);
                o.incdom_e = Some(v);
            }
            "--incdomT" => {
                let v = val(&mut i);
                real_arg("--incdomT", &v, false);
                o.incdom_t = Some(v);
            }
            "--cut_ga" => o.cut_ga = true,
            "--cut_nc" => o.cut_nc = true,
            "--cut_tc" => o.cut_tc = true,
            "--max" => o.max = true,
            "--F1" => {
                let v = val(&mut i);
                real_arg("--F1", &v, false);
                o.f1 = Some(v);
            }
            "--F2" => {
                let v = val(&mut i);
                real_arg("--F2", &v, false);
                o.f2 = Some(v);
            }
            "--F3" => {
                let v = val(&mut i);
                real_arg("--F3", &v, false);
                o.f3 = Some(v);
            }
            "--nobias" => o.nobias = true,
            "--nonull2" => o.nonull2 = true,
            "-Z" => {
                let v = val(&mut i);
                real_arg("-Z", &v, true);
                o.z = Some(v);
            }
            "--domZ" => {
                let v = val(&mut i);
                real_arg("--domZ", &v, true);
                o.dom_z = Some(v);
            }
            "--seed" => {
                let v = val(&mut i);
                int_arg("--seed", &v, 0);
                o.seed = Some(v);
            }
            "--cpu" | "--threads" | "-threads" => {
                let v = val(&mut i);
                threads = Some(int_arg(&name, &v, 0) as usize);
                o.cpu = Some(v);
            }
            "--device" => {
                device = match val(&mut i).as_str() {
                    "auto" => Device::Auto,
                    "cuda" | "gpu" => Device::Cuda,
                    "cpu" => Device::Cpu,
                    v => die(format!("--device takes auto|cuda|cpu; got {v}")),
                }
            }
            "--qformat" | "--tformat" => {
                let v = val(&mut i);
                if !v.eq_ignore_ascii_case("fasta") {
                    die(format!("{name} {v}: hmmer-fast reads FASTA only"));
                }
            }
            "-A" | "--pfamtblout" => die(format!("Option {name} is not supported by hmmer-fast")),
            _ => die(format!("No such option \"{name}\".\n\n{}", usage(prog))),
        }
        i += 1;
    }
    if threads.is_none() {
        if let Ok(v) = std::env::var("HMMER_NCPU") {
            threads = Some(int_arg("HMMER_NCPU", &v, 0) as usize);
            o.cpu = Some(v);
        }
    }
    let threads = threads
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1))
        .max(1);

    // esl_getopts toggle groups
    let ncut = o.cut_ga as u8 + o.cut_nc as u8 + o.cut_tc as u8;
    if ncut > 1 {
        die("Options --cut_ga, --cut_nc, --cut_tc are mutually exclusive");
    }
    if ncut == 1 {
        let used = [("-E", &o.e), ("-T", &o.t), ("--domE", &o.dom_e), ("--domT", &o.dom_t), ("--incE", &o.inc_e), ("--incT", &o.inc_t), ("--incdomE", &o.incdom_e), ("--incdomT", &o.incdom_t)];
        if let Some((n, _)) = used.iter().find(|(_, v)| v.is_some()) {
            die(format!("Option {n} is incompatible with --cut_ga/--cut_nc/--cut_tc"));
        }
    }
    if o.max && (o.f1.is_some() || o.f2.is_some() || o.f3.is_some()) {
        die("Option --max is incompatible with --F1/--F2/--F3");
    }
    if o.notextw && o.textw.is_some() {
        die("Option --notextw is incompatible with --textw");
    }

    // p7_pipeline_Create()
    let mut pli = PliConfig::new(mode);
    let r = |v: &Option<String>| v.as_deref().map(crate::hmm::atof);
    if let Some(x) = r(&o.e) {
        pli.e = x;
    }
    if let Some(x) = r(&o.t) {
        pli.t = x;
        pli.by_e = false;
    }
    if let Some(x) = r(&o.dom_e) {
        pli.dom_e = x;
    }
    if let Some(x) = r(&o.dom_t) {
        pli.dom_t = x;
        pli.dom_by_e = false;
    }
    if let Some(x) = r(&o.inc_e) {
        pli.inc_e = x;
    }
    if let Some(x) = r(&o.inc_t) {
        pli.inc_t = x;
        pli.inc_by_e = false;
    }
    if let Some(x) = r(&o.incdom_e) {
        pli.incdom_e = x;
    }
    if let Some(x) = r(&o.incdom_t) {
        pli.incdom_t = x;
        pli.incdom_by_e = false;
    }
    if o.cut_ga {
        pli.set_bit_cutoffs(BitCutoff::Ga);
    }
    if o.cut_nc {
        pli.set_bit_cutoffs(BitCutoff::Nc);
    }
    if o.cut_tc {
        pli.set_bit_cutoffs(BitCutoff::Tc);
    }
    if let Some(x) = r(&o.z) {
        pli.z = x;
        pli.z_set_by_option = true;
    }
    if let Some(x) = r(&o.dom_z) {
        pli.dom_z = x;
        pli.domz_set_by_option = true;
    }
    if let Some(x) = r(&o.f1) {
        pli.f1 = x.min(1.0);
    }
    if let Some(x) = r(&o.f2) {
        pli.f2 = x.min(1.0);
    }
    if let Some(x) = r(&o.f3) {
        pli.f3 = x.min(1.0);
    }
    if o.nobias {
        pli.do_biasfilter = false;
    }
    if o.nonull2 {
        pli.do_null2 = false;
    }
    if o.max {
        pli.set_max();
    }
    if let Some(v) = &o.seed {
        let s = crate::hmm::atoi(v);
        pli.seed = if s == 0 {
            // one-time arbitrary seed, as C (it also stops per-comparison reseeding)
            (std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(1) as u32) | 1
        } else {
            s as u32
        };
    }
    Parsed { opts: o, pli, threads, device, info }
}

fn open_out(path: &str) -> Box<dyn Write + Send> {
    if path == "-" {
        return Box::new(BufWriter::with_capacity(1 << 20, std::io::stdout()));
    }
    let f = std::fs::File::create(path).unwrap_or_else(|e| die(format!("Failed to open output file {path} for writing: {e}")));
    Box::new(BufWriter::with_capacity(1 << 20, f))
}

pub fn make_engine(threads: usize, device: Device, verbose: bool) -> Engine {
    let isa = crate::simd::detect();
    let gpu = match device {
        Device::Cpu => None,
        Device::Auto | Device::Cuda => match crate::cuda::Gpu::load(0) {
            Ok(g) => Some(g),
            Err(e) => {
                if device == Device::Cuda {
                    die(format!("--device cuda: no usable CUDA device ({e})"));
                }
                if verbose {
                    eprintln!("# GPU: not used ({e})");
                }
                None
            }
        },
    };
    Engine { isa, threads, gpu }
}

pub fn print_info(eng: &Engine) {
    println!("hmmer-fast {VERSION} (HMMER 3.4 compatible hmmsearch/hmmscan)");
    println!("cpu isa      : {}", eng.isa.name());
    println!("threads      : {}", eng.threads);
    match &eng.gpu {
        Some(g) => {
            println!("gpu          : {} ({} SMs, {} MiB) via {}", g.name, g.sm_count, g.total_mem >> 20, g.lib);
            for w in &g.skipped {
                println!("gpu skipped  : {w}");
            }
        }
        None => println!("gpu          : none (CPU SIMD path)"),
    }
}

/// Entry for hmmsearch / hmmscan.
pub fn run_search_or_scan(prog: &str, argv0: &str, args: &[String]) {
    crate::simd::hmmer_fp_init();
    let p = parse(prog, argv0, args);
    let eng = make_engine(p.threads, p.device, p.info);
    if p.info {
        print_info(&eng);
        return;
    }
    if p.opts.args.len() != 2 {
        die(format!("Incorrect number of command line arguments.\n{}\n\nTo see more help on available options, do {prog} -h\n", usage(prog)));
    }
    let mode = if prog == "hmmscan" { Mode::Scan } else { Mode::Search };
    let (hmmfile, seqfile) = (p.opts.args[0].clone(), p.opts.args[1].clone());
    let out = open_out(p.opts.o.as_deref().unwrap_or("-"));
    let tbl = p.opts.tblout.as_deref().map(open_out);
    let dom = p.opts.domtblout.as_deref().map(open_out);
    // residues per sequence batch (a batch costs ~1.4 bytes per residue); HMMER_FAST_BATCH_MRES overrides
    let batch_res = std::env::var("HMMER_FAST_BATCH_MRES").ok().and_then(|v| v.parse::<usize>().ok()).map(|m| m << 20).unwrap_or(16 << 20);
    let ro = RunOpts {
        opts: p.opts,
        pli: p.pli,
        hmmfile,
        seqfile,
        out,
        tbl,
        dom,
        model_budget: 48 << 20,
        batch_res,
        db_cache_res: 64 << 20,
        // held hits of one hmmsearch model group (bytes); HMMER_FAST_HIT_MB overrides
        hit_budget: std::env::var("HMMER_FAST_HIT_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(48) << 20,
    };
    match mode {
        Mode::Search => driver::hmmsearch(&eng, ro),
        Mode::Scan => driver::hmmscan(&eng, ro),
    }
    crate::prof::report();
    if crate::prof::enabled() {
        eprintln!("# gpu cascade: final CPU share of the Forward stage {:.3}", crate::gpupipe::cpu_share_now());
    }
}

/// `hmmpress [-f] <hmmfile>`: write the binary model pack `<hmmfile>.hfp`.
pub fn run_press(args: &[String]) {
    let mut force = false;
    let mut files = Vec::new();
    for a in args {
        match a.as_str() {
            "-f" => force = true,
            "-h" | "--help" => {
                println!("{}\n\n  -f : force: overwrite any previous pressed files", usage("hmmpress"));
                return;
            }
            s if s.starts_with('-') => die(format!("No such option \"{s}\".")),
            s => files.push(s.to_string()),
        }
    }
    if files.len() != 1 {
        die(format!("Incorrect number of command line arguments.\n{}", usage("hmmpress")));
    }
    let t0 = std::time::Instant::now();
    match crate::pack::press(&files[0], force) {
        Ok((n, nodes)) => {
            println!("Working...    done.");
            println!("Pressed and indexed {n} HMMs ({nodes} nodes) into {}", crate::pack::pack_path(&files[0]));
            println!("# elapsed {:.2}s", t0.elapsed().as_secs_f64());
        }
        Err(e) => die(e),
    }
}
