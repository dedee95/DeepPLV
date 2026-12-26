//! Command-line driver replicating upstream main.c control flow and I/O.

use crate::dprog::dprog;
use crate::node::*;
use crate::pipeline::*;
use crate::sequence::*;
use crate::training::*;
use std::io::{Read, Write};
use std::process::exit;

fn version() -> ! {
    eprint!("\nProdigal V{}: {}\n\n", VERSION, DATE);
    exit(0);
}

const USAGE_LINES: &str = "\nUsage:  prodigal [-a trans_file] [-c] [-d nuc_file] [-f output_type]\n                 [-g tr_table] [-h] [-i input_file] [-m] [-n] [-o output_file]\n                 [-p mode] [-q] [-s start_file] [-t training_file] [-v]\n";

fn usage(msg: &str) -> ! {
    eprint!("\n{}\n", msg);
    eprint!("{}", USAGE_LINES);
    eprint!("\nDo 'prodigal -h' for more information.\n\n");
    exit(15);
}

fn help() -> ! {
    eprint!("{}", USAGE_LINES);
    eprint!(
        "\n         -a:  Write protein translations to the selected file.\n\
         \x20        -c:  Closed ends.  Do not allow genes to run off edges.\n\
         \x20        -d:  Write nucleotide sequences of genes to the selected file.\n\
         \x20        -f:  Select output format (gbk, gff, or sco).  Default is gbk.\n\
         \x20        -g:  Specify a translation table to use (default 11).\n\
         \x20        -h:  Print help menu and exit.\n\
         \x20        -i:  Specify FASTA/Genbank input file (default reads from stdin).\n\
         \x20        -m:  Treat runs of N as masked sequence; don't build genes across them.\n\
         \x20        -n:  Bypass Shine-Dalgarno trainer and force a full motif scan.\n\
         \x20        -o:  Specify output file (default writes to stdout).\n\
         \x20        -p:  Select procedure (single or meta).  Default is single.\n\
         \x20        -q:  Run quietly (suppress normal stderr output).\n\
         \x20        -s:  Write all potential genes (with scores) to the selected file.\n\
         \x20        -t:  Write a training file (if none exists); otherwise, read and use\n\
         \x20             the specified training file.\n\
         \x20        -v:  Print version number and exit.\n\n"
    );
    eprint!(
        "  prodigal-fast extensions:\n\
         \x20        --threads N        worker threads (default: all CPUs available to this process)\n\
         \x20        --device D         auto|cuda|cpu (default auto: CUDA if usable, else CPU SIMD)\n\
         \x20        --info             print build/runtime dispatch information and exit\n\n"
    );
    exit(0);
}

fn read_input(path: Option<&str>) -> Vec<u8> {
    let mut raw = Vec::new();
    match path {
        Some(p) => match std::fs::File::open(p) {
            Ok(mut f) => {
                if f.read_to_end(&mut raw).is_err() {
                    eprint!("\nError: can't open input file {}.\n\n", p);
                    exit(5);
                }
            }
            Err(_) => {
                eprint!("\nError: can't open input file {}.\n\n", p);
                exit(5);
            }
        },
        None => {
            let _ = std::io::stdin().lock().read_to_end(&mut raw);
        }
    }
    // gzopen transparently reads gzip (possibly multi-member) or plain data
    if raw.len() >= 2 && raw[0] == 0x1f && raw[1] == 0x8b {
        let mut out = Vec::new();
        let mut d = flate2::read::MultiGzDecoder::new(&raw[..]);
        if d.read_to_end(&mut out).is_err() {
            // zlib returns what it could decode; keep partial data
        }
        return out;
    }
    raw
}

fn open_out(path: &Option<String>, what: &str, code: i32) -> Option<Box<dyn Write + Send>> {
    match path {
        None => None,
        Some(p) => match std::fs::File::create(p) {
            Ok(f) => Some(Box::new(std::io::BufWriter::with_capacity(1 << 20, f))),
            Err(_) => {
                eprint!("\nError: can't open {} file {}.\n\n", what, p);
                exit(code);
            }
        },
    }
}

pub fn main_entry(argv: Vec<String>) -> i32 {
    let mut tinf = Training { st_wt: 4.35, trans_table: 11, ..Default::default() };
    let mut opt = Options {
        closed: false,
        do_mask: false,
        force_nonsd: false,
        is_meta: false,
        quiet: false,
        output: 0,
        threads: crate::pool::default_threads(),
        device: Device::Auto,
    };
    let mut user_tt = 0;
    let (mut train_file, mut start_file, mut trans_file, mut nuc_file): (Option<String>, Option<String>, Option<String>, Option<String>) =
        (None, None, None, None);
    let mut input_file: Option<String> = None;
    let mut output_file: Option<String> = None;
    let mut want_info = false;

    let argc = argv.len();
    let mut i = 1;
    let need = ["-t", "-T", "-a", "-A", "-g", "-f", "-F", "-s", "-S", "-i", "-I", "-o", "-O", "-p", "-P"];
    while i < argc {
        let a = argv[i].as_str();
        let next = argv.get(i + 1).cloned();
        // prodigal-fast extensions (long options never collide with upstream)
        if a == "--threads" || a == "--cpu" || a == "-threads" {
            let v = next.unwrap_or_else(|| usage("--threads requires a parameter."));
            opt.threads = v.parse::<usize>().unwrap_or_else(|_| usage("Invalid thread count.")).max(1);
            i += 2;
            continue;
        }
        if let Some(v) = a.strip_prefix("--threads=") {
            opt.threads = v.parse::<usize>().unwrap_or_else(|_| usage("Invalid thread count.")).max(1);
            i += 1;
            continue;
        }
        if a == "--device" || a.starts_with("--device=") {
            let v = if let Some(v) = a.strip_prefix("--device=") {
                i += 1;
                v.to_string()
            } else {
                i += 2;
                next.unwrap_or_else(|| usage("--device requires a parameter."))
            };
            opt.device = match v.as_str() {
                "auto" => Device::Auto,
                "cpu" => Device::Cpu,
                "cuda" | "gpu" => Device::Cuda,
                _ => usage("Invalid device (auto|cuda|cpu)."),
            };
            continue;
        }
        if a == "--info" {
            want_info = true;
            i += 1;
            continue;
        }
        if a == "--help" {
            help();
        }
        if a == "--version" {
            version();
        }
        if i == argc - 1 && need.contains(&a) {
            usage("-a/-f/-g/-i/-o/-p/-s options require parameters.");
        }
        match a {
            "-c" | "-C" => opt.closed = true,
            "-q" | "-Q" => opt.quiet = true,
            "-m" | "-M" => opt.do_mask = true,
            "-n" | "-N" => opt.force_nonsd = true,
            "-h" | "-H" => help(),
            "-v" | "-V" => version(),
            "-a" | "-A" => {
                trans_file = next;
                i += 1;
            }
            "-d" => {
                nuc_file = next;
                i += 1;
            }
            "-i" | "-I" => {
                input_file = next;
                i += 1;
            }
            "-o" | "-O" => {
                output_file = next;
                i += 1;
            }
            "-s" | "-S" => {
                start_file = next;
                i += 1;
            }
            "-t" | "-T" => {
                train_file = next;
                i += 1;
            }
            "-g" | "-G" => {
                let v = next.unwrap_or_default();
                tinf.trans_table = atoi(&v);
                let tt = tinf.trans_table;
                if !(1..=25).contains(&tt) || tt == 7 || tt == 8 || (17..=20).contains(&tt) {
                    usage("Invalid translation table specified.");
                }
                user_tt = tt;
                i += 1;
            }
            "-p" | "-P" => {
                let v = next.unwrap_or_default();
                let c = v.as_bytes().first().copied().unwrap_or(0);
                if c == b'0' || c == b's' || c == b'S' {
                    opt.is_meta = false;
                } else if c == b'1' || c == b'm' || c == b'M' {
                    opt.is_meta = true;
                } else {
                    usage("Invalid meta/single genome type specified.");
                }
                i += 1;
            }
            "-f" | "-F" => {
                let v = next.unwrap_or_default();
                opt.output = if v.starts_with('0') || v == "gbk" || v == "GBK" {
                    0
                } else if v.starts_with('1') || v == "gca" || v == "GCA" {
                    1
                } else if v.starts_with('2') || v == "sco" || v == "SCO" {
                    2
                } else if v.starts_with('3') || v == "gff" || v == "GFF" {
                    3
                } else {
                    usage("Invalid output format specified.");
                };
                i += 1;
            }
            _ => usage("Unknown option."),
        }
        i += 1;
    }

    if want_info {
        crate::info::print_info(&opt);
        exit(0);
    }

    if !opt.quiet {
        eprint!("-------------------------------------\n");
        eprint!("PRODIGAL v{} [{}]         \n", VERSION, DATE);
        eprint!("Univ of Tenn / Oak Ridge National Lab\n");
        eprint!("Doug Hyatt, Loren Hauser, et al.     \n");
        eprint!("-------------------------------------\n");
    }

    let mut do_training = false;
    if let Some(tf) = &train_file {
        if opt.is_meta {
            eprint!("\nError: cannot specify metagenomic sequence with a");
            eprint!(" training file.\n");
            exit(2);
        }
        let (rv, t) = read_training_file(tf);
        if rv == 1 {
            do_training = true;
        } else {
            if opt.force_nonsd {
                eprint!("\nError: cannot force non-SD finder with a training");
                eprint!(" file already created!\n");
                exit(3);
            }
            if !opt.quiet {
                eprint!("Reading in training data from file {}...", tf);
            }
            let t = t.unwrap();
            if user_tt > 0 && user_tt != t.trans_table {
                eprint!("\n\nWarning: user-specified translation table does");
                eprint!("not match the one in the specified training file! \n\n");
            }
            tinf = t;
            if rv == -1 {
                eprint!("\n\nError: training file did not read correctly!\n");
                exit(4);
            }
            if !opt.quiet {
                eprint!("done!\n");
                eprint!("-------------------------------------\n");
            }
        }
    }

    if !opt.is_meta && train_file.is_none() && input_file.is_none() {
        // upstream: a terminal on stdin prints help; a pipe is copied to a tmp file
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe { libc::fstat(0, &mut st) } == -1 {
            eprint!("\nError: can't fstat standard input.\n\n");
            exit(5);
        }
        let fmt = st.st_mode & libc::S_IFMT;
        if fmt == libc::S_IFCHR {
            help();
        } else if fmt == libc::S_IFIFO && !opt.quiet {
            eprint!("Piped input detected, copying stdin to a tmp file...");
            eprint!("done!\n");
            eprint!("-------------------------------------\n");
        }
    }

    let data = {
        let _t = crate::pool::prof::t("read input");
        read_input(input_file.as_deref())
    };
    let mut out_w: Box<dyn Write + Send> = match open_out(&output_file, "output", 6) {
        Some(w) => w,
        None => Box::new(std::io::BufWriter::with_capacity(1 << 20, std::io::stdout())),
    };
    let mut start_w = open_out(&start_file, "start", 7);
    let mut trans_w = open_out(&trans_file, "translation", 8);
    let mut nuc_w = open_out(&nuc_file, "gene nucleotide", 16);


    let mut rd = LineReader::new(&data);
    if !opt.is_meta && (do_training || train_file.is_none()) {
        if !opt.quiet {
            eprint!("Request:  Single Genome, Phase:  Training\n");
            eprint!("Reading in the sequence(s) to train...");
        }
        let mut ts = {
            let _t = crate::pool::prof::t("train: parse+encode");
            read_seq_training(&mut rd, opt.do_mask)
        };
        let slen = ts.enc.slen;
        tinf.gc = ts.gc;
        if slen == 0 {
            eprint!("\n\nSequence read failed (file must be Fasta, ");
            eprint!("Genbank, or EMBL format).\n\n");
            exit(9);
        }
        if slen < MIN_SINGLE_GENOME {
            eprint!("\n\nError:  Sequence must be {}", MIN_SINGLE_GENOME);
            eprint!(" characters (only {} read).\n(Consider", slen);
            eprint!(" running with the -p meta option or finding");
            eprint!(" more contigs from the same genome.)\n\n");
            exit(10);
        }
        if slen < IDEAL_SINGLE_GENOME {
            eprint!("\n\nWarning:  ideally Prodigal should be given at");
            eprint!(" least {} bases for ", IDEAL_SINGLE_GENOME);
            eprint!("training.\nYou may get better results with the ");
            eprint!("-p meta option.\n\n");
        }
        if !opt.quiet {
            eprint!("{} bp seq created, {} pct GC\n", slen, crate::cfmt::f(2, tinf.gc * 100.0));
            eprint!("Locating all potential starts and stops...");
        }
        train_single(&ts, &mut tinf, &opt);
        ts.masks.clear();
        if do_training {
            let tf = train_file.as_ref().unwrap();
            if !opt.quiet {
                eprint!("Writing data to training file {}...", tf);
            }
            if write_training_file(tf, &tinf) != 0 {
                eprint!("\nError: could not write training file!\n");
                exit(12);
            }
            if !opt.quiet {
                eprint!("done!\n");
            }
            flush_all(&mut out_w, &mut start_w, &mut trans_w, &mut nuc_w);
            exit(0);
        }
        if !opt.quiet {
            eprint!("-------------------------------------\n");
        }
        rd.rewind();
    } else if opt.is_meta && !opt.quiet {
        eprint!("Request:  Metagenomic, Phase:  Training\n");
        eprint!("Initializing training files...");
    }
    let mm = if opt.is_meta { Some(MetaModels::load()) } else { None };
    let tg = crate::pool::prof::t("gpu: init + model upload");
    let gpu = crate::gpu::init(opt.device, opt.quiet, mm.as_ref());
    drop(tg);
    if opt.is_meta && !opt.quiet {
        eprint!("done!\n");
        eprint!("-------------------------------------\n");
    }
    if !opt.quiet {
        if opt.is_meta {
            eprint!("Request:  Metagenomic, Phase:  Gene Finding\n");
        } else {
            eprint!("Request:  Single Genome, Phase:  Gene Finding\n");
        }
    }

    let sinks = Sinks { want_start: start_w.is_some(), want_trans: trans_w.is_some(), want_nuc: nuc_w.is_some() };
    let lf = LenFactor::new(&tinf);
    let mut mr = MultiReader::new(rd, opt.do_mask);
    // the GPU pipeline keeps two batches' precompute in memory: smaller cap
    let default_mb = if gpu.is_some() { 16 } else { 32 };
    let batch_bases: usize =
        std::env::var("PF_BATCH_MB").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&v| v > 0).unwrap_or(default_mb) * 1_000_000;
    let batch_recs: usize = 65_536;
    let mut nseq_total = 0;
    // compute batch k+1 while a writer thread emits batch k (in order)
    let quiet = opt.quiet;
    std::thread::scope(|sc| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<(Vec<(i32, usize)>, Vec<SeqOut>)>(1);
        let (ow, sw, tw, nw) = (&mut out_w, &mut start_w, &mut trans_w, &mut nuc_w);
        let writer = sc.spawn(move || {
            for (ids, outs) in rx {
                let _t = crate::pool::prof::t("batch: write");
                for ((num, len), so) in ids.into_iter().zip(outs) {
                    if !quiet {
                        eprint!("Finding genes in sequence #{} ({} bp)...", num, len);
                        eprint!("done!\n");
                    }
                    let _ = ow.write_all(&so.out);
                    if let Some(w) = sw.as_mut() {
                        let _ = w.write_all(&so.start);
                    }
                    if let Some(w) = tw.as_mut() {
                        let _ = w.write_all(&so.trans);
                    }
                    if let Some(w) = nw.as_mut() {
                        let _ = w.write_all(&so.nuc);
                    }
                }
                let _ = ow.flush();
            }
        });
        // parse batch k+1 on its own thread while batch k is computed
        let (btx, brx) = std::sync::mpsc::sync_channel::<Vec<Record>>(1);
        let mr_ref = &mut mr;
        let reader = sc.spawn(move || {
            // ramp batch sizes (1, 2, 4, ... Mbp) so workers start at once
            let mut cap = 1_000_000usize;
            loop {
                let batch_bases = cap.min(batch_bases);
                cap *= 2;
                let _t = crate::pool::prof::t("batch: parse");
                let mut batch: Vec<Record> = Vec::new();
                let mut bases = 0usize;
                while bases < batch_bases && batch.len() < batch_recs {
                    match mr_ref.next_record() {
                        Some(r) => {
                            bases += r.seq.len();
                            batch.push(r);
                        }
                        None => break,
                    }
                }
                drop(_t);
                if batch.is_empty() || btx.send(batch).is_err() {
                    break;
                }
            }
        });
        if let (Some(mm), Some(g)) = (&mm, gpu.as_ref()) {
            // GPU pipeline: prepare batch k+1 on the CPU while the GPU runs k
            use crate::meta_run::{gpu_execute, gpu_finish, gpu_prepare, GpuBatch};
            let (opt_r, sinks_r) = (&opt, &sinks);
            let mut inflight: Option<std::thread::ScopedJoinHandle<(GpuBatch, Option<Vec<f64>>)>> = None;
            let emit = |h: std::thread::ScopedJoinHandle<(GpuBatch, Option<Vec<f64>>)>| -> bool {
                let (gb, path) = h.join().unwrap();
                let _t = crate::pool::prof::t("batch: gpu finish");
                let ids: Vec<(i32, usize)> = gb.batch.iter().map(|r| (r.num, r.seq.len())).collect();
                let outs = gpu_finish(gb, path, mm, opt_r, sinks_r);
                tx.send((ids, outs)).is_ok()
            };
            for batch in brx {
                nseq_total += batch.len();
                let t = crate::pool::prof::t("batch: gpu prepare");
                let mut gb = gpu_prepare(batch, mm, opt_r, sinks_r);
                drop(t);
                if let Some(h) = inflight.take() {
                    if !emit(h) {
                        break;
                    }
                }
                inflight = Some(sc.spawn(move || {
                    let path = gpu_execute(&mut gb, g, mm, opt_r);
                    (gb, path)
                }));
            }
            if let Some(h) = inflight.take() {
                emit(h);
            }
        } else {
            for batch in brx {
                nseq_total += batch.len();
                let _t = crate::pool::prof::t("batch: compute");
                let outs = if let Some(mm) = &mm {
                    crate::meta_run::run_meta_batch(&batch, mm, &opt, &sinks)
                } else {
                    run_single_batch(&batch, &tinf, &lf, &opt, &sinks)
                };
                drop(_t);
                let ids = batch.iter().map(|r| (r.num, r.seq.len())).collect();
                drop(batch);
                if tx.send((ids, outs)).is_err() {
                    break;
                }
            }
        }
        let _ = reader.join();
        drop(tx);
        let _ = writer.join();
    });
    if let Some(code) = mr.fatal {
        flush_all(&mut out_w, &mut start_w, &mut trans_w, &mut nuc_w);
        exit(code);
    }
    if nseq_total == 0 {
        flush_all(&mut out_w, &mut start_w, &mut trans_w, &mut nuc_w);
        eprint!("\nError:  no input sequences to analyze.\n\n");
        exit(18);
    }
    flush_all(&mut out_w, &mut start_w, &mut trans_w, &mut nuc_w);
    if let (true, Some(g)) = (crate::pool::prof::on(), gpu.as_ref()) {
        eprint!("[prof] gpu: peak device memory {:.1} MiB\n", g.mem_used() as f64 / 1048576.0);
    }
    crate::pool::prof::dump();
    let _ = dprog; // keep import used in all cfgs
    0
}

fn flush_all(
    o: &mut Box<dyn Write + Send>,
    s: &mut Option<Box<dyn Write + Send>>,
    t: &mut Option<Box<dyn Write + Send>>,
    n: &mut Option<Box<dyn Write + Send>>,
) {
    let _ = o.flush();
    for w in [s, t, n] {
        if let Some(w) = w.as_mut() {
            let _ = w.flush();
        }
    }
}

fn atoi(s: &str) -> i32 {
    let b = s.trim_start().as_bytes();
    let mut i = 0;
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut v: i64 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        v = v * 10 + (b[i] - b'0') as i64;
        if v > i32::MAX as i64 {
            break;
        }
        i += 1;
    }
    (if neg { -v } else { v }) as i32
}

fn run_single_batch(batch: &[Record], tinf: &Training, lf: &LenFactor, opt: &Options, sinks: &Sinks) -> Vec<SeqOut> {
    let threads = opt.threads;
    let big = 1_000_000usize;
    let mut outs: Vec<Option<SeqOut>> = (0..batch.len()).map(|_| None).collect();
    let small: Vec<usize> = (0..batch.len()).filter(|&k| batch[k].seq.len() < big).collect();
    let res = crate::pool::par_map(small.len(), threads, |q| {
        let r = &batch[small[q]];
        let enc = EncSeq::new(r.seq.clone(), r.useq.clone());
        find_single(r, &enc, tinf, lf, opt, sinks, 1)
    });
    for (q, so) in res.into_iter().enumerate() {
        outs[small[q]] = Some(so);
    }
    for k in 0..batch.len() {
        if outs[k].is_none() {
            let r = &batch[k];
            let enc = EncSeq::new(r.seq.clone(), r.useq.clone());
            outs[k] = Some(find_single(r, &enc, tinf, lf, opt, sinks, threads));
        }
    }
    outs.into_iter().map(|o| o.unwrap()).collect()
}
