//! Search orchestration: input, query batching, device selection, threading, output.
//!
//! Queries are grouped exactly like blastp groups them (CBlastInput::GetNextSeqBatch: add
//! queries until the batch holds at least `BATCH_SIZE` residues) because the composition-based
//! traceback looks at every query of a batch at once. Within a batch, the preliminary stage is
//! independent per (query, subject) and runs on all threads (CPU) or on the GPU; the collector
//! is order-insensitive, so results never depend on scheduling.

use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use crate::cli::{Args, Device};
use crate::db::{BlastDb, SubjectSet, SubjectSource};
use crate::format::{self, DisplayMatrix, Gumbel, PairwiseParams, Tabular, TabularContext};
use crate::prelim::{PrelimCollector, PrelimSearcher, SharedCollectors};
use crate::setup::{self, QuerySetup};
use crate::traceback::SubjectSeqs;
use crate::types::{HspList, Query, QueryResult, SearchOptions};

/// `GetQueryBatchSize(eBlastp)`; blastp honours the BATCH_SIZE environment variable.
const DEFAULT_BATCH_SIZE: usize = 10000;

pub fn cpu_features() -> &'static str {
    crate::simd::active_isa_name()
}

fn print_info(args: &Args) {
    println!("blastp-fast {} (NCBI BLAST+ 2.9.0 blastp compatible)", env!("CARGO_PKG_VERSION"));
    println!(
        "cpu: {} threads available, simd {}",
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        cpu_features()
    );
    if args.device == Device::Cpu {
        println!("gpu: disabled (--device cpu)");
        return;
    }
    match crate::cuda::Gpu::load(args.gpu_id) {
        Ok(g) => {
            println!(
                "gpu: {} ({} SMs, {:.1} GiB) via {}",
                g.name,
                g.sm_count,
                g.total_mem as f64 / (1u64 << 30) as f64,
                g.lib
            );
            for s in &g.skipped {
                println!("gpu: skipped {s}");
            }
        }
        Err(e) => println!("gpu: unavailable ({e}); CPU fallback"),
    }
}

struct Subjects<'a>(&'a (dyn SubjectSource + Sync));

impl SubjectSeqs for Subjects<'_> {
    fn subject(&self, oid: u32) -> &[u8] {
        self.0.seq(oid)
    }
}

fn verbose() -> bool {
    std::env::var_os("BLASTP_FAST_VERBOSE").is_some()
}

/// Query batches as blastp forms them.
pub fn query_batches(lens: &[usize], batch_size: usize) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < lens.len() {
        let mut j = i;
        let mut size = 0usize;
        while j < lens.len() && size < batch_size {
            size += lens[j];
            j += 1;
        }
        out.push(i..j);
        i = j;
    }
    out
}

fn batch_size() -> usize {
    std::env::var("BATCH_SIZE").ok().and_then(|v| v.trim().parse().ok()).filter(|&v| v > 0).unwrap_or(DEFAULT_BATCH_SIZE)
}

/// Preliminary search for every query of a batch on CPU threads.
pub fn prelim_cpu(
    searchers: &[PrelimSearcher],
    subjects: &(dyn SubjectSource + Sync),
    threads: usize,
) -> Vec<PrelimCollector> {
    if crate::multiscan::supported(searchers) && std::env::var_os("BLASTP_FAST_NO_GROUPS").is_none() {
        return crate::multiscan::prelim_groups(searchers, subjects, threads);
    }
    let n = subjects.num_seqs();
    const CHUNK: usize = 1024;
    let chunks_per_query = n.div_ceil(CHUNK);
    let total = chunks_per_query * searchers.len();
    let next = AtomicUsize::new(0);
    let shared = SharedCollectors::new(searchers);
    let worker = || {
        let mut ws: Vec<Option<crate::prelim::Workspace>> = (0..searchers.len()).map(|_| None).collect();
        let mut cols = shared.local();
        loop {
            let item = next.fetch_add(1, Ordering::Relaxed);
            if item >= total {
                break;
            }
            let qi = item / chunks_per_query;
            let c = item % chunks_per_query;
            let srch = &searchers[qi];
            let w = ws[qi].get_or_insert_with(|| srch.new_workspace());
            for oid in c * CHUNK..((c + 1) * CHUNK).min(n) {
                let s = subjects.seq(oid as u32);
                if let Some(list) = srch.search_subject(w, oid as u32, s) {
                    cols.add(qi, list);
                }
            }
        }
    };
    if threads <= 1 {
        worker();
    } else {
        std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(worker);
            }
        });
    }
    shared.into_inner()
}

enum Output {
    Tabular(Tabular),
    Pairwise,
}

pub fn run(args: &Args) -> Result<(), String> {
    if args.info {
        print_info(args);
        return Ok(());
    }
    let t0 = Instant::now();
    let qpath = args.query.clone().unwrap_or_else(|| "-".into());
    let parsed = if qpath == "-" {
        let mut data = Vec::new();
        std::io::Read::read_to_end(&mut std::io::stdin(), &mut data).map_err(|e| e.to_string())?;
        crate::fasta::parse_fasta(&data, "Query_")?
    } else {
        crate::fasta::read_query_file(&qpath)?
    };
    for w in &parsed.warnings {
        eprintln!("{w}");
    }
    let queries = parsed.queries;

    let subject_set;
    let blastdb;
    let subjects: &(dyn SubjectSource + Sync) = if let Some(db) = &args.db {
        blastdb = BlastDb::open(db)?;
        &blastdb
    } else {
        let path = args.subject.as_ref().expect("checked by the CLI");
        let (set, warns) = SubjectSet::from_fasta_file(path)?;
        for w in warns {
            eprintln!("{w}");
        }
        subject_set = set;
        &subject_set
    };

    let outfmt = format::parse_outfmt(&args.outfmt)?;
    let pairwise = outfmt.format == 0;
    if !pairwise && outfmt.format != 6 && outfmt.format != 7 && outfmt.format != 10 {
        return Err(format!("-outfmt {} is not supported by blastp-fast (0, 6, 7, 10)", outfmt.format));
    }
    let mut opts: SearchOptions = args.opts.clone();
    let (num_descriptions, num_alignments) = if pairwise {
        match args.max_target_seqs {
            Some(m) => (m, m),
            None => (args.num_descriptions.unwrap_or(500), args.num_alignments.unwrap_or(250)),
        }
    } else {
        if args.num_descriptions.is_some() {
            eprintln!("Warning: [blastp] The parameter -num_descriptions is ignored for output formats > 4 . Use -max_target_seqs to control output");
        }
        if args.num_alignments.is_some() {
            eprintln!("Warning: [blastp] The parameter -num_alignments is ignored for output formats > 4 . Use -max_target_seqs to control output");
        }
        (0, 0)
    };
    opts.max_target_seqs = if pairwise {
        args.max_target_seqs.unwrap_or(num_descriptions.max(num_alignments)).max(1)
    } else {
        args.max_target_seqs.unwrap_or(500)
    };
    if opts.max_target_seqs < 5 {
        eprintln!("Warning: [blastp] Examining 5 or more matches is recommended");
    }

    let src = setup::SubjectSource {
        total_length: subjects.total_length(),
        num_seqs: subjects.num_seqs() as i64,
        avg_seq_len: (subjects.total_length() / (subjects.num_seqs().max(1) as i64)) as i32,
        min_seq_len: subjects.min_seq_len() as i32,
        first_seq_len: if subjects.num_seqs() > 0 { subjects.seq_len(0) as i32 } else { 0 },
    };

    let threads = args.num_threads.max(1);
    let gpu = match args.device {
        Device::Cpu => None,
        Device::Auto => crate::cuda::Gpu::load(args.gpu_id).ok(),
        Device::Cuda => Some(crate::cuda::Gpu::load(args.gpu_id).map_err(|e| format!("--device cuda: {e}"))?),
    };
    if verbose() {
        match &gpu {
            Some(g) => eprintln!("[blastp-fast] device: {} via {}", g.name, g.lib),
            None => eprintln!("[blastp-fast] device: CPU x{threads} ({})", cpu_features()),
        }
    }
    let mut gpu_engine = match &gpu {
        Some(g) => Some(crate::gpu_engine::GpuEngine::new(g, subjects)?),
        None => None,
    };

    let display_matrix = {
        let m = crate::matrix::Matrix::load(&opts.matrix)?;
        DisplayMatrix::new(move |a, b| m.s[a as usize][b as usize])
    };
    let output = if pairwise { Output::Pairwise } else { Output::Tabular(Tabular::new(&outfmt)?) };

    let mut out: Box<dyn Write> = match &args.out {
        Some(p) if p != "-" => Box::new(std::io::BufWriter::with_capacity(
            1 << 20,
            std::fs::File::create(p).map_err(|e| format!("cannot create {p}: {e}"))?,
        )),
        _ => Box::new(std::io::BufWriter::with_capacity(1 << 20, std::io::stdout())),
    };
    let mut gumbel: Option<Gumbel> = None;

    let lens: Vec<usize> = queries.iter().map(|q| q.seq.len()).collect();
    let subj = Subjects(subjects);
    let mut t_prelim = 0.0;
    let t_tb = std::sync::Mutex::new(0.0f64);
    let mut prolog_done = false;
    // Traceback + formatting of one batch (CPU threads). With a GPU it overlaps the next
    // batch's preliminary stage; output is still written in batch order.
    let finish = |range: std::ops::Range<usize>,
                  setups: Vec<QuerySetup>,
                  prelim: Vec<Vec<HspList>>,
                  prolog: bool,
                  gumbel: Option<Gumbel>|
     -> Result<Vec<u8>, String> {
        let batch: &[Query] = &queries[range];
        let tt = Instant::now();
        let results: Vec<QueryResult> = if opts.ungapped {
            prelim
                .into_iter()
                .enumerate()
                .map(|(i, lists)| crate::tb_engine::ungapped_results(i, &setups[i], lists, &opts))
                .collect()
        } else {
            let pairs: Vec<(&QuerySetup, &Query)> = setups.iter().zip(batch.iter()).collect();
            crate::tb_engine::traceback_parallel(&pairs, &subj, prelim, &opts, threads)?
        };
        *t_tb.lock().unwrap() += tt.elapsed().as_secs_f64();
        let mut buf: Vec<u8> = Vec::with_capacity(1 << 20);
        match &output {
            Output::Tabular(tab) => {
                let ctx = TabularContext {
                    program_version: format::PROGRAM_VERSION,
                    subjects,
                    matrix: &display_matrix,
                    hitlist_size: opts.max_target_seqs,
                };
                for (q, r) in batch.iter().zip(&results) {
                    tab.write_query(&mut buf, &ctx, q, r)?;
                }
            }
            Output::Pairwise => {
                let params = PairwiseParams {
                    program_version: format::PROGRAM_VERSION,
                    matrix_name: &opts.matrix,
                    matrix: &display_matrix,
                    gapped: !opts.ungapped,
                    gap_open: opts.gap_open,
                    gap_extend: opts.gap_extend,
                    threshold: opts.threshold,
                    window_size: opts.window_size,
                    num_descriptions,
                    num_alignments,
                    gumbel,
                };
                if prolog {
                    format::pairwise::write_prolog(&mut buf, &params, &subjects.report_info());
                }
                for (q, r) in batch.iter().zip(&results) {
                    format::pairwise::write_query(&mut buf, &params, q, r, subjects)?;
                }
            }
        }
        Ok(buf)
    };
    let overlap = gpu_engine.is_some();
    std::thread::scope(|sc| -> Result<(), String> {
        let mut pending: Option<std::thread::ScopedJoinHandle<'_, Result<Vec<u8>, String>>> = None;
        for range in query_batches(&lens, batch_size()) {
            let batch: &[Query] = &queries[range.clone()];
            let mut setups = Vec::with_capacity(batch.len());
            for q in batch {
                let s = QuerySetup::with_source(&opts, q, src)?;
                for w in &s.warnings {
                    eprintln!("Warning: [blastp] Query_{} {}: {}", range.start + setups.len() + 1, q.id, w);
                }
                setups.push(s);
            }
            if gumbel.is_none() {
                if let Some(g) = setups.first().and_then(|s| s.gbp) {
                    gumbel = Some(Gumbel { a: g.a, alpha: g.alpha, sigma: g.sigma, a_un: g.a_un, alpha_un: g.alpha_un });
                }
            }
            let tp = Instant::now();
            let mut searchers = Vec::with_capacity(batch.len());
            for (q, s) in batch.iter().zip(&setups) {
                searchers.push(PrelimSearcher::new(&opts, s, &q.seq)?);
            }
            let collectors = match gpu_engine.as_mut() {
                Some(ge) => ge.prelim(&searchers, subjects, threads)?,
                None => prelim_cpu(&searchers, subjects, threads),
            };
            drop(searchers);
            let cbs = opts.comp_based_stats > 0;
            let prelim: Vec<Vec<HspList>> = collectors.into_iter().map(|c| c.finish(cbs)).collect();
            t_prelim += tp.elapsed().as_secs_f64();
            if let Some(h) = pending.take() {
                let b = h.join().expect("traceback worker panicked")?;
                out.write_all(&b).map_err(|e| format!("write: {e}"))?;
            }
            let prolog = !prolog_done;
            prolog_done = true;
            let g = gumbel;
            let finish = &finish;
            if overlap {
                pending = Some(sc.spawn(move || finish(range, setups, prelim, prolog, g)));
            } else {
                let b = finish(range, setups, prelim, prolog, g)?;
                out.write_all(&b).map_err(|e| format!("write: {e}"))?;
            }
        }
        if let Some(h) = pending.take() {
            let b = h.join().expect("traceback worker panicked")?;
            out.write_all(&b).map_err(|e| format!("write: {e}"))?;
        }
        Ok(())
    })?;
    let t_tb = *t_tb.lock().unwrap();
    let mut buf: Vec<u8> = Vec::new();
    match &output {
        Output::Tabular(tab) => tab.write_epilog(&mut buf, queries.len()),
        Output::Pairwise => {
            let params = PairwiseParams {
                program_version: format::PROGRAM_VERSION,
                matrix_name: &opts.matrix,
                matrix: &display_matrix,
                gapped: !opts.ungapped,
                gap_open: opts.gap_open,
                gap_extend: opts.gap_extend,
                threshold: opts.threshold,
                window_size: opts.window_size,
                num_descriptions,
                num_alignments,
                gumbel,
            };
            if !prolog_done {
                format::pairwise::write_prolog(&mut buf, &params, &subjects.report_info());
            }
            format::pairwise::write_epilog(&mut buf, &params, &subjects.report_info());
        }
    }
    out.write_all(&buf).map_err(|e| format!("write: {e}"))?;
    out.flush().map_err(|e| format!("write: {e}"))?;
    if verbose() {
        if let Some(p) = gpu.as_ref().and_then(|g| g.peak_bytes()) {
            eprintln!("[blastp-fast] gpu peak device allocations: {:.1} MiB", p as f64 / (1u64 << 20) as f64);
        }
        eprintln!(
            "[blastp-fast] queries={} prelim={:.3}s traceback={:.3}s total={:.3}s",
            queries.len(),
            t_prelim,
            t_tb,
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}
