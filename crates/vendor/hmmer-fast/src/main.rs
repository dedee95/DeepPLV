use hmmer_fast::*;

fn filterstats(args: &[String]) {
    let isa = simd::detect();
    let hmms = hmm::read_all_hmms(&args[0]).unwrap_or_else(|e| panic!("{e}"));
    let batch = seqio::read_all(&args[1]).unwrap_or_else(|e| panic!("{e}"));
    let cfg = pipeline::PliConfig::new(pipeline::Mode::Search);
    let targets: Vec<vit::Target> = (0..batch.n()).map(|i| vit::Target { dsq: batch.dsq(i), l: batch.len[i] }).collect();
    let t0 = std::time::Instant::now();
    for (mi, h) in hmms.iter().enumerate() {
        let ctx = model::ModelCtx::new(mi, h, isa);
        let mut bg = bg::Bg::new();
        bg.set_filter(h.m, &h.compo);
        let mut st = types::PipelineStats::default();
        let mut ws = filter::FilterWorkspace::default();
        let mut out = Vec::new();
        filter::run_filters(&ctx, &mut bg, &cfg, isa, &targets, None, &mut st, &mut ws, &mut out);
        println!("{}\t{}\t{}\t{}\t{}", h.name, st.nseqs, st.n_past_msv, st.n_past_bias, st.n_past_vit);
    }
    eprintln!("isa={} elapsed={:.3}s", isa.name(), t0.elapsed().as_secs_f64());
}

fn prof(args: &[String]) {
    let isa = simd::detect();
    let hmms = hmm::read_all_hmms(&args[0]).unwrap_or_else(|e| panic!("{e}"));
    let batch = seqio::read_all(&args[1]).unwrap_or_else(|e| panic!("{e}"));
    let (mut tm, mut tb, mut tv, mut tc) = (0f64, 0f64, 0f64, 0f64);
    let (mut nb, mut nv) = (0usize, 0usize);
    for (mi, h) in hmms.iter().enumerate() {
        let t = std::time::Instant::now();
        let ctx = model::ModelCtx::new(mi, h, isa);
        tc += t.elapsed().as_secs_f64();
        let mut bg = bg::Bg::new();
        bg.set_filter(h.m, &h.compo);
        let t = std::time::Instant::now();
        let mut sc = vec![0f32; batch.n()];
        for i in 0..batch.n() { if batch.len[i] > 0 { sc[i] = ctx.msv.score(isa, batch.dsq(i), batch.len[i]); } }
        tm += t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let mut keep = Vec::new();
        for i in 0..batch.n() { if batch.len[i] > 0 && i % 8 == 0 { bg.set_length(batch.len[i]); let _ = bg.filter_score(batch.dsq(i), batch.len[i]); nb += 1; keep.push(i);} }
        tb += t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let tg: Vec<vit::Target> = keep.iter().filter(|&&i| i % 64 == 0).map(|&i| vit::Target { dsq: batch.dsq(i), l: batch.len[i] }).collect();
        nv += tg.len();
        let mut o = vec![0f32; tg.len()];
        let mut ws = vit::VitWorkspace::default();
        vit::vit_batch(&ctx.vit, isa, &tg, &mut o, &mut ws);
        tv += t.elapsed().as_secs_f64();
    }
    let res: usize = batch.len.iter().sum();
    let summ: usize = hmms.iter().map(|h| h.m).sum();
    let cells = res as f64 * summ as f64;
    println!("ctx {:.3}s  msv {:.3}s ({:.1} Gcells/s)  bias {:.3}s ({} seqs)  vit {:.3}s ({} seqs, {:.2} Gcells/s)", tc, tm, cells / tm / 1e9, tb, nb, tv, nv, (cells / batch.n() as f64 * nv as f64 / hmms.len() as f64) / tv / 1e9);
}

fn gpustats(args: &[String]) {
    let isa = simd::detect();
    let gpu = cuda::Gpu::load(0).unwrap_or_else(|e| panic!("GPU load failed: {e}"));
    eprintln!("gpu: {} ({} SMs, {} MB) via {}", gpu.name, gpu.sm_count, gpu.total_mem >> 20, gpu.lib);
    let hmms = hmm::read_all_hmms(&args[0]).unwrap_or_else(|e| panic!("{e}"));
    let batch = seqio::read_all(&args[1]).unwrap_or_else(|e| panic!("{e}"));
    let cfg = pipeline::PliConfig::new(pipeline::Mode::Search);
    let targets: Vec<vit::Target> = (0..batch.n()).map(|i| vit::Target { dsq: batch.dsq(i), l: batch.len[i] }).collect();
    let ctxs: Vec<model::ModelCtx> = hmms.iter().enumerate().map(|(i, h)| model::ModelCtx::new(i, h, isa)).collect();
    let (mut tabs, mut moff, mut ps, mut gidx) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (g, c) in ctxs.iter().enumerate() {
        let (t, p) = cuda::gpu_table(&c.msv);
        if p > cuda::GPU_MAX_P {
            continue;
        }
        moff.push(tabs.len() as i64);
        tabs.extend_from_slice(&t);
        ps.push(p);
        gidx.push(g);
    }
    gpu.upload_models(&tabs, &moff, &ps).unwrap();
    let soff: Vec<i64> = batch.off.iter().map(|&o| o as i64).collect();
    let slen: Vec<i32> = batch.len.iter().map(|&l| l as i32).collect();
    let n = batch.n();
    let mut out = vec![0i16; gidx.len() * n];
    let res: usize = batch.len.iter().sum();
    let summ: usize = gidx.iter().map(|&g| hmms[g].m).sum();
    for pass in ["cold", "warm"] {
        let t0 = std::time::Instant::now();
        gpu.ssv_cross(&batch.dsq, &soff, &slen, gidx.len(), &mut out).unwrap();
        let el = t0.elapsed().as_secs_f64();
        eprintln!("gpu ssv ({pass}) {:.3}s  {:.1} Gcells/s  ({} of {} models on GPU)", el, res as f64 * summ as f64 / el / 1e9, gidx.len(), hmms.len());
    }
    let mut nmis = 0usize;
    let mut nchk = 0usize;
    let mut xe_all: Vec<Option<Vec<msv::Xe>>> = vec![None; ctxs.len()];
    for (j, &g) in gidx.iter().enumerate() {
        let c = &ctxs[g];
        let xe: Vec<msv::Xe> = (0..n).map(|s| c.msv.xe_from_signed(out[j * n + s])).collect();
        for s in (0..n).step_by(7) {
            let cpu = msv::ssv_xe(&c.msv, isa, batch.dsq(s), batch.len[s]);
            let ok = match xe[s] { msv::Xe::Value(v) => v == cpu, msv::Xe::Overflow => cpu as i32 >= 255 - c.msv.bias_b as i32 };
            nchk += 1;
            if !ok { nmis += 1; }
        }
        xe_all[g] = Some(xe);
    }
    for (mi, c) in ctxs.iter().enumerate() {
        let mut bg = bg::Bg::new();
        bg.set_filter(c.m, &hmms[mi].compo);
        let mut st = types::PipelineStats::default();
        let mut ws = filter::FilterWorkspace::default();
        let mut o = Vec::new();
        filter::run_filters(c, &mut bg, &cfg, isa, &targets, xe_all[mi].as_deref(), &mut st, &mut ws, &mut o);
        println!("{}\t{}\t{}\t{}\t{}", hmms[mi].name, st.nseqs, st.n_past_msv, st.n_past_bias, st.n_past_vit);
    }
    eprintln!("xe mismatches: {nmis} of {nchk} checked pairs (every 7th sequence, all GPU models)");
}

fn gpucheck(args: &[String]) {
    let isa = simd::detect();
    let gpu = cuda::Gpu::load(0).unwrap_or_else(|e| panic!("GPU load failed: {e}"));
    eprintln!("gpu: {} ({} SMs) via {}", gpu.name, gpu.sm_count, gpu.lib);
    let hmms = hmm::read_all_hmms(&args[0]).unwrap_or_else(|e| panic!("{e}"));
    let batch = seqio::read_all(&args[1]).unwrap_or_else(|e| panic!("{e}"));
    let max_pairs = args.get(2).map(|v| v.parse().unwrap()).unwrap_or(50_000);
    let ctxs: Vec<model::ModelCtx> = hmms.iter().enumerate().map(|(i, h)| model::ModelCtx::new(i, h, isa)).collect();
    let bad = gpupipe::selfcheck(&gpu, &ctxs, &batch, isa, max_pairs);
    eprintln!("GPUCHECK {}", if bad == 0 { "PASS" } else { "FAIL" });
    std::process::exit(if bad == 0 { 0 } else { 1 });
}

fn main() {
    hmmer_fast::simd::malloc_tune();
    hmmer_fast::simd::hmmer_fp_init();
    let args: Vec<String> = std::env::args().collect();
    let argv0 = args.first().cloned().unwrap_or_else(|| "hmmer-fast".into());
    let base = std::path::Path::new(&argv0).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    // multi-call: invoked as hmmsearch / hmmscan / hmmpress (symlink or wrapper), or as a subcommand
    let (prog, rest, a0) = match base.as_str() {
        "hmmsearch" | "hmmscan" | "hmmpress" => (base.clone(), &args[1..], argv0.clone()),
        _ => match args.get(1).map(|s| s.as_str()) {
            Some(p @ ("hmmsearch" | "hmmscan" | "hmmpress" | "filterstats" | "prof" | "gpustats" | "gpucheck" | "info")) => {
                (p.to_string(), &args[2..], p.to_string())
            }
            Some("--info") => ("info".to_string(), &args[2..], argv0.clone()),
            _ => {
                eprintln!("hmmer-fast {}: HMMER 3.4 compatible hmmsearch/hmmscan", env!("CARGO_PKG_VERSION"));
                eprintln!("usage: hmmer-fast <hmmsearch|hmmscan|hmmpress|info> [options] ...");
                eprintln!("       (or invoke through a hmmsearch/hmmscan/hmmpress symlink)");
                std::process::exit(1);
            }
        },
    };
    match prog.as_str() {
        "hmmsearch" | "hmmscan" => cli::run_search_or_scan(&prog, &a0, rest),
        "hmmpress" => cli::run_press(rest),
        "info" => {
            let mut a = rest.to_vec();
            a.push("--info".into());
            cli::run_search_or_scan("hmmsearch", &a0, &a)
        }
        "filterstats" => filterstats(rest),
        "prof" => prof(rest),
        "gpustats" => gpustats(rest),
        "gpucheck" => gpucheck(rest),
        _ => unreachable!(),
    }
}
