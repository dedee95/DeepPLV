//! End-to-end parity of the post-Viterbi stack against C HMMER 3.4 hmmsearch output.
//!
//! Runs post_viterbi() on EVERY (model, sequence) pair (F3 decides; MSV/Viterbi are not run),
//! applies p7_tophits_Threshold logic, formats tblout/domtblout numeric columns like C, and
//! compares to the C HMMER reference tables in $HMMER_FAST_TEST_REF. domZ is taken from the C
//! reference (number of C-reported targets per query) so rows that C dropped at MSV/Viterbi
//! cannot perturb c-Evalues of other rows.
//!
//! Fixtures: HMMER_FAST_PARITY=globins,mgnifams300,pfam200_sprot20k (default: globins).

use hmmer_fast::bg::Bg;
use hmmer_fast::hmm::read_all_hmms;
use hmmer_fast::pipeline::{Mode, PliConfig};
use hmmer_fast::post::{post_viterbi, FbProfile, PostOutcome, PostWorkspace};
use hmmer_fast::profile::Profile;
use hmmer_fast::seqio::read_all;
use hmmer_fast::types::Hit;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

fn env_dir(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("{name} must point at the parity data (see README, 'Tests'); run with `cargo test -- --ignored`"))
}
/// HMM + FASTA inputs of the parity fixtures.
fn data() -> String {
    env_dir("HMMER_FAST_TEST_DATA")
}
/// Reference tables and output written by C HMMER 3.4 for the same inputs.
fn refd() -> String {
    env_dir("HMMER_FAST_TEST_REF")
}
/// Scratch directory for the per-fixture parity reports.
fn outd() -> String {
    env_dir("HMMER_FAST_TEST_OUT")
}

/// C printf "%.{p}g"
fn fmt_g(x: f64, p: usize) -> String {
    if x == 0.0 {
        return "0".to_string();
    }
    if !x.is_finite() {
        return if x.is_nan() { "nan".into() } else if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let e_str = format!("{:.*e}", p - 1, x);
    let (mant, exp) = e_str.split_once('e').unwrap();
    let e: i32 = exp.parse().unwrap();
    if e < -4 || e >= p as i32 {
        let mut m = mant.to_string();
        if m.contains('.') {
            while m.ends_with('0') {
                m.pop();
            }
            if m.ends_with('.') {
                m.pop();
            }
        }
        format!("{}e{}{:02}", m, if e < 0 { '-' } else { '+' }, e.abs())
    } else {
        let prec = (p as i32 - 1 - e).max(0) as usize;
        let mut s = format!("{:.*}", prec, x);
        if s.contains('.') {
            while s.ends_with('0') {
                s.pop();
            }
            if s.ends_with('.') {
                s.pop();
            }
        }
        s
    }
}

/// C HMMER runs with FTZ|DAZ: an E-value that underflows to a subnormal double prints as 0.
fn ev(x: f64) -> String {
    fmt_g(if x != 0.0 && x.abs() < f64::MIN_POSITIVE { 0.0 } else { x }, 2)
}

fn f1(x: f64) -> String {
    format!("{:.1}", x)
}

struct Fixture {
    name: &'static str,
    hmm: &'static str,
    seq: &'static str,
    scan: bool,
    /// --cut_ga (hmmsearch)
    ga: bool,
}

const FIXTURES: &[Fixture] = &[
    Fixture { name: "globins", hmm: "globins4.hmm", seq: "globins45.fa", scan: false, ga: false },
    Fixture { name: "mgnifams300", hmm: "hmm300.hmm", seq: "queries300.faa", scan: false, ga: false },
    Fixture { name: "pfam200_sprot20k", hmm: "pfam200.hmm", seq: "sprot20k.fa", scan: false, ga: false },
    Fixture { name: "pfam200_ga", hmm: "pfam200.hmm", seq: "sprot20k.fa", scan: false, ga: true },
    Fixture { name: "scan_sprot500", hmm: "pfam2000.hmm", seq: "sprot500.fa", scan: true, ga: false },
];

fn read_ref(path: &str, nfields: usize) -> Vec<Vec<String>> {
    let txt = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    txt.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| l.split_whitespace().take(nfields).map(str::to_string).collect())
        .collect()
}

const CONST_LOG2R: f64 = 1.442_695_040_888_963_41;

struct QueryHits {
    qname: String,
    qacc: String,
    qlen: usize,
    hits: Vec<Hit>,
}

fn run_fixture(fx: &Fixture, nthreads: usize) -> (usize, usize, usize, usize) {
    hmmer_fast::simd::hmmer_fp_init();
    let hmms = read_all_hmms(&format!("{}/{}", data(), fx.hmm)).expect("hmm read");
    let seqs = read_all(&format!("{}/{}", data(), fx.seq)).expect("seq read");
    let nseq = seqs.n();
    let mut cfg = PliConfig::new(if fx.scan { Mode::Scan } else { Mode::Search });
    cfg.z = 0.0; // unknown during search, as in hmmsearch without -Z

    let mut all: Vec<QueryHits> = Vec::new();
    let t0 = std::time::Instant::now();
    let mut n_f3 = 0usize;
    if fx.scan {
        let models: Vec<(Profile, FbProfile)> = hmms
            .iter()
            .map(|h| {
                let gm = Profile::config(h, &Bg::new(), 100);
                let om = FbProfile::new(&gm);
                (gm, om)
            })
            .collect();
        for i in 0..nseq {
            let l = seqs.len[i];
            let dsq = seqs.dsq(i);
            let next = std::sync::atomic::AtomicUsize::new(0);
            let desc = if seqs.descs[i].is_empty() { None } else { Some(seqs.descs[i].as_str()) };
            let mut results: Vec<(usize, Hit)> = std::thread::scope(|s| {
                let mut hs = Vec::new();
                for _ in 0..nthreads {
                    let (models, seqs, cfg, next) = (&models, &seqs, &cfg, &next);
                    hs.push(s.spawn(move || {
                    hmmer_fast::simd::hmmer_fp_init();
                        let mut ws = PostWorkspace::new(cfg.seed);
                        let mut out = Vec::new();
                        let mut npass = 0;
                        loop {
                            let m = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if m >= models.len() {
                                break;
                            }
                            let (gm, om0) = &models[m];
                            let mut om = om0.clone();
                            let mut bg = Bg::new();
                            bg.set_filter(gm.m, &gm.compo);
                            bg.set_length(l);
                            om.reconfig_length(l);
                            let nullsc = bg.null_one(l);
                            let filtersc = bg.filter_score(dsq, l);
                            let r = post_viterbi(&mut ws, &mut om, gm, &bg, cfg, &seqs.names[i], None, desc, dsq, l, nullsc, filtersc, m as i64);
                            match r.outcome {
                                PostOutcome::FailF3 => {}
                                PostOutcome::NoDomains | PostOutcome::NotReportable => npass += 1,
                                PostOutcome::Hit(h) => {
                                    npass += 1;
                                    out.push((m, *h));
                                }
                            }
                        }
                        (out, npass)
                    }));
                }
                let mut v = Vec::new();
                for h in hs {
                    let (o, np) = h.join().unwrap();
                    n_f3 += np;
                    v.extend(o);
                }
                v
            });
            results.sort_by_key(|(m, _)| *m);
            all.push(QueryHits {
                qname: seqs.names[i].clone(),
                qacc: "-".into(),
                qlen: l,
                hits: results.into_iter().map(|(_, h)| h).collect(),
            });
        }
    }
    for hmm in hmms.iter().filter(|_| !fx.scan) {
        let mut bg = Bg::new();
        let gm = Profile::config(hmm, &bg, 100);
        let om0 = FbProfile::new(&gm);
        let mut cfg = cfg.clone();
        if fx.ga {
            cfg.set_bit_cutoffs(hmmer_fast::pipeline::BitCutoff::Ga);
            cfg.new_model_thresholds(&hmm.cutoff, &hmm.name).unwrap();
        }
        bg.set_filter(gm.m, &gm.compo);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let results: Vec<(usize, Hit)> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for _ in 0..nthreads {
                let (gm, seqs, cfg, next) = (&gm, &seqs, &cfg, &next);
                let mut om = om0.clone();
                let mut bg = bg.clone();
                hs.push(s.spawn(move || {
                    hmmer_fast::simd::hmmer_fp_init();
                    let mut ws = PostWorkspace::new(cfg.seed);
                    let mut out = Vec::new();
                    let mut npass = 0usize;
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= seqs.n() {
                            break;
                        }
                        let l = seqs.len[i];
                        if l == 0 {
                            continue;
                        }
                        let dsq = seqs.dsq(i);
                        bg.set_length(l);
                        om.reconfig_length(l);
                        let nullsc = bg.null_one(l);
                        let filtersc = bg.filter_score(dsq, l);
                        let desc = if seqs.descs[i].is_empty() { None } else { Some(seqs.descs[i].as_str()) };
                        let r = post_viterbi(&mut ws, &mut om, gm, &bg, cfg, &seqs.names[i], None, desc, dsq, l, nullsc, filtersc, i as i64);
                        match r.outcome {
                            PostOutcome::FailF3 => {}
                            PostOutcome::NoDomains | PostOutcome::NotReportable => npass += 1,
                            PostOutcome::Hit(h) => {
                                npass += 1;
                                out.push((i, *h));
                            }
                        }
                    }
                    (out, npass)
                }));
            }
            let mut v = Vec::new();
            for h in hs {
                let (o, np) = h.join().unwrap();
                n_f3 += np;
                v.extend(o);
            }
            v
        });
        let mut results = results;
        results.sort_by_key(|(i, _)| *i);
        all.push(QueryHits {
            qname: hmm.name.clone(),
            qacc: hmm.acc.clone().unwrap_or_else(|| "-".into()),
            qlen: hmm.m,
            hits: results.into_iter().map(|(_, h)| h).collect(),
        });
    }
    let secs = t0.elapsed().as_secs_f64();
    eprintln!("[{}] {} models x {} seqs: {} passed F3, {:.1}s", fx.name, hmms.len(), nseq, n_f3, secs);

    // C reference: domZ per query = number of reported targets
    let rtbl = read_ref(&format!("{}/{}.tbl", refd(), fx.name), 18);
    let rdom = read_ref(&format!("{}/{}.dom", refd(), fx.name), 22);
    let mut domz_c: HashMap<String, usize> = HashMap::new();
    for r in &rtbl {
        *domz_c.entry(r[2].clone()).or_default() += 1;
    }

    let z = if fx.scan { hmms.len() } else { nseq } as f64;
    let e_thr = 10.0;
    let mut my_tbl: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();
    let mut my_dom: BTreeMap<(String, String, String), Vec<String>> = BTreeMap::new();
    let mut my_ali: HashMap<(String, String, String), [String; 6]> = HashMap::new();
    for q in &mut all {
        let domz = *domz_c.get(&q.qname).unwrap_or(&0) as f64;
        for h in &mut q.hits {
            if fx.ga {
                // flags were set inside the pipeline (use_bit_cutoffs)
                if h.flags & hmmer_fast::types::IS_REPORTED == 0 {
                    continue;
                }
            } else {
                let rep = h.lnp.exp() * z <= e_thr;
                let inc = h.lnp.exp() * z <= 0.01;
                if !rep {
                    continue;
                }
                for d in &mut h.dcl {
                    d.is_reported = d.lnp.exp() * domz <= 10.0;
                    d.is_included = inc && d.lnp.exp() * domz <= 0.01;
                }
            }
            h.nreported = h.dcl.iter().filter(|d| d.is_reported).count() as i32;
            h.nincluded = h.dcl.iter().filter(|d| d.is_included).count() as i32;
            if h.noverlaps > 0 {
                let nd = h.dcl.len();
                for d1 in 0..nd {
                    for d2 in d1 + 1..nd {
                        if h.dcl[d1].iali == h.dcl[d2].iali && h.dcl[d1].jali == h.dcl[d2].jali {
                            let dr = if h.dcl[d1].bitscore >= h.dcl[d2].bitscore { d2 } else { d1 };
                            if h.dcl[dr].is_reported {
                                h.dcl[dr].is_reported = false;
                                h.nreported -= 1;
                            }
                            if h.dcl[dr].is_included {
                                h.dcl[dr].is_included = false;
                                h.nincluded -= 1;
                            }
                        }
                    }
                }
            }
            let bd = &h.dcl[h.best_domain];
            let tacc = h.acc.clone().unwrap_or_else(|| "-".into());
            let row = vec![
                h.name.clone(),
                tacc.clone(),
                q.qname.clone(),
                q.qacc.clone(),
                ev(h.lnp.exp() * z),
                f1(h.score as f64),
                f1((h.pre_score - h.score) as f64),
                ev(bd.lnp.exp() * z),
                f1(bd.bitscore as f64),
                f1(bd.dombias as f64 * CONST_LOG2R),
                f1(h.nexpected as f64),
                h.nregions.to_string(),
                h.nclustered.to_string(),
                h.noverlaps.to_string(),
                h.nenvelopes.to_string(),
                h.ndom.to_string(),
                h.nreported.to_string(),
                h.nincluded.to_string(),
            ];
            my_tbl.insert((h.name.clone(), q.qname.clone()), row);
            let mut nd = 0;
            for d in &h.dcl {
                if !d.is_reported {
                    continue;
                }
                nd += 1;
                let ad = d.ad.as_ref().unwrap();
                let row = vec![
                    h.name.clone(),
                    tacc.clone(),
                    if fx.scan { ad.m.to_string() } else { ad.l.to_string() },
                    q.qname.clone(),
                    q.qacc.clone(),
                    if fx.scan { ad.l.to_string() } else { ad.m.to_string() },
                    ev(h.lnp.exp() * z),
                    f1(h.score as f64),
                    f1((h.pre_score - h.score) as f64),
                    nd.to_string(),
                    h.nreported.to_string(),
                    ev(d.lnp.exp() * domz),
                    ev(d.lnp.exp() * z),
                    f1(d.bitscore as f64),
                    f1(d.dombias as f64 * CONST_LOG2R),
                    ad.hmmfrom.to_string(),
                    ad.hmmto.to_string(),
                    ad.sqfrom.to_string(),
                    ad.sqto.to_string(),
                    d.ienv.to_string(),
                    d.jenv.to_string(),
                    format!("{:.2}", d.oasc as f64 / (1.0 + ((d.jenv - d.ienv) as f32).abs() as f64)),
                ];
                my_dom.insert((h.name.clone(), q.qname.clone(), nd.to_string()), row);
                my_ali.insert(
                    (h.name.clone(), q.qname.clone(), nd.to_string()),
                    [
                        ad.model.clone(),
                        ad.mline.clone(),
                        ad.aseq.clone(),
                        ad.ppline.clone().unwrap(),
                        ad.csline.clone().unwrap_or_default(),
                        ad.rfline.clone().unwrap_or_default(),
                    ],
                );
            }
        }
    }

    let mut report = String::new();
    let (mut tbl_same, mut dom_same) = (0usize, 0usize);
    let mut ref_tbl_keys = std::collections::HashSet::new();
    for r in &rtbl {
        let key = (r[0].clone(), r[2].clone());
        ref_tbl_keys.insert(key.clone());
        match my_tbl.get(&key) {
            Some(m) if m == r => tbl_same += 1,
            Some(m) => writeln!(report, "TBL DIFF\n  C : {}\n  RS: {}", r.join(" "), m.join(" ")).unwrap(),
            None => writeln!(report, "TBL MISSING {}", r.join(" ")).unwrap(),
        }
    }
    for (k, m) in &my_tbl {
        if !ref_tbl_keys.contains(k) {
            writeln!(report, "TBL EXTRA (C dropped at MSV/Vit?) {}", m.join(" ")).unwrap();
        }
    }
    let mut ref_dom_keys = std::collections::HashSet::new();
    for r in &rdom {
        let key = (r[0].clone(), r[3].clone(), r[9].clone());
        ref_dom_keys.insert(key.clone());
        match my_dom.get(&key) {
            Some(m) if m == r => dom_same += 1,
            Some(m) => writeln!(report, "DOM DIFF\n  C : {}\n  RS: {}", r.join(" "), m.join(" ")).unwrap(),
            None => writeln!(report, "DOM MISSING {}", r.join(" ")).unwrap(),
        }
    }
    for (k, m) in &my_dom {
        if !ref_dom_keys.contains(k) {
            writeln!(report, "DOM EXTRA {}", m.join(" ")).unwrap();
        }
    }
    // alignment displays vs the C .out alignment blocks
    let c_ali = if fx.ga { HashMap::new() } else { parse_out_alignments(&format!("{}/{}.out", refd(), fx.name)) };
    let (mut ali_same, mut ali_n) = (0usize, 0usize);
    for (k, c) in &c_ali {
        ali_n += 1;
        match my_ali.get(k) {
            Some(m) if m == c => ali_same += 1,
            Some(m) => writeln!(report, "ALI DIFF {:?}\n  C : {:?}\n  RS: {:?}", k, c, m).unwrap(),
            None => writeln!(report, "ALI MISSING {:?}", k).unwrap(),
        }
    }
    eprintln!("[{}] alignment displays identical {}/{}", fx.name, ali_same, ali_n);
    std::fs::create_dir_all(outd()).unwrap();
    let path = format!("{}/parity_{}.txt", outd(), fx.name);
    std::fs::write(&path, &report).unwrap();
    eprintln!(
        "[{}] tblout identical {}/{} ; domtblout identical {}/{} ; ours {} tbl / {} dom rows ; details: {}",
        fx.name,
        tbl_same,
        rtbl.len(),
        dom_same,
        rdom.len(),
        my_tbl.len(),
        my_dom.len(),
        path
    );
    (tbl_same, rtbl.len(), dom_same, rdom.len())
}

/// Parse "== domain" alignment blocks from a C hmmsearch -o file:
/// (target, query, domain#) -> [model, mline, aseq, pp, cs, rf] (concatenated over blocks).
fn parse_out_alignments(path: &str) -> HashMap<(String, String, String), [String; 6]> {
    let txt = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let lines: Vec<&str> = txt.lines().collect();
    let mut out = HashMap::new();
    let mut query = String::new();
    let mut target = String::new();
    let mut z = 0;
    while z < lines.len() {
        let ln = lines[z];
        if let Some(r) = ln.strip_prefix("Query:") {
            query = r.split_whitespace().next().unwrap().to_string();
        } else if let Some(r) = ln.strip_prefix(">> ") {
            target = r.split_whitespace().next().unwrap().to_string();
        } else if let Some(r) = ln.trim_start().strip_prefix("== domain ") {
            let dn = r.split_whitespace().next().unwrap().to_string();
            let mut acc: [String; 6] = Default::default();
            z += 1;
            // blocks until the next "== domain", ">>", or section end
            loop {
                while z < lines.len() && lines[z].trim().is_empty() {
                    z += 1;
                }
                if z >= lines.len() {
                    break;
                }
                let l0 = lines[z];
                if l0.trim_start().starts_with("==") || l0.starts_with(">>") || !l0.starts_with("  ") || l0.starts_with("Internal") {
                    break;
                }
                let mut cs = None;
                let mut rf = None;
                while lines[z].ends_with(" CS") || lines[z].ends_with(" RF") {
                    let t = lines[z].trim_start();
                    let t = &t[..t.len() - 3];
                    if lines[z].ends_with(" CS") { cs = Some(t.to_string()) } else { rf = Some(t.to_string()) }
                    z += 1;
                }
                let ml = lines[z];
                let toks: Vec<&str> = ml.split_whitespace().collect();
                assert_eq!(toks.len(), 4, "model line: {ml}");
                let text = toks[2];
                // column of the model text: after name and from-coordinate
                let p_name = ml.find(toks[0]).unwrap() + toks[0].len();
                let p_from = ml[p_name..].find(toks[1]).unwrap() + p_name + toks[1].len();
                let col = p_from + 1;
                assert_eq!(&ml[col..col + text.len()], text);
                let mline = &lines[z + 1][col..col + text.len()];
                let sl: Vec<&str> = lines[z + 2].split_whitespace().collect();
                let pl = lines[z + 3];
                assert!(pl.ends_with(" PP"), "pp line: {pl}");
                let pp = &pl[col..col + text.len()];
                acc[0].push_str(text);
                acc[1].push_str(mline);
                acc[2].push_str(sl[2]);
                acc[3].push_str(pp);
                if let Some(c) = cs {
                    acc[4].push_str(c.split_whitespace().last().unwrap_or(""));
                    let _ = c;
                }
                if let Some(r) = rf {
                    acc[5].push_str(r.split_whitespace().last().unwrap_or(""));
                }
                z += 4;
            }
            out.insert((target.clone(), query.clone(), dn), acc);
            continue;
        }
        z += 1;
    }
    out
}

#[test]
#[ignore = "needs HMMER_FAST_TEST_DATA/REF/OUT (C HMMER reference outputs)"]
fn post_parity_vs_c_hmmer() {
    let which = std::env::var("HMMER_FAST_PARITY").unwrap_or_else(|_| "globins".into());
    let nthreads: usize = std::env::var("HMMER_FAST_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(4);
    for name in which.split(',') {
        let fx = FIXTURES.iter().find(|f| f.name == name).unwrap_or_else(|| panic!("unknown fixture {name}"));
        let (ts, tn, ds, dn) = run_fixture(fx, nthreads);
        if fx.name != "pfam200_sprot20k" {
            assert_eq!((ts, ds), (tn, dn), "{}: not 100% identical", fx.name);
        }
    }
}

#[test]
fn fmt_g_matches_c() {
    assert_eq!(fmt_g(8.7e-67, 2), "8.7e-67");
    assert_eq!(fmt_g(0.0012, 2), "0.0012");
    assert_eq!(fmt_g(1.0, 2), "1");
    assert_eq!(fmt_g(10.0, 2), "10");
    assert_eq!(fmt_g(123.0, 2), "1.2e+02");
    assert_eq!(fmt_g(0.00001, 2), "1e-05");
    assert_eq!(fmt_g(2.5, 2), "2.5");
}

/// Throughput of the Forward/Backward parsers (single thread). HMMER_FAST_BENCH=1 to run.
#[test]
#[ignore = "needs HMMER_FAST_TEST_DATA/REF/OUT (C HMMER reference outputs)"]
fn bench_forward_parser() {
    if std::env::var("HMMER_FAST_BENCH").is_err() {
        return;
    }
    use hmmer_fast::fwdback::{backward, forward, Omx};
    hmmer_fast::simd::hmmer_fp_init();
    let hmms = read_all_hmms(&format!("{}/pfam200.hmm", data())).unwrap();
    let seqs = read_all(&format!("{}/sprot20k.fa", data())).unwrap();
    let (mut ox, mut ob) = (Omx::default(), Omx::default());
    let (mut cells, mut tf, mut tb) = (0f64, 0f64, 0f64);
    let mut chk = 0f64;
    for hmm in hmms.iter().take(20) {
        let bg = Bg::new();
        let gm = Profile::config(hmm, &bg, 100);
        let mut om = FbProfile::new(&gm);
        for i in 0..500 {
            let l = seqs.len[i];
            om.reconfig_length(l);
            let t = std::time::Instant::now();
            chk += forward(false, seqs.dsq(i), l, &om, &mut ox) as f64;
            tf += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            chk += backward(false, seqs.dsq(i), l, &om, &ox, &mut ob) as f64;
            tb += t.elapsed().as_secs_f64();
            cells += (l * gm.m) as f64;
        }
    }
    eprintln!("forward {:.0} Mcells/s, backward {:.0} Mcells/s (chk {chk})", cells / tf / 1e6, cells / tb / 1e6);
}
