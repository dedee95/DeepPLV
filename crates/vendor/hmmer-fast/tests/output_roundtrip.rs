//! Round-trip tests for the output writers against C HMMER 3.4 reference outputs.
//!
//! For each reference run we rebuild Hit/Domain/AliDisplay values from the reference
//! tblout + domtblout (numbers) and .out (inclusion marks, alignments, pipeline counters),
//! run them through sort/merge/threshold, re-print every output file and require:
//!   - tblout/domtblout byte-identical except the `# Date:` line (cwd is taken from the ref),
//!   - main output byte-identical except the `# CPU time:` / `# Mc/sec:` timing lines.
//! E-values are only known to 2 significant digits, so lnP is chosen inside the interval
//! that reproduces every printed E-value of that hit/domain (full, best-domain, c-, i-).

use hmmer_fast::output::{self, DisplayOpts, OptEcho};
use hmmer_fast::pipeline::{BitCutoff, Mode, PliConfig};
use hmmer_fast::tophits::TopHits;
use hmmer_fast::types::{AliDisplay, Domain, Hit, PipelineStats, IS_INCLUDED, IS_REPORTED};

/// Directory with the C HMMER 3.4 reference outputs (`<stem>.out/.tbl/.dom`).
fn refd() -> String {
    std::env::var("HMMER_FAST_TEST_REF").unwrap_or_else(|_| panic!("HMMER_FAST_TEST_REF must point at the C HMMER reference outputs; run with `cargo test -- --ignored`"))
}
const LOG2R: f64 = std::f64::consts::LOG2_E; // eslCONST_LOG2R

fn read(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

/// First `n` whitespace-separated tokens with their start offsets, and the rest of the
/// line after exactly one separator following token n.
fn fields(line: &str, n: usize) -> (Vec<(usize, &str)>, &str) {
    let b = line.as_bytes();
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while out.len() < n {
        while i < b.len() && b[i] == b' ' {
            i += 1;
        }
        assert!(i < b.len(), "line has fewer than {n} fields: {line}");
        let st = i;
        while i < b.len() && b[i] != b' ' {
            i += 1;
        }
        out.push((st, &line[st..i]));
    }
    let rest = if i < b.len() { &line[i + 1..] } else { "" };
    (out, rest)
}

fn opt_dash(s: &str) -> Option<String> {
    if s == "-" {
        None
    } else {
        Some(s.to_string())
    }
}

// ---------------------------------------------------------------- tabular parsing

#[derive(Debug)]
struct TblRow {
    name: String,
    acc: Option<String>,
    qname: String,
    e_full: String,
    score: String,
    bias: String,
    e_best: String,
    best_score: String,
    best_bias: String,
    exp: String,
    counts: [i32; 7], // reg clu ov env dom rep inc
    desc: Option<String>,
    tnamew: usize,
    taccw: usize,
}

fn parse_tbl_row(l: &str) -> TblRow {
    let (f, rest) = fields(l, 18);
    let mut counts = [0i32; 7];
    for k in 0..7 {
        counts[k] = f[11 + k].1.parse().unwrap();
    }
    TblRow {
        name: f[0].1.into(),
        acc: opt_dash(f[1].1),
        qname: f[2].1.into(),
        e_full: f[4].1.into(),
        score: f[5].1.into(),
        bias: f[6].1.into(),
        e_best: f[7].1.into(),
        best_score: f[8].1.into(),
        best_bias: f[9].1.into(),
        exp: f[10].1.into(),
        counts,
        desc: opt_dash(rest),
        tnamew: f[1].0 - 1,
        taccw: f[2].0 - f[1].0 - 1,
    }
}

#[derive(Debug)]
struct DomRow {
    name: String,
    tlen: i64,
    qname: String,
    qlen: i64,
    num: i32,
    of: i32,
    c_e: String,
    i_e: String,
    score: String,
    bias: String,
    coords: [i64; 6],
    acc: String,
}

fn parse_dom_row(l: &str) -> DomRow {
    let (f, _rest) = fields(l, 22);
    let mut coords = [0i64; 6];
    for k in 0..6 {
        coords[k] = f[15 + k].1.parse().unwrap();
    }
    DomRow {
        name: f[0].1.into(),
        tlen: f[2].1.parse().unwrap(),
        qname: f[3].1.into(),
        qlen: f[5].1.parse().unwrap(),
        num: f[9].1.parse().unwrap(),
        of: f[10].1.parse().unwrap(),
        c_e: f[11].1.into(),
        i_e: f[12].1.into(),
        score: f[13].1.into(),
        bias: f[14].1.into(),
        coords,
        acc: f[21].1.into(),
    }
}

struct Tail {
    mode: Mode,
    qfile: String,
    tfile: String,
    opts: OptEcho,
    cwd: String,
}

fn parse_tail(text: &str) -> Tail {
    let get = |key: &str| -> String {
        text.lines()
            .find_map(|l| l.strip_prefix(key))
            .unwrap_or_else(|| panic!("no {key} in tail"))
            .to_string()
    };
    let mode = match get("# Pipeline mode:   ").as_str() {
        "SEARCH" => Mode::Search,
        "SCAN" => Mode::Scan,
        m => panic!("mode {m}"),
    };
    let toks: Vec<String> = get("# Option settings: ").split_whitespace().map(String::from).collect();
    let mut o = OptEcho { argv0: toks[0].clone(), ..Default::default() };
    let mut i = 1;
    while i < toks.len() {
        let t = toks[i].as_str();
        let mut val = || {
            i += 1;
            Some(toks[i].clone())
        };
        match t {
            "--acc" => o.acc = true,
            "--noali" => o.noali = true,
            "--notextw" => o.notextw = true,
            "--cut_ga" => o.cut_ga = true,
            "--cut_nc" => o.cut_nc = true,
            "--cut_tc" => o.cut_tc = true,
            "--max" => o.max = true,
            "--nobias" => o.nobias = true,
            "--nonull2" => o.nonull2 = true,
            "-o" => o.o = val(),
            "--tblout" => o.tblout = val(),
            "--domtblout" => o.domtblout = val(),
            "--textw" => o.textw = val(),
            "-E" => o.e = val(),
            "-T" => o.t = val(),
            "--domE" => o.dom_e = val(),
            "--domT" => o.dom_t = val(),
            "--incE" => o.inc_e = val(),
            "--incT" => o.inc_t = val(),
            "--incdomE" => o.incdom_e = val(),
            "--incdomT" => o.incdom_t = val(),
            "--F1" => o.f1 = val(),
            "--F2" => o.f2 = val(),
            "--F3" => o.f3 = val(),
            "-Z" => o.z = val(),
            "--domZ" => o.dom_z = val(),
            "--seed" => o.seed = val(),
            "--cpu" => o.cpu = val(),
            _ if t.starts_with('-') => panic!("unhandled option {t}"),
            _ => o.args.push(t.to_string()),
        }
        i += 1;
    }
    Tail { mode, qfile: get("# Query file:      "), tfile: get("# Target file:     "), opts: o, cwd: get("# Current dir:     ") }
}

// ---------------------------------------------------------------- .out parsing

#[derive(Default, Debug)]
struct ParsedAli {
    model: String,
    mline: String,
    aseq: String,
    pp: Option<String>,
    cs: Option<String>,
    rf: Option<String>,
    mm: Option<String>,
}

#[derive(Default, Debug)]
struct OutHit {
    name: String,
    dom_included: Vec<bool>,
    alis: Vec<ParsedAli>,
}

#[derive(Default, Debug)]
struct OutQuery {
    name: String,
    acc: Option<String>,
    desc: Option<String>,
    len: i64,
    namew: usize,
    nrows: usize,
    nincluded: usize,
    hits: Vec<OutHit>,
    stats: PipelineStats,
    z: f64,
    dom_z: f64,
}

fn last_token(l: &str) -> &str {
    l.split_whitespace().last().unwrap_or("")
}

/// Offset of the alignment text in a model/aseq line: after name and the start coordinate.
fn ali_offset(l: &str) -> usize {
    let (f, _) = fields(l, 2);
    f[1].0 + f[1].1.len() + 1
}

fn parse_block(lines: &[&str], ali: &mut ParsedAli) {
    let mut k = 0;
    let mut annots: Vec<(&str, &str)> = Vec::new();
    while matches!(last_token(lines[k]), "CS" | "RF" | "MM") {
        annots.push((last_token(lines[k]), lines[k]));
        k += 1;
    }
    let model_line = lines[k];
    let off = ali_offset(model_line);
    let width = model_line[off..].find(' ').unwrap();
    let seg = |l: &str| l[off..off + width].to_string();
    ali.model.push_str(&seg(model_line));
    ali.mline.push_str(&seg(lines[k + 1]));
    ali.aseq.push_str(&seg(lines[k + 2]));
    for (tag, l) in annots {
        let slot = match tag {
            "CS" => &mut ali.cs,
            "RF" => &mut ali.rf,
            _ => &mut ali.mm,
        };
        slot.get_or_insert_with(String::new).push_str(&seg(l));
    }
    if k + 3 < lines.len() {
        assert_eq!(last_token(lines[k + 3]), "PP");
        ali.pp.get_or_insert_with(String::new).push_str(&seg(lines[k + 3]));
        assert_eq!(k + 4, lines.len(), "unexpected lines in alignment block");
    }
}

fn first_int(s: &str) -> u64 {
    s.split_whitespace().next().unwrap().parse().unwrap()
}

fn parse_out(text: &str) -> Vec<OutQuery> {
    let lines: Vec<&str> = text.split('\n').collect();
    let mut i = 0;
    let mut queries = Vec::new();
    loop {
        while i < lines.len() && !lines[i].starts_with("Query:       ") {
            i += 1;
        }
        if i >= lines.len() {
            break;
        }
        let mut q = OutQuery::default();
        let h = &lines[i]["Query:       ".len()..];
        let br = h.rfind("  [").unwrap();
        q.name = h[..br].to_string();
        q.len = h[br + 5..h.len() - 1].parse().unwrap();
        i += 1;
        if let Some(a) = lines[i].strip_prefix("Accession:   ") {
            q.acc = Some(a.into());
            i += 1;
        }
        if let Some(d) = lines[i].strip_prefix("Description: ") {
            q.desc = Some(d.into());
            i += 1;
        }
        assert!(lines[i].starts_with("Scores for complete"), "{}", lines[i]);
        let dashes = lines[i + 3];
        q.namew = dashes[60..].find(" -").unwrap();
        i += 4;
        let mut included = true;
        while !lines[i].is_empty() {
            if lines[i] == "  ------ inclusion threshold ------" {
                included = false;
            } else {
                q.nrows += 1;
                if included {
                    q.nincluded += 1;
                }
            }
            i += 1;
        }
        while !lines[i].starts_with("Domain annotation for each") {
            i += 1;
        }
        let show_ali = lines[i].contains("(and alignments)");
        i += 1;
        while !lines[i].starts_with("Internal pipeline statistics summary:") {
            if let Some(rest) = lines[i].strip_prefix(">> ") {
                let mut hit = OutHit { name: rest[..rest.find("  ").unwrap()].to_string(), ..Default::default() };
                i += 1;
                if lines[i].starts_with("   [No individual domains") {
                    i += 2;
                    q.hits.push(hit);
                    continue;
                }
                i += 2;
                while !lines[i].is_empty() {
                    hit.dom_included.push(lines[i].as_bytes()[5] == b'!');
                    i += 1;
                }
                i += 1;
                if show_ali {
                    assert_eq!(lines[i], "  Alignments for each domain:");
                    i += 1;
                    while lines[i].starts_with("  == domain ") {
                        i += 1;
                        let mut ali = ParsedAli::default();
                        loop {
                            let st = i;
                            while !lines[i].is_empty() {
                                i += 1;
                            }
                            parse_block(&lines[st..i], &mut ali);
                            i += 1;
                            let nx = lines[i];
                            if nx.is_empty() || nx.starts_with("  == domain ") || nx.starts_with(">> ") || nx.starts_with("Internal pipeline") {
                                break;
                            }
                        }
                        hit.alis.push(ali);
                    }
                }
                q.hits.push(hit);
            } else {
                i += 1;
            }
        }
        i += 2;
        let val = |l: &str| l[28..].to_string();
        let (a, b) = (val(lines[i]), val(lines[i + 1]));
        let paren = |s: &str| -> u64 { s[s.find('(').unwrap() + 1..].split_whitespace().next().unwrap().parse().unwrap() };
        let st = &mut q.stats;
        if lines[i].starts_with("Query model(s):") {
            st.nmodels = first_int(&a);
            st.nnodes = paren(&a);
            st.nseqs = first_int(&b);
            st.nres = paren(&b);
        } else {
            st.nseqs = first_int(&a);
            st.nres = paren(&a);
            st.nmodels = first_int(&b);
            st.nnodes = paren(&b);
        }
        st.n_past_msv = first_int(&val(lines[i + 2]));
        st.n_past_bias = first_int(&val(lines[i + 3]));
        st.n_past_vit = first_int(&val(lines[i + 4]));
        st.n_past_fwd = first_int(&val(lines[i + 5]));
        q.z = first_int(&val(lines[i + 6])) as f64;
        q.dom_z = first_int(&val(lines[i + 7])) as f64;
        i += 8;
        queries.push(q);
    }
    queries
}

// ---------------------------------------------------------------- value fitting

fn num(s: &str) -> f64 {
    s.parse().unwrap_or_else(|_| panic!("number {s}"))
}

/// lnP interval whose `%.2g` of exp(lnP)*scale prints as `target`.
fn lnp_interval(target: &str, scale: f64) -> (f64, f64) {
    let t = num(target);
    if t == 0.0 {
        return (f64::NEG_INFINITY, f64::NEG_INFINITY);
    }
    let pr = |x: f64| num(&output::g(x.exp() * scale, 2));
    let x0 = (t / scale).ln();
    assert_eq!(output::g(x0.exp() * scale, 2), target, "center does not reproduce {target}");
    // lower: smallest x with pr(x) >= t
    let (mut a, mut b) = (x0 - 0.3, x0);
    assert!(pr(a) < t);
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        if pr(m) >= t {
            b = m
        } else {
            a = m
        }
    }
    let lo = b;
    let (mut a, mut b) = (x0, x0 + 0.3);
    assert!(pr(b) > t);
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        if pr(m) <= t {
            a = m
        } else {
            b = m
        }
    }
    (lo, a)
}

/// lnP reproducing every printed E-value in `cons`, kept inside (`lo_bound`, `hi_bound`]
/// (the side of each reporting/inclusion threshold the reference says the value is on).
fn fit_lnp_in(cons: &[(&str, f64)], lo_bound: f64, hi_bound: f64) -> f64 {
    let mut lo = lo_bound;
    let mut hi = hi_bound;
    for &(t, sc) in cons {
        let (a, b) = lnp_interval(t, sc);
        if a == f64::NEG_INFINITY && b == f64::NEG_INFINITY {
            return f64::NEG_INFINITY;
        }
        lo = lo.max(a);
        hi = hi.min(b);
    }
    assert!(lo < hi, "no lnP reproduces {cons:?} within ({lo_bound}, {hi_bound}]");
    let x = 0.5 * (lo + hi);
    for &(t, sc) in cons {
        assert_eq!(output::g(x.exp() * sc, 2), t, "fit_lnp {cons:?}");
    }
    x
}

fn fit_lnp(cons: &[(&str, f64)]) -> f64 {
    fit_lnp_in(cons, f64::NEG_INFINITY, f64::INFINITY)
}

/// Bounds on lnP from "E-value <= thr" being `holds` (E = exp(lnP) * scale).
fn side(bounds: (f64, f64), thr: f64, scale: f64, holds: bool) -> (f64, f64) {
    let edge = (thr / scale).ln();
    if holds {
        (bounds.0, bounds.1.min(edge))
    } else {
        (bounds.0.max(edge), bounds.1)
    }
}

/// f32 whose `%.{prec}f` of `map(x)` prints `target` (nudging by ulps from the parse).
fn fit_f32(target: &str, prec: usize, start: f32, map: impl Fn(f32) -> f64) -> f32 {
    let mut cands = vec![start];
    let (mut up, mut dn) = (start, start);
    for _ in 0..8 {
        up = f32::from_bits(if up >= 0.0 { up.to_bits() + 1 } else { up.to_bits() - 1 });
        dn = if dn == 0.0 { -f32::MIN_POSITIVE } else { f32::from_bits(if dn > 0.0 { dn.to_bits() - 1 } else { dn.to_bits() + 1 }) };
        cands.push(up);
        cands.push(dn);
    }
    if target.starts_with("-0") {
        cands.insert(0, -0.0);
    }
    cands
        .into_iter()
        .find(|&c| output::f(map(c), prec) == target)
        .unwrap_or_else(|| panic!("cannot fit {target} from {start}"))
}

// ---------------------------------------------------------------- reconstruction

struct Rebuilt {
    th: TopHits,
    pli: PliConfig,
}

fn make_pli(mode: Mode, o: &OptEcho) -> PliConfig {
    let mut pli = PliConfig::new(mode);
    let real = |v: &Option<String>| v.as_deref().map(|s| s.parse::<f64>().unwrap());
    assert!(o.t.is_none() && o.dom_t.is_none() && o.inc_t.is_none() && o.incdom_t.is_none(), "score options not modelled");
    assert!(!o.cut_nc && !o.cut_tc, "cut_nc/cut_tc not modelled");
    if o.cut_ga {
        pli.set_bit_cutoffs(BitCutoff::Ga);
    }
    if let Some(v) = real(&o.e) {
        pli.e = v;
    }
    if let Some(v) = real(&o.dom_e) {
        pli.dom_e = v;
    }
    if let Some(v) = real(&o.inc_e) {
        pli.inc_e = v;
    }
    if let Some(v) = real(&o.incdom_e) {
        pli.incdom_e = v;
    }
    if let Some(v) = real(&o.z) {
        pli.z = v;
        pli.z_set_by_option = true;
    }
    if let Some(v) = real(&o.dom_z) {
        pli.dom_z = v;
        pli.domz_set_by_option = true;
    }
    pli
}

/// Build the hit list of one query. Hits get `sortkey` from their reference rank.
fn rebuild_query(
    mode: Mode,
    o: &OptEcho,
    q: &OutQuery,
    tbl: &[TblRow],
    dom: &[DomRow],
    tbl_widths: Option<(usize, usize)>,
) -> Rebuilt {
    let pli0 = make_pli(mode, o);
    let bitcut = pli0.use_bit_cutoffs.is_some();
    let (z, dom_z) = (q.z, q.dom_z);
    let mut hits = Vec::new();
    let mut di = 0;
    assert_eq!(tbl.len(), q.nrows, "{}: tbl rows vs .out rows", q.name);
    assert_eq!(q.hits.len(), q.nrows);
    for (rank, r) in tbl.iter().enumerate() {
        assert_eq!(r.qname, q.name);
        let oh = &q.hits[rank];
        let shown = match &r.acc {
            Some(a) if o.acc && !a.is_empty() => a,
            _ => &r.name,
        };
        assert_eq!(&oh.name, shown);
        let [reg, clu, ov, env, ndom, rep, _inc] = r.counts;
        let score = fit_f32(&r.score, 1, num(&r.score) as f32, |x| x as f64);
        let pre = fit_f32(&r.bias, 1, score + num(&r.bias) as f32, |p| (p - score) as f64);
        let mut h = Hit {
            name: r.name.clone(),
            acc: r.acc.clone(),
            desc: r.desc.clone(),
            sortkey: (tbl.len() - rank) as f64,
            score,
            pre_score: pre,
            lnp: {
                let mut bd = (f64::NEG_INFINITY, f64::INFINITY);
                if !bitcut {
                    bd = side(bd, pli0.e, z, true);
                    bd = side(bd, pli0.inc_e, z, rank < q.nincluded);
                }
                fit_lnp_in(&[(&r.e_full, z)], bd.0, bd.1)
            },
            nexpected: fit_f32(&r.exp, 1, num(&r.exp) as f32, |x| x as f64),
            nregions: reg,
            nclustered: clu,
            noverlaps: ov,
            nenvelopes: env,
            ndom,
            ..Default::default()
        };
        // reported domains, in order
        let mut best: Option<usize> = None;
        for k in 0..rep as usize {
            let d = &dom[di];
            di += 1;
            assert_eq!((d.name.as_str(), d.num, d.of), (r.name.as_str(), k as i32 + 1, rep));
            assert_eq!(d.qname, q.name);
            let is_best = best.is_none() && d.score == r.best_score && d.bias == r.best_bias && d.i_e == r.e_best;
            let mut cons = vec![(d.c_e.as_str(), dom_z), (d.i_e.as_str(), z)];
            if is_best {
                cons.push((r.e_best.as_str(), z));
                best = Some(k);
            }
            let [hf, ht, af, at, ef, et] = d.coords;
            let (m, l) = if mode == Mode::Search { (d.qlen, d.tlen) } else { (d.tlen, d.qlen) };
            let (hmmname, sqname) = if mode == Mode::Search { (q.name.clone(), r.name.clone()) } else { (r.name.clone(), q.name.clone()) };
            let (hmmacc, sqacc) = if mode == Mode::Search {
                (q.acc.clone().unwrap_or_default(), r.acc.clone().unwrap_or_default())
            } else {
                (r.acc.clone().unwrap_or_default(), q.acc.clone().unwrap_or_default())
            };
            let mut ad = AliDisplay {
                hmmname,
                sqname,
                hmmacc,
                sqacc,
                hmmfrom: hf as i32,
                hmmto: ht as i32,
                m: m as i32,
                sqfrom: af,
                sqto: at,
                l,
                ..Default::default()
            };
            if let Some(pa) = oh.alis.get(k) {
                ad.model = pa.model.clone();
                ad.mline = pa.mline.clone();
                ad.aseq = pa.aseq.clone();
                ad.ppline = pa.pp.clone();
                ad.csline = pa.cs.clone();
                ad.rfline = pa.rf.clone();
                ad.mmline = pa.mm.clone();
                ad.n = ad.model.len();
            }
            let span = 1.0 + ((et - ef) as f32 as f64).abs();
            let bitscore = fit_f32(&d.score, 1, num(&d.score) as f32, |x| x as f64);
            h.dcl.push(Domain {
                ienv: ef,
                jenv: et,
                iali: af,
                jali: at,
                bitscore,
                dombias: fit_f32(&d.bias, 1, (num(&d.bias) / LOG2R) as f32, |x| x as f64 * LOG2R),
                oasc: fit_f32(&d.acc, 2, (num(&d.acc) * span) as f32, |x| x as f64 / span),
                lnp: {
                    let mut bd = (f64::NEG_INFINITY, f64::INFINITY);
                    if !bitcut {
                        bd = side(bd, pli0.dom_e, dom_z, true);
                        if rank < q.nincluded {
                            bd = side(bd, pli0.incdom_e, dom_z, oh.dom_included[k]);
                        }
                    }
                    fit_lnp_in(&cons, bd.0, bd.1)
                },
                is_reported: true,
                is_included: oh.dom_included[k],
                ad: Some(ad),
                ..Default::default()
            });
        }
        // unreported domains: one carries the best-domain values if no reported one does
        let nunrep = ndom - rep;
        for k in 0..nunrep {
            let mut d = Domain { lnp: 100.0, bitscore: -1000.0, ..Default::default() };
            if k == 0 && best.is_none() {
                d.lnp = fit_lnp(&[(&r.e_best, z)]);
                d.bitscore = fit_f32(&r.best_score, 1, num(&r.best_score) as f32, |x| x as f64);
                d.dombias = fit_f32(&r.best_bias, 1, (num(&r.best_bias) / LOG2R) as f32, |x| x as f64 * LOG2R);
                best = Some(h.dcl.len());
            }
            h.dcl.push(d);
        }
        h.best_domain = best.unwrap_or_else(|| panic!("{}: best domain not found", r.name));
        hits.push(h);
    }
    assert_eq!(di, dom.len(), "{}: unused domtblout rows", q.name);

    // phantom unreported hit carrying the widest name/accession C saw among all its hits
    let max_name = hits.iter().map(|h| h.name.len()).max().unwrap_or(0);
    let max_acc = hits.iter().map(|h| h.acc.as_ref().map_or(0, |a| a.len())).max().unwrap_or(0);
    let mut need_name = if q.namew > 8 && !o.acc { q.namew } else { 0 };
    // under --acc the .out name column is the widest shown name (accession when present)
    let mut need_acc = if q.namew > 8 && o.acc { q.namew } else { 0 };
    let all_have_acc = hits.iter().all(|h| h.acc.as_deref().is_some_and(|a| !a.is_empty()));
    assert!(need_acc == 0 || all_have_acc, "{}: --acc phantom width with accession-less hits not modelled", q.name);
    if let Some((tnw, taw)) = tbl_widths {
        if tnw > 20 {
            assert!(need_name == 0 || need_name == tnw, "{}: .out namew {} vs tbl {}", q.name, q.namew, tnw);
            need_name = tnw;
        }
        if taw > 10 {
            assert!(need_acc <= taw, "{}: --acc width {} > tbl acc width {}", q.name, need_acc, taw);
            need_acc = taw;
        }
    }
    if need_name > max_name || need_acc > max_acc {
        hits.push(Hit {
            name: "~".repeat(need_name.max(1)),
            acc: if need_acc > 0 { Some("~".repeat(need_acc)) } else { None },
            sortkey: -1.0,
            lnp: 100.0,
            score: -1000.0,
            ndom: 1,
            dcl: vec![Domain { lnp: 100.0, bitscore: -1000.0, iali: 1, jali: 2, ..Default::default() }],
            ..Default::default()
        });
    }

    // expected flags from the reference
    let expect: Vec<(u32, Vec<(bool, bool)>)> = hits
        .iter()
        .enumerate()
        .map(|(k, h)| {
            let f = if k < q.nrows { IS_REPORTED | if k < q.nincluded { IS_INCLUDED } else { 0 } } else { 0 };
            (f, h.dcl.iter().map(|d| (d.is_reported, d.is_included)).collect())
        })
        .collect();

    if bitcut {
        // the pipeline set these per model; reproduce them from the reference
        for (h, (f, _)) in hits.iter_mut().zip(&expect) {
            h.flags = *f;
        }
    } else {
        for h in hits.iter_mut() {
            for d in h.dcl.iter_mut() {
                d.is_reported = false;
                d.is_included = false;
            }
        }
    }

    // shuffle, split into three per-thread lists, merge back
    let n = hits.len();
    let mut lcg: u64 = 0x9e3779b97f4a7c15 ^ n as u64;
    for k in (1..n).rev() {
        lcg = lcg.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        hits.swap(k, (lcg >> 33) as usize % (k + 1));
    }
    let mut parts = [TopHits::new(), TopHits::new(), TopHits::new()];
    for (k, h) in hits.into_iter().enumerate() {
        parts[k % 3].push(h);
    }
    let [mut th, p1, p2] = parts;
    th.merge(p1);
    th.merge(p2);
    th.sort_by_sortkey();
    for (k, h) in th.hits.iter().enumerate() {
        assert_eq!(h.sortkey, if k < q.nrows { (q.nrows - k) as f64 } else { -1.0 }, "sort order");
    }

    let mut pli = pli0;
    th.threshold(&mut pli, &q.stats);
    assert_eq!(pli.z, z, "{}: Z", q.name);
    assert_eq!(pli.dom_z, dom_z, "{}: domZ", q.name);
    for (k, (h, (f, doms))) in th.hits.iter().zip(&expect).enumerate() {
        assert_eq!(h.flags, *f, "{}: hit {} ({}) flags", q.name, k, h.name);
        let got: Vec<(bool, bool)> = h.dcl.iter().map(|d| (d.is_reported, d.is_included)).collect();
        assert_eq!(&got, doms, "{}: hit {} domain flags", q.name, h.name);
    }
    Rebuilt { th, pli }
}

fn strip_timing(text: &str) -> String {
    text.split_inclusive('\n').filter(|l| !l.starts_with("# CPU time: ") && !l.starts_with("# Mc/sec: ")).collect()
}

fn roundtrip(stem: &str) {
    roundtrip_in(&refd(), stem)
}

fn roundtrip_in(dir: &str, stem: &str) {
    let out_ref = read(&format!("{dir}/{stem}.out"));
    let tbl_ref = read(&format!("{dir}/{stem}.tbl"));
    let dom_ref = read(&format!("{dir}/{stem}.dom"));
    let tail = parse_tail(&tbl_ref);
    let mode = tail.mode;
    let o = &tail.opts;
    let (hmmfile, seqfile) = match mode {
        Mode::Search => (tail.qfile.clone(), tail.tfile.clone()),
        Mode::Scan => (tail.tfile.clone(), tail.qfile.clone()),
    };
    let disp: DisplayOpts = o.display();

    let queries = parse_out(&out_ref);
    let tbl_lines: Vec<&str> = tbl_ref.lines().collect();
    let tbl_rows: Vec<TblRow> = tbl_lines.iter().filter(|l| !l.starts_with('#')).map(|l| parse_tbl_row(l)).collect();
    let dom_rows: Vec<DomRow> = dom_ref.lines().filter(|l| !l.starts_with('#')).map(parse_dom_row).collect();
    // header dash line of tblout gives the first query's widths even without hits
    // "#" + right-justified dash runs of widths tnamew-1 and taccw
    let dash = tbl_lines[2].as_bytes();
    let run_end = |from: usize| -> usize {
        let st = from + dash[from..].iter().position(|&c| c == b'-').unwrap();
        st + dash[st..].iter().position(|&c| c == b' ').unwrap()
    };
    let tnamew = run_end(0);
    let first_widths = (tnamew, run_end(tnamew) - tnamew - 1);

    let mut out: Vec<u8> = Vec::new();
    let mut tbl: Vec<u8> = Vec::new();
    let mut dom: Vec<u8> = Vec::new();
    output::write_header(&mut out, mode, o, &hmmfile, &seqfile).unwrap();
    let (mut ti, mut di) = (0, 0);
    for (qi, q) in queries.iter().enumerate() {
        let nt = q.nrows;
        let t = &tbl_rows[ti..ti + nt];
        ti += nt;
        let ndom: usize = t.iter().map(|r| r.counts[5] as usize).sum();
        let d = &dom_rows[di..di + ndom];
        di += ndom;
        let widths = if qi == 0 { Some(first_widths) } else { t.first().map(|r| (r.tnamew, r.taccw)) };
        let rb = rebuild_query(mode, o, q, t, d, widths);

        output::write_query_header(&mut out, mode, &q.name, q.acc.as_deref(), q.desc.as_deref(), q.len).unwrap();
        output::write_query_results(&mut out, &rb.th, &rb.pli, &q.stats, &disp, None).unwrap();
        output::write_tabular_targets(&mut tbl, &q.name, q.acc.as_deref(), &rb.th, &rb.pli, qi == 0).unwrap();
        output::write_tabular_domains(&mut dom, &q.name, q.acc.as_deref(), &rb.th, &rb.pli, qi == 0).unwrap();
    }
    assert_eq!(ti, tbl_rows.len());
    assert_eq!(di, dom_rows.len());
    output::write_ok(&mut out).unwrap();
    let t0 = 1_797_609_027; // any time; the Date line is excluded below
    output::write_tabular_tail_at(&mut tbl, mode, &hmmfile, &seqfile, o, &tail.cwd, t0).unwrap();
    output::write_tabular_tail_at(&mut dom, mode, &hmmfile, &seqfile, o, &tail.cwd, t0).unwrap();

    let no_date = |s: &str| -> String { s.split_inclusive('\n').filter(|l| !l.starts_with("# Date:")).collect() };
    compare(stem, "out", &strip_timing(&out_ref), &String::from_utf8(out).unwrap());
    compare(stem, "tbl", &no_date(&tbl_ref), &no_date(&String::from_utf8(tbl).unwrap()));
    compare(stem, "dom", &no_date(&dom_ref), &no_date(&String::from_utf8(dom).unwrap()));
}

fn compare(stem: &str, kind: &str, want: &str, got: &str) {
    if want == got {
        return;
    }
    let (wl, gl): (Vec<&str>, Vec<&str>) = (want.lines().collect(), got.lines().collect());
    for k in 0..wl.len().max(gl.len()) {
        let (a, b) = (wl.get(k).copied().unwrap_or("<EOF>"), gl.get(k).copied().unwrap_or("<EOF>"));
        if a != b {
            panic!("{stem}.{kind}: first difference at line {}:\n want: {a:?}\n  got: {b:?}", k + 1);
        }
    }
    panic!("{stem}.{kind}: differs only in trailing newline");
}

#[test]
#[ignore = "needs HMMER_FAST_TEST_REF (C HMMER reference outputs)"]
fn roundtrip_globins() {
    roundtrip("globins");
}

#[test]
#[ignore = "needs HMMER_FAST_TEST_REF (C HMMER reference outputs)"]
fn roundtrip_mgnifams300() {
    roundtrip("mgnifams300");
}

#[test]
#[ignore = "needs HMMER_FAST_TEST_REF (C HMMER reference outputs)"]
fn roundtrip_pfam200_sprot20k() {
    roundtrip("pfam200_sprot20k");
}

#[test]
#[ignore = "needs HMMER_FAST_TEST_REF (C HMMER reference outputs)"]
fn roundtrip_pfam200_ga_noali() {
    roundtrip("pfam200_ga");
}

#[test]
#[ignore = "needs HMMER_FAST_TEST_REF (C HMMER reference outputs)"]
fn roundtrip_scan_sprot500() {
    roundtrip("scan_sprot500");
}

/// hmmscan --acc --notextw -E 1 --domE 1 (20 sprot seqs vs pfam2000)
#[test]
#[ignore = "needs HMMER_FAST_TEST_REF (C HMMER reference outputs)"]
fn roundtrip_scan_acc_notextw() {
    roundtrip_in(&format!("{}/extra_output", refd()), "scan_acc");
}

/// hmmsearch --textw 150 --incE/--incdomE 1e-60 -Z 1000 --domZ 50 --seed 7
#[test]
#[ignore = "needs HMMER_FAST_TEST_REF (C HMMER reference outputs)"]
fn roundtrip_search_textw_z_domz() {
    roundtrip_in(&format!("{}/extra_output", refd()), "globins_opts");
}

#[test]
fn header_echo_all_options() {
    let o = OptEcho {
        argv0: "hmmscan".into(),
        acc: true,
        notextw: true,
        e: Some("1e-3".into()),
        dom_t: Some("25".into()),
        inc_e: Some("0.001".into()),
        cut_tc: true,
        max: true,
        nonull2: true,
        z: Some("1000000".into()),
        seed: Some("0".into()),
        cpu: Some("0".into()),
        args: vec!["db.hmm".into(), "q.fa".into()],
        ..Default::default()
    };
    let mut b = Vec::new();
    output::write_header(&mut b, Mode::Scan, &o, "db.hmm", "q.fa").unwrap();
    let s = String::from_utf8(b).unwrap();
    let want = "\
# hmmscan :: search sequence(s) against a profile database
# HMMER 3.4 (Aug 2023); http://hmmer.org/
# Copyright (C) 2023 Howard Hughes Medical Institute.
# Freely distributed under the BSD open source license.
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# query sequence file:             q.fa
# target HMM database:             db.hmm
# prefer accessions over names:    yes
# max ASCII text line length:      unlimited
# profile reporting threshold:     E-value <= 0.001
# domain reporting threshold:      score >= 25
# profile inclusion threshold:     E-value <= 0.001
# model-specific thresholding:     TC cutoffs
# Max sensitivity mode:            on [all heuristic filters off]
# null2 bias corrections:          off
# sequence search space set to:    1000000
# random number seed:              one-time arbitrary
# multithread parallelization:     off
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

";
    assert_eq!(s, want);
    assert_eq!(
        o.spoof_cmdline(),
        "hmmscan --acc --notextw -E 1e-3 --domT 25 --incE 0.001 --cut_tc --max --nonull2 -Z 1000000 --seed 0 --cpu 0 db.hmm q.fa "
    );
    assert_eq!(o.display().textw, 0);
}
