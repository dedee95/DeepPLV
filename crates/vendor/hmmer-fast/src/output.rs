//! Output writers for hmmsearch / hmmscan, byte-compatible with HMMER 3.4.
//!
//! Ports of p7_banner + output_header (hmmsearch.c / hmmscan.c), p7_tophits_Targets,
//! p7_tophits_Domains, p7_alidisplay_Print, p7_pli_Statistics, p7_tophits_TabularTargets,
//! p7_tophits_TabularDomains and p7_tophits_TabularTail. Numbers are formatted with
//! C printf semantics (`%g`, `%e`, `%f`, widths) by the helpers at the bottom.
//!
//! Driver sequence per run (same for both modes; C's order across files):
//! ```text
//! write_header(out, mode, &opts, hmmfile, seqfile)
//! for each query:
//!     write_query_header(out, mode, name, acc, desc, M_or_L)
//!     th.sort_by_sortkey(); th.threshold(&mut pli, &stats)
//!     write_query_results(out, &th, &pli, &stats, &disp, Some(&timing))   // tables, stats, "//"
//!     write_tabular_targets(tbl, qname, qacc, &th, &pli, nquery == 1)
//!     write_tabular_domains(dom, qname, qacc, &th, &pli, nquery == 1)
//! write_tabular_tail(tbl, mode, hmmfile, seqfile, &opts); same for dom
//! write_ok(out)
//! ```

use crate::pipeline::{Mode, PliConfig};
use crate::tophits::{shown_name, TopHits};
use crate::types::{AliDisplay, PipelineStats, IS_DROPPED, IS_INCLUDED, IS_NEW, IS_REPORTED};
use std::io::{self, Write};

/// eslCONST_LOG2R (1.44269504088896341) as C uses it: a double literal, so the
/// nats -> bits conversion happens in double. Same double as LOG2_E.
const LOG2R: f64 = std::f64::consts::LOG2_E;
const HMMER_VERSION: &str = "3.4";
const HMMER_DATE: &str = "Aug 2023";

/// Command-line options as the user gave them, for the header echo lines and for the
/// `# Option settings:` spoofed command line. Valued options hold the raw argument string
/// (C echoes atof/atoi of it in the header and the raw string in the spoof line).
/// `None`/`false` means "not used" (left at default) -- C's esl_opt_IsUsed().
/// Note: in C an option set through its environment variable (HMMER_NCPU for --cpu)
/// also counts as used; the driver decides that by filling `cpu`.
#[derive(Clone, Debug, Default)]
pub struct OptEcho {
    /// argv[0] verbatim (spoof line prints it as typed)
    pub argv0: String,
    pub o: Option<String>,
    pub tblout: Option<String>,
    pub domtblout: Option<String>,
    pub acc: bool,
    pub noali: bool,
    pub notextw: bool,
    pub textw: Option<String>,
    pub e: Option<String>,
    pub t: Option<String>,
    pub dom_e: Option<String>,
    pub dom_t: Option<String>,
    pub inc_e: Option<String>,
    pub inc_t: Option<String>,
    pub incdom_e: Option<String>,
    pub incdom_t: Option<String>,
    pub cut_ga: bool,
    pub cut_nc: bool,
    pub cut_tc: bool,
    pub max: bool,
    pub f1: Option<String>,
    pub f2: Option<String>,
    pub f3: Option<String>,
    pub nobias: bool,
    pub nonull2: bool,
    pub z: Option<String>,
    pub dom_z: Option<String>,
    pub seed: Option<String>,
    pub cpu: Option<String>,
    /// positional arguments in command-line order (hmmsearch: hmmfile seqdb; hmmscan: hmmdb seqfile)
    pub args: Vec<String>,
}

/// Text output display settings (pli->show_accessions, pli->show_alignments, textw).
#[derive(Clone, Copy, Debug)]
pub struct DisplayOpts {
    /// max line width; 0 = unlimited (--notextw)
    pub textw: usize,
    pub show_acc: bool,
    pub show_alignments: bool,
}

impl Default for DisplayOpts {
    fn default() -> Self {
        DisplayOpts { textw: 120, show_acc: false, show_alignments: true }
    }
}

impl OptEcho {
    pub fn display(&self) -> DisplayOpts {
        let textw = if self.notextw {
            0
        } else {
            match &self.textw {
                Some(v) => usize::try_from(crate::hmm::atoi(v)).unwrap_or_else(|_| panic!("bad --textw {v}")),
                None => 120,
            }
        };
        DisplayOpts { textw, show_acc: self.acc, show_alignments: !self.noali }
    }

    /// esl_opt_SpoofCmdline(): argv0, used options in option-table order, then the
    /// positional args; every item followed by one space.
    pub fn spoof_cmdline(&self) -> String {
        enum A<'a> {
            Flag(bool),
            Val(&'a Option<String>),
        }
        use A::{Flag, Val};
        let table = [
            ("-o", Val(&self.o)),
            ("--tblout", Val(&self.tblout)),
            ("--domtblout", Val(&self.domtblout)),
            ("--acc", Flag(self.acc)),
            ("--noali", Flag(self.noali)),
            ("--notextw", Flag(self.notextw)),
            ("--textw", Val(&self.textw)),
            ("-E", Val(&self.e)),
            ("-T", Val(&self.t)),
            ("--domE", Val(&self.dom_e)),
            ("--domT", Val(&self.dom_t)),
            ("--incE", Val(&self.inc_e)),
            ("--incT", Val(&self.inc_t)),
            ("--incdomE", Val(&self.incdom_e)),
            ("--incdomT", Val(&self.incdom_t)),
            ("--cut_ga", Flag(self.cut_ga)),
            ("--cut_nc", Flag(self.cut_nc)),
            ("--cut_tc", Flag(self.cut_tc)),
            ("--max", Flag(self.max)),
            ("--F1", Val(&self.f1)),
            ("--F2", Val(&self.f2)),
            ("--F3", Val(&self.f3)),
            ("--nobias", Flag(self.nobias)),
            ("--nonull2", Flag(self.nonull2)),
            ("-Z", Val(&self.z)),
            ("--domZ", Val(&self.dom_z)),
            ("--seed", Val(&self.seed)),
            ("--cpu", Val(&self.cpu)),
        ];
        let mut s = format!("{} ", self.argv0);
        for (name, a) in table {
            match a {
                Flag(true) => s.push_str(&format!("{name} ")),
                Val(Some(v)) => s.push_str(&format!("{name} {v} ")),
                _ => {}
            }
        }
        for a in &self.args {
            s.push_str(a);
            s.push(' ');
        }
        s
    }
}

fn progname(mode: Mode) -> &'static str {
    match mode {
        Mode::Search => "hmmsearch",
        Mode::Scan => "hmmscan",
    }
}

/// p7_banner() + output_header() of hmmsearch.c / hmmscan.c.
/// `hmmfile` is the query (search) or target database (scan); `seqfile` the reverse.
pub fn write_header(w: &mut dyn Write, mode: Mode, o: &OptEcho, hmmfile: &str, seqfile: &str) -> io::Result<()> {
    let search = mode == Mode::Search;
    let mut b: Vec<u8> = Vec::with_capacity(2048);
    let banner = if search {
        "search profile(s) against a sequence database"
    } else {
        "search sequence(s) against a profile database"
    };
    line(&mut b, &format!("# {} :: {}", progname(mode), banner));
    line(&mut b, &format!("# HMMER {HMMER_VERSION} ({HMMER_DATE}); http://hmmer.org/"));
    line(&mut b, "# Copyright (C) 2023 Howard Hughes Medical Institute.");
    line(&mut b, "# Freely distributed under the BSD open source license.");
    line(&mut b, "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -");
    if search {
        line(&mut b, &format!("# query HMM file:                  {hmmfile}"));
        line(&mut b, &format!("# target sequence database:        {seqfile}"));
    } else {
        line(&mut b, &format!("# query sequence file:             {seqfile}"));
        line(&mut b, &format!("# target HMM database:             {hmmfile}"));
    }
    let real = |v: &String| crate::hmm::atof(v);
    let int = |v: &String| crate::hmm::atoi(v) as i32;
    let (rep, inc) = if search {
        ("sequence reporting threshold:    ", "sequence inclusion threshold:    ")
    } else {
        ("profile reporting threshold:     ", "profile inclusion threshold:     ")
    };
    if let Some(v) = &o.o {
        line(&mut b, &format!("# output directed to file:         {v}"));
    }
    if let Some(v) = &o.tblout {
        line(&mut b, &format!("# per-seq hits tabular output:     {v}"));
    }
    if let Some(v) = &o.domtblout {
        line(&mut b, &format!("# per-dom hits tabular output:     {v}"));
    }
    if o.acc {
        line(&mut b, "# prefer accessions over names:    yes");
    }
    if o.noali {
        line(&mut b, "# show alignments in output:       no");
    }
    if o.notextw {
        line(&mut b, "# max ASCII text line length:      unlimited");
    }
    if let Some(v) = &o.textw {
        line(&mut b, &format!("# max ASCII text line length:      {}", int(v)));
    }
    if let Some(v) = &o.e {
        line(&mut b, &format!("# {rep}E-value <= {}", g(real(v), 6)));
    }
    if let Some(v) = &o.t {
        line(&mut b, &format!("# {rep}score >= {}", g(real(v), 6)));
    }
    if let Some(v) = &o.dom_e {
        line(&mut b, &format!("# domain reporting threshold:      E-value <= {}", g(real(v), 6)));
    }
    if let Some(v) = &o.dom_t {
        line(&mut b, &format!("# domain reporting threshold:      score >= {}", g(real(v), 6)));
    }
    if let Some(v) = &o.inc_e {
        line(&mut b, &format!("# {inc}E-value <= {}", g(real(v), 6)));
    }
    if let Some(v) = &o.inc_t {
        line(&mut b, &format!("# {inc}score >= {}", g(real(v), 6)));
    }
    if let Some(v) = &o.incdom_e {
        line(&mut b, &format!("# domain inclusion threshold:      E-value <= {}", g(real(v), 6)));
    }
    if let Some(v) = &o.incdom_t {
        line(&mut b, &format!("# domain inclusion threshold:      score >= {}", g(real(v), 6)));
    }
    if o.cut_ga {
        line(&mut b, "# model-specific thresholding:     GA cutoffs");
    }
    if o.cut_nc {
        line(&mut b, "# model-specific thresholding:     NC cutoffs");
    }
    if o.cut_tc {
        line(&mut b, "# model-specific thresholding:     TC cutoffs");
    }
    if o.max {
        line(&mut b, "# Max sensitivity mode:            on [all heuristic filters off]");
    }
    if let Some(v) = &o.f1 {
        line(&mut b, &format!("# MSV filter P threshold:       <= {}", g(real(v), 6)));
    }
    if let Some(v) = &o.f2 {
        line(&mut b, &format!("# Vit filter P threshold:       <= {}", g(real(v), 6)));
    }
    if let Some(v) = &o.f3 {
        line(&mut b, &format!("# Fwd filter P threshold:       <= {}", g(real(v), 6)));
    }
    if o.nobias {
        line(&mut b, "# biased composition HMM filter:   off");
    }
    if o.nonull2 {
        line(&mut b, "# null2 bias corrections:          off");
    }
    if let Some(v) = &o.z {
        line(&mut b, &format!("# sequence search space set to:    {}", f(real(v), 0)));
    }
    if let Some(v) = &o.dom_z {
        line(&mut b, &format!("# domain search space set to:      {}", f(real(v), 0)));
    }
    if let Some(v) = &o.seed {
        if int(v) == 0 {
            line(&mut b, "# random number seed:              one-time arbitrary");
        } else {
            line(&mut b, &format!("# random number seed set to:       {}", int(v)));
        }
    }
    if let Some(v) = &o.cpu {
        if search {
            line(&mut b, &format!("# number of worker threads:        {}", int(v)));
        } else if int(v) == 0 {
            line(&mut b, "# multithread parallelization:     off");
        } else {
            line(&mut b, &format!("# multithread parallelization:     {} workers", int(v)));
        }
    }
    line(&mut b, "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -");
    line(&mut b, "");
    w.write_all(&b)
}

/// `Query:` / `Accession:` / `Description:` lines. `len` is M (search) or L (scan).
/// `acc`/`desc` are printed only when present and non-empty.
pub fn write_query_header(
    w: &mut dyn Write,
    mode: Mode,
    name: &str,
    acc: Option<&str>,
    desc: Option<&str>,
    len: i64,
) -> io::Result<()> {
    let mut b = Vec::with_capacity(256);
    let tag = if mode == Mode::Search { 'M' } else { 'L' };
    line(&mut b, &format!("Query:       {name}  [{tag}={len}]"));
    if let Some(a) = acc.filter(|a| !a.is_empty()) {
        line(&mut b, &format!("Accession:   {a}"));
    }
    if let Some(d) = desc.filter(|d| !d.is_empty()) {
        b.extend_from_slice(b"Description: ");
        b.extend_from_slice(d.as_bytes());
        b.push(b'\n');
    }
    w.write_all(&b)
}

/// The per-query main-output block after the query header, as hmmsearch/hmmscan print it:
/// target table, "\n\n", domain annotation, "\n\n", pipeline statistics, "//".
pub fn write_query_results(
    w: &mut dyn Write,
    th: &TopHits,
    pli: &PliConfig,
    stats: &PipelineStats,
    disp: &DisplayOpts,
    timing: Option<&Timing>,
) -> io::Result<()> {
    write_targets(w, th, pli, disp)?;
    w.write_all(b"\n\n")?;
    write_domains(w, th, pli, disp)?;
    w.write_all(b"\n\n")?;
    write_statistics(w, pli, stats, timing)?;
    w.write_all(b"//\n")
}

/// Final `[ok]` line of the main output.
pub fn write_ok(w: &mut dyn Write) -> io::Result<()> {
    w.write_all(b"[ok]\n")
}

/// p7_tophits_Targets()
pub fn write_targets(w: &mut dyn Write, th: &TopHits, pli: &PliConfig, disp: &DisplayOpts) -> io::Result<()> {
    let search = pli.mode == Mode::Search;
    let namew = 8.max(if disp.show_acc { th.max_shown_length() } else { th.max_name_length() });
    let descw = if disp.textw > 0 { 32.max(disp.textw as i64 - namew as i64 - 61) as usize } else { 0 };

    let mut b: Vec<u8> = Vec::with_capacity(4096);
    s(&mut b, &format!("Scores for complete sequence{} (score includes all domains):\n", if search { "s" } else { "" }));
    s(&mut b, "  ");
    rs(&mut b, " --- full sequence ---", 22);
    s(&mut b, "  ");
    rs(&mut b, " --- best 1 domain ---", 22);
    s(&mut b, "  ");
    rs(&mut b, "-#dom-", 8);
    s(&mut b, "\n");
    let hdr = |b: &mut Vec<u8>, c: [&str; 10]| {
        s(b, "  ");
        rs(b, c[0], 9);
        s(b, " ");
        rs(b, c[1], 6);
        s(b, " ");
        rs(b, c[2], 5);
        s(b, "  ");
        rs(b, c[3], 9);
        s(b, " ");
        rs(b, c[4], 6);
        s(b, " ");
        rs(b, c[5], 5);
        s(b, "  ");
        rs(b, c[6], 5);
        s(b, " ");
        rs(b, c[7], 2);
        s(b, "  ");
        ls(b, c[8], namew);
        s(b, " ");
        s(b, c[9]);
        s(b, "\n");
    };
    let tname = if search { "Sequence" } else { "Model" };
    hdr(&mut b, ["E-value", " score", " bias", "E-value", " score", " bias", "  exp", "N", tname, "Description"]);
    hdr(&mut b, ["-------", "------", "-----", "-------", "------", "-----", " ----", "--", "--------", "-----------"]);

    let mut printed_incthresh = false;
    for h in th.hits.iter().filter(|h| h.flags & IS_REPORTED != 0) {
        let d = &h.dcl[h.best_domain];
        if h.flags & IS_INCLUDED == 0 && !printed_incthresh {
            s(&mut b, "  ------ inclusion threshold ------\n");
            printed_incthresh = true;
        }
        let newness = if h.flags & IS_NEW != 0 {
            b'+'
        } else if h.flags & IS_DROPPED != 0 {
            b'-'
        } else {
            b' '
        };
        b.push(newness);
        s(&mut b, " ");
        rg(&mut b, h.lnp.exp() * pli.z, 9, 2);
        s(&mut b, " ");
        rf(&mut b, h.score as f64, 6, 1);
        s(&mut b, " ");
        rf(&mut b, (h.pre_score - h.score) as f64, 5, 1);
        s(&mut b, "  ");
        rg(&mut b, d.lnp.exp() * pli.z, 9, 2);
        s(&mut b, " ");
        rf(&mut b, d.bitscore as f64, 6, 1);
        s(&mut b, " ");
        rf(&mut b, LOG2R * d.dombias as f64, 5, 1);
        s(&mut b, "  ");
        rf(&mut b, h.nexpected as f64, 5, 1);
        s(&mut b, " ");
        rd(&mut b, h.nreported as i64, 2);
        s(&mut b, "  ");
        ls(&mut b, shown_name(h, disp.show_acc), namew);
        s(&mut b, " ");
        s(&mut b, " ");
        let desc = h.desc.as_deref().unwrap_or("").as_bytes();
        b.extend_from_slice(if disp.textw > 0 { &desc[..desc.len().min(descw)] } else { desc });
        s(&mut b, "\n");
        if b.len() > 1 << 16 {
            w.write_all(&b)?;
            b.clear();
        }
    }
    if th.nreported == 0 {
        s(&mut b, "\n   [No hits detected that satisfy reporting thresholds]\n");
    }
    w.write_all(&b)
}

/// p7_tophits_Domains()
pub fn write_domains(w: &mut dyn Write, th: &TopHits, pli: &PliConfig, disp: &DisplayOpts) -> io::Result<()> {
    let search = pli.mode == Mode::Search;
    let mut b: Vec<u8> = Vec::with_capacity(1 << 16);
    s(
        &mut b,
        &format!(
            "Domain annotation for each {}{}:\n",
            if search { "sequence" } else { "model" },
            if disp.show_alignments { " (and alignments)" } else { "" }
        ),
    );
    for h in th.hits.iter().filter(|h| h.flags & IS_REPORTED != 0) {
        let showname = shown_name(h, disp.show_acc);
        s(&mut b, ">> ");
        s(&mut b, showname);
        s(&mut b, "  ");
        let desc = h.desc.as_deref().unwrap_or("").as_bytes();
        if disp.textw > 0 {
            let descw = 32.max(disp.textw as i64 - showname.len() as i64 - 5) as usize;
            b.extend_from_slice(&desc[..desc.len().min(descw)]);
        } else {
            b.extend_from_slice(desc);
        }
        s(&mut b, "\n");

        if h.nreported == 0 {
            s(&mut b, "   [No individual domains that satisfy reporting thresholds (although complete target did)]\n\n");
            continue;
        }

        let cols = |b: &mut Vec<u8>, c: [&str; 15]| {
            s(b, " ");
            rs(b, c[0], 3);
            s(b, "   ");
            let widths = [6, 5, 9, 9, 7, 7, 2, 7, 7, 2, 7, 7, 2, 4];
            for (i, wd) in widths.iter().enumerate() {
                if i > 0 {
                    s(b, " ");
                }
                rs(b, c[i + 1], *wd);
            }
            s(b, "\n");
        };
        cols(&mut b, ["#", "score", "bias", "c-Evalue", "i-Evalue", "hmmfrom", "hmm to", "  ", "alifrom", "ali to", "  ", "envfrom", "env to", "  ", "acc"]);
        cols(&mut b, ["---", "------", "-----", "---------", "---------", "-------", "-------", "  ", "-------", "-------", "  ", "-------", "-------", "  ", "----"]);

        let nd_total = usize::try_from(h.ndom).expect("negative ndom");
        let mut nd = 0;
        for dom in h.dcl[..nd_total].iter().filter(|d| d.is_reported) {
            nd += 1;
            let ad = dom.ad.as_ref().unwrap_or_else(|| panic!("reported domain of {} has no alignment display", h.name));
            s(&mut b, " ");
            rd(&mut b, nd, 3);
            s(&mut b, " ");
            b.push(if dom.is_included { b'!' } else { b'?' });
            s(&mut b, " ");
            rf(&mut b, dom.bitscore as f64, 6, 1);
            s(&mut b, " ");
            rf(&mut b, dom.dombias as f64 * LOG2R, 5, 1);
            s(&mut b, " ");
            rg(&mut b, dom.lnp.exp() * pli.dom_z, 9, 2);
            s(&mut b, " ");
            rg(&mut b, dom.lnp.exp() * pli.z, 9, 2);
            s(&mut b, " ");
            rd(&mut b, ad.hmmfrom as i64, 7);
            s(&mut b, " ");
            rd(&mut b, ad.hmmto as i64, 7);
            s(&mut b, " ");
            b.push(if ad.hmmfrom == 1 { b'[' } else { b'.' });
            b.push(if ad.hmmto == ad.m { b']' } else { b'.' });
            s(&mut b, " ");
            rd(&mut b, ad.sqfrom, 7);
            s(&mut b, " ");
            rd(&mut b, ad.sqto, 7);
            s(&mut b, " ");
            b.push(if ad.sqfrom == 1 { b'[' } else { b'.' });
            b.push(if ad.sqto == ad.l { b']' } else { b'.' });
            s(&mut b, " ");
            rd(&mut b, dom.ienv, 7);
            s(&mut b, " ");
            rd(&mut b, dom.jenv, 7);
            s(&mut b, " ");
            b.push(if dom.ienv == 1 { b'[' } else { b'.' });
            b.push(if dom.jenv == ad.l { b']' } else { b'.' });
            s(&mut b, " ");
            rf(&mut b, acc_per_res(dom.oasc, dom.ienv, dom.jenv), 4, 2);
            s(&mut b, "\n");
        }

        if disp.show_alignments {
            s(&mut b, "\n  Alignments for each domain:\n");
            let mut nd = 0;
            for dom in h.dcl[..nd_total].iter().filter(|d| d.is_reported) {
                nd += 1;
                s(&mut b, &format!("  == domain {nd}"));
                s(&mut b, &format!("  score: {} bits", f(dom.bitscore as f64, 1)));
                s(&mut b, &format!(";  conditional E-value: {}\n", g(dom.lnp.exp() * pli.dom_z, 2)));
                let ad = dom.ad.as_ref().expect("reported domain without alignment display");
                alidisplay_print(&mut b, ad, 40, disp.textw, disp.show_acc);
                s(&mut b, "\n");
            }
        } else {
            s(&mut b, "\n");
        }
        if b.len() > 1 << 16 {
            w.write_all(&b)?;
            b.clear();
        }
    }
    if th.nreported == 0 {
        s(&mut b, "\n   [No targets detected that satisfy reporting thresholds]\n");
    }
    w.write_all(&b)
}

/// The domain "acc" column: oasc / (1.0 + fabs((float)(jenv - ienv))), in double.
fn acc_per_res(oasc: f32, ienv: i64, jenv: i64) -> f64 {
    oasc as f64 / (1.0 + ((jenv - ienv) as f32 as f64).abs())
}

fn integer_textwidth(mut n: i64) -> usize {
    let mut w = if n < 0 { 1 } else { 0 };
    while n != 0 {
        n /= 10;
        w += 1;
    }
    w
}

/// p7_alidisplay_Print() (p7_nontranslated_alidisplay_Print). `linewidth` 0 = one block.
pub fn write_alidisplay(w: &mut dyn Write, ad: &AliDisplay, min_aliwidth: usize, linewidth: usize, show_acc: bool) -> io::Result<()> {
    let mut b = Vec::with_capacity(4096);
    alidisplay_print(&mut b, ad, min_aliwidth, linewidth, show_acc);
    w.write_all(&b)
}

fn alidisplay_print(b: &mut Vec<u8>, ad: &AliDisplay, min_aliwidth: usize, linewidth: usize, show_acc: bool) {
    let hmmname = if show_acc && !ad.hmmacc.is_empty() { &ad.hmmacc } else { &ad.hmmname };
    let seqname = if show_acc && !ad.sqacc.is_empty() { &ad.sqacc } else { &ad.sqname };
    let n = ad.n;
    assert!(
        ad.model.len() == n && ad.mline.len() == n && ad.aseq.len() == n,
        "alidisplay {}/{}: line lengths differ from N={}",
        ad.hmmname,
        ad.sqname,
        n
    );
    for opt in [&ad.csline, &ad.rfline, &ad.mmline, &ad.ppline].into_iter().flatten() {
        assert_eq!(opt.len(), n, "alidisplay optional line length != N");
    }

    let namewidth = hmmname.len().max(seqname.len());
    let coordwidth = integer_textwidth(ad.hmmfrom as i64)
        .max(integer_textwidth(ad.hmmto as i64))
        .max(integer_textwidth(ad.sqfrom).max(integer_textwidth(ad.sqto)));
    let mut aliwidth: i64 = if linewidth > 0 {
        linewidth as i64 - namewidth as i64 - 2 * coordwidth as i64 - 5
    } else {
        n as i64
    };
    if aliwidth < n as i64 && aliwidth < min_aliwidth as i64 {
        aliwidth = min_aliwidth as i64;
    }
    // C: a non-positive width would loop forever; N=0 alignments do not exist
    assert!(aliwidth > 0, "alidisplay: non-positive alignment width");
    let aliwidth = aliwidth as usize;

    let model = ad.model.as_bytes();
    let aseq = ad.aseq.as_bytes();
    let pad = namewidth + coordwidth + 1;
    let mut i1 = ad.sqfrom;
    let mut k1 = ad.hmmfrom as i64;
    let mut pos = 0;
    while pos < n {
        if pos > 0 {
            b.push(b'\n');
        }
        let end = (pos + aliwidth).min(n);
        let nk = model[pos..end].iter().filter(|&&c| c != b'.').count() as i64;
        let ni = aseq[pos..end].iter().filter(|&&c| c != b'-').count() as i64;
        let k2 = k1 + nk - 1;
        let i2 = if ad.sqfrom < ad.sqto { i1 + ni - 1 } else { i1 - ni + 1 };

        let annot = |b: &mut Vec<u8>, l: &Option<String>, tag: &str| {
            if let Some(l) = l {
                s(b, "  ");
                rs(b, "", pad);
                s(b, " ");
                b.extend_from_slice(&l.as_bytes()[pos..end]);
                s(b, " ");
                s(b, tag);
                s(b, "\n");
            }
        };
        annot(b, &ad.csline, "CS");
        annot(b, &ad.rfline, "RF");
        annot(b, &ad.mmline, "MM");

        s(b, "  ");
        rs(b, hmmname, namewidth);
        s(b, " ");
        rd(b, k1, coordwidth);
        s(b, " ");
        b.extend_from_slice(&model[pos..end]);
        s(b, " ");
        ld(b, k2, coordwidth);
        s(b, "\n");

        s(b, "  ");
        rs(b, " ", pad);
        s(b, " ");
        b.extend_from_slice(&ad.mline.as_bytes()[pos..end]);
        s(b, "\n");

        s(b, "  ");
        rs(b, seqname, namewidth);
        s(b, " ");
        if ni > 0 {
            rd(b, i1, coordwidth);
            s(b, " ");
            b.extend_from_slice(&aseq[pos..end]);
            s(b, " ");
            ld(b, i2, coordwidth);
        } else {
            rs(b, "-", coordwidth);
            s(b, " ");
            b.extend_from_slice(&aseq[pos..end]);
            s(b, " ");
            rs(b, "-", coordwidth);
        }
        s(b, "\n");

        annot(b, &ad.ppline, "PP");

        k1 += nk;
        if ad.sqfrom < ad.sqto {
            i1 += ni;
        } else {
            i1 -= ni;
        }
        pos += aliwidth;
    }
}

/// CPU/wall time of one query, as esl_stopwatch reports it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    pub user: f64,
    pub sys: f64,
    pub elapsed: f64,
}

/// esl_stopwatch equivalent: wall clock plus process user/sys CPU from /proc/self/stat
/// (Linux; clock ticks at USER_HZ = 100, as times() reports them).
pub struct Stopwatch {
    t0: std::time::Instant,
    user0: f64,
    sys0: f64,
}

fn proc_cpu_times() -> (f64, f64) {
    let stat = std::fs::read_to_string("/proc/self/stat").expect("read /proc/self/stat");
    let rest = &stat[stat.rfind(')').expect("malformed /proc/self/stat") + 1..];
    let fields: Vec<&str> = rest.split_whitespace().collect();
    // fields[0] is field 3 (state); utime is field 14, stime field 15
    let utime: u64 = fields[11].parse().expect("utime");
    let stime: u64 = fields[12].parse().expect("stime");
    (utime as f64 / 100.0, stime as f64 / 100.0)
}

impl Stopwatch {
    pub fn start() -> Self {
        let (user0, sys0) = proc_cpu_times();
        Stopwatch { t0: std::time::Instant::now(), user0, sys0 }
    }

    pub fn stop(&self) -> Timing {
        let elapsed = self.t0.elapsed().as_secs_f64();
        let (u, s) = proc_cpu_times();
        Timing { user: u - self.user0, sys: s - self.sys0, elapsed }
    }
}

fn format_time_string(sec: f64) -> String {
    let h = (sec / 3600.0) as i32;
    let m = (sec / 60.0) as i32 - h * 60;
    let s = sec as i32 - h * 3600 - m * 60;
    let hs = (sec * 100.0) as i32 - h * 360000 - m * 6000 - s * 100;
    format!("{h:02}:{m:02}:{s:02}.{hs:02}")
}

/// p7_pli_Statistics() (non-long-target branch). With `timing`, appends the
/// `# CPU time:` and `# Mc/sec:` lines (these cannot match C, they are our own timings).
pub fn write_statistics(w: &mut dyn Write, pli: &PliConfig, st: &PipelineStats, timing: Option<&Timing>) -> io::Result<()> {
    let mut b: Vec<u8> = Vec::with_capacity(1024);
    s(&mut b, "Internal pipeline statistics summary:\n");
    s(&mut b, "-------------------------------------\n");
    let ntargets = if pli.mode == Mode::Search {
        s(&mut b, &format!("Query model(s):              {:>15}  ({} nodes)\n", st.nmodels, st.nnodes));
        s(&mut b, &format!("Target sequences:            {:>15}  ({} residues searched)\n", st.nseqs, st.nres));
        st.nseqs as f64
    } else {
        s(&mut b, &format!("Query sequence(s):           {:>15}  ({} residues searched)\n", st.nseqs, st.nres));
        s(&mut b, &format!("Target model(s):             {:>15}  ({} nodes)\n", st.nmodels, st.nnodes));
        st.nmodels as f64
    };
    let pass = |b: &mut Vec<u8>, label: &str, n: u64, fthr: f64| {
        s(
            b,
            &format!(
                "{label}{:>15}  ({}); expected {} ({})\n",
                n,
                g(n as f64 / ntargets, 6),
                f(fthr * ntargets, 1),
                g(fthr, 6)
            ),
        );
    };
    pass(&mut b, "Passed MSV filter:           ", st.n_past_msv, pli.f1);
    pass(&mut b, "Passed bias filter:          ", st.n_past_bias, pli.f1);
    pass(&mut b, "Passed Vit filter:           ", st.n_past_vit, pli.f2);
    pass(&mut b, "Passed Fwd filter:           ", st.n_past_fwd, pli.f3);
    s(
        &mut b,
        &format!(
            "Initial search space (Z):    {:>15}  {}\n",
            f(pli.z, 0),
            if pli.z_set_by_option { "[as set by --Z on cmdline]" } else { "[actual number of targets]" }
        ),
    );
    s(
        &mut b,
        &format!(
            "Domain search space  (domZ): {:>15}  {}\n",
            f(pli.dom_z, 0),
            if pli.domz_set_by_option {
                "[as set by --domZ on cmdline]"
            } else {
                "[number of targets reported over threshold]"
            }
        ),
    );
    if let Some(t) = timing {
        s(
            &mut b,
            &format!(
                "# CPU time: {}u {}s {} Elapsed: {}\n",
                f(t.user, 2),
                f(t.sys, 2),
                format_time_string(t.user + t.sys),
                format_time_string(t.elapsed)
            ),
        );
        s(&mut b, &format!("# Mc/sec: {}\n", f(st.nres as f64 * st.nnodes as f64 / (t.elapsed * 1.0e6), 2)));
    }
    w.write_all(&b)
}

fn tab_widths(qname: &str, qacc: Option<&str>, th: &TopHits) -> (usize, usize, usize, usize) {
    let qnamew = 20.max(qname.len());
    let tnamew = 20.max(th.max_name_length());
    let qaccw = qacc.map_or(10, |a| 10.max(a.len()));
    let taccw = 10.max(th.max_accession_length());
    (qnamew, tnamew, qaccw, taccw)
}

fn qacc_shown(qacc: Option<&str>) -> &str {
    match qacc {
        Some(a) if !a.is_empty() => a,
        _ => "-",
    }
}

/// p7_tophits_TabularTargets() (--tblout). `show_header` for the first query only.
pub fn write_tabular_targets(
    w: &mut dyn Write,
    qname: &str,
    qacc: Option<&str>,
    th: &TopHits,
    pli: &PliConfig,
    show_header: bool,
) -> io::Result<()> {
    let (qnamew, tnamew, qaccw, taccw) = tab_widths(qname, qacc, th);
    let mut b: Vec<u8> = Vec::with_capacity(1 << 16);
    if show_header {
        s(&mut b, "#");
        rs(&mut b, "", tnamew + qnamew + taccw + qaccw + 2);
        s(&mut b, " ");
        rs(&mut b, "--- full sequence ----", 22);
        s(&mut b, " ");
        rs(&mut b, "--- best 1 domain ----", 22);
        s(&mut b, " ");
        rs(&mut b, "--- domain number estimation ----", 33);
        s(&mut b, "\n");
        let rest = |b: &mut Vec<u8>, c: [&str; 15]| {
            let widths = [9, 6, 5, 9, 6, 5, 5, 3, 3, 3, 3, 3, 3, 3];
            for (i, wd) in widths.iter().enumerate() {
                s(b, " ");
                rs(b, c[i], *wd);
            }
            s(b, " ");
            s(b, c[14]);
            s(b, "\n");
        };
        s(&mut b, "#");
        ls(&mut b, " target name", tnamew - 1);
        s(&mut b, " ");
        ls(&mut b, "accession", taccw);
        s(&mut b, " ");
        ls(&mut b, "query name", qnamew);
        s(&mut b, " ");
        ls(&mut b, "accession", qaccw);
        rest(&mut b, ["  E-value", " score", " bias", "  E-value", " score", " bias", "exp", "reg", "clu", " ov", "env", "dom", "rep", "inc", "description of target"]);
        s(&mut b, "#");
        rs(&mut b, "-------------------", tnamew - 1);
        s(&mut b, " ");
        rs(&mut b, "----------", taccw);
        s(&mut b, " ");
        rs(&mut b, "--------------------", qnamew);
        s(&mut b, " ");
        rs(&mut b, "----------", qaccw);
        rest(&mut b, ["---------", "------", "-----", "---------", "------", "-----", "---", "---", "---", "---", "---", "---", "---", "---", "---------------------"]);
    }
    for h in th.hits.iter().filter(|h| h.flags & IS_REPORTED != 0) {
        let d = &h.dcl[h.best_domain];
        ls(&mut b, &h.name, tnamew);
        s(&mut b, " ");
        ls(&mut b, h.acc.as_deref().unwrap_or("-"), taccw);
        s(&mut b, " ");
        ls(&mut b, qname, qnamew);
        s(&mut b, " ");
        ls(&mut b, qacc_shown(qacc), qaccw);
        s(&mut b, " ");
        rg(&mut b, h.lnp.exp() * pli.z, 9, 2);
        s(&mut b, " ");
        rf(&mut b, h.score as f64, 6, 1);
        s(&mut b, " ");
        rf(&mut b, (h.pre_score - h.score) as f64, 5, 1);
        s(&mut b, " ");
        rg(&mut b, d.lnp.exp() * pli.z, 9, 2);
        s(&mut b, " ");
        rf(&mut b, d.bitscore as f64, 6, 1);
        s(&mut b, " ");
        rf(&mut b, d.dombias as f64 * LOG2R, 5, 1);
        s(&mut b, " ");
        rf(&mut b, h.nexpected as f64, 5, 1);
        for v in [h.nregions, h.nclustered, h.noverlaps, h.nenvelopes, h.ndom, h.nreported, h.nincluded] {
            s(&mut b, " ");
            rd(&mut b, v as i64, 3);
        }
        s(&mut b, " ");
        s(&mut b, h.desc.as_deref().unwrap_or("-"));
        s(&mut b, "\n");
        if b.len() > 1 << 16 {
            w.write_all(&b)?;
            b.clear();
        }
    }
    w.write_all(&b)
}

/// p7_tophits_TabularDomains() (--domtblout). `show_header` for the first query only.
pub fn write_tabular_domains(
    w: &mut dyn Write,
    qname: &str,
    qacc: Option<&str>,
    th: &TopHits,
    pli: &PliConfig,
    show_header: bool,
) -> io::Result<()> {
    let (qnamew, tnamew, qaccw, taccw) = tab_widths(qname, qacc, th);
    let mut b: Vec<u8> = Vec::with_capacity(1 << 16);
    if show_header {
        s(&mut b, "#");
        rs(&mut b, "", tnamew + qnamew - 1 + 15 + taccw + qaccw);
        s(&mut b, " ");
        rs(&mut b, "--- full sequence ---", 22);
        s(&mut b, " ");
        rs(&mut b, "-------------- this domain -------------", 40);
        for c in ["hmm coord", "ali coord", "env coord"] {
            s(&mut b, " ");
            rs(&mut b, c, 11);
        }
        s(&mut b, "\n");
        let widths = [9, 6, 5, 3, 3, 9, 9, 6, 5, 5, 5, 5, 5, 5, 5, 4];
        let rest = |b: &mut Vec<u8>, c: [&str; 17]| {
            for (i, wd) in widths.iter().enumerate() {
                s(b, " ");
                rs(b, c[i], *wd);
            }
            s(b, " ");
            s(b, c[16]);
            s(b, "\n");
        };
        s(&mut b, "#");
        ls(&mut b, " target name", tnamew - 1);
        s(&mut b, " ");
        ls(&mut b, "accession", taccw);
        s(&mut b, " ");
        rs(&mut b, "tlen", 5);
        s(&mut b, " ");
        ls(&mut b, "query name", qnamew);
        s(&mut b, " ");
        ls(&mut b, "accession", qaccw);
        s(&mut b, " ");
        rs(&mut b, "qlen", 5);
        rest(
            &mut b,
            [
                "E-value", "score", "bias", "#", "of", "c-Evalue", "i-Evalue", "score", "bias", "from", "to", "from", "to", "from", "to", "acc",
                "description of target",
            ],
        );
        s(&mut b, "#");
        rs(&mut b, "-------------------", tnamew - 1);
        s(&mut b, " ");
        rs(&mut b, "----------", taccw);
        s(&mut b, " ");
        rs(&mut b, "-----", 5);
        s(&mut b, " ");
        rs(&mut b, "--------------------", qnamew);
        s(&mut b, " ");
        rs(&mut b, "----------", qaccw);
        s(&mut b, " ");
        rs(&mut b, "-----", 5);
        rest(
            &mut b,
            [
                "---------", "------", "-----", "---", "---", "---------", "---------", "------", "-----", "-----", "-----", "-----", "-----",
                "-----", "-----", "----", "---------------------",
            ],
        );
    }
    let search = pli.mode == Mode::Search;
    for h in th.hits.iter().filter(|h| h.flags & IS_REPORTED != 0) {
        let nd_total = usize::try_from(h.ndom).expect("negative ndom");
        let mut nd = 0;
        for dom in h.dcl[..nd_total].iter().filter(|d| d.is_reported) {
            nd += 1;
            let ad = dom.ad.as_ref().unwrap_or_else(|| panic!("reported domain of {} has no alignment display", h.name));
            // C stores ad->L (int64) into an int
            let (qlen, tlen) = if search { (ad.m as i64, ad.l as i32 as i64) } else { (ad.l as i32 as i64, ad.m as i64) };
            ls(&mut b, &h.name, tnamew);
            s(&mut b, " ");
            ls(&mut b, h.acc.as_deref().unwrap_or("-"), taccw);
            s(&mut b, " ");
            rd(&mut b, tlen, 5);
            s(&mut b, " ");
            ls(&mut b, qname, qnamew);
            s(&mut b, " ");
            ls(&mut b, qacc_shown(qacc), qaccw);
            s(&mut b, " ");
            rd(&mut b, qlen, 5);
            s(&mut b, " ");
            rg(&mut b, h.lnp.exp() * pli.z, 9, 2);
            s(&mut b, " ");
            rf(&mut b, h.score as f64, 6, 1);
            s(&mut b, " ");
            rf(&mut b, (h.pre_score - h.score) as f64, 5, 1);
            s(&mut b, " ");
            rd(&mut b, nd, 3);
            s(&mut b, " ");
            rd(&mut b, h.nreported as i64, 3);
            s(&mut b, " ");
            rg(&mut b, dom.lnp.exp() * pli.dom_z, 9, 2);
            s(&mut b, " ");
            rg(&mut b, dom.lnp.exp() * pli.z, 9, 2);
            s(&mut b, " ");
            rf(&mut b, dom.bitscore as f64, 6, 1);
            s(&mut b, " ");
            rf(&mut b, dom.dombias as f64 * LOG2R, 5, 1);
            for v in [ad.hmmfrom as i64, ad.hmmto as i64, ad.sqfrom, ad.sqto, dom.ienv, dom.jenv] {
                s(&mut b, " ");
                rd(&mut b, v, 5);
            }
            s(&mut b, " ");
            rf(&mut b, acc_per_res(dom.oasc, dom.ienv, dom.jenv), 4, 2);
            s(&mut b, " ");
            s(&mut b, h.desc.as_deref().unwrap_or("-"));
            s(&mut b, "\n");
        }
        if b.len() > 1 << 16 {
            w.write_all(&b)?;
            b.clear();
        }
    }
    w.write_all(&b)
}

/// p7_tophits_TabularTail(). `hmmfile`/`seqfile` as in `write_header`; the
/// Query/Target file lines are assigned by mode. The `# Date:` line is UTC
/// (C prints local time via ctime()).
pub fn write_tabular_tail(w: &mut dyn Write, mode: Mode, hmmfile: &str, seqfile: &str, o: &OptEcho) -> io::Result<()> {
    let cwd = std::env::current_dir().map(|p| p.display().to_string()).unwrap_or_else(|_| "[unknown]".into());
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).expect("clock before 1970").as_secs();
    write_tabular_tail_at(w, mode, hmmfile, seqfile, o, &cwd, now as i64)
}

/// `write_tabular_tail` with explicit current dir and UNIX time (for tests).
pub fn write_tabular_tail_at(
    w: &mut dyn Write,
    mode: Mode,
    hmmfile: &str,
    seqfile: &str,
    o: &OptEcho,
    cwd: &str,
    unix_secs: i64,
) -> io::Result<()> {
    let (qfile, tfile, modestamp) = match mode {
        Mode::Search => (hmmfile, seqfile, "SEARCH"),
        Mode::Scan => (seqfile, hmmfile, "SCAN"),
    };
    let mut b: Vec<u8> = Vec::with_capacity(1024);
    s(&mut b, "#\n");
    s(&mut b, &format!("# Program:         {}\n", progname(mode)));
    s(&mut b, &format!("# Version:         {HMMER_VERSION} ({HMMER_DATE})\n"));
    s(&mut b, &format!("# Pipeline mode:   {modestamp}\n"));
    s(&mut b, &format!("# Query file:      {qfile}\n"));
    s(&mut b, &format!("# Target file:     {tfile}\n"));
    s(&mut b, &format!("# Option settings: {}\n", o.spoof_cmdline()));
    s(&mut b, &format!("# Current dir:     {cwd}\n"));
    s(&mut b, &format!("# Date:            {}", ctime_utc(unix_secs)));
    s(&mut b, "# [ok]\n");
    w.write_all(&b)
}

/// ctime() layout ("Fri Dec 18 15:50:27 2026\n") for a UNIX time, in UTC.
pub fn ctime_utc(t: i64) -> String {
    const WDAY: [&str; 7] = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"];
    const MON: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let days = t.div_euclid(86400);
    let sod = t.rem_euclid(86400);
    // civil_from_days (H. Hinnant)
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!(
        "{} {}{:>3} {:02}:{:02}:{:02} {}\n",
        WDAY[days.rem_euclid(7) as usize],
        MON[(m - 1) as usize],
        d,
        sod / 3600,
        sod % 3600 / 60,
        sod % 60,
        y
    )
}

// ---------------------------------------------------------------------------
// C printf-compatible formatting.
// Rust's `{:.N}` / `{:.Ne}` round the exact binary value half-to-even, as glibc does.

fn line(b: &mut Vec<u8>, t: &str) {
    b.extend_from_slice(t.as_bytes());
    b.push(b'\n');
}

fn s(b: &mut Vec<u8>, t: &str) {
    b.extend_from_slice(t.as_bytes());
}

/// `%*s`: right-justify, width in bytes
fn rs(b: &mut Vec<u8>, t: &str, w: usize) {
    for _ in t.len()..w {
        b.push(b' ');
    }
    b.extend_from_slice(t.as_bytes());
}

/// `%-*s`: left-justify, width in bytes
fn ls(b: &mut Vec<u8>, t: &str, w: usize) {
    b.extend_from_slice(t.as_bytes());
    for _ in t.len()..w {
        b.push(b' ');
    }
}

fn rd(b: &mut Vec<u8>, v: i64, w: usize) {
    rs(b, &v.to_string(), w);
}

fn ld(b: &mut Vec<u8>, v: i64, w: usize) {
    ls(b, &v.to_string(), w);
}

fn rf(b: &mut Vec<u8>, x: f64, w: usize, prec: usize) {
    rs(b, &f(x, prec), w);
}

fn rg(b: &mut Vec<u8>, x: f64, w: usize, prec: usize) {
    rs(b, &g(x, prec), w);
}

fn nonfinite(x: f64) -> Option<String> {
    if x.is_nan() {
        Some(if x.is_sign_negative() { "-nan" } else { "nan" }.into())
    } else if x.is_infinite() {
        Some(if x < 0.0 { "-inf" } else { "inf" }.into())
    } else {
        None
    }
}

/// C `%.{prec}f`
pub fn f(x: f64, prec: usize) -> String {
    if let Some(t) = nonfinite(x) {
        return t;
    }
    format!("{:.*}", prec, x)
}

/// C `%.{prec}e`
pub fn e(x: f64, prec: usize) -> String {
    if let Some(t) = nonfinite(x) {
        return t;
    }
    let r = format!("{:.*e}", prec, x);
    let (mant, exp) = r.split_once('e').expect("rust exponent format");
    let exp: i32 = exp.parse().expect("rust exponent");
    format!("{}e{}{:02}", mant, if exp < 0 { '-' } else { '+' }, exp.abs())
}

/// C `%.{prec}g`
pub fn g(x: f64, prec: usize) -> String {
    if let Some(t) = nonfinite(x) {
        return t;
    }
    let p = if prec == 0 { 1 } else { prec } as i32;
    let x_exp = if x == 0.0 {
        0
    } else {
        let r = format!("{:.*e}", (p - 1) as usize, x);
        r.split_once('e').unwrap().1.parse::<i32>().unwrap()
    };
    if p > x_exp && x_exp >= -4 {
        strip_zeros(f(x, (p - 1 - x_exp) as usize))
    } else {
        let t = e(x, (p - 1) as usize);
        let (mant, exp) = t.split_once('e').unwrap();
        format!("{}e{}", strip_zeros(mant.to_string()), exp)
    }
}

fn strip_zeros(mut t: String) -> String {
    if t.contains('.') {
        while t.ends_with('0') {
            t.pop();
        }
        if t.ends_with('.') {
            t.pop();
        }
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn printf_g() {
        let cases: &[(f64, usize, &str)] = &[
            (8.7e-67, 2, "8.7e-67"),
            (2e-61, 2, "2e-61"),
            (0.00024, 2, "0.00024"),
            (1.0, 6, "1"),
            (0.02, 6, "0.02"),
            (1e-5, 6, "1e-05"),
            (0.001, 6, "0.001"),
            (100000.0, 6, "100000"),
            (1e6, 6, "1e+06"),
            (0.0, 2, "0"),
            (9.96, 2, "10"),
            (99.6, 2, "1e+02"),
            (0.000099996, 2, "0.0001"),
            (1.5, 2, "1.5"),
            (12345.0, 2, "1.2e+04"),
            (-0.5, 2, "-0.5"),
        ];
        for &(x, p, want) in cases {
            assert_eq!(g(x, p), want, "g({x}, {p})");
        }
        assert_eq!(f(-0.04, 1), "-0.0");
        assert_eq!(f(0.125, 2), "0.12");
        assert_eq!(e(1.0, 2), "1.00e+00");
    }

    #[test]
    fn ctime_layout() {
        // 2026-12-18 15:50:27 UTC
        assert_eq!(ctime_utc(1797609027), "Fri Dec 18 15:50:27 2026\n");
        assert_eq!(ctime_utc(0), "Thu Jan  1 00:00:00 1970\n");
    }

    #[test]
    fn time_string() {
        assert_eq!(format_time_string(0.2), "00:00:00.20");
        assert_eq!(format_time_string(3723.456), "01:02:03.45");
    }
}
