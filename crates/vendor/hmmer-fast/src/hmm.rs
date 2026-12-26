//! Core profile HMM (P7_HMM) and the HMMER3 ASCII save-file parser (formats 3/a..3/f).

use crate::alphabet::{K, SYM};
use std::io::BufRead;

pub const NTRANS: usize = 7;
// p7H transition indices
pub const H_MM: usize = 0;
pub const H_MI: usize = 1;
pub const H_MD: usize = 2;
pub const H_IM: usize = 3;
pub const H_II: usize = 4;
pub const H_DM: usize = 5;
pub const H_DD: usize = 6;

// evparam indices
pub const MMU: usize = 0;
pub const MLAMBDA: usize = 1;
pub const VMU: usize = 2;
pub const VLAMBDA: usize = 3;
pub const FTAU: usize = 4;
pub const FLAMBDA: usize = 5;

// cutoff indices
pub const GA1: usize = 0;
pub const GA2: usize = 1;
pub const TC1: usize = 2;
pub const TC2: usize = 3;
pub const NC1: usize = 4;
pub const NC2: usize = 5;

pub const UNSET: f32 = -99999.0;

#[derive(Clone, Debug, Default)]
pub struct Hmm {
    pub name: String,
    pub acc: Option<String>,
    pub desc: Option<String>,
    pub m: usize,
    pub max_length: i32,
    /// t[k][0..7], k = 0..M
    pub t: Vec<[f32; NTRANS]>,
    /// mat[k][0..K], k = 0..M (mat[0] unused but kept)
    pub mat: Vec<[f32; K]>,
    pub ins: Vec<[f32; K]>,
    pub evparam: [f32; 6],
    pub has_stats: bool,
    pub cutoff: [f32; 6],
    pub has_ga: bool,
    pub has_tc: bool,
    pub has_nc: bool,
    pub compo: [f32; K],
    pub has_compo: bool,
    /// consensus line, 1-indexed; index 0 is ' '. Length M+1.
    pub consensus: Vec<u8>,
    pub rf: Option<Vec<u8>>,
    pub mm: Option<Vec<u8>>,
    pub cs: Option<Vec<u8>>,
    pub nseq: i32,
    pub eff_nseq: f32,
}

#[inline]
fn prob_of(tok: &str) -> f32 {
    if tok.starts_with('*') {
        0.0
    } else {
        // C: expf(-1.0 * atof(tok)) -> double negation, implicit narrowing to float, then expf
        let v: f64 = atof(tok);
        ((-1.0f64 * v) as f32).exp()
    }
}

/// C atof(): parse the longest valid numeric prefix, 0.0 if none.
pub fn atof(s: &str) -> f64 {
    if let Ok(v) = s.parse::<f64>() {
        return v;
    }
    let b = s.as_bytes();
    let mut end = 0;
    let mut seen_digit = false;
    let mut i = 0;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        i += 1;
    }
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
        seen_digit = true;
        end = i;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
            seen_digit = true;
            end = i;
        }
    }
    if seen_digit && i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let mut j = i + 1;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
            j += 1;
        }
        let st = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        if j > st {
            end = j;
        }
    }
    if !seen_digit {
        return 0.0;
    }
    s[..end].parse::<f64>().unwrap_or(0.0)
}

pub fn atoi(s: &str) -> i64 {
    let b = s.as_bytes();
    let mut i = 0;
    let mut neg = false;
    if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
        neg = b[i] == b'-';
        i += 1;
    }
    let mut v: i64 = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        v = v * 10 + (b[i] - b'0') as i64;
        i += 1;
    }
    if neg {
        -v
    } else {
        v
    }
}

#[derive(Debug)]
pub struct ParseError(pub String);

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

macro_rules! perr {
    ($($t:tt)*) => { return Err(ParseError(format!($($t)*))) };
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Format {
    F3a,
    F3b,
    F3c,
    F3d,
    F3e,
    F3f,
}

/// Streaming reader over a HMMER3 ASCII file (possibly a multi-model library).
pub struct HmmReader<R: BufRead> {
    rdr: R,
    line: String,
    lineno: usize,
    pub path: String,
}

impl<R: BufRead> HmmReader<R> {
    pub fn new(rdr: R, path: &str) -> Self {
        HmmReader { rdr, line: String::new(), lineno: 0, path: path.to_string() }
    }

    fn next_line(&mut self) -> Result<bool, ParseError> {
        self.line.clear();
        match self.rdr.read_line(&mut self.line) {
            Ok(0) => Ok(false),
            Ok(_) => {
                self.lineno += 1;
                Ok(true)
            }
            Err(e) => perr!("{}: read error: {}", self.path, e),
        }
    }

    /// Next non-blank line; false at EOF.
    fn next_data_line(&mut self) -> Result<bool, ParseError> {
        loop {
            if !self.next_line()? {
                return Ok(false);
            }
            if !self.line.trim().is_empty() {
                return Ok(true);
            }
        }
    }

    /// Read the next HMM; Ok(None) at clean EOF.
    pub fn read(&mut self) -> Result<Option<Hmm>, ParseError> {
        if !self.next_data_line()? {
            return Ok(None);
        }
        let first = self.line.split_whitespace().next().unwrap_or("").to_string();
        let format = match first.as_str() {
            "HMMER3/f" => Format::F3f,
            "HMMER3/e" => Format::F3e,
            "HMMER3/d" => Format::F3d,
            "HMMER3/c" => Format::F3c,
            "HMMER3/b" => Format::F3b,
            "HMMER3/a" => Format::F3a,
            _ => perr!(
                "{} line {}: format tag is '{}': unrecognized (only HMMER3 ASCII save files are supported)",
                self.path, self.lineno, first
            ),
        };
        let mut h = Hmm {
            evparam: [UNSET; 6],
            cutoff: [UNSET; 6],
            max_length: -1,
            nseq: -1,
            eff_nseq: -1.0,
            ..Default::default()
        };
        let mut has_rf = false;
        let mut has_mm = false;
        let mut has_cons = false;
        let mut has_cs = false;
        let mut stats = 0u32;
        let mut alph_ok = false;
        // ---- header
        loop {
            if !self.next_data_line()? {
                perr!("{}: premature EOF in header", self.path);
            }
            let line = self.line.trim_end_matches(['\n', '\r']).to_string();
            let mut it = line.split_whitespace();
            let tag = it.next().unwrap_or("");
            match tag {
                "HMM" => break,
                "NAME" => h.name = it.next().unwrap_or("").to_string(),
                "ACC" => h.acc = it.next().map(|s| s.to_string()),
                "DESC" => {
                    let rest = line.trim_start();
                    let rest = rest[4..].trim_start().trim_end();
                    if rest.is_empty() {
                        perr!("{} line {}: no description on DESC line", self.path, self.lineno);
                    }
                    h.desc = Some(rest.to_string());
                }
                "LENG" => h.m = atoi(it.next().unwrap_or("0")) as usize,
                "MAXL" if format >= Format::F3c => h.max_length = atoi(it.next().unwrap_or("0")) as i32,
                "ALPH" => {
                    let a = it.next().unwrap_or("");
                    if !a.eq_ignore_ascii_case("amino") {
                        perr!("{}: alphabet '{}' unsupported; hmmer-fast supports protein (amino) HMMs only", self.path, a);
                    }
                    alph_ok = true;
                }
                "RF" => has_rf = it.next().map(|s| s.eq_ignore_ascii_case("yes")).unwrap_or(false),
                "MM" => has_mm = it.next().map(|s| s.eq_ignore_ascii_case("yes")).unwrap_or(false),
                "CONS" => has_cons = it.next().map(|s| s.eq_ignore_ascii_case("yes")).unwrap_or(false),
                "CS" => has_cs = it.next().map(|s| s.eq_ignore_ascii_case("yes")).unwrap_or(false),
                "NSEQ" => h.nseq = atoi(it.next().unwrap_or("0")) as i32,
                "EFFN" => h.eff_nseq = atof(it.next().unwrap_or("0")) as f32,
                "GA" | "TC" | "NC" => {
                    let a = it.next().map(|s| s.trim_end_matches(';')).unwrap_or("");
                    let b = it.next().map(|s| s.trim_end_matches(';'));
                    let (i1, i2) = match tag {
                        "GA" => (GA1, GA2),
                        "TC" => (TC1, TC2),
                        _ => (NC1, NC2),
                    };
                    h.cutoff[i1] = atof(a) as f32;
                    match b {
                        Some(b) if !b.is_empty() => h.cutoff[i2] = atof(b) as f32,
                        _ => perr!("{} line {}: {} line needs two cutoff values", self.path, self.lineno, tag),
                    }
                    match tag {
                        "GA" => h.has_ga = true,
                        "TC" => h.has_tc = true,
                        _ => h.has_nc = true,
                    }
                }
                "STATS" => {
                    let t1 = it.next().unwrap_or("");
                    let t2 = it.next().unwrap_or("");
                    let t3 = it.next().unwrap_or("");
                    if !t1.eq_ignore_ascii_case("LOCAL") {
                        perr!("{}: failed to parse STATS, {} unrecognized as field 2", self.path, t1);
                    }
                    if format >= Format::F3b {
                        let t4 = it.next().unwrap_or("");
                        if t2.eq_ignore_ascii_case("MSV") {
                            h.evparam[MMU] = atof(t3) as f32;
                            h.evparam[MLAMBDA] = atof(t4) as f32;
                            stats |= 1;
                        } else if t2.eq_ignore_ascii_case("VITERBI") {
                            h.evparam[VMU] = atof(t3) as f32;
                            h.evparam[VLAMBDA] = atof(t4) as f32;
                            stats |= 2;
                        } else if t2.eq_ignore_ascii_case("FORWARD") {
                            h.evparam[FTAU] = atof(t3) as f32;
                            h.evparam[FLAMBDA] = atof(t4) as f32;
                            stats |= 4;
                        } else {
                            perr!("{}: failed to parse STATS, {} unrecognized as field 3", self.path, t2);
                        }
                    } else if t2.eq_ignore_ascii_case("VLAMBDA") {
                        let v = atof(t3) as f32;
                        h.evparam[MLAMBDA] = v;
                        h.evparam[VLAMBDA] = v;
                        h.evparam[FLAMBDA] = v;
                        stats |= 1;
                    } else if t2.eq_ignore_ascii_case("VMU") {
                        let v = atof(t3) as f32;
                        h.evparam[MMU] = v;
                        h.evparam[VMU] = v;
                        stats |= 2;
                    } else if t2.eq_ignore_ascii_case("FTAU") {
                        h.evparam[FTAU] = atof(t3) as f32;
                        stats |= 4;
                    } else {
                        perr!("{}: failed to parse STATS, {} unrecognized as field 3", self.path, t2);
                    }
                }
                _ => {} // DATE, COM, CKSUM, BM, SM, ... ignored
            }
        }
        if stats == 7 {
            h.has_stats = true;
        } else if stats != 0 {
            perr!("{}: missing one or more STATS parameter lines in {}", self.path, h.name);
        }
        if !h.has_stats {
            perr!("{}: model {} has no STATS lines (not calibrated); hmmsearch/hmmscan need them", self.path, h.name);
        }
        if h.name.is_empty() {
            perr!("{}: no NAME found for HMM", self.path);
        }
        if h.m == 0 {
            perr!("{}: no LENG found for HMM {}", self.path, h.name);
        }
        if !alph_ok {
            perr!("{}: no ALPH found for HMM {}", self.path, h.name);
        }
        let m = h.m;
        // ---- skip the transition-label line after "HMM"
        if !self.next_line()? {
            perr!("{}: premature EOF before main model section", self.path);
        }
        h.t = vec![[0.0; NTRANS]; m + 1];
        h.mat = vec![[0.0; K]; m + 1];
        h.ins = vec![[0.0; K]; m + 1];
        let mut cons = vec![b' '; m + 2];
        let mut rf = vec![b' '; m + 2];
        let mut mmv = vec![b' '; m + 2];
        let mut cs = vec![b' '; m + 2];
        if !self.next_data_line()? {
            perr!("{}: premature EOF in model {}", self.path, h.name);
        }
        let mut toks: Vec<String> = self.line.split_whitespace().map(|s| s.to_string()).collect();
        if toks.first().map(|s| s == "COMPO").unwrap_or(false) {
            if toks.len() < K + 1 {
                perr!("{}: too few fields on COMPO line", self.path);
            }
            for x in 0..K {
                h.compo[x] = prob_of(&toks[x + 1]);
            }
            h.has_compo = true;
            if !self.next_data_line()? {
                perr!("{}: premature EOF after COMPO", self.path);
            }
            toks = self.line.split_whitespace().map(|s| s.to_string()).collect();
        }
        if toks.len() < K {
            perr!("{} line {}: too few fields on insert line, node 0", self.path, self.lineno);
        }
        for x in 0..K {
            h.ins[0][x] = prob_of(&toks[x]);
        }
        if !self.next_data_line()? {
            perr!("{}: no node 0 transition line", self.path);
        }
        let toks: Vec<&str> = self.line.split_whitespace().collect();
        if toks.len() < NTRANS {
            perr!("{}: too few fields on begin transition line", self.path);
        }
        for x in 0..NTRANS {
            h.t[0][x] = prob_of(toks[x]);
        }
        for k in 1..=m {
            if !self.next_data_line()? {
                perr!("{}: premature end of data at node {} of {}", self.path, k, m);
            }
            let toks: Vec<String> = self.line.split_whitespace().map(|s| s.to_string()).collect();
            if toks.is_empty() || atoi(&toks[0]) != k as i64 {
                perr!("{} line {}: expected match line to start with {} (of {})", self.path, self.lineno, k, m);
            }
            if toks.len() < 1 + K + 1 {
                perr!("{} line {}: too few fields on match line", self.path, self.lineno);
            }
            for x in 0..K {
                h.mat[k][x] = prob_of(&toks[1 + x]);
            }
            let mut p = 1 + K;
            p += 1; // MAP
            if format >= Format::F3e {
                cons[k] = toks.get(p).map(|s| s.as_bytes()[0]).unwrap_or(b'-');
                p += 1;
            }
            rf[k] = toks.get(p).map(|s| s.as_bytes()[0]).unwrap_or(b'-');
            p += 1;
            if format >= Format::F3f {
                mmv[k] = toks.get(p).map(|s| s.as_bytes()[0]).unwrap_or(b'-');
                p += 1;
            }
            cs[k] = toks.get(p).map(|s| s.as_bytes()[0]).unwrap_or(b'-');
            if !self.next_data_line()? {
                perr!("{}: no insert emission line, node {}", self.path, k);
            }
            let toks: Vec<&str> = self.line.split_whitespace().collect();
            if toks.len() < K {
                perr!("{}: too few fields on insert line, node {}", self.path, k);
            }
            for x in 0..K {
                h.ins[k][x] = prob_of(toks[x]);
            }
            if !self.next_data_line()? {
                perr!("{}: no transition line, node {}", self.path, k);
            }
            let toks: Vec<&str> = self.line.split_whitespace().collect();
            if toks.len() < NTRANS {
                perr!("{}: too few fields on transition line, node {}", self.path, k);
            }
            for x in 0..NTRANS {
                h.t[k][x] = prob_of(toks[x]);
            }
        }
        if !self.next_data_line()? || self.line.split_whitespace().next() != Some("//") {
            perr!("{}: expected closing // for model {}", self.path, h.name);
        }
        cons.truncate(m + 1);
        if !has_cons || format < Format::F3e {
            set_consensus(&mut h, &mut cons);
        }
        cons[0] = b' ';
        h.consensus = cons;
        if has_rf {
            rf.truncate(m + 1);
            rf[0] = b' ';
            h.rf = Some(rf);
        }
        if has_mm {
            mmv.truncate(m + 1);
            mmv[0] = b' ';
            h.mm = Some(mmv);
        }
        if has_cs {
            cs.truncate(m + 1);
            cs[0] = b' ';
            h.cs = Some(cs);
        }
        Ok(Some(h))
    }
}

/// p7_hmm_SetConsensus() without a seed sequence: argmax residue per match state,
/// upper case if p >= 0.5 (amino: mthresh 0.5), else lower case.
fn set_consensus(h: &mut Hmm, cons: &mut [u8]) {
    for k in 1..=h.m {
        let mut x = 0;
        for y in 1..K {
            if h.mat[k][y] > h.mat[k][x] {
                x = y;
            }
        }
        let c = SYM[x];
        cons[k] = if h.mat[k][x] >= 0.5 { c } else { c.to_ascii_lowercase() };
    }
}

pub fn read_all_hmms(path: &str) -> Result<Vec<Hmm>, ParseError> {
    let f = std::fs::File::open(path).map_err(|e| ParseError(format!("{}: {}", path, e)))?;
    let mut rdr = HmmReader::new(std::io::BufReader::with_capacity(1 << 20, f), path);
    let mut v = Vec::new();
    while let Some(h) = rdr.read()? {
        v.push(h);
    }
    if v.is_empty() {
        return Err(ParseError(format!("{}: no HMMs found", path)));
    }
    Ok(v)
}
