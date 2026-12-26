//! Streaming FASTA reader producing digitized sequence batches with Easel-compatible parsing.
//!
//! A batch stores residues contiguously with shared sentinels:
//! `S r1..rL S r1..rL S ...`, so sequence i occupies `dsq[off[i] ..= off[i]+len[i]+1]`
//! and is directly usable as a 1-indexed HMMER `dsq`.

use crate::alphabet::{IGNORED, ILLEGAL, SENTINEL, SEQ_INMAP};
use std::io::Read;

#[derive(Default, Clone, Debug)]
pub struct SeqBatch {
    pub names: Vec<String>,
    pub descs: Vec<String>,
    pub off: Vec<usize>,
    pub len: Vec<usize>,
    pub dsq: Vec<u8>,
    /// index of the first sequence of this batch within the whole file
    pub first_index: usize,
}

impl SeqBatch {
    pub fn n(&self) -> usize {
        self.names.len()
    }
    /// 1-indexed digital sequence with sentinels at 0 and L+1.
    #[inline]
    pub fn dsq(&self, i: usize) -> &[u8] {
        &self.dsq[self.off[i]..self.off[i] + self.len[i] + 2]
    }
    pub fn residues(&self) -> usize {
        self.len.iter().sum()
    }
    fn clear(&mut self) {
        self.names.clear();
        self.descs.clear();
        self.off.clear();
        self.len.clear();
        self.dsq.clear();
        self.dsq.push(SENTINEL);
    }
}

pub struct FastaReader {
    src: Box<dyn Read + Send>,
    buf: Vec<u8>,
    pos: usize,
    end: usize,
    eof: bool,
    pub path: String,
    line: usize,
    nread: usize,
    started: bool,
}

#[derive(Debug)]
pub struct SeqError(pub String);
impl std::fmt::Display for SeqError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl FastaReader {
    pub fn open(path: &str) -> Result<Self, SeqError> {
        let src: Box<dyn Read + Send> = if path == "-" {
            Box::new(std::io::stdin())
        } else {
            let f = std::fs::File::open(path).map_err(|e| SeqError(format!("Failed to open sequence file {}: {}", path, e)))?;
            if path.ends_with(".gz") {
                return Err(SeqError(format!("{}: gzip input is not supported; decompress first or pipe with '-'", path)));
            }
            Box::new(f)
        };
        Ok(FastaReader { src, buf: vec![0; 1 << 22], pos: 0, end: 0, eof: false, path: path.to_string(), line: 1, nread: 0, started: false })
    }

    #[inline]
    fn fill(&mut self) -> Result<bool, SeqError> {
        if self.pos < self.end {
            return Ok(true);
        }
        if self.eof {
            return Ok(false);
        }
        self.pos = 0;
        self.end = 0;
        loop {
            match self.src.read(&mut self.buf[..]) {
                Ok(0) => {
                    self.eof = true;
                    return Ok(false);
                }
                Ok(n) => {
                    self.end = n;
                    return Ok(true);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(SeqError(format!("{}: read error: {}", self.path, e))),
            }
        }
    }

    #[inline]
    fn peek(&mut self) -> Result<Option<u8>, SeqError> {
        if self.fill()? {
            Ok(Some(self.buf[self.pos]))
        } else {
            Ok(None)
        }
    }

    /// Read sequences into `batch` until at least `max_res` residues or `max_seqs` sequences.
    /// Returns false when the file is exhausted and nothing was read.
    pub fn read_batch(&mut self, batch: &mut SeqBatch, max_res: usize, max_seqs: usize) -> Result<bool, SeqError> {
        batch.clear();
        batch.first_index = self.nread;
        let mut nres = 0usize;
        loop {
            if batch.n() >= max_seqs || nres >= max_res {
                break;
            }
            // skip whitespace before header
            loop {
                match self.peek()? {
                    None => {
                        if !self.started {
                            return Err(SeqError(format!("Sequence file {} is empty?", self.path)));
                        }
                        return Ok(batch.n() > 0);
                    }
                    Some(c) if c.is_ascii_whitespace() => {
                        if c == b'\n' {
                            self.line += 1;
                        }
                        self.pos += 1;
                    }
                    Some(b'>') => {
                        self.pos += 1;
                        break;
                    }
                    Some(c) => {
                        return Err(SeqError(format!(
                            "Parse failed (sequence file {}):\nLine {}: unexpected char {}; expected FASTA to start with >",
                            self.path, self.line, c as char
                        )))
                    }
                }
            }
            self.started = true;
            // header line
            let mut hdr: Vec<u8> = Vec::with_capacity(128);
            loop {
                match self.peek()? {
                    None => break,
                    Some(b'\n') => {
                        self.pos += 1;
                        self.line += 1;
                        break;
                    }
                    Some(_) => {
                        // fast scan to newline within buffer
                        let s = self.pos;
                        let e = self.end;
                        let nl = self.buf[s..e].iter().position(|&c| c == b'\n');
                        match nl {
                            Some(p) => {
                                hdr.extend_from_slice(&self.buf[s..s + p]);
                                self.pos = s + p;
                            }
                            None => {
                                hdr.extend_from_slice(&self.buf[s..e]);
                                self.pos = e;
                            }
                        }
                    }
                }
            }
            let (name, desc) = parse_header(&hdr);
            if name.is_empty() {
                return Err(SeqError(format!("Parse failed (sequence file {}):\nLine {}: no FASTA name found", self.path, self.line - 1)));
            }
            // residues until next '>' at line start or EOF
            let start = batch.dsq.len();
            let mut at_line_start = true;
            loop {
                if !self.fill()? {
                    break;
                }
                let mut i = self.pos;
                let e = self.end;
                let mut stop = false;
                while i < e {
                    let c = self.buf[i];
                    if c == b'>' && at_line_start {
                        stop = true;
                        break;
                    }
                    let x = SEQ_INMAP[c as usize];
                    if x < 128 {
                        batch.dsq.push(x);
                        at_line_start = false;
                    } else if x == IGNORED {
                        if c == b'\n' {
                            self.line += 1;
                            at_line_start = true;
                        }
                    } else {
                        debug_assert!(x == ILLEGAL);
                        let msg = if c >= 128 {
                            format!("Line {}: non-ASCII character {} in sequence", self.line, c as char)
                        } else {
                            format!("Line {}: illegal character {}", self.line, c as char)
                        };
                        return Err(SeqError(format!("Parse failed (sequence file {}):\n{}", self.path, msg)));
                    }
                    i += 1;
                }
                self.pos = i;
                if stop {
                    break;
                }
            }
            let l = batch.dsq.len() - start;
            batch.dsq.push(SENTINEL);
            batch.off.push(start - 1);
            batch.len.push(l);
            batch.names.push(name);
            batch.descs.push(desc);
            nres += l;
            self.nread += 1;
        }
        Ok(batch.n() > 0)
    }
}

/// Easel header_fasta(): name = up to first whitespace; desc = rest of line after
/// spaces/tabs, cut at CR or ctrl-A.
fn parse_header(h: &[u8]) -> (String, String) {
    let mut i = 0;
    while i < h.len() && (h[i] == b' ' || h[i] == b'\t') {
        i += 1;
    }
    let ns = i;
    while i < h.len() && !h[i].is_ascii_whitespace() {
        i += 1;
    }
    let name = String::from_utf8_lossy(&h[ns..i]).into_owned();
    while i < h.len() && (h[i] == b' ' || h[i] == b'\t') {
        i += 1;
    }
    let ds = i;
    while i < h.len() && h[i] != b'\r' && h[i] != 1 && h[i] != b'\n' {
        i += 1;
    }
    let desc = String::from_utf8_lossy(&h[ds..i]).into_owned();
    (name, desc)
}

/// Read a whole FASTA file into one batch (used for small query sets).
pub fn read_all(path: &str) -> Result<SeqBatch, SeqError> {
    let mut r = FastaReader::open(path)?;
    let mut b = SeqBatch::default();
    r.read_batch(&mut b, usize::MAX, usize::MAX)?;
    Ok(b)
}
