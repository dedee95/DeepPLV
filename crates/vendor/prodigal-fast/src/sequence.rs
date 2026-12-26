//! Sequence encoding, input parsing and basic codon logic (port of sequence.c).
//!
//! Bases are stored one per byte as the 2-bit code upstream keeps in its bitmap:
//! A=0, G=1, C=2, T=3 (bit0 = upstream bit 2n, bit1 = bit 2n+1). Unknown letters
//! are stored as C (2) and flagged in the `useq` mask, exactly like upstream.
//! Every buffer carries `PAD` trailing zero bases, mirroring upstream's
//! zero-filled `MAX_SEQ` buffers that some routines read slightly past the end.

pub const MAX_SEQ: usize = 32_000_000;
pub const MAX_LINE: usize = 10_000;
pub const WINDOW: i32 = 120;
pub const MASK_SIZE: i32 = 50;
pub const MAX_MASKS: usize = 5000;
pub const ATG: i32 = 0;
pub const GTG: i32 = 1;
pub const TTG: i32 = 2;
pub const STOP: i32 = 3;
pub const PAD: usize = 64;

pub const A: u8 = 0;
pub const G: u8 = 1;
pub const C: u8 = 2;
pub const T: u8 = 3;

#[derive(Clone, Copy, Debug, Default)]
pub struct Mask {
    pub begin: i32,
    pub end: i32,
}

/// Per translation table codon lookup (codon index = c0 + 4*c1 + 16*c2).
pub struct CodonTables {
    pub stop: [bool; 64],
    pub start: [bool; 64],
    pub aa: [u8; 64],
    pub aa_init: [u8; 64],
}

#[inline(always)]
fn cdx(a: u8, b: u8, c: u8) -> usize {
    (a as usize) | ((b as usize) << 2) | ((c as usize) << 4)
}

fn is_stop_c(s: [u8; 3], tt: i32) -> bool {
    let (a, b, c) = (s[0], s[1], s[2]);
    if a == T && b == A && c == G {
        return !(tt == 6 || tt == 15 || tt == 16 || tt == 22);
    }
    if a == T && b == G && c == A {
        return !((2..=5).contains(&tt) || tt == 9 || tt == 10 || tt == 13 || tt == 14 || tt == 21 || tt == 25);
    }
    if a == T && b == A && c == A {
        return !(tt == 6 || tt == 14);
    }
    if tt == 2 && a == A && b == G && c == A {
        return true;
    }
    if tt == 2 && a == A && b == G && c == G {
        return true;
    }
    if tt == 22 && a == T && b == C && c == A {
        return true;
    }
    if tt == 23 && a == T && b == T && c == A {
        return true;
    }
    false
}

fn is_start_c(s: [u8; 3], tt: i32) -> bool {
    let (a, b, c) = (s[0], s[1], s[2]);
    if a == A && b == T && c == G {
        return true;
    }
    if tt == 6 || tt == 10 || tt == 14 || tt == 15 || tt == 16 || tt == 22 {
        return false;
    }
    if a == G && b == T && c == G {
        return !(tt == 1 || tt == 3 || tt == 12 || tt == 22);
    }
    if a == T && b == T && c == G {
        return !(tt < 4 || tt == 9 || (tt >= 21 && tt < 25));
    }
    false
}

fn amino_c(s: [u8; 3], tt: i32, is_init: bool) -> u8 {
    let (x, y, z) = (s[0], s[1], s[2]);
    if is_stop_c(s, tt) {
        return b'*';
    }
    if is_start_c(s, tt) && is_init {
        return b'M';
    }
    let t = |q: u8| q == T;
    let a = |q: u8| q == A;
    let c = |q: u8| q == C;
    let g = |q: u8| q == G;
    if t(x) && t(y) && t(z) { return b'F'; }
    if t(x) && t(y) && c(z) { return b'F'; }
    if t(x) && t(y) && a(z) { return b'L'; }
    if t(x) && t(y) && g(z) { return b'L'; }
    if t(x) && c(y) { return b'S'; }
    if t(x) && a(y) && t(z) { return b'Y'; }
    if t(x) && a(y) && c(z) { return b'Y'; }
    if t(x) && a(y) && a(z) {
        if tt == 6 { return b'Q'; }
        if tt == 14 { return b'Y'; }
    }
    if t(x) && a(y) && g(z) {
        if tt == 6 || tt == 15 { return b'Q'; }
        if tt == 22 { return b'L'; }
    }
    if t(x) && g(y) && t(z) { return b'C'; }
    if t(x) && g(y) && c(z) { return b'C'; }
    if t(x) && g(y) && a(z) {
        if tt == 25 { return b'G'; } else { return b'W'; }
    }
    if t(x) && g(y) && g(z) { return b'W'; }
    if c(x) && t(y) && t(z) { if tt == 3 { return b'T'; } return b'L'; }
    if c(x) && t(y) && c(z) { if tt == 3 { return b'T'; } return b'L'; }
    if c(x) && t(y) && a(z) { if tt == 3 { return b'T'; } return b'L'; }
    if c(x) && t(y) && g(z) {
        if tt == 3 { return b'T'; }
        if tt == 12 { return b'S'; }
        return b'L';
    }
    if c(x) && c(y) { return b'P'; }
    if c(x) && a(y) && t(z) { return b'H'; }
    if c(x) && a(y) && c(z) { return b'H'; }
    if c(x) && a(y) && a(z) { return b'Q'; }
    if c(x) && a(y) && g(z) { return b'Q'; }
    if c(x) && g(y) { return b'R'; }
    if a(x) && t(y) && t(z) { return b'I'; }
    if a(x) && t(y) && c(z) { return b'I'; }
    if a(x) && t(y) && a(z) {
        if tt == 2 || tt == 3 || tt == 5 || tt == 13 || tt == 21 { return b'M'; }
        return b'I';
    }
    if a(x) && t(y) && g(z) { return b'M'; }
    if a(x) && c(y) { return b'T'; }
    if a(x) && a(y) && t(z) { return b'N'; }
    if a(x) && a(y) && c(z) { return b'N'; }
    if a(x) && a(y) && a(z) {
        if tt == 9 || tt == 14 || tt == 21 { return b'N'; }
        return b'K';
    }
    if a(x) && a(y) && g(z) { return b'K'; }
    if a(x) && g(y) && t(z) { return b'S'; }
    if a(x) && g(y) && c(z) { return b'S'; }
    if a(x) && g(y) && (a(z) || g(z)) {
        if tt == 13 { return b'G'; }
        if tt == 5 || tt == 9 || tt == 14 || tt == 21 { return b'S'; }
        return b'R';
    }
    if g(x) && t(y) { return b'V'; }
    if g(x) && c(y) { return b'A'; }
    if g(x) && a(y) && t(z) { return b'D'; }
    if g(x) && a(y) && c(z) { return b'D'; }
    if g(x) && a(y) && a(z) { return b'E'; }
    if g(x) && a(y) && g(z) { return b'E'; }
    if g(x) && g(y) { return b'G'; }
    b'X'
}

impl CodonTables {
    pub fn new(tt: i32) -> Self {
        let mut ct = CodonTables { stop: [false; 64], start: [false; 64], aa: [b'X'; 64], aa_init: [b'X'; 64] };
        for i in 0..64usize {
            let s = [(i & 3) as u8, ((i >> 2) & 3) as u8, ((i >> 4) & 3) as u8];
            ct.stop[i] = is_stop_c(s, tt);
            ct.start[i] = is_start_c(s, tt);
            ct.aa[i] = amino_c(s, tt, false);
            ct.aa_init[i] = amino_c(s, tt, true);
        }
        ct
    }
}

static TABLES: std::sync::OnceLock<Vec<CodonTables>> = std::sync::OnceLock::new();

/// Codon tables for translation table `tt` (1..=25; other values map to table 0 slot).
#[inline]
pub fn tables(tt: i32) -> &'static CodonTables {
    let v = TABLES.get_or_init(|| (0..=25).map(CodonTables::new).collect());
    let i = if (0..=25).contains(&tt) { tt as usize } else { 0 };
    &v[i]
}

#[inline(always)]
pub fn codon(seq: &[u8], n: usize) -> usize {
    cdx(seq[n], seq[n + 1], seq[n + 2])
}

#[inline(always)]
pub fn is_gc(seq: &[u8], n: usize) -> i32 {
    let c = seq[n];
    (c == G || c == C) as i32
}

/// mer_ndx: little-endian base-4 index of `len` bases starting at `pos`.
#[inline(always)]
pub fn mer_ndx(len: usize, seq: &[u8], pos: usize) -> usize {
    let mut ndx = 0usize;
    for i in 0..len {
        ndx |= (seq[pos + i] as usize) << (2 * i);
    }
    ndx
}

#[inline(always)]
pub fn mer6(seq: &[u8], pos: usize) -> usize {
    let s = &seq[pos..pos + 6];
    (s[0] as usize)
        | ((s[1] as usize) << 2)
        | ((s[2] as usize) << 4)
        | ((s[3] as usize) << 6)
        | ((s[4] as usize) << 8)
        | ((s[5] as usize) << 10)
}

pub fn mer_text(len: i32, ndx: i32) -> String {
    let letters = [b'A', b'G', b'C', b'T'];
    if len == 0 {
        return "None".to_string();
    }
    let mut s = String::with_capacity(len as usize);
    for i in 0..len {
        let val = ((ndx & (1 << (2 * i))) + (ndx & (1 << (2 * i + 1)))) >> (i * 2);
        s.push(letters[val as usize] as char);
    }
    s
}

/// An encoded sequence: forward codes, reverse-complement codes, unknown mask.
pub struct EncSeq {
    pub slen: usize,
    pub seq: Vec<u8>,
    pub rseq: Vec<u8>,
    pub useq: Vec<u8>,
}

impl EncSeq {
    /// Build from forward codes + unknown flags (each with len slen); adds padding
    /// and computes the reverse complement exactly as rcom_seq does.
    pub fn new(mut seq: Vec<u8>, mut useq: Vec<u8>) -> Self {
        let slen = seq.len();
        let mut rseq = vec![0u8; slen + PAD];
        for i in 0..slen {
            let q = slen - 1 - i;
            rseq[q] = if useq[i] != 0 { seq[i] } else { 3 - seq[i] };
        }
        seq.resize(slen + PAD, 0);
        useq.resize(slen + PAD, 0);
        EncSeq { slen, seq, rseq, useq }
    }
}

/// fgets/gzgets emulation over an in-memory buffer: yields chunks of at most
/// MAX_LINE-1 bytes, ending after a newline when one is found.
pub struct LineReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> LineReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        LineReader { data, pos: 0 }
    }
    pub fn rewind(&mut self) {
        self.pos = 0;
    }
    pub fn position(&self) -> usize {
        self.pos
    }
    #[inline]
    pub fn gets(&mut self) -> Option<&'a [u8]> {
        if self.pos >= self.data.len() {
            return None;
        }
        let rest = &self.data[self.pos..];
        let lim = rest.len().min(MAX_LINE - 1);
        let n = match memchr(b'\n', &rest[..lim]) {
            Some(i) => i + 1,
            None => lim,
        };
        self.pos += n;
        Some(&rest[..n])
    }
}

#[inline]
fn memchr(c: u8, s: &[u8]) -> Option<usize> {
    if s.is_empty() {
        return None;
    }
    // glibc's vectorized memchr
    let p = unsafe { libc::memchr(s.as_ptr() as *const libc::c_void, c as i32, s.len()) };
    if p.is_null() {
        None
    } else {
        Some(p as usize - s.as_ptr() as usize)
    }
}

/// C strlen semantics on a chunk (stops at the first NUL byte).
#[inline]
pub fn cstr(chunk: &[u8]) -> &[u8] {
    match memchr(0, chunk) {
        Some(i) => &chunk[..i],
        None => chunk,
    }
}

/// Byte classes for sequence lines: 0..=3 base codes, 4 other letter in
/// 'A'..='z' (stored as C, flagged unknown), 5 skipped, 6 'E' (the line may
/// be a GenBank "Expand ... gap" line: take the literal path).
const fn seq_lut() -> [u8; 256] {
    let mut t = [5u8; 256];
    let mut c = b'A';
    while c <= b'z' {
        t[c as usize] = 4;
        c += 1;
    }
    t[b'A' as usize] = A;
    t[b'a' as usize] = A;
    t[b'G' as usize] = G;
    t[b'g' as usize] = G;
    t[b'C' as usize] = C;
    t[b'c' as usize] = C;
    t[b'T' as usize] = T;
    t[b't' as usize] = T;
    t[b'E' as usize] = 6;
    t
}
static SEQ_LUT: [u8; 256] = seq_lut();

fn find_sub(h: &[u8], n: &[u8]) -> Option<usize> {
    if n.len() > h.len() {
        return None;
    }
    (0..=h.len() - n.len()).find(|&i| &h[i..i + n.len()] == n)
}

/// sscanf("%u") on the bytes after "gap"+4. Returns 0 on failure (gapsize stays 0
/// in upstream when sscanf fails; it was initialised to 0 and kept across lines).
fn scan_u(s: &[u8], prev: u32) -> u32 {
    let mut i = 0;
    while i < s.len() && (s[i] == b' ' || s[i] == b'\t' || s[i] == b'\n' || s[i] == b'\r' || s[i] == 0x0b || s[i] == 0x0c) {
        i += 1;
    }
    let mut neg = false;
    if i < s.len() && (s[i] == b'+' || s[i] == b'-') {
        neg = s[i] == b'-';
        i += 1;
    }
    let st = i;
    let mut v: u64 = 0;
    while i < s.len() && s[i].is_ascii_digit() {
        v = v.wrapping_mul(10).wrapping_add((s[i] - b'0') as u64);
        i += 1;
    }
    if i == st {
        return prev;
    }
    let v = v as u32;
    if neg { v.wrapping_neg() } else { v }
}

/// Process the bytes of one sequence chunk into the accumulating buffers.
struct SeqAcc {
    seq: Vec<u8>,
    useq: Vec<u8>,
    gc_cont: i64,
    mask_beg: i32,
}

impl SeqAcc {
    fn new() -> Self {
        SeqAcc { seq: Vec::new(), useq: Vec::new(), gc_cont: 0, mask_beg: -1 }
    }
    #[inline]
    fn len(&self) -> i32 {
        self.seq.len() as i32
    }
    fn feed(&mut self, line: &[u8], do_mask: bool, masks: &mut Vec<Mask>, exit_code: i32) -> Result<(), i32> {
        for &ch in line {
            if !(b'A'..=b'z').contains(&ch) {
                continue;
            }
            let is_n = ch == b'N' || ch == b'n';
            if do_mask && self.mask_beg != -1 && !is_n {
                if self.len() - self.mask_beg >= MASK_SIZE {
                    if masks.len() == MAX_MASKS {
                        eprint!("Error: saw too many regions of 'N''s in the ");
                        eprint!("sequence.\n");
                        return Err(exit_code);
                    }
                    masks.push(Mask { begin: self.mask_beg, end: self.len() - 1 });
                }
                self.mask_beg = -1;
            }
            if do_mask && self.mask_beg == -1 && is_n {
                self.mask_beg = self.len();
            }
            let (code, unk) = match ch {
                b'g' | b'G' => {
                    self.gc_cont += 1;
                    (G, 0u8)
                }
                b't' | b'T' => (T, 0),
                b'c' | b'C' => {
                    self.gc_cont += 1;
                    (C, 0)
                }
                b'a' | b'A' => (A, 0),
                _ => (C, 1),
            };
            self.seq.push(code);
            self.useq.push(unk);
        }
        Ok(())
    }
    /// Fast path of feed for unmasked input; returns false (having appended
    /// nothing) when the line needs the literal path.
    #[inline]
    fn feed_fast(&mut self, line: &[u8]) -> bool {
        let n0 = self.seq.len();
        self.seq.resize(n0 + line.len(), 0);
        self.useq.resize(n0 + line.len(), 0);
        let (sq, uq) = (&mut self.seq[n0..], &mut self.useq[n0..]);
        let mut gc = 0i64;
        let mut k = 0usize;
        for &ch in line {
            let v = SEQ_LUT[ch as usize];
            if v <= 4 {
                gc += (v == G || v == C) as i64;
                sq[k] = if v == 4 { C } else { v };
                uq[k] = (v == 4) as u8;
                k += 1;
            } else if v == 6 {
                self.seq.truncate(n0);
                self.useq.truncate(n0);
                return false;
            }
        }
        self.seq.truncate(n0 + k);
        self.useq.truncate(n0 + k);
        self.gc_cont += gc;
        true
    }

    fn push_spacer(&mut self) {
        for i in 0..12 {
            let code = if i % 4 == 0 || i % 4 == 1 { T } else { A };
            self.seq.push(code);
            self.useq.push(0);
        }
    }
}

fn expand_gap(line: &[u8], gapsize: &mut u32, exit_code: i32) -> Result<Option<Vec<u8>>, i32> {
    if find_sub(line, b"Expand").is_some() {
        if let Some(gp) = find_sub(line, b"gap") {
            let after = if gp + 4 <= line.len() { &line[gp + 4..] } else { &line[line.len()..] };
            *gapsize = scan_u(after, *gapsize);
            if *gapsize < 1 || *gapsize as usize > MAX_LINE {
                eprint!("Error: gap size in gbk file can't exceed line");
                eprint!(" size.\n");
                return Err(exit_code);
            }
            return Ok(Some(vec![b'n'; *gapsize as usize]));
        }
    }
    Ok(None)
}

/// Exit immediately (training input: nothing has been written yet).
fn or_exit<T>(r: Result<T, i32>) -> T {
    match r {
        Ok(v) => v,
        Err(code) => std::process::exit(code),
    }
}

/// Port of read_seq_training: concatenates all sequences with TTAATTAATTAA spacers.
pub struct TrainingSeq {
    pub enc: EncSeq,
    pub gc: f64,
    pub masks: Vec<Mask>,
}

pub fn read_seq_training(rd: &mut LineReader, do_mask: bool) -> TrainingSeq {
    let mut acc = SeqAcc::new();
    let mut masks = Vec::new();
    let mut hdr = 0;
    let mut fhdr = 0;
    let mut wrn = 0;
    let mut gapsize: u32 = 0;
    while let Some(raw) = rd.gets() {
        let line = cstr(raw);
        if hdr == 0 && line.last() != Some(&b'\n') && wrn == 0 {
            wrn = 1;
            eprint!("\n\nWarning: saw non-sequence line longer than ");
            eprint!("{} chars, sequence might not be read ", MAX_LINE);
            eprint!("correctly.\n\n");
        }
        let l0 = line.first().copied().unwrap_or(0);
        let l1 = line.get(1).copied().unwrap_or(0);
        if l0 == b'>' || (l0 == b'S' && l1 == b'Q') || (line.len() > 6 && line.starts_with(b"ORIGIN")) {
            hdr = 1;
            if fhdr > 0 {
                acc.push_spacer();
            }
            fhdr += 1;
        } else if hdr == 1 && (l0 == b'/' && l1 == b'/') {
            hdr = 0;
        } else if hdr == 1 && !(!do_mask && acc.feed_fast(line)) {
            match or_exit(expand_gap(line, &mut gapsize, 51)) {
                Some(g) => or_exit(acc.feed(&g, do_mask, &mut masks, 52)),
                None => or_exit(acc.feed(line, do_mask, &mut masks, 52)),
            }
        }
        if acc.seq.len() + MAX_LINE >= MAX_SEQ {
            eprint!("\n\nWarning:  Sequence is long (max {} for training).\n", MAX_SEQ);
            eprint!("Training on the first {} bases.\n\n", MAX_SEQ);
            break;
        }
    }
    if fhdr > 1 {
        acc.push_spacer();
    }
    let len = acc.seq.len();
    let gc = (acc.gc_cont as f64) / (len as f64);
    TrainingSeq { enc: EncSeq::new(acc.seq, acc.useq), gc, masks }
}

/// One record as returned by next_seq_multi.
pub struct Record {
    pub num: i32,
    pub header: Vec<u8>,
    pub seq: Vec<u8>,
    pub useq: Vec<u8>,
    pub gc: f64,
    pub masks: Vec<Mask>,
}

/// Stateful port of the next_seq_multi loop in main().
pub struct MultiReader<'a> {
    rd: LineReader<'a>,
    num_seq: i32,
    cur_header: Vec<u8>,
    do_mask: bool,
    done: bool,
    /// upstream exit code of a fatal input error hit while reading; the
    /// caller finishes the sequences read so far, then exits with it.
    pub fatal: Option<i32>,
}

impl<'a> MultiReader<'a> {
    pub fn new(rd: LineReader<'a>, do_mask: bool) -> Self {
        MultiReader {
            rd,
            num_seq: 0,
            cur_header: b"Prodigal_Seq_1".to_vec(),
            do_mask,
            done: false,
            fatal: None,
        }
    }

    fn fail(&mut self, code: i32) -> Option<Record> {
        self.done = true;
        self.fatal = Some(code);
        None
    }

    pub fn num_seq(&self) -> i32 {
        self.num_seq
    }

    /// Returns the next record, or None when upstream's loop would terminate.
    pub fn next_record(&mut self) -> Option<Record> {
        if self.done {
            return None;
        }
        let mut new_hdr = format!("Prodigal_Seq_{}", self.num_seq + 2).into_bytes();
        let mut acc = SeqAcc::new();
        let mut masks = Vec::new();
        let mut reading_seq = if self.num_seq > 0 { 1 } else { 0 };
        let mut genbank_end = 0;
        let mut wrn = 0;
        let mut gapsize: u32 = 0;
        let mut cur_hdr = std::mem::take(&mut self.cur_header);
        while let Some(raw) = self.rd.gets() {
            let line = cstr(raw);
            if reading_seq == 0 && line.last() != Some(&b'\n') && wrn == 0 {
                wrn = 1;
                eprint!("\n\nWarning: saw non-sequence line longer than ");
                eprint!("{} chars, sequence might not be read ", MAX_LINE);
                eprint!("correctly.\n\n");
            }
            let l0 = line.first().copied().unwrap_or(0);
            let l1 = line.get(1).copied().unwrap_or(0);
            if line.len() > 10 && line.starts_with(b"DEFINITION") {
                let mut h = if line.len() >= 12 { line[12..].to_vec() } else { Vec::new() };
                h.pop();
                if genbank_end == 0 {
                    cur_hdr = h;
                } else {
                    new_hdr = h;
                }
            }
            if l0 == b'>' || (l0 == b'S' && l1 == b'Q') || (line.len() > 6 && line.starts_with(b"ORIGIN")) {
                if reading_seq == 1 || genbank_end == 1 || self.num_seq > 0 {
                    if l0 == b'>' {
                        let mut h = line[1..].to_vec();
                        h.pop();
                        new_hdr = h;
                    }
                    break;
                }
                if l0 == b'>' {
                    let mut h = line[1..].to_vec();
                    h.pop();
                    cur_hdr = h;
                }
                reading_seq = 1;
            } else if reading_seq == 1 && (l0 == b'/' && l1 == b'/') {
                reading_seq = 0;
                genbank_end = 1;
            } else if reading_seq == 1 {
                if !self.do_mask && acc.feed_fast(line) {
                    // no 'E' in the line, so no "Expand" gap: plain bases
                } else {
                let r = match expand_gap(line, &mut gapsize, 54) {
                    Ok(Some(g)) => acc.feed(&g, self.do_mask, &mut masks, 55),
                    Ok(None) => acc.feed(line, self.do_mask, &mut masks, 55),
                    Err(c) => Err(c),
                };
                if let Err(c) = r {
                    return self.fail(c);
                }
                }
            }
            if acc.seq.len() + MAX_LINE >= MAX_SEQ {
                eprint!("Sequence too long (max {} permitted).\n", MAX_SEQ);
                return self.fail(56);
            }
        }
        if acc.seq.is_empty() {
            self.done = true;
            self.cur_header = cur_hdr;
            return None;
        }
        let len = acc.seq.len();
        let gc = (acc.gc_cont as f64) / (len as f64);
        self.num_seq += 1;
        let rec = Record { num: self.num_seq, header: cur_hdr, seq: acc.seq, useq: acc.useq, gc, masks };
        // main(): strcpy(cur_header, new_header)
        self.cur_header = new_hdr;
        Some(rec)
    }
}

/// calc_short_header: first whitespace-delimited word, or Prodigal_Seq_N if empty.
pub fn short_header(header: &[u8], sctr: i32) -> Vec<u8> {
    for (i, &b) in header.iter().enumerate() {
        if b == b' ' || b == b'\t' || b == b'\r' || b == b'\n' {
            if i == 0 {
                return format!("Prodigal_Seq_{}", sctr).into_bytes();
            }
            return header[..i].to_vec();
        }
    }
    if header.is_empty() {
        return format!("Prodigal_Seq_{}", sctr).into_bytes();
    }
    header.to_vec()
}

#[inline(always)]
pub fn imin(x: i32, y: i32) -> i32 {
    if x < y { x } else { y }
}

/// shine_dalgarno_exact port. `seq` positions >= 0 only are read.
pub fn shine_dalgarno_exact(seq: &[u8], pos: i32, start: i32, rwt: &[f64; 28]) -> i32 {
    let limit = imin(6, start - 4 - pos);
    let mut matchv = [-10.0f64; 6];
    let mut i = 0;
    while i < limit {
        if pos + i >= 0 {
            let b = seq[(pos + i) as usize];
            if i % 3 == 0 && b == A {
                matchv[i as usize] = 2.0;
            } else if i % 3 != 0 && b == G {
                matchv[i as usize] = 3.0;
            }
        }
        i += 1;
    }
    let mut max_val: i32 = 0;
    let mut cur_val: i32 = 0;
    let mut i = limit;
    while i >= 3 {
        for j in 0..=(limit - i) {
            let mut cur_ctr = -2.0f64;
            let mut mism = 0;
            for k in j..j + i {
                cur_ctr += matchv[k as usize];
                if matchv[k as usize] < 0.0 {
                    mism += 1;
                }
            }
            if mism > 0 {
                continue;
            }
            let rdis = start - (pos + j + i);
            let dis_flag: f64 = if rdis < 5 && i < 5 {
                2.0
            } else if rdis < 5 && i >= 5 {
                1.0
            } else if rdis > 10 && rdis <= 12 && i < 5 {
                1.0
            } else if rdis > 10 && rdis <= 12 && i >= 5 {
                2.0
            } else if rdis >= 13 {
                3.0
            } else {
                0.0
            };
            if rdis > 15 || cur_ctr < 6.0 {
                continue;
            }
            cur_val = sd_exact_val(cur_ctr, dis_flag, cur_val);
            if rwt[cur_val as usize] < rwt[max_val as usize] {
                continue;
            }
            if rwt[cur_val as usize] == rwt[max_val as usize] && cur_val < max_val {
                continue;
            }
            max_val = cur_val;
        }
        i -= 1;
    }
    max_val
}

#[inline(always)]
fn sd_exact_val(cur_ctr: f64, dis_flag: f64, prev: i32) -> i32 {
    if cur_ctr < 6.0 { 0 }
    else if cur_ctr == 6.0 && dis_flag == 2.0 { 1 }
    else if cur_ctr == 6.0 && dis_flag == 3.0 { 2 }
    else if cur_ctr == 8.0 && dis_flag == 3.0 { 3 }
    else if cur_ctr == 9.0 && dis_flag == 3.0 { 3 }
    else if cur_ctr == 6.0 && dis_flag == 1.0 { 6 }
    else if cur_ctr == 11.0 && dis_flag == 3.0 { 10 }
    else if cur_ctr == 12.0 && dis_flag == 3.0 { 10 }
    else if cur_ctr == 14.0 && dis_flag == 3.0 { 10 }
    else if cur_ctr == 8.0 && dis_flag == 2.0 { 11 }
    else if cur_ctr == 9.0 && dis_flag == 2.0 { 11 }
    else if cur_ctr == 8.0 && dis_flag == 1.0 { 12 }
    else if cur_ctr == 9.0 && dis_flag == 1.0 { 12 }
    else if cur_ctr == 6.0 && dis_flag == 0.0 { 13 }
    else if cur_ctr == 8.0 && dis_flag == 0.0 { 15 }
    else if cur_ctr == 9.0 && dis_flag == 0.0 { 16 }
    else if cur_ctr == 11.0 && dis_flag == 2.0 { 20 }
    else if cur_ctr == 11.0 && dis_flag == 1.0 { 21 }
    else if cur_ctr == 11.0 && dis_flag == 0.0 { 22 }
    else if cur_ctr == 12.0 && dis_flag == 2.0 { 20 }
    else if cur_ctr == 12.0 && dis_flag == 1.0 { 23 }
    else if cur_ctr == 12.0 && dis_flag == 0.0 { 24 }
    else if cur_ctr == 14.0 && dis_flag == 2.0 { 25 }
    else if cur_ctr == 14.0 && dis_flag == 1.0 { 26 }
    else if cur_ctr == 14.0 && dis_flag == 0.0 { 27 }
    else { prev }
}

/// shine_dalgarno_mm port.
pub fn shine_dalgarno_mm(seq: &[u8], pos: i32, start: i32, rwt: &[f64; 28]) -> i32 {
    let limit = imin(6, start - 4 - pos);
    let mut matchv = [-10.0f64; 6];
    let mut i = 0;
    while i < limit {
        if pos + i >= 0 {
            let b = seq[(pos + i) as usize];
            if i % 3 == 0 {
                matchv[i as usize] = if b == A { 2.0 } else { -3.0 };
            } else {
                matchv[i as usize] = if b == G { 3.0 } else { -2.0 };
            }
        }
        i += 1;
    }
    let mut max_val: i32 = 0;
    let mut cur_val: i32 = 0;
    let mut i = limit;
    while i >= 5 {
        for j in 0..=(limit - i) {
            let mut cur_ctr = -2.0f64;
            let mut mism = 0;
            for k in j..j + i {
                cur_ctr += matchv[k as usize];
                if matchv[k as usize] < 0.0 {
                    mism += 1;
                }
                if matchv[k as usize] < 0.0 && (k <= j + 1 || k >= j + i - 2) {
                    cur_ctr -= 10.0;
                }
            }
            if mism != 1 {
                continue;
            }
            let rdis = start - (pos + j + i);
            let dis_flag: f64 = if rdis < 5 {
                1.0
            } else if rdis > 10 && rdis <= 12 {
                2.0
            } else if rdis >= 13 {
                3.0
            } else {
                0.0
            };
            if rdis > 15 || cur_ctr < 6.0 {
                continue;
            }
            cur_val = if cur_ctr < 6.0 { 0 }
            else if cur_ctr == 6.0 && dis_flag == 3.0 { 2 }
            else if cur_ctr == 7.0 && dis_flag == 3.0 { 2 }
            else if cur_ctr == 9.0 && dis_flag == 3.0 { 3 }
            else if cur_ctr == 6.0 && dis_flag == 2.0 { 4 }
            else if cur_ctr == 6.0 && dis_flag == 1.0 { 5 }
            else if cur_ctr == 6.0 && dis_flag == 0.0 { 9 }
            else if cur_ctr == 7.0 && dis_flag == 2.0 { 7 }
            else if cur_ctr == 7.0 && dis_flag == 1.0 { 8 }
            else if cur_ctr == 7.0 && dis_flag == 0.0 { 14 }
            else if cur_ctr == 9.0 && dis_flag == 2.0 { 17 }
            else if cur_ctr == 9.0 && dis_flag == 1.0 { 18 }
            else if cur_ctr == 9.0 && dis_flag == 0.0 { 19 }
            else { cur_val };
            if rwt[cur_val as usize] < rwt[max_val as usize] {
                continue;
            }
            if rwt[cur_val as usize] == rwt[max_val as usize] && cur_val < max_val {
                continue;
            }
            max_val = cur_val;
        }
        i -= 1;
    }
    max_val
}

/// max_fr: 3-way argmax with upstream's tie rules.
#[inline(always)]
pub fn max_fr(n1: i32, n2: i32, n3: i32) -> i32 {
    if n1 > n2 {
        if n1 > n3 { 0 } else { 2 }
    } else if n2 > n3 {
        1
    } else {
        2
    }
}

/// calc_most_gc_frame port: single sliding window per reading frame (exact match, 1/4 memory).
pub fn calc_most_gc_frame(seq: &[u8], slen: usize) -> Vec<i32> {
    let mut gp = vec![-1i32; slen];
    let half = (WINDOW / 2) as usize; // 60 (multiple of 3)
    let mut i = 0usize;
    if slen < 3 {
        return gp;
    }
    // Initial window sums for i = 0, 1, 2: indices [0, half) in each frame.
    let mut sum = [0i32; 3];
    let end0 = half.min(slen);
    for (j, &b) in seq[..end0].iter().enumerate() {
        sum[j % 3] += (b == G || b == C) as i32;
    }
    while i + 2 < slen {
        let win = max_fr(sum[0], sum[1], sum[2]);
        gp[i] = win;
        gp[i + 1] = win;
        gp[i + 2] = win;
        let next = i + 3;
        if next + 2 >= slen {
            break;
        }
        // Advance each frame's open interval (f - half, f + half) by +3.
        for (f, sf) in sum.iter_mut().enumerate() {
            let add_idx = i + half + f;
            if add_idx < slen {
                *sf += is_gc(seq, add_idx);
            }
            let sub_pos = next + f;
            if sub_pos >= half {
                *sf -= is_gc(seq, sub_pos - half);
            }
        }
        i = next;
    }
    gp
}

/// calc_mer_bg port for len=6 (both strands).
pub fn calc_mer_bg6(seq: &[u8], rseq: &[u8], slen: usize, bg: &mut [f64; 4096]) {
    let mut counts = [0i32; 4096];
    let mut glob: i32 = 0;
    if slen >= 6 {
        let mut hf = mer6(seq, 0);
        let mut hr = mer6(rseq, 0);
        counts[hf] += 1;
        counts[hr] += 1;
        glob += 2;
        for i in 1..(slen - 5) {
            hf = (hf >> 2) | ((seq[i + 5] as usize) << 10);
            hr = (hr >> 2) | ((rseq[i + 5] as usize) << 10);
            counts[hf] += 1;
            counts[hr] += 1;
            glob += 2;
        }
    }
    let g = glob as f64;
    for i in 0..4096 {
        bg[i] = (counts[i] as f64) / g;
    }
}

/// Model-independent candidate set of shine_dalgarno_exact: bit v is set when
/// upstream would offer cur_val == v to its weight-based argmax. The weighted
/// result is then `rbs_pick(mask, rank)` for any weight vector.
pub fn shine_dalgarno_exact_mask(seq: &[u8], pos: i32, start: i32) -> u32 {
    let limit = imin(6, start - 4 - pos);
    let mut matchv = [-10.0f64; 6];
    let mut i = 0;
    while i < limit {
        if pos + i >= 0 {
            let b = seq[(pos + i) as usize];
            if i % 3 == 0 && b == A {
                matchv[i as usize] = 2.0;
            } else if i % 3 != 0 && b == G {
                matchv[i as usize] = 3.0;
            }
        }
        i += 1;
    }
    let mut mask = 0u32;
    let mut cur_val: i32 = 0;
    let mut i = limit;
    while i >= 3 {
        for j in 0..=(limit - i) {
            let mut cur_ctr = -2.0f64;
            let mut mism = 0;
            for k in j..j + i {
                cur_ctr += matchv[k as usize];
                if matchv[k as usize] < 0.0 {
                    mism += 1;
                }
            }
            if mism > 0 {
                continue;
            }
            let rdis = start - (pos + j + i);
            let dis_flag: f64 = if rdis < 5 && i < 5 {
                2.0
            } else if rdis < 5 && i >= 5 {
                1.0
            } else if rdis > 10 && rdis <= 12 && i < 5 {
                1.0
            } else if rdis > 10 && rdis <= 12 && i >= 5 {
                2.0
            } else if rdis >= 13 {
                3.0
            } else {
                0.0
            };
            if rdis > 15 || cur_ctr < 6.0 {
                continue;
            }
            cur_val = sd_exact_val(cur_ctr, dis_flag, cur_val);
            mask |= 1 << cur_val;
        }
        i -= 1;
    }
    mask
}

/// Model-independent candidate set of shine_dalgarno_mm (see above).
pub fn shine_dalgarno_mm_mask(seq: &[u8], pos: i32, start: i32) -> u32 {
    let limit = imin(6, start - 4 - pos);
    let mut matchv = [-10.0f64; 6];
    let mut i = 0;
    while i < limit {
        if pos + i >= 0 {
            let b = seq[(pos + i) as usize];
            if i % 3 == 0 {
                matchv[i as usize] = if b == A { 2.0 } else { -3.0 };
            } else {
                matchv[i as usize] = if b == G { 3.0 } else { -2.0 };
            }
        }
        i += 1;
    }
    let mut mask = 0u32;
    let mut cur_val: i32 = 0;
    let mut i = limit;
    while i >= 5 {
        for j in 0..=(limit - i) {
            let mut cur_ctr = -2.0f64;
            let mut mism = 0;
            for k in j..j + i {
                cur_ctr += matchv[k as usize];
                if matchv[k as usize] < 0.0 {
                    mism += 1;
                }
                if matchv[k as usize] < 0.0 && (k <= j + 1 || k >= j + i - 2) {
                    cur_ctr -= 10.0;
                }
            }
            if mism != 1 {
                continue;
            }
            let rdis = start - (pos + j + i);
            let dis_flag: f64 = if rdis < 5 {
                1.0
            } else if rdis > 10 && rdis <= 12 {
                2.0
            } else if rdis >= 13 {
                3.0
            } else {
                0.0
            };
            if rdis > 15 || cur_ctr < 6.0 {
                continue;
            }
            cur_val = if cur_ctr < 6.0 { 0 }
            else if cur_ctr == 6.0 && dis_flag == 3.0 { 2 }
            else if cur_ctr == 7.0 && dis_flag == 3.0 { 2 }
            else if cur_ctr == 9.0 && dis_flag == 3.0 { 3 }
            else if cur_ctr == 6.0 && dis_flag == 2.0 { 4 }
            else if cur_ctr == 6.0 && dis_flag == 1.0 { 5 }
            else if cur_ctr == 6.0 && dis_flag == 0.0 { 9 }
            else if cur_ctr == 7.0 && dis_flag == 2.0 { 7 }
            else if cur_ctr == 7.0 && dis_flag == 1.0 { 8 }
            else if cur_ctr == 7.0 && dis_flag == 0.0 { 14 }
            else if cur_ctr == 9.0 && dis_flag == 2.0 { 17 }
            else if cur_ctr == 9.0 && dis_flag == 1.0 { 18 }
            else if cur_ctr == 9.0 && dis_flag == 0.0 { 19 }
            else { cur_val };
            mask |= 1 << cur_val;
        }
        i -= 1;
    }
    mask
}

/// Lexicographic (weight, index) rank of each RBS motif index for a model:
/// upstream's argmax keeps the larger index on equal weights.
pub fn rbs_rank(rwt: &[f64; 28]) -> [u8; 28] {
    let mut idx: Vec<usize> = (0..28).collect();
    idx.sort_by(|&a, &b| {
        if rwt[a] < rwt[b] {
            std::cmp::Ordering::Less
        } else if rwt[a] > rwt[b] {
            std::cmp::Ordering::Greater
        } else {
            a.cmp(&b)
        }
    });
    let mut r = [0u8; 28];
    for (k, &v) in idx.iter().enumerate() {
        r[v] = k as u8;
    }
    r
}

/// Weighted pick from a candidate mask (0 is always a candidate).
#[inline(always)]
pub fn rbs_pick(mut mask: u32, rank: &[u8; 28]) -> i32 {
    let mut best = 0usize;
    let mut br = rank[0];
    mask &= !1;
    while mask != 0 {
        let v = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        if rank[v] > br {
            br = rank[v];
            best = v;
        }
    }
    best as i32
}
