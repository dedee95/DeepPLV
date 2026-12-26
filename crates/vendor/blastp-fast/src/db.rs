//! NCBI BLAST protein databases (format v4 and v5 `.pin/.psq/.phr`, `.pal` alias files) read
//! through `mmap`, plus the in-memory `-subject` FASTA set. Both implement [`SubjectSource`].

mod alias;
mod asn;
mod mmap;
pub mod seqid;

use std::path::Path;

use crate::types::Query;
use alias::Walk;
use mmap::Mmap;
pub use seqid::{best_by_text_score, find_gi, ObjectId, PatentSeqId, PdbSeqId, SeqId, TextKind, TextseqId};

/// One `Blast-def-line` of a database entry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BlastDefLine {
    pub title: Option<String>,
    pub seqids: Vec<SeqId>,
    pub taxid: Option<i64>,
    pub memberships: Option<Vec<i64>>,
    pub links: Option<Vec<i64>>,
    pub other_info: Option<Vec<i64>>,
}

/// What the formatters know about a subject sequence (the CBioseq that SeqDB or the FASTA
/// reader would build).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Defline {
    /// Bioseq Seq-ids: the first Blast-def-line's ids, or the generated `Subject_N` local id.
    pub ids: Vec<SeqId>,
    /// Bioseq title (s_GetBioseqTitle for databases, the FASTA title for `-subject`).
    pub title: String,
    /// The Blast-def-line-set (None for `-subject` sequences).
    pub set: Option<Vec<BlastDefLine>>,
}

/// Header information printed by the report formatters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DbReportInfo {
    Database { name: String, title: String, date: String, num_seqs: i64, total_length: i64 },
    Subjects { input: String, num_seqs: i64, total_length: i64 },
}

/// A searchable set of subject sequences.
pub trait SubjectSource {
    fn num_seqs(&self) -> usize;
    /// Total residues as reported by blastp (database `.pin` volume length, alias LENGTH).
    fn total_length(&self) -> i64;
    fn max_seq_len(&self) -> usize;
    /// BlastSeqSrcGetMinSeqLen: never below BLAST_SEQSRC_MINLENGTH (10).
    fn min_seq_len(&self) -> usize;
    /// NCBIstdaa residues, no sentinels.
    fn seq(&self, oid: u32) -> &[u8];
    fn seq_len(&self, oid: u32) -> usize;
    fn defline(&self, oid: u32) -> Result<Defline, String>;
    fn report_info(&self) -> DbReportInfo;
}

/// BLAST_SEQSRC_MINLENGTH (blast_seqsrc.h).
pub const BLAST_SEQSRC_MINLENGTH: usize = 10;

/// One database volume (`.pin/.psq/.phr`).
pub struct Volume {
    pub base: String,
    pub version: u32,
    pub title: String,
    pub date: String,
    pub num_oids: u32,
    pub vol_len: u64,
    pub max_len: u32,
    pin: Mmap,
    psq: Mmap,
    phr: Mmap,
    hdr_arr: usize,
    seq_arr: usize,
}

fn be32(d: &[u8], at: usize) -> Result<u32, String> {
    d.get(at..at + 4)
        .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
        .ok_or_else(|| "index file truncated".to_string())
}

fn pin_string(d: &[u8], at: &mut usize) -> Result<String, String> {
    let n = be32(d, *at)? as usize;
    let s = d.get(*at + 4..*at + 4 + n).ok_or("index file truncated (string)")?;
    *at += 4 + n;
    let end = s.iter().rposition(|&c| c != 0).map(|p| p + 1).unwrap_or(0);
    String::from_utf8(s[..end].to_vec()).map_err(|_| "index file string is not UTF-8".to_string())
}

impl Volume {
    /// Port of CSeqDBIdxFile::CSeqDBIdxFile (protein, format 4 or 5) plus consistency checks.
    pub fn open(base: &str) -> Result<Volume, String> {
        let pin = Mmap::open(Path::new(&format!("{}.pin", base)))?;
        let d = pin.as_slice();
        let version = be32(d, 0)?;
        if version != 4 && version != 5 {
            return Err(format!("{}.pin: Not a valid version 4 or 5 database.", base));
        }
        if be32(d, 4)? != 1 {
            return Err(format!("{}.pin: requested sequence type does not match DB (not protein).", base));
        }
        let mut at = 8;
        if version == 5 {
            be32(d, at)?;
            at += 4;
        }
        let title = pin_string(d, &mut at)?;
        if version == 5 {
            pin_string(d, &mut at)?;
        }
        let date = pin_string(d, &mut at)?;
        let num_oids = be32(d, at)?;
        let lb = d.get(at + 4..at + 12).ok_or("index file truncated")?;
        let vol_len = u64::from_le_bytes([lb[0], lb[1], lb[2], lb[3], lb[4], lb[5], lb[6], lb[7]]);
        let max_len = be32(d, at + 12)?;
        let hdr_arr = at + 16;
        let region = 4 * (num_oids as usize + 1);
        let seq_arr = hdr_arr + region;
        if seq_arr + region > d.len() {
            return Err(format!("{}.pin: offset arrays overrun the file", base));
        }
        let psq = Mmap::open(Path::new(&format!("{}.psq", base)))?;
        let phr = Mmap::open(Path::new(&format!("{}.phr", base)))?;
        let v = Volume { base: base.to_string(), version, title, date, num_oids, vol_len, max_len, pin, psq, phr, hdr_arr, seq_arr };
        v.validate()?;
        Ok(v)
    }

    fn validate(&self) -> Result<(), String> {
        let d = self.pin.as_slice();
        let q = self.psq.as_slice();
        let n = self.num_oids as usize;
        let mut prev_s = be32(d, self.seq_arr)? as usize;
        let mut prev_h = be32(d, self.hdr_arr)? as usize;
        if n > 0 && (prev_s == 0 || q.get(prev_s - 1) != Some(&0)) {
            return Err(format!("{}.psq: missing leading sentinel", self.base));
        }
        let mut total: u64 = 0;
        for i in 1..=n {
            let s = be32(d, self.seq_arr + 4 * i)? as usize;
            let h = be32(d, self.hdr_arr + 4 * i)? as usize;
            if s <= prev_s || s > q.len() || q[s - 1] != 0 {
                return Err(format!("{}.psq: bad sequence offset for oid {}", self.base, i - 1));
            }
            if h < prev_h || h > self.phr.as_slice().len() {
                return Err(format!("{}.phr: bad header offset for oid {}", self.base, i - 1));
            }
            total += (s - prev_s - 1) as u64;
            prev_s = s;
            prev_h = h;
        }
        if total != self.vol_len {
            return Err(format!("{}: residue count {} != index volume length {}", self.base, total, self.vol_len));
        }
        Ok(())
    }

    #[inline]
    fn off(&self, arr: usize, i: u32) -> usize {
        let d = self.pin.as_slice();
        let p = arr + 4 * i as usize;
        u32::from_be_bytes([d[p], d[p + 1], d[p + 2], d[p + 3]]) as usize
    }

    #[inline]
    pub fn seq(&self, oid: u32) -> &[u8] {
        assert!(oid < self.num_oids, "oid {} out of range for volume {}", oid, self.base);
        let s = self.off(self.seq_arr, oid);
        let e = self.off(self.seq_arr, oid + 1) - 1;
        &self.psq.as_slice()[s..e]
    }

    pub fn header_bytes(&self, oid: u32) -> &[u8] {
        assert!(oid < self.num_oids, "oid {} out of range for volume {}", oid, self.base);
        let s = self.off(self.hdr_arr, oid);
        let e = self.off(self.hdr_arr, oid + 1);
        &self.phr.as_slice()[s..e]
    }
}

/// An opened BLAST protein database (one or more volumes).
pub struct BlastDb {
    name: String,
    vols: Vec<Volume>,
    /// First OID of each volume, plus the total OID count at the end.
    vol_start: Vec<u32>,
    total_length: i64,
    max_seq_len: usize,
    title: String,
    date: String,
}

/// Parse "Mon D, YYYY  H:MM AM" (CTime format "b d, Y  H:m P") into a sortable key.
fn date_key(s: &str) -> Option<(i64, i64, i64, i64, i64)> {
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let t: Vec<&str> = s.split_whitespace().collect();
    if t.len() != 5 {
        return None;
    }
    let mon = MONTHS.iter().position(|m| *m == t[0])? as i64;
    let day: i64 = t[1].strip_suffix(',')?.parse().ok()?;
    let year: i64 = t[2].parse().ok()?;
    let (h, m) = t[3].split_once(':')?;
    let mut h: i64 = h.parse().ok()?;
    let m: i64 = m.parse().ok()?;
    match t[4] {
        "AM" => {
            if h == 12 {
                h = 0
            }
        }
        "PM" => {
            if h != 12 {
                h += 12
            }
        }
        _ => return None,
    }
    Some((year, mon, day, h, m))
}

impl BlastDb {
    /// Open a database the way `blastp -db <name>` does (search path: cwd, then `BLASTDB`).
    pub fn open(name: &str) -> Result<BlastDb, String> {
        let (root, vol_names) = alias::resolve(name)?;
        let mut vols = Vec::with_capacity(vol_names.len());
        for v in &vol_names {
            vols.push(Volume::open(v)?);
        }
        let mut vol_start = Vec::with_capacity(vols.len() + 1);
        let mut acc: u64 = 0;
        for v in &vols {
            vol_start.push(acc as u32);
            acc += v.num_oids as u64;
        }
        if acc > u32::MAX as u64 {
            return Err("database has more than 2^32 sequences".into());
        }
        vol_start.push(acc as u32);
        let find_vol = |n: &str| vols.iter().find(|v| v.base == n);

        let mut title = String::new();
        root.walk("TITLE", &mut |w| match w {
            Walk::Value(v) => join_delim(&mut title, v),
            Walk::Volume(vn) => join_delim(&mut title, &find_vol(vn).expect("volume").title),
        });
        let mut bad = None;
        let mut sum = |key: &str, max: bool, vol_val: &dyn Fn(&Volume) -> u64| -> u64 {
            let mut acc: u64 = 0;
            root.walk(key, &mut |w| {
                let x = match w {
                    Walk::Value(v) => match v.trim().parse::<u64>() {
                        Ok(x) => x,
                        Err(_) => {
                            bad = Some(format!("bad {} value in alias file: {}", key, v));
                            0
                        }
                    },
                    Walk::Volume(vn) => vol_val(find_vol(vn).expect("volume")),
                };
                acc = if max { acc.max(x) } else { acc + x };
            });
            acc
        };
        let total_length = sum("LENGTH", false, &|v| v.vol_len);
        let nseq = sum("NSEQ", false, &|v| v.num_oids as u64);
        let max_len = sum("MAX_SEQ_LENGTH", true, &|v| v.max_len as u64);
        if let Some(e) = bad {
            return Err(e);
        }
        if nseq != acc {
            return Err(format!("alias NSEQ {} differs from the {} sequences in the volumes (filtering is not supported)", nseq, acc));
        }
        let mut date = String::new();
        for v in &vols {
            if date.is_empty() {
                date = v.date.clone();
            } else if v.date != date {
                if let (Some(a), Some(b)) = (date_key(&date), date_key(&v.date)) {
                    if b > a {
                        date = v.date.clone();
                    }
                }
            }
        }
        Ok(BlastDb {
            name: name.to_string(),
            vols,
            vol_start,
            total_length: total_length as i64,
            max_seq_len: max_len as usize,
            title,
            date,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn title(&self) -> &str {
        &self.title
    }
    pub fn date(&self) -> &str {
        &self.date
    }
    pub fn volumes(&self) -> &[Volume] {
        &self.vols
    }

    #[inline]
    fn locate(&self, oid: u32) -> (&Volume, u32) {
        if self.vols.len() == 1 {
            return (&self.vols[0], oid);
        }
        let i = self.vol_start.partition_point(|&s| s <= oid) - 1;
        (&self.vols[i], oid - self.vol_start[i])
    }

    /// Port of CSeqDBVol::x_GetHdrAsn1 (with BL_ORD_ID adjustment by the volume start OID).
    pub fn defline_set(&self, oid: u32) -> Result<Vec<BlastDefLine>, String> {
        let (v, local) = self.locate(oid);
        let mut set = asn::decode_defline_set(v.header_bytes(local))
            .map_err(|e| format!("{} (oid {} of {})", e, oid, self.name))?;
        let start = oid - local;
        if start > 0 {
            for dl in &mut set {
                for id in &mut dl.seqids {
                    if let SeqId::General { db, tag: ObjectId::Id(n) } = id {
                        if db == "BL_ORD_ID" {
                            *n += start as i64;
                        }
                    }
                }
            }
        }
        Ok(set)
    }
}

/// SeqDB_JoinDelim(a, b, "; ").
fn join_delim(a: &mut String, b: &str) {
    if b.is_empty() {
        return;
    }
    if !a.is_empty() {
        a.push_str("; ");
    }
    a.push_str(b);
}

/// Port of s_GetBioseqTitle (seqdbvol.cpp).
pub fn bioseq_title(set: &[BlastDefLine]) -> String {
    let mut title = String::new();
    for (i, dl) in set.iter().enumerate() {
        let mut s = String::new();
        if !title.is_empty() {
            s.push(' ');
        }
        let mut wrote = false;
        if i > 0 {
            for (j, id) in dl.seqids.iter().enumerate() {
                s.push(if j == 0 { '>' } else { '|' });
                s.push_str(&id.as_fasta());
                wrote = true;
            }
        }
        if let Some(t) = &dl.title {
            if wrote {
                s.push(' ');
            }
            s.push_str(t);
        }
        title.push_str(&s);
    }
    title
}

impl SubjectSource for BlastDb {
    fn num_seqs(&self) -> usize {
        *self.vol_start.last().unwrap() as usize
    }
    fn total_length(&self) -> i64 {
        self.total_length
    }
    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
    /// CSeqDBImpl: volumes carry no minimum length, so BLAST_SEQSRC_MINLENGTH.
    fn min_seq_len(&self) -> usize {
        BLAST_SEQSRC_MINLENGTH
    }
    #[inline]
    fn seq(&self, oid: u32) -> &[u8] {
        let (v, l) = self.locate(oid);
        v.seq(l)
    }
    #[inline]
    fn seq_len(&self, oid: u32) -> usize {
        let (v, l) = self.locate(oid);
        v.off(v.seq_arr, l + 1) - v.off(v.seq_arr, l) - 1
    }
    fn defline(&self, oid: u32) -> Result<Defline, String> {
        let set = self.defline_set(oid)?;
        let first = set.first().ok_or_else(|| format!("oid {} has an empty Blast-def-line-set", oid))?;
        Ok(Defline { ids: first.seqids.clone(), title: bioseq_title(&set), set: Some(set) })
    }
    fn report_info(&self) -> DbReportInfo {
        DbReportInfo::Database {
            name: self.name.clone(),
            title: self.title.clone(),
            date: self.date.clone(),
            num_seqs: self.num_seqs() as i64,
            total_length: self.total_length,
        }
    }
}

/// `-subject` FASTA sequences (bl2seq mode), read like blastp reads them (local ids `Subject_N`).
pub struct SubjectSet {
    pub input: String,
    pub seqs: Vec<Query>,
    total_length: i64,
    max_len: usize,
}

impl SubjectSet {
    /// Build from already parsed sequences (see `fasta::parse_fasta` with prefix "Subject_").
    pub fn new(input: &str, seqs: Vec<Query>) -> SubjectSet {
        let total_length = seqs.iter().map(|q| q.seq.len() as i64).sum();
        let max_len = seqs.iter().map(|q| q.seq.len()).max().unwrap_or(0);
        SubjectSet { input: input.to_string(), seqs, total_length, max_len }
    }

    /// Read a `-subject` FASTA file.
    pub fn from_fasta_file(path: &str) -> Result<(SubjectSet, Vec<String>), String> {
        let data = std::fs::read(path).map_err(|e| format!("cannot read {}: {}", path, e))?;
        let parsed = crate::fasta::parse_fasta(&data, "Subject_")?;
        Ok((SubjectSet::new(path, parsed.queries), parsed.warnings))
    }
}

impl SubjectSource for SubjectSet {
    fn num_seqs(&self) -> usize {
        self.seqs.len()
    }
    fn total_length(&self) -> i64 {
        self.total_length
    }
    fn max_seq_len(&self) -> usize {
        self.max_len
    }
    /// Port of s_MultiSeqGetMinLength.
    fn min_seq_len(&self) -> usize {
        self.seqs.iter().map(|q| q.seq.len()).min().unwrap_or(i32::MAX as usize).max(BLAST_SEQSRC_MINLENGTH)
    }
    fn seq(&self, oid: u32) -> &[u8] {
        &self.seqs[oid as usize].seq
    }
    fn seq_len(&self, oid: u32) -> usize {
        self.seqs[oid as usize].seq.len()
    }
    fn defline(&self, oid: u32) -> Result<Defline, String> {
        let q = self.seqs.get(oid as usize).ok_or_else(|| format!("subject index {} out of range", oid))?;
        Ok(Defline {
            ids: vec![SeqId::Local(ObjectId::Str(format!("Subject_{}", oid + 1)))],
            title: q.title.clone(),
            set: None,
        })
    }
    fn report_info(&self) -> DbReportInfo {
        DbReportInfo::Subjects { input: self.input.clone(), num_seqs: self.seqs.len() as i64, total_length: self.total_length }
    }
}
