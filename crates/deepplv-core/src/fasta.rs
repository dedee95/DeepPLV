//! Low-memory FASTA / FASTA.gz genome reader with O(1) slice fetching and zero sidecar files.
//!
//! - Uncompressed FASTA: builds a lightweight in-memory byte-offset index (~48 bytes/contig,
//!   zero per-line allocation on regular FASTAs) and reads requested slices using POSIX `pread`
//!   (`read_at`) on a single persistent file descriptor (thread-safe, zero repeated `open`/`close`).
//! - Gzipped FASTA (`.gz`): streams through once, storing compact uppercase sequences in RAM
//!   when total uncompressed size <= 256 MB, or spilling to an indexed temporary file when larger.

use flate2::read::MultiGzDecoder;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

const IN_MEM_GZ_LIMIT: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct ContigMeta {
    pub name: String,
    pub length: usize,
    /// Byte offset of first sequence base in `backing_path` (when file-backed).
    file_offset: u64,
    /// Bases per line (constant for regular FASTA) or 0 if variable line lengths.
    line_bases: usize,
    /// Bytes per line including newline (or 0 if variable).
    line_bytes: usize,
    /// Non-empty when line lengths vary (stores `(cum_base, file_offset, bases)` per line).
    line_index: Vec<(usize, u64, usize)>,
}

enum Storage {
    InMemory(Vec<Vec<u8>>),
    FileBacked {
        file: File,
        path: PathBuf,
        delete_on_drop: bool,
    },
}

pub struct GenomeFasta {
    pub contigs: Vec<ContigMeta>,
    by_name: HashMap<String, usize>,
    storage: Storage,
}

impl Drop for GenomeFasta {
    fn drop(&mut self) {
        if let Storage::FileBacked {
            path,
            delete_on_drop: true,
            ..
        } = &self.storage
        {
            let _ = std::fs::remove_file(path);
        }
    }
}

fn is_gzip(path: &Path) -> Result<bool, String> {
    let mut f = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    let mut magic = [0u8; 2];
    let n = f
        .read(&mut magic)
        .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
    Ok(n == 2 && magic == [0x1f, 0x8b])
}

#[cfg(unix)]
fn read_at_up_to(file: &File, _path: &Path, mut offset: u64, buf: &mut [u8]) -> Result<usize, String> {
    use std::os::unix::fs::FileExt;
    let mut filled = 0usize;
    while filled < buf.len() {
        let n = file
            .read_at(&mut buf[filled..], offset)
            .map_err(|e| format!("Read failed: {e}"))?;
        if n == 0 {
            break;
        }
        filled += n;
        offset += n as u64;
    }
    Ok(filled)
}

#[cfg(not(unix))]
fn read_at_up_to(_file: &File, path: &Path, offset: u64, buf: &mut [u8]) -> Result<usize, String> {
    use std::io::{Seek, SeekFrom};
    let mut f = File::open(path).map_err(|e| format!("Cannot open {} for fetch: {e}", path.display()))?;
    f.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("Seek failed: {e}"))?;
    let mut filled = 0usize;
    while filled < buf.len() {
        let n = f
            .read(&mut buf[filled..])
            .map_err(|e| format!("Read failed: {e}"))?;
        if n == 0 {
            break;
        }
        filled += n;
    }
    Ok(filled)
}

impl GenomeFasta {
    pub fn open(path: &Path) -> Result<Self, String> {
        if is_gzip(path)? {
            Self::open_gzipped(path)
        } else {
            Self::open_plain(path)
        }
    }

    fn open_plain(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
        let mut reader = BufReader::with_capacity(1 << 20, f);
        let mut contigs: Vec<ContigMeta> = Vec::new();
        let mut by_name: HashMap<String, usize> = HashMap::new();
        let mut line = Vec::with_capacity(256);
        let mut pos = 0u64;

        let mut cur_name: Option<String> = None;
        let mut cur_start = 0u64;
        let mut cur_len = 0usize;
        let mut cur_lb = 0usize;
        let mut cur_lbytes = 0usize;
        let mut cur_line_count = 0usize;
        let mut last_line_bases = 0usize;
        let mut regular = true;
        let mut prev_short = false;
        // Lazily populated ONLY when a contig breaks fixed-line regularity.
        let mut lines: Vec<(usize, u64, usize)> = Vec::new();

        let backfill_regular = |lines: &mut Vec<(usize, u64, usize)>,
                                cur_start: u64,
                                cur_lb: usize,
                                cur_lbytes: usize,
                                cur_line_count: usize,
                                prev_short: bool,
                                last_line_bases: usize| {
            lines.reserve(cur_line_count + 1);
            for li in 0..cur_line_count {
                let b_i = if li + 1 == cur_line_count && prev_short {
                    last_line_bases
                } else {
                    cur_lb
                };
                lines.push((li * cur_lb, cur_start + (li * cur_lbytes) as u64, b_i));
            }
        };

        let flush = |contigs: &mut Vec<ContigMeta>,
                     by_name: &mut HashMap<String, usize>,
                     cur_name: &mut Option<String>,
                     cur_start: u64,
                     cur_len: usize,
                     cur_lb: usize,
                     cur_lbytes: usize,
                     regular: bool,
                     lines: &mut Vec<(usize, u64, usize)>| {
            if let Some(name) = cur_name.take() {
                let idx = contigs.len();
                by_name.insert(name.clone(), idx);
                contigs.push(ContigMeta {
                    name,
                    length: cur_len,
                    file_offset: cur_start,
                    line_bases: if regular { cur_lb } else { 0 },
                    line_bytes: if regular { cur_lbytes } else { 0 },
                    line_index: if regular {
                        Vec::new()
                    } else {
                        std::mem::take(lines)
                    },
                });
                lines.clear();
            }
        };

        loop {
            line.clear();
            let n = reader
                .read_until(b'\n', &mut line)
                .map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
            if n == 0 {
                break;
            }
            let line_off = pos;
            pos += n as u64;

            if line.first() == Some(&b'>') {
                flush(
                    &mut contigs,
                    &mut by_name,
                    &mut cur_name,
                    cur_start,
                    cur_len,
                    cur_lb,
                    cur_lbytes,
                    regular,
                    &mut lines,
                );
                let header = String::from_utf8_lossy(&line[1..]);
                let name = header
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .to_string();
                if name.is_empty() {
                    return Err(format!("Empty FASTA header in {}", path.display()));
                }
                cur_name = Some(name);
                cur_start = pos;
                cur_len = 0;
                cur_lb = 0;
                cur_lbytes = 0;
                cur_line_count = 0;
                last_line_bases = 0;
                regular = true;
                prev_short = false;
                lines.clear();
                continue;
            }

            if cur_name.is_none() {
                continue;
            }

            // Strip trailing \r\n
            let mut bases = n;
            while bases > 0 && (line[bases - 1] == b'\n' || line[bases - 1] == b'\r') {
                bases -= 1;
            }
            if bases == 0 {
                if regular {
                    backfill_regular(
                        &mut lines,
                        cur_start,
                        cur_lb,
                        cur_lbytes,
                        cur_line_count,
                        prev_short,
                        last_line_bases,
                    );
                    regular = false;
                }
                continue;
            }

            if regular {
                if cur_line_count == 0 {
                    cur_start = line_off;
                    cur_lb = bases;
                    cur_lbytes = n;
                } else if prev_short || bases > cur_lb || (bases == cur_lb && n != cur_lbytes) {
                    backfill_regular(
                        &mut lines,
                        cur_start,
                        cur_lb,
                        cur_lbytes,
                        cur_line_count,
                        prev_short,
                        last_line_bases,
                    );
                    regular = false;
                    lines.push((cur_len, line_off, bases));
                } else if bases < cur_lb {
                    prev_short = true;
                }
            } else {
                lines.push((cur_len, line_off, bases));
            }
            cur_line_count += 1;
            last_line_bases = bases;
            cur_len += bases;
        }

        flush(
            &mut contigs,
            &mut by_name,
            &mut cur_name,
            cur_start,
            cur_len,
            cur_lb,
            cur_lbytes,
            regular,
            &mut lines,
        );

        let backing = reader.into_inner();
        Ok(Self {
            contigs,
            by_name,
            storage: Storage::FileBacked {
                file: backing,
                path: path.to_path_buf(),
                delete_on_drop: false,
            },
        })
    }

    fn open_gzipped(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
        let dec = MultiGzDecoder::new(BufReader::with_capacity(1 << 20, f));
        let mut reader = BufReader::with_capacity(1 << 20, dec);

        let mut contigs: Vec<ContigMeta> = Vec::new();
        let mut by_name: HashMap<String, usize> = HashMap::new();
        let mut mem_seqs: Vec<Vec<u8>> = Vec::new();
        let mut total_bytes = 0usize;
        let mut spilled: Option<(PathBuf, BufWriter<File>, u64)> = None;

        let mut line = Vec::with_capacity(256);
        let mut cur_name: Option<String> = None;
        let mut cur_seq: Vec<u8> = Vec::new();

        let finish_contig = |cur_name: &mut Option<String>,
                             cur_seq: &mut Vec<u8>,
                             contigs: &mut Vec<ContigMeta>,
                             by_name: &mut HashMap<String, usize>,
                             mem_seqs: &mut Vec<Vec<u8>>,
                             total_bytes: &mut usize,
                             spilled: &mut Option<(PathBuf, BufWriter<File>, u64)>|
         -> Result<(), String> {
            let Some(name) = cur_name.take() else {
                return Ok(());
            };
            let len = cur_seq.len();
            let idx = contigs.len();
            by_name.insert(name.clone(), idx);

            if spilled.is_none() && *total_bytes + len > IN_MEM_GZ_LIMIT {
                // Spill existing in-memory contigs into a compact contiguous binary temp file
                let pid = std::process::id();
                let ts = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0);
                let tmp_path = std::env::temp_dir().join(format!("deepplv_fa_{pid}_{ts}.bin"));
                let tf = File::create(&tmp_path)
                    .map_err(|e| format!("Cannot create temp sequence cache: {e}"))?;
                let mut w = BufWriter::with_capacity(1 << 20, tf);
                let mut offset = 0u64;
                for (ci, seq) in mem_seqs.drain(..).enumerate() {
                    w.write_all(&seq)
                        .map_err(|e| format!("Temp sequence cache write failed: {e}"))?;
                    contigs[ci].file_offset = offset;
                    contigs[ci].line_bases = seq.len().max(1);
                    contigs[ci].line_bytes = seq.len().max(1);
                    offset += seq.len() as u64;
                }
                *spilled = Some((tmp_path, w, offset));
            }

            if let Some((_, ref mut w, ref mut offset)) = spilled {
                let start_off = *offset;
                w.write_all(cur_seq)
                    .map_err(|e| format!("Temp sequence cache write failed: {e}"))?;
                *offset += len as u64;
                contigs.push(ContigMeta {
                    name,
                    length: len,
                    file_offset: start_off,
                    line_bases: len.max(1),
                    line_bytes: len.max(1),
                    line_index: Vec::new(),
                });
                cur_seq.clear();
            } else {
                *total_bytes += len;
                contigs.push(ContigMeta {
                    name,
                    length: len,
                    file_offset: 0,
                    line_bases: 0,
                    line_bytes: 0,
                    line_index: Vec::new(),
                });
                mem_seqs.push(std::mem::take(cur_seq));
            }
            Ok(())
        };

        loop {
            line.clear();
            let n = reader
                .read_until(b'\n', &mut line)
                .map_err(|e| format!("Failed reading gzipped FASTA {}: {e}", path.display()))?;
            if n == 0 {
                break;
            }
            if line.first() == Some(&b'>') {
                finish_contig(
                    &mut cur_name,
                    &mut cur_seq,
                    &mut contigs,
                    &mut by_name,
                    &mut mem_seqs,
                    &mut total_bytes,
                    &mut spilled,
                )?;
                let header = String::from_utf8_lossy(&line[1..]);
                let name = header
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .to_string();
                if name.is_empty() {
                    return Err(format!("Empty FASTA header in {}", path.display()));
                }
                cur_name = Some(name);
                continue;
            }
            if cur_name.is_none() {
                continue;
            }
            for &b in &line {
                if !b.is_ascii_whitespace() {
                    cur_seq.push(b.to_ascii_uppercase());
                }
            }
        }

        finish_contig(
            &mut cur_name,
            &mut cur_seq,
            &mut contigs,
            &mut by_name,
            &mut mem_seqs,
            &mut total_bytes,
            &mut spilled,
        )?;

        let storage = if let Some((tmp_path, mut w, _)) = spilled {
            w.flush()
                .map_err(|e| format!("Failed flushing temp sequence cache: {e}"))?;
            drop(w);
            let rf = File::open(&tmp_path)
                .map_err(|e| format!("Cannot reopen temp sequence cache: {e}"))?;
            Storage::FileBacked {
                file: rf,
                path: tmp_path,
                delete_on_drop: true,
            }
        } else {
            Storage::InMemory(mem_seqs)
        };

        Ok(Self {
            contigs,
            by_name,
            storage,
        })
    }

    pub fn contig_index(&self, name: &str) -> Option<usize> {
        self.by_name.get(name).copied()
    }

    /// Fetch 1-based inclusive uppercase sequence `[start1..=end1]`.
    pub fn fetch(&self, contig: &str, start1: usize, end1: usize) -> Result<Vec<u8>, String> {
        let idx = *self
            .by_name
            .get(contig)
            .ok_or_else(|| format!("Contig not found in FASTA: {contig}"))?;
        self.fetch_by_index(idx, start1, end1)
    }

    /// Fetch 1-based inclusive uppercase sequence by contig index.
    pub fn fetch_by_index(&self, idx: usize, start1: usize, end1: usize) -> Result<Vec<u8>, String> {
        let meta = &self.contigs[idx];
        let s1 = start1.max(1);
        let e1 = end1.max(s1).min(meta.length);
        if meta.length == 0 || s1 > meta.length {
            return Ok(Vec::new());
        }
        let s0 = s1 - 1;
        let len = e1 - s0;

        match &self.storage {
            Storage::InMemory(seqs) => Ok(seqs[idx][s0..s0 + len].to_vec()),
            Storage::FileBacked { file, path, .. } => {
                if meta.line_bases > 0 && meta.line_bases == meta.line_bytes {
                    // Contiguous flat cache
                    let mut buf = vec![0u8; len];
                    let got = read_at_up_to(file, path, meta.file_offset + s0 as u64, &mut buf)?;
                    if got != len {
                        return Err(format!("Unexpected EOF reading {}", path.display()));
                    }
                    for b in &mut buf {
                        *b = b.to_ascii_uppercase();
                    }
                    return Ok(buf);
                }
                if meta.line_bases > 0 {
                    let start_line = s0 / meta.line_bases;
                    let start_col = s0 % meta.line_bases;
                    let end_line = (e1 - 1) / meta.line_bases;
                    let byte_start =
                        meta.file_offset + (start_line * meta.line_bytes + start_col) as u64;
                    let raw_len = ((end_line - start_line + 1) * meta.line_bytes)
                        .saturating_sub(start_col);
                    let mut raw = vec![0u8; raw_len];
                    let got = read_at_up_to(file, path, byte_start, &mut raw)?;
                    raw.truncate(got);
                    let mut out = Vec::with_capacity(len);
                    for &b in &raw {
                        if !b.is_ascii_whitespace() {
                            out.push(b.to_ascii_uppercase());
                            if out.len() == len {
                                break;
                            }
                        }
                    }
                    Ok(out)
                } else {
                    // Irregular line lengths: binary search `line_index`
                    let li = &meta.line_index;
                    let pos = li
                        .partition_point(|&(cum, _, bases)| cum + bases <= s0)
                        .min(li.len().saturating_sub(1));
                    let mut out = Vec::with_capacity(len);
                    let mut cur_s0 = s0;
                    for &(cum, foff, bases) in &li[pos..] {
                        if out.len() >= len {
                            break;
                        }
                        let skip = cur_s0.saturating_sub(cum);
                        let avail = bases.saturating_sub(skip);
                        let take = avail.min(len - out.len());
                        if take == 0 {
                            continue;
                        }
                        let mut tmp = vec![0u8; take];
                        let got = read_at_up_to(file, path, foff + skip as u64, &mut tmp)?;
                        if got != take {
                            return Err(format!("Unexpected EOF reading {}", path.display()));
                        }
                        for b in tmp {
                            out.push(b.to_ascii_uppercase());
                        }
                        cur_s0 += take;
                    }
                    Ok(out)
                }
            }
        }
    }
}

/// Simple FASTA iterator for smaller PLV FASTA files (`.fna`, `.pep`, optionally `.gz`).
pub fn read_simple_fasta(path: &Path) -> Result<Vec<(String, String)>, String> {
    let reader: Box<dyn BufRead> = if is_gzip(path)? {
        let f = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
        Box::new(BufReader::new(MultiGzDecoder::new(f)))
    } else {
        let f = File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
        Box::new(BufReader::new(f))
    };

    let mut records = Vec::new();
    let mut name: Option<String> = None;
    let mut seq = String::new();

    for (lineno, line_res) in reader.lines().enumerate() {
        let raw = line_res.map_err(|e| format!("Failed reading {}: {e}", path.display()))?;
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('>') {
            if let Some(prev) = name.take() {
                records.push((prev, std::mem::take(&mut seq)));
            }
            let id = rest.split_whitespace().next().unwrap_or("").to_string();
            if id.is_empty() {
                return Err(format!("Empty FASTA header at {}:{}", path.display(), lineno + 1));
            }
            name = Some(id);
        } else if name.is_none() {
            return Err(format!(
                "Sequence before first FASTA header at {}:{}",
                path.display(),
                lineno + 1
            ));
        } else {
            seq.push_str(&line.to_ascii_uppercase());
        }
    }
    if let Some(prev) = name.take() {
        records.push((prev, seq));
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_fasta_regular_and_irregular_slices() {
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("deepplv_fasta_test_{pid}.fa"));
        // Mix of regular (LF), CRLF, short-mid-line transition to irregular, and empty line mid-contig
        let content = concat!(
            ">c_reg desc\n",
            "ACGTACGT\n",
            "TTAACCGG\n",
            "atgc\n",
            ">c_crlf\r\n",
            "GGGGCCCC\r\n",
            "AAAATTTT\r\n",
            "cc\r\n",
            ">c_irreg_short_mid\n",
            "AAAAAAAA\n",
            "CCCC\n",
            "GGGGTTTT\n",
            ">c_irreg_blank\n",
            "ACGT\n",
            "\n",
            "TGCA\n",
            ">c_lead_blank\n",
            "\n",
            "CTAG\n",
        );
        std::fs::write(&path, content).unwrap();
        let fa = GenomeFasta::open(&path).unwrap();
        assert_eq!(fa.contigs.len(), 5);
        assert!(fa.contigs[0].line_index.is_empty());
        assert!(fa.contigs[1].line_index.is_empty());
        assert!(!fa.contigs[2].line_index.is_empty());
        assert!(!fa.contigs[3].line_index.is_empty());
        assert!(!fa.contigs[4].line_index.is_empty());

        let expected = [
            ("c_reg", "ACGTACGTTTAACCGGATGC"),
            ("c_crlf", "GGGGCCCCAAAATTTTCC"),
            ("c_irreg_short_mid", "AAAAAAAACCCCGGGGTTTT"),
            ("c_irreg_blank", "ACGTTGCA"),
            ("c_lead_blank", "CTAG"),
        ];
        for (name, full) in expected {
            assert_eq!(
                String::from_utf8(fa.fetch(name, 1, full.len()).unwrap()).unwrap(),
                full
            );
            for s in 1..=full.len() {
                for e in s..=full.len() {
                    let got = String::from_utf8(fa.fetch(name, s, e).unwrap()).unwrap();
                    assert_eq!(got, &full[s - 1..e], "contig={name} {s}..={e}");
                }
            }
        }
        let _ = std::fs::remove_file(&path);
    }
}
