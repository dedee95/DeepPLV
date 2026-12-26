//! Binary model pack (`<hmmdb>.hfp`), written by `hmmpress`: the parsed HMMs as raw
//! little-endian f32 arrays, so hmmscan can stream a large database (e.g. Pfam) at disk/page-
//! cache speed instead of re-parsing ASCII. Values are the exact f32s the ASCII parser
//! produces, so results are identical either way.

use crate::alphabet::K;
use crate::hmm::{Hmm, NTRANS};
use std::io::{BufReader, BufWriter, Read, Write};

const MAGIC: &[u8; 8] = b"HFPACK01";

pub fn pack_path(hmmdb: &str) -> String {
    format!("{hmmdb}.hfp")
}

fn put_str(w: &mut Vec<u8>, s: &str) {
    w.extend_from_slice(&(s.len() as u32).to_le_bytes());
    w.extend_from_slice(s.as_bytes());
}
fn put_opt(w: &mut Vec<u8>, s: &Option<String>) {
    match s {
        None => w.extend_from_slice(&u32::MAX.to_le_bytes()),
        Some(s) => put_str(w, s),
    }
}
fn put_bytes_opt(w: &mut Vec<u8>, s: &Option<Vec<u8>>) {
    match s {
        None => w.push(0),
        Some(v) => {
            w.push(1);
            w.extend_from_slice(v);
        }
    }
}
fn put_f32s(w: &mut Vec<u8>, v: &[f32]) {
    for x in v {
        w.extend_from_slice(&x.to_le_bytes());
    }
}

pub fn encode(h: &Hmm, buf: &mut Vec<u8>) {
    buf.clear();
    put_str(buf, &h.name);
    put_opt(buf, &h.acc);
    put_opt(buf, &h.desc);
    buf.extend_from_slice(&(h.m as u32).to_le_bytes());
    buf.extend_from_slice(&h.max_length.to_le_bytes());
    put_f32s(buf, &h.evparam);
    put_f32s(buf, &h.cutoff);
    let flags = (h.has_stats as u8) | (h.has_ga as u8) << 1 | (h.has_tc as u8) << 2 | (h.has_nc as u8) << 3 | (h.has_compo as u8) << 4;
    buf.push(flags);
    put_f32s(buf, &h.compo);
    buf.extend_from_slice(&h.nseq.to_le_bytes());
    put_f32s(buf, &[h.eff_nseq]);
    assert_eq!(h.consensus.len(), h.m + 1);
    buf.extend_from_slice(&h.consensus);
    put_bytes_opt(buf, &h.rf);
    put_bytes_opt(buf, &h.mm);
    put_bytes_opt(buf, &h.cs);
    for k in 0..=h.m {
        put_f32s(buf, &h.t[k]);
    }
    for k in 0..=h.m {
        put_f32s(buf, &h.mat[k]);
    }
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}
impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        s
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn i32(&mut self) -> i32 {
        i32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn f32(&mut self) -> f32 {
        f32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn str(&mut self) -> String {
        let n = self.u32() as usize;
        String::from_utf8(self.take(n).to_vec()).expect("pack: bad utf8")
    }
    fn opt(&mut self) -> Option<String> {
        let n = self.u32();
        if n == u32::MAX {
            None
        } else {
            Some(String::from_utf8(self.take(n as usize).to_vec()).expect("pack: bad utf8"))
        }
    }
    fn bytes_opt(&mut self, n: usize) -> Option<Vec<u8>> {
        if self.take(1)[0] == 0 {
            None
        } else {
            Some(self.take(n).to_vec())
        }
    }
}

pub fn decode(b: &[u8]) -> Hmm {
    let mut c = Cur { b, p: 0 };
    let mut h = Hmm { name: c.str(), acc: c.opt(), desc: c.opt(), ..Default::default() };
    h.m = c.u32() as usize;
    h.max_length = c.i32();
    for i in 0..6 {
        h.evparam[i] = c.f32();
    }
    for i in 0..6 {
        h.cutoff[i] = c.f32();
    }
    let flags = c.take(1)[0];
    h.has_stats = flags & 1 != 0;
    h.has_ga = flags & 2 != 0;
    h.has_tc = flags & 4 != 0;
    h.has_nc = flags & 8 != 0;
    h.has_compo = flags & 16 != 0;
    for x in 0..K {
        h.compo[x] = c.f32();
    }
    h.nseq = c.i32();
    h.eff_nseq = c.f32();
    let m = h.m;
    h.consensus = c.take(m + 1).to_vec();
    h.rf = c.bytes_opt(m + 1);
    h.mm = c.bytes_opt(m + 1);
    h.cs = c.bytes_opt(m + 1);
    h.t = vec![[0.0; NTRANS]; m + 1];
    h.mat = vec![[0.0; K]; m + 1];
    for k in 0..=m {
        for s in 0..NTRANS {
            h.t[k][s] = c.f32();
        }
    }
    for k in 0..=m {
        for x in 0..K {
            h.mat[k][x] = c.f32();
        }
    }
    assert_eq!(c.p, b.len(), "pack record length mismatch");
    h
}

/// `hmmpress`: write `<hmmfile>.hfp`. Returns (#models, #nodes).
pub fn press(hmmfile: &str, force: bool) -> Result<(usize, usize), String> {
    let out = pack_path(hmmfile);
    if std::path::Path::new(&out).exists() && !force {
        return Err(format!("Pressed file {out} already exists (use -f to overwrite)"));
    }
    let f = std::fs::File::open(hmmfile).map_err(|e| format!("{hmmfile}: {e}"))?;
    let mut rdr = crate::hmm::HmmReader::new(BufReader::with_capacity(1 << 22, f), hmmfile);
    let tmp = format!("{out}.tmp{}", std::process::id());
    let mut w = BufWriter::with_capacity(1 << 22, std::fs::File::create(&tmp).map_err(|e| format!("{tmp}: {e}"))?);
    w.write_all(MAGIC).map_err(|e| e.to_string())?;
    let mut buf = Vec::new();
    let (mut n, mut nodes) = (0usize, 0usize);
    while let Some(h) = rdr.read().map_err(|e| e.0)? {
        encode(&h, &mut buf);
        w.write_all(&(buf.len() as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&buf).map_err(|e| e.to_string())?;
        n += 1;
        nodes += h.m;
    }
    if n == 0 {
        return Err(format!("{hmmfile}: no HMMs found"));
    }
    w.flush().map_err(|e| e.to_string())?;
    drop(w);
    std::fs::rename(&tmp, &out).map_err(|e| format!("rename {tmp} -> {out}: {e}"))?;
    Ok((n, nodes))
}

/// Model source for hmmscan/hmmsearch: pack if present (and newer than the ASCII file), else ASCII.
pub enum ModelSource {
    Pack { rdr: BufReader<std::fs::File>, buf: Vec<u8> },
    Ascii(crate::hmm::HmmReader<BufReader<std::fs::File>>),
}

impl ModelSource {
    pub fn open(hmmfile: &str, prefer_pack: bool) -> Result<ModelSource, String> {
        let pk = pack_path(hmmfile);
        if prefer_pack && std::path::Path::new(&pk).exists() {
            let ascii_newer = match (std::fs::metadata(hmmfile).and_then(|m| m.modified()), std::fs::metadata(&pk).and_then(|m| m.modified())) {
                (Ok(a), Ok(p)) => a > p,
                _ => false,
            };
            if ascii_newer {
                return Err(format!("{pk} is older than {hmmfile}; re-run hmmpress -f"));
            }
            let mut rdr = BufReader::with_capacity(1 << 22, std::fs::File::open(&pk).map_err(|e| format!("{pk}: {e}"))?);
            let mut magic = [0u8; 8];
            rdr.read_exact(&mut magic).map_err(|e| format!("{pk}: {e}"))?;
            if &magic != MAGIC {
                return Err(format!("{pk}: not a hmmer-fast pack (bad magic)"));
            }
            return Ok(ModelSource::Pack { rdr, buf: Vec::new() });
        }
        let f = std::fs::File::open(hmmfile).map_err(|e| format!("Failed to open HMM file {hmmfile}: {e}"))?;
        Ok(ModelSource::Ascii(crate::hmm::HmmReader::new(BufReader::with_capacity(1 << 22, f), hmmfile)))
    }

    pub fn next(&mut self) -> Result<Option<Hmm>, String> {
        match self {
            ModelSource::Ascii(r) => r.read().map_err(|e| e.0),
            ModelSource::Pack { rdr, buf } => {
                let mut lb = [0u8; 8];
                match rdr.read_exact(&mut lb) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
                    Err(e) => return Err(e.to_string()),
                }
                let n = u64::from_le_bytes(lb) as usize;
                buf.resize(n, 0);
                rdr.read_exact(buf).map_err(|e| format!("truncated pack: {e}"))?;
                Ok(Some(decode(buf)))
            }
        }
    }
}
