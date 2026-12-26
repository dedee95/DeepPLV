//! BER decoding of the ASN.1 `Blast-def-line-set` stored in `.phr` files.

use super::seqid::{ObjectId, PatentSeqId, PdbSeqId, SeqId, TextKind, TextseqId};
use super::BlastDefLine;

enum Node<'a> {
    Prim { tag: u8, data: &'a [u8] },
    Cons { tag: u8, kids: Vec<Node<'a>> },
}

impl<'a> Node<'a> {
    fn tag(&self) -> u8 {
        match self {
            Node::Prim { tag, .. } | Node::Cons { tag, .. } => *tag,
        }
    }
    fn kids(&self) -> Result<&[Node<'a>], String> {
        match self {
            Node::Cons { kids, .. } => Ok(kids),
            Node::Prim { tag, .. } => Err(format!("ASN.1: expected constructed element, got primitive tag {:#x}", tag)),
        }
    }
    /// Content of an explicit context tag wrapper ([n] EXPLICIT T): the single inner element.
    fn inner(&self) -> Result<&Node<'a>, String> {
        let k = self.kids()?;
        if k.len() != 1 {
            return Err(format!("ASN.1: tag {:#x} wraps {} elements, expected 1", self.tag(), k.len()));
        }
        Ok(&k[0])
    }
    fn integer(&self) -> Result<i64, String> {
        match self {
            Node::Prim { tag: 0x02, data } => {
                if data.is_empty() || data.len() > 8 {
                    return Err(format!("ASN.1: bad INTEGER length {}", data.len()));
                }
                let mut v: i64 = if data[0] & 0x80 != 0 { -1 } else { 0 };
                for &b in data.iter() {
                    v = (v << 8) | b as i64;
                }
                Ok(v)
            }
            _ => Err(format!("ASN.1: expected INTEGER, got tag {:#x}", self.tag())),
        }
    }
    fn string(&self) -> Result<String, String> {
        match self {
            Node::Prim { tag: 0x1A, data } | Node::Prim { tag: 0x0C, data } => String::from_utf8(data.to_vec())
                .map_err(|_| "ASN.1: string in defline is not valid UTF-8".to_string()),
            _ => Err(format!("ASN.1: expected VisibleString, got tag {:#x}", self.tag())),
        }
    }
}

fn parse_node<'a>(d: &'a [u8], pos: &mut usize) -> Result<Node<'a>, String> {
    let at = |p: usize| -> Result<u8, String> { d.get(p).copied().ok_or_else(|| "ASN.1: truncated header".to_string()) };
    let tag = at(*pos)?;
    if tag & 0x1F == 0x1F {
        return Err(format!("ASN.1: multi-byte tags are not supported (tag byte {:#x})", tag));
    }
    let b = at(*pos + 1)?;
    *pos += 2;
    let len: Option<usize> = if b == 0x80 {
        None
    } else if b < 0x80 {
        Some(b as usize)
    } else {
        let n = (b & 0x7F) as usize;
        if n > 8 {
            return Err("ASN.1: length too long".into());
        }
        let mut l = 0usize;
        for i in 0..n {
            l = (l << 8) | at(*pos + i)? as usize;
        }
        *pos += n;
        Some(l)
    };
    let constructed = tag & 0x20 != 0;
    if !constructed {
        let l = len.ok_or("ASN.1: indefinite length on primitive element")?;
        let end = *pos + l;
        if end > d.len() {
            return Err("ASN.1: primitive element overruns buffer".into());
        }
        let data = &d[*pos..end];
        *pos = end;
        return Ok(Node::Prim { tag, data });
    }
    let mut kids = Vec::new();
    match len {
        None => loop {
            if at(*pos)? == 0 && at(*pos + 1)? == 0 {
                *pos += 2;
                break;
            }
            kids.push(parse_node(d, pos)?);
        },
        Some(l) => {
            let end = *pos + l;
            if end > d.len() {
                return Err("ASN.1: constructed element overruns buffer".into());
            }
            while *pos < end {
                kids.push(parse_node(d, pos)?);
            }
            if *pos != end {
                return Err("ASN.1: constructed element length mismatch".into());
            }
        }
    }
    Ok(Node::Cons { tag, kids })
}

fn object_id(n: &Node) -> Result<ObjectId, String> {
    match n.tag() {
        0xA0 => Ok(ObjectId::Id(n.inner()?.integer()?)),
        0xA1 => Ok(ObjectId::Str(n.inner()?.string()?)),
        t => Err(format!("ASN.1: bad Object-id choice {:#x}", t)),
    }
}

fn textseq(n: &Node) -> Result<TextseqId, String> {
    let mut t = TextseqId::default();
    for f in n.kids()? {
        match f.tag() {
            0xA0 => t.name = Some(f.inner()?.string()?),
            0xA1 => t.accession = Some(f.inner()?.string()?),
            0xA2 => t.release = Some(f.inner()?.string()?),
            0xA3 => t.version = Some(f.inner()?.integer()?),
            x => return Err(format!("ASN.1: bad Textseq-id field {:#x}", x)),
        }
    }
    Ok(t)
}

fn seq_id(n: &Node) -> Result<SeqId, String> {
    let choice = n.tag();
    if choice & 0xE0 != 0xA0 {
        return Err(format!("ASN.1: bad Seq-id choice tag {:#x}", choice));
    }
    let v = n.inner()?;
    let text = |k: TextKind| -> Result<SeqId, String> { Ok(SeqId::Text(k, textseq(v)?)) };
    match choice & 0x1F {
        0 => Ok(SeqId::Local(object_id(v)?)),
        1 => Ok(SeqId::Gibbsq(v.integer()?)),
        2 => Ok(SeqId::Gibbmt(v.integer()?)),
        3 => {
            let mut id = None;
            for f in v.kids()? {
                if f.tag() == 0xA0 {
                    id = Some(f.inner()?.integer()?);
                }
            }
            Ok(SeqId::Giim(id.ok_or("ASN.1: Giimport-id without id")?))
        }
        4 => text(TextKind::Genbank),
        5 => text(TextKind::Embl),
        6 => text(TextKind::Pir),
        7 => text(TextKind::Swissprot),
        8 => {
            let mut seqid = None;
            let mut country = None;
            let mut pid = None;
            for f in v.kids()? {
                match f.tag() {
                    0xA0 => seqid = Some(f.inner()?.integer()?),
                    0xA1 => {
                        for g in f.inner()?.kids()? {
                            match g.tag() {
                                0xA0 => country = Some(g.inner()?.string()?),
                                0xA1 => {
                                    let c = g.inner()?;
                                    pid = Some((c.tag() == 0xA0, c.inner()?.string()?));
                                }
                                _ => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
            let (is_number, id) = pid.ok_or("ASN.1: Id-pat without id")?;
            Ok(SeqId::Patent(PatentSeqId {
                seqid: seqid.ok_or("ASN.1: Patent-seq-id without seqid")?,
                country: country.ok_or("ASN.1: Id-pat without country")?,
                is_number,
                id,
            }))
        }
        9 => text(TextKind::Other),
        10 => {
            let mut db = None;
            let mut tag = None;
            for f in v.kids()? {
                match f.tag() {
                    0xA0 => db = Some(f.inner()?.string()?),
                    0xA1 => tag = Some(object_id(f.inner()?)?),
                    x => return Err(format!("ASN.1: bad Dbtag field {:#x}", x)),
                }
            }
            Ok(SeqId::General { db: db.ok_or("ASN.1: Dbtag without db")?, tag: tag.ok_or("ASN.1: Dbtag without tag")? })
        }
        11 => Ok(SeqId::Gi(v.integer()?)),
        12 => text(TextKind::Ddbj),
        13 => text(TextKind::Prf),
        14 => {
            let mut p = PdbSeqId { mol: String::new(), chain: None, chain_id: None };
            let mut have_mol = false;
            for f in v.kids()? {
                match f.tag() {
                    0xA0 => {
                        p.mol = f.inner()?.string()?;
                        have_mol = true;
                    }
                    0xA1 => p.chain = Some(f.inner()?.integer()?),
                    0xA2 => {}
                    0xA3 => p.chain_id = Some(f.inner()?.string()?),
                    x => return Err(format!("ASN.1: bad PDB-seq-id field {:#x}", x)),
                }
            }
            if !have_mol {
                return Err("ASN.1: PDB-seq-id without mol".into());
            }
            Ok(SeqId::Pdb(p))
        }
        15 => text(TextKind::Tpg),
        16 => text(TextKind::Tpe),
        17 => text(TextKind::Tpd),
        18 => text(TextKind::Gpipe),
        19 => text(TextKind::NamedAnnotTrack),
        x => Err(format!("ASN.1: unknown Seq-id choice {}", x)),
    }
}

fn int_list(n: &Node) -> Result<Vec<i64>, String> {
    n.inner()?.kids()?.iter().map(|k| k.integer()).collect()
}

/// Decode one `Blast-def-line-set` (BER) as written by makeblastdb.
pub fn decode_defline_set(data: &[u8]) -> Result<Vec<BlastDefLine>, String> {
    let mut pos = 0;
    let root = parse_node(data, &mut pos)?;
    if root.tag() != 0x30 {
        return Err(format!("ASN.1: Blast-def-line-set must be a SEQUENCE, got {:#x}", root.tag()));
    }
    let mut out = Vec::new();
    for dl in root.kids()? {
        if dl.tag() != 0x30 {
            return Err(format!("ASN.1: Blast-def-line must be a SEQUENCE, got {:#x}", dl.tag()));
        }
        let mut d = BlastDefLine::default();
        for f in dl.kids()? {
            match f.tag() {
                0xA0 => d.title = Some(f.inner()?.string()?),
                0xA1 => {
                    for s in f.inner()?.kids()? {
                        d.seqids.push(seq_id(s)?);
                    }
                }
                0xA2 => d.taxid = Some(f.inner()?.integer()?),
                0xA3 => d.memberships = Some(int_list(f)?),
                0xA4 => d.links = Some(int_list(f)?),
                0xA5 => d.other_info = Some(int_list(f)?),
                x => return Err(format!("ASN.1: bad Blast-def-line field {:#x}", x)),
            }
        }
        out.push(d);
    }
    Ok(out)
}
