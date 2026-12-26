//! Seq-id model (objects/seqloc/Seq_id.cpp subset) with the printing and ranking rules the
//! BLAST formatters rely on.

use std::fmt::Write as _;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ObjectId {
    Id(i64),
    Str(String),
}

impl ObjectId {
    /// Port of CObject_id::AsString.
    pub fn as_string(&self) -> String {
        match self {
            ObjectId::Id(i) => i.to_string(),
            ObjectId::Str(s) => s.clone(),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TextseqId {
    pub name: Option<String>,
    pub accession: Option<String>,
    pub release: Option<String>,
    pub version: Option<i64>,
}

/// Seq-id CHOICE alternatives that carry a Textseq-id; value = CSeq_id::E_Choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextKind {
    Genbank = 5,
    Embl = 6,
    Pir = 7,
    Swissprot = 8,
    Other = 10,
    Ddbj = 13,
    Prf = 14,
    Tpg = 16,
    Tpe = 17,
    Tpd = 18,
    Gpipe = 19,
    NamedAnnotTrack = 20,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PatentSeqId {
    pub seqid: i64,
    pub country: String,
    /// Id-pat.id: `number` (true) or `app-number` (false).
    pub is_number: bool,
    pub id: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PdbSeqId {
    pub mol: String,
    pub chain: Option<i64>,
    pub chain_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SeqId {
    Local(ObjectId),
    Gibbsq(i64),
    Gibbmt(i64),
    Giim(i64),
    Text(TextKind, TextseqId),
    Patent(PatentSeqId),
    General { db: String, tag: ObjectId },
    Gi(i64),
    Pdb(PdbSeqId),
}

/// s_TextId (FASTA_LONG prefixes) indexed by CSeq_id::E_Choice.
const TEXT_ID: [&str; 21] = [
    "???", "lcl", "bbs", "bbm", "gim", "gb", "emb", "pir", "sp", "pat", "ref", "gnl", "gi", "dbj", "prf",
    "pdb", "tpg", "tpe", "tpd", "gpp", "nat",
];

impl SeqId {
    /// CSeq_id::Which().
    pub fn choice(&self) -> usize {
        match self {
            SeqId::Local(_) => 1,
            SeqId::Gibbsq(_) => 2,
            SeqId::Gibbmt(_) => 3,
            SeqId::Giim(_) => 4,
            SeqId::Text(k, _) => *k as usize,
            SeqId::Patent(_) => 9,
            SeqId::General { .. } => 11,
            SeqId::Gi(_) => 12,
            SeqId::Pdb(_) => 15,
        }
    }

    pub fn is_local(&self) -> bool {
        matches!(self, SeqId::Local(_))
    }

    pub fn is_gi(&self) -> bool {
        matches!(self, SeqId::Gi(_))
    }

    fn textseq(&self) -> Option<&TextseqId> {
        match self {
            SeqId::Text(_, t) => Some(t),
            _ => None,
        }
    }

    /// Port of CSeq_id::AsFastaString / WriteAsFasta.
    pub fn as_fasta(&self) -> String {
        let mut s = String::new();
        match self {
            SeqId::Patent(p) if !p.is_number => s.push_str("pgp|"),
            SeqId::Text(TextKind::Swissprot, t) if t.release.as_deref() == Some("unreviewed") => s.push_str("tr|"),
            _ => {
                s.push_str(TEXT_ID[self.choice()]);
                s.push('|');
            }
        }
        s.push_str(&self.fasta_content());
        s
    }

    /// Port of CSeq_id::x_WriteContentAsFasta.
    pub fn fasta_content(&self) -> String {
        match self {
            SeqId::Local(o) => o.as_string(),
            SeqId::Gibbsq(v) | SeqId::Gibbmt(v) | SeqId::Giim(v) | SeqId::Gi(v) => v.to_string(),
            SeqId::Text(_, t) => {
                let mut s = String::new();
                if let Some(acc) = &t.accession {
                    s.push_str(acc);
                    if let Some(v) = t.version {
                        if v != 0 {
                            let _ = write!(s, ".{}", v);
                        }
                    }
                }
                s.push('|');
                if let Some(n) = &t.name {
                    s.push_str(n);
                }
                s
            }
            SeqId::Patent(p) => format!("{}|{}|{}", p.country, p.id, p.seqid),
            SeqId::General { db, tag } => format!("{}|{}", db, tag.as_string()),
            SeqId::Pdb(p) => {
                if let Some(cid) = &p.chain_id {
                    return format!("{}|{}", p.mol, cid);
                }
                let chain = p.chain.unwrap_or(32) as u8;
                if chain == b'|' {
                    format!("{}|VB", p.mol)
                } else if chain.is_ascii_lowercase() {
                    let u = chain.to_ascii_uppercase() as char;
                    format!("{}|{}{}", p.mol, u, u)
                } else if chain == 0 {
                    format!("{}| ", p.mol)
                } else {
                    format!("{}|{}", p.mol, chain as char)
                }
            }
        }
    }

    /// Port of x_GetLabel_Content (CSeq_id::GetLabel with eContent); `with_version` = fLabel_Version.
    pub fn label_content(&self, with_version: bool) -> String {
        if let Some(t) = self.textseq() {
            let mut s = String::new();
            if let Some(acc) = &t.accession {
                s = acc.to_ascii_uppercase();
            } else if let Some(n) = &t.name {
                s = n.clone();
            }
            if !s.is_empty() && with_version {
                if let Some(v) = t.version {
                    let _ = write!(s, ".{}", v);
                }
            }
            return s;
        }
        match self {
            SeqId::Local(o) => o.as_string(),
            SeqId::Gibbsq(v) | SeqId::Gibbmt(v) | SeqId::Giim(v) | SeqId::Gi(v) => v.to_string(),
            SeqId::General { db, tag } => format!("{}:{}", db, tag.as_string()),
            SeqId::Patent(p) => format!("{}{}_{}", p.country, p.id, p.seqid),
            SeqId::Pdb(p) => {
                let mut s = p.mol.clone();
                if let Some(cid) = &p.chain_id {
                    s.push('_');
                    s.push_str(cid);
                } else if let Some(c) = p.chain {
                    let chain = c as u8;
                    if chain > b' ' {
                        s.push('_');
                        if chain.is_ascii_lowercase() {
                            let u = chain.to_ascii_uppercase() as char;
                            s.push(u);
                            s.push(u);
                        } else {
                            s.push(chain as char);
                        }
                    }
                }
                s
            }
            SeqId::Text(..) => unreachable!(),
        }
    }

    /// Port of CSeq_id::AdjustScore.
    fn adjust_score(&self, base: i32) -> i32 {
        let mut score = base * 10;
        match self {
            SeqId::General { db, .. } => {
                if db == "TRACE" {
                    score += 5;
                }
            }
            SeqId::Text(_, t) => {
                if t.version.is_none() {
                    score += 4;
                }
                if t.accession.is_none() {
                    score += 3;
                }
                if t.name.is_none() {
                    score += 2;
                }
            }
            _ => {}
        }
        score
    }

    /// Port of CSeq_id::TextScore (= CSeq_id::Score = CSeq_id::WorstRank).
    pub fn text_score(&self) -> i32 {
        let base = match self {
            SeqId::Giim(_) => 20,
            SeqId::Gi(_) => 20,
            SeqId::General { .. } | SeqId::Gibbsq(_) | SeqId::Gibbmt(_) => 15,
            SeqId::Local(_) | SeqId::Patent(_) => 10,
            SeqId::Text(TextKind::Gpipe, _) | SeqId::Text(TextKind::NamedAnnotTrack, _) => 9,
            SeqId::Text(TextKind::Other, _) => 8,
            _ => 5,
        };
        self.adjust_score(base)
    }

    /// Port of CSeq_id::BestRankScore.
    pub fn best_rank_score(&self) -> i32 {
        let base = match self {
            SeqId::General { .. } | SeqId::Local(_) => 80,
            SeqId::Gibbsq(_) | SeqId::Gibbmt(_) | SeqId::Giim(_) => 70,
            SeqId::Text(TextKind::NamedAnnotTrack, _) => 69,
            SeqId::Text(TextKind::Gpipe, _) => 68,
            SeqId::Patent(_) => 67,
            SeqId::Text(TextKind::Other, _) => 65,
            SeqId::Gi(_) => 51,
            _ => 60,
        };
        self.adjust_score(base)
    }

    /// Port of CAlignFormatUtil::GetBareId.
    pub fn bare_id(&self) -> String {
        match self {
            SeqId::Gi(_) | SeqId::Text(TextKind::Prf, _) | SeqId::Text(TextKind::Pir, _) => self.as_fasta(),
            _ => self.label_content(true),
        }
    }

    /// CSeq_id::IsGeneral() && db == "BL_ORD_ID".
    pub fn is_bl_ord_id(&self) -> bool {
        matches!(self, SeqId::General { db, .. } if db == "BL_ORD_ID")
    }
}

/// FindBestChoice(ids, CSeq_id::Score) — first id with the minimal text score.
pub fn best_by_text_score(ids: &[SeqId]) -> Option<&SeqId> {
    let mut best: Option<&SeqId> = None;
    let mut best_score = i32::MAX;
    for id in ids {
        let s = id.text_score();
        if s < best_score {
            best = Some(id);
            best_score = s;
        }
    }
    best
}

/// FindGi: the first gi in the list, 0 if none.
pub fn find_gi(ids: &[SeqId]) -> i64 {
    for id in ids {
        if let SeqId::Gi(g) = id {
            return *g;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sp(acc: &str, name: &str) -> SeqId {
        SeqId::Text(
            TextKind::Swissprot,
            TextseqId { name: Some(name.into()), accession: Some(acc.into()), release: Some("reviewed".into()), version: None },
        )
    }

    #[test]
    fn swissprot_printing() {
        let id = sp("Q6GZX4", "001R_FRG3G");
        assert_eq!(id.as_fasta(), "sp|Q6GZX4|001R_FRG3G");
        assert_eq!(id.label_content(true), "Q6GZX4");
        assert_eq!(id.bare_id(), "Q6GZX4");
        let r = SeqId::Text(
            TextKind::Other,
            TextseqId { name: None, accession: Some("NP_000001".into()), release: None, version: Some(1) },
        );
        assert_eq!(r.as_fasta(), "ref|NP_000001.1|");
        assert_eq!(r.label_content(true), "NP_000001.1");
        assert_eq!(r.label_content(false), "NP_000001");
        let gi = SeqId::Gi(12345);
        let ids = vec![gi.clone(), r.clone()];
        assert_eq!(best_by_text_score(&ids), Some(&r));
        assert_eq!(find_gi(&ids), 12345);
        let g = SeqId::General { db: "BL_ORD_ID".into(), tag: ObjectId::Id(7) };
        assert_eq!(g.as_fasta(), "gnl|BL_ORD_ID|7");
        assert!(g.is_bl_ord_id());
    }
}
