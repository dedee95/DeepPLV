//! BLAST+ tabular output formatters (`-outfmt 6` and `-outfmt 7`) supporting all standard
//! and extended nucleotide columns (`qlen`, `slen`, `sstrand`, `qcovs`, `qcovhsp`, `btop`,
//! `stitle`, `qtitle`, `score`, `gaps`, `nident`, `qseq`, `sseq`, etc.) with fail-closed
//! rejection of unsupported formats (XML, ASN.1, JSON, pairwise).

use std::io::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutFmtKind {
    Tabular6,
    Tabular7,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Col {
    Qseqid,
    Sseqid,
    Qacc,
    Sacc,
    Qaccver,
    Saccver,
    Pident,
    Length,
    Mismatch,
    Gapopen,
    Gaps,
    Qstart,
    Qend,
    Sstart,
    Send,
    Evalue,
    Bitscore,
    Score,
    Qlen,
    Slen,
    Qframe,
    Sframe,
    Frames,
    Sstrand,
    Qcovs,
    Qcovhsp,
    Btop,
    Stitle,
    Qtitle,
    Nident,
    Positive,
    Ppos,
    Qseq,
    Sseq,
}

impl Col {
    fn from_kw(kw: &str) -> Result<Self, String> {
        Ok(match kw {
            "qseqid" => Col::Qseqid,
            "sseqid" => Col::Sseqid,
            "qacc" => Col::Qacc,
            "sacc" => Col::Sacc,
            "qaccver" => Col::Qaccver,
            "saccver" => Col::Saccver,
            "pident" => Col::Pident,
            "length" => Col::Length,
            "mismatch" => Col::Mismatch,
            "gapopen" => Col::Gapopen,
            "gaps" => Col::Gaps,
            "qstart" => Col::Qstart,
            "qend" => Col::Qend,
            "sstart" => Col::Sstart,
            "send" => Col::Send,
            "evalue" => Col::Evalue,
            "bitscore" => Col::Bitscore,
            "score" => Col::Score,
            "qlen" => Col::Qlen,
            "slen" => Col::Slen,
            "qframe" => Col::Qframe,
            "sframe" => Col::Sframe,
            "frames" => Col::Frames,
            "sstrand" => Col::Sstrand,
            "qcovs" => Col::Qcovs,
            "qcovhsp" => Col::Qcovhsp,
            "btop" => Col::Btop,
            "stitle" => Col::Stitle,
            "qtitle" => Col::Qtitle,
            "nident" => Col::Nident,
            "positive" => Col::Positive,
            "ppos" => Col::Ppos,
            "qseq" => Col::Qseq,
            "sseq" => Col::Sseq,
            _ => return Err(format!("Unsupported -outfmt column specifier '{kw}'")),
        })
    }

    pub fn header_label(self) -> &'static str {
        match self {
            Col::Qseqid | Col::Qacc | Col::Qaccver => "query acc.ver",
            Col::Sseqid | Col::Sacc | Col::Saccver => "subject acc.ver",
            Col::Pident => "% identity",
            Col::Length => "alignment length",
            Col::Mismatch => "mismatches",
            Col::Gapopen => "gap opens",
            Col::Gaps => "gaps",
            Col::Qstart => "q. start",
            Col::Qend => "q. end",
            Col::Sstart => "s. start",
            Col::Send => "s. end",
            Col::Evalue => "evalue",
            Col::Bitscore => "bit score",
            Col::Score => "score",
            Col::Qlen => "query length",
            Col::Slen => "subject length",
            Col::Qframe => "query frame",
            Col::Sframe => "sbjct frame",
            Col::Frames => "query/sbjct frames",
            Col::Sstrand => "subject strand",
            Col::Qcovs => "% query coverage per subject",
            Col::Qcovhsp => "% query coverage per hsp",
            Col::Btop => "BTOP",
            Col::Stitle => "subject title",
            Col::Qtitle => "query title",
            Col::Nident => "identical",
            Col::Positive => "positives",
            Col::Ppos => "% positives",
            Col::Qseq => "query seq",
            Col::Sseq => "subject seq",
        }
    }
}

pub const STD_COLS: [Col; 12] = [
    Col::Qseqid,
    Col::Sseqid,
    Col::Pident,
    Col::Length,
    Col::Mismatch,
    Col::Gapopen,
    Col::Qstart,
    Col::Qend,
    Col::Sstart,
    Col::Send,
    Col::Evalue,
    Col::Bitscore,
];

#[derive(Clone, Debug)]
pub struct OutFmtSpec {
    pub kind: OutFmtKind,
    pub cols: Vec<Col>,
    pub need_btop: bool,
    pub need_seqs: bool,
}

pub fn parse_outfmt(spec: &str) -> Result<OutFmtSpec, String> {
    let tokens: Vec<&str> = spec.split_whitespace().collect();
    if tokens.is_empty() {
        return Err("Empty -outfmt specification".into());
    }
    let kind = match tokens[0] {
        "6" => OutFmtKind::Tabular6,
        "7" => OutFmtKind::Tabular7,
        other => {
            return Err(format!(
                "Unsupported -outfmt mode '{other}'. Supported modes: 6 (tabular), 7 (commented tabular)."
            ));
        }
    };
    let mut cols = Vec::new();
    if tokens.len() == 1 {
        cols.extend_from_slice(&STD_COLS);
    } else {
        for &tok in &tokens[1..] {
            if tok == "std" {
                cols.extend_from_slice(&STD_COLS);
            } else {
                cols.push(Col::from_kw(tok)?);
            }
        }
    }
    let need_btop = cols.contains(&Col::Btop);
    let need_seqs = cols.contains(&Col::Qseq) || cols.contains(&Col::Sseq);
    Ok(OutFmtSpec {
        kind,
        cols,
        need_btop,
        need_seqs,
    })
}

#[derive(Clone, Debug)]
pub struct FinalHsp {
    pub qseqid: String,
    pub qtitle: String,
    pub sseqid: String,
    pub stitle: String,
    pub pident: f64,
    pub length: usize,
    pub nident: usize,
    pub mismatch: usize,
    pub gapopen: usize,
    pub gaps: usize,
    pub qstart: usize,
    pub qend: usize,
    pub sstart: usize,
    pub send: usize,
    pub evalue: f64,
    pub bitscore: f64,
    pub score: i32,
    pub qlen: usize,
    pub slen: usize,
    pub is_minus: bool,
    pub qcovs: usize,
    pub qcovhsp: usize,
    pub btop: String,
    pub qseq: String,
    pub sseq: String,
    pub subj_oid: u32,
}

pub fn format_evalue(ev: f64) -> String {
    if ev < 1e-180 {
        "0.0".to_string()
    } else if ev < 1e-4 {
        let s = format!("{:.2e}", ev);
        if let Some((m, e)) = s.split_once('e') {
            if let Ok(exp) = e.parse::<i32>() {
                return if exp < 0 {
                    format!("{m}e-{:02}", -exp)
                } else {
                    format!("{m}e+{:02}", exp)
                };
            }
        }
        s
    } else if ev < 1.0 {
        format!("{:.3}", ev)
    } else if ev < 10.0 {
        format!("{:.2}", ev)
    } else {
        format!("{:.1}", ev)
    }
}

pub fn format_bitscore(bs: f64) -> String {
    if bs >= 100.0 {
        format!("{:.0}", bs)
    } else {
        format!("{:.1}", bs)
    }
}

pub fn write_query_hits(
    w: &mut impl Write,
    db_label: &str,
    qtitle: &str,
    spec: &OutFmtSpec,
    hsps: &[FinalHsp],
) -> Result<(), String> {
    if spec.kind == OutFmtKind::Tabular7 {
        writeln!(w, "# BLASTN 2.9.0+").map_err(|e| e.to_string())?;
        writeln!(w, "# Query: {}", qtitle).map_err(|e| e.to_string())?;
        writeln!(w, "# Database: {}", db_label).map_err(|e| e.to_string())?;
        if !hsps.is_empty() {
            let labels: Vec<&str> = spec.cols.iter().map(|c| c.header_label()).collect();
            writeln!(w, "# Fields: {}", labels.join(", ")).map_err(|e| e.to_string())?;
        }
        writeln!(w, "# {} hits found", hsps.len()).map_err(|e| e.to_string())?;
    }

    for h in hsps {
        let sframe: i8 = if h.is_minus { -1 } else { 1 };
        for (i, &col) in spec.cols.iter().enumerate() {
            if i > 0 {
                w.write_all(b"\t").map_err(|e| e.to_string())?;
            }
            match col {
                Col::Qseqid | Col::Qacc | Col::Qaccver => write!(w, "{}", h.qseqid),
                Col::Sseqid | Col::Sacc | Col::Saccver => write!(w, "{}", h.sseqid),
                Col::Pident => write!(w, "{:.3}", h.pident),
                Col::Length => write!(w, "{}", h.length),
                Col::Mismatch => write!(w, "{}", h.mismatch),
                Col::Gapopen => write!(w, "{}", h.gapopen),
                Col::Gaps => write!(w, "{}", h.gaps),
                Col::Qstart => write!(w, "{}", h.qstart),
                Col::Qend => write!(w, "{}", h.qend),
                Col::Sstart => write!(w, "{}", h.sstart),
                Col::Send => write!(w, "{}", h.send),
                Col::Evalue => write!(w, "{}", format_evalue(h.evalue)),
                Col::Bitscore => write!(w, "{}", format_bitscore(h.bitscore)),
                Col::Score => write!(w, "{}", h.score),
                Col::Qlen => write!(w, "{}", h.qlen),
                Col::Slen => write!(w, "{}", h.slen),
                Col::Qframe => write!(w, "1"),
                Col::Sframe => write!(w, "{sframe}"),
                Col::Frames => write!(w, "1/{sframe}"),
                Col::Sstrand => write!(w, "{}", if h.is_minus { "minus" } else { "plus" }),
                Col::Qcovs => write!(w, "{}", h.qcovs),
                Col::Qcovhsp => write!(w, "{}", h.qcovhsp),
                Col::Btop => write!(w, "{}", h.btop),
                Col::Stitle => write!(w, "{}", h.stitle),
                Col::Qtitle => write!(w, "{}", h.qtitle),
                Col::Nident => write!(w, "{}", h.nident),
                Col::Positive => write!(w, "{}", h.nident),
                Col::Ppos => write!(w, "{:.2}", h.pident),
                Col::Qseq => write!(w, "{}", h.qseq),
                Col::Sseq => write!(w, "{}", h.sseq),
            }
            .map_err(|e| e.to_string())?;
        }
        w.write_all(b"\n").map_err(|e| e.to_string())?;
    }
    Ok(())
}

pub fn write_outfmt7_footer(w: &mut impl Write, n_queries: usize) -> Result<(), String> {
    writeln!(w, "# BLAST processed {} queries", n_queries).map_err(|e| e.to_string())
}
