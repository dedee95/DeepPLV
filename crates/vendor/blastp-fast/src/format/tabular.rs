//! `-outfmt 6`, `7` and `10`: port of CBlastTabularInfo (objtools/align_format/tabular.cpp) and
//! CBlastFormat::x_PrintTabularReport.

use super::aln::{AlnRows, DisplayMatrix};
use super::defline::generate_defline;
use super::printf::{fmt_e, score_strings};
use crate::db::{best_by_text_score, find_gi, BlastDefLine, Defline, ObjectId, SeqId, SubjectSource};
use crate::types::{HspList, Query, QueryResult};

/// ETabularField.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    QuerySeqId,
    QueryGi,
    QueryAccession,
    QueryAccessionVersion,
    QueryLength,
    SubjectSeqId,
    SubjectAllSeqIds,
    SubjectGi,
    SubjectAllGis,
    SubjectAccession,
    SubjAccessionVersion,
    SubjectAllAccessions,
    SubjectLength,
    QueryStart,
    QueryEnd,
    SubjectStart,
    SubjectEnd,
    QuerySeq,
    SubjectSeq,
    Evalue,
    BitScore,
    Score,
    AlignmentLength,
    PercentIdentical,
    NumIdentical,
    Mismatches,
    Positives,
    GapOpenings,
    Gaps,
    PercentPositives,
    Frames,
    QueryFrame,
    SubjFrame,
    Btop,
    SubjectTaxId,
    SubjectSciName,
    SubjectCommonName,
    SubjectBlastName,
    SubjectSuperKingdom,
    SubjectTaxIds,
    SubjectSciNames,
    SubjectCommonNames,
    SubjectBlastNames,
    SubjectSuperKingdoms,
    SubjectTitle,
    SubjectAllTitles,
    SubjectStrand,
    QueryCovSubject,
    QueryCovSeqalign,
    QueryCovUniqSubject,
}

/// sc_FormatSpecifiers (format_flags.cpp).
pub const FORMAT_SPECIFIERS: [(&str, Field); 50] = [
    ("qseqid", Field::QuerySeqId),
    ("qgi", Field::QueryGi),
    ("qacc", Field::QueryAccession),
    ("qaccver", Field::QueryAccessionVersion),
    ("qlen", Field::QueryLength),
    ("sseqid", Field::SubjectSeqId),
    ("sallseqid", Field::SubjectAllSeqIds),
    ("sgi", Field::SubjectGi),
    ("sallgi", Field::SubjectAllGis),
    ("sacc", Field::SubjectAccession),
    ("saccver", Field::SubjAccessionVersion),
    ("sallacc", Field::SubjectAllAccessions),
    ("slen", Field::SubjectLength),
    ("qstart", Field::QueryStart),
    ("qend", Field::QueryEnd),
    ("sstart", Field::SubjectStart),
    ("send", Field::SubjectEnd),
    ("qseq", Field::QuerySeq),
    ("sseq", Field::SubjectSeq),
    ("evalue", Field::Evalue),
    ("bitscore", Field::BitScore),
    ("score", Field::Score),
    ("length", Field::AlignmentLength),
    ("pident", Field::PercentIdentical),
    ("nident", Field::NumIdentical),
    ("mismatch", Field::Mismatches),
    ("positive", Field::Positives),
    ("gapopen", Field::GapOpenings),
    ("gaps", Field::Gaps),
    ("ppos", Field::PercentPositives),
    ("frames", Field::Frames),
    ("qframe", Field::QueryFrame),
    ("sframe", Field::SubjFrame),
    ("btop", Field::Btop),
    ("staxid", Field::SubjectTaxId),
    ("ssciname", Field::SubjectSciName),
    ("scomname", Field::SubjectCommonName),
    ("sblastname", Field::SubjectBlastName),
    ("sskingdom", Field::SubjectSuperKingdom),
    ("staxids", Field::SubjectTaxIds),
    ("sscinames", Field::SubjectSciNames),
    ("scomnames", Field::SubjectCommonNames),
    ("sblastnames", Field::SubjectBlastNames),
    ("sskingdoms", Field::SubjectSuperKingdoms),
    ("stitle", Field::SubjectTitle),
    ("salltitles", Field::SubjectAllTitles),
    ("sstrand", Field::SubjectStrand),
    ("qcovs", Field::QueryCovSubject),
    ("qcovhsp", Field::QueryCovSeqalign),
    ("qcovus", Field::QueryCovUniqSubject),
];

/// kDfltArgTabularOutputFmt.
pub const DEFAULT_FIELDS: &str =
    "qaccver saccver pident length mismatch gapopen qstart qend sstart send evalue bitscore";

/// Stderr warning of CBlastTabularInfo::x_CheckTaxDB (no taxdb support here).
pub const TAXDB_WARNING: &str = "Taxonomy name lookup from taxid requires installation of taxdb database with ftp://ftp.ncbi.nlm.nih.gov/blast/db/taxdb.tar.gz";

const NA: &str = "N/A";

/// Parsed `-outfmt` argument.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutFmt {
    pub format: i32,
    pub custom_spec: String,
    pub custom_delim: String,
}

/// Port of CFormattingArgs::ParseFormattingString + s_ValidateCustomDelim.
pub fn parse_outfmt(arg: &str) -> Result<OutFmt, String> {
    let fmt = arg.trim_matches(|c: char| c.is_ascii_whitespace());
    let (mut choice, mut spec) = match fmt.find(' ') {
        Some(p) => (fmt[..p].to_string(), fmt[p + 1..].to_string()),
        None => (fmt.to_string(), String::new()),
    };
    let mut delim = String::new();
    if !spec.is_empty() && spec.starts_with("delim") {
        let token = spec.split(' ').next().unwrap_or("").to_string();
        match token.split_once('=') {
            Some((_, d)) => delim = d.to_string(),
            None => return Err("Delimiter format is invalid. Valid format is delim=<delimiter value>".into()),
        }
        spec = spec.replace(&token, "");
    }
    choice = choice.trim().to_string();
    let val: i32 = choice.parse().map_err(|_| format!("'{}' is not a valid output format", choice))?;
    if !(0..=18).contains(&val) {
        return Err("Formatting choice is out of range".into());
    }
    if !matches!(val, 6 | 7 | 10 | 17) {
        spec.clear();
    }
    validate_custom_delim(&spec, &delim)?;
    Ok(OutFmt { format: val, custom_spec: spec, custom_delim: delim })
}

/// Port of s_ValidateCustomDelim (blast_args.cpp).
fn validate_custom_delim(spec: &str, delim: &str) -> Result<(), String> {
    let spec = spec.trim_matches(|c: char| c.is_ascii_whitespace());
    if spec.is_empty() {
        return Ok(());
    }
    let mut check = "";
    if delim == ";" {
        for t in ["sallseqid", "staxids", "sscinames", "scomnames", "sblastnames", "sskingdoms"] {
            if spec.contains(t) {
                check = t;
                break;
            }
        }
    } else if delim == "/" && spec.contains("frames") {
        check = "frames";
    } else if delim == "<>" && spec.contains("salltitles") {
        check = "salltitles";
    }
    if check.is_empty() {
        return Ok(());
    }
    Err(format!(
        "Your custom record separator ({}) is also used by the format specifier ({}) to separate multiple entries. Please use a different record separator (delim keyword).",
        delim, check
    ))
}

fn field_by_name(name: &str) -> Option<Field> {
    FORMAT_SPECIFIERS.iter().find(|(n, _)| *n == name).map(|&(_, f)| f)
}

/// Port of CBlastTabularInfo::x_SetFieldsToShow.
pub fn fields_from_spec(spec: &str) -> Vec<Field> {
    let mut fields: Vec<Field> = Vec::new();
    let add_defaults = |fields: &mut Vec<Field>| {
        for t in DEFAULT_FIELDS.split(' ') {
            let f = field_by_name(t).unwrap();
            if !fields.contains(&f) {
                fields.push(f);
            }
        }
    };
    let tokens: Vec<&str> = if spec.is_empty() { Vec::new() } else { spec.split(' ').collect() };
    if tokens.is_empty() {
        add_defaults(&mut fields);
    }
    for t in tokens {
        if t == "std" {
            add_defaults(&mut fields);
        } else if let Some(name) = t.strip_prefix('-') {
            if let Some(f) = field_by_name(name) {
                fields.retain(|&x| x != f);
            }
        } else if let Some(f) = field_by_name(t) {
            if !fields.contains(&f) {
                fields.push(f);
            }
        }
    }
    if fields.is_empty() {
        add_defaults(&mut fields);
    }
    fields
}

/// What the tabular header needs to know about the search.
pub struct TabularContext<'a> {
    /// "BLASTP 2.9.0+".
    pub program_version: &'a str,
    pub subjects: &'a dyn SubjectSource,
    pub matrix: &'a DisplayMatrix,
    /// hitlist_size (`-max_target_seqs`, default 500).
    pub hitlist_size: usize,
}

/// A configured tabular writer (`-outfmt 6/7/10`).
pub struct Tabular {
    pub fields: Vec<Field>,
    pub delimiter: Vec<u8>,
    pub commented: bool,
}

impl Tabular {
    /// Configure from a parsed `-outfmt` (format must be 6, 7 or 10).
    pub fn new(fmt: &OutFmt) -> Result<Tabular, String> {
        let base: &[u8] = match fmt.format {
            6 | 7 => b"\t",
            10 => b",",
            f => return Err(format!("output format {} is not tabular", f)),
        };
        let delimiter = if fmt.custom_delim.is_empty() { base.to_vec() } else { fmt.custom_delim.as_bytes().to_vec() };
        Ok(Tabular { fields: fields_from_spec(&fmt.custom_spec), delimiter, commented: fmt.format == 7 })
    }

    fn requested(&self, f: Field) -> bool {
        self.fields.contains(&f)
    }

    /// True when blastp would print [`TAXDB_WARNING`] (x_CheckTaxDB). blastp prints it each time a
    /// CBlastTabularInfo is built: once per query, plus once at the end for `-outfmt 7`.
    pub fn warns_taxdb(&self) -> bool {
        [Field::SubjectSciNames, Field::SubjectCommonNames, Field::SubjectBlastNames, Field::SubjectSuperKingdoms]
            .iter()
            .any(|&f| self.requested(f))
    }

    /// Output for one query (header lines for `-outfmt 7` plus one line per HSP).
    pub fn write_query(&self, out: &mut Vec<u8>, ctx: &TabularContext, query: &Query, result: &QueryResult) -> Result<(), String> {
        if self.commented {
            self.write_header(out, ctx, query, result);
        }
        for (subjects_seen, hl) in result.hits.iter().enumerate() {
            if subjects_seen >= ctx.hitlist_size {
                break;
            }
            self.write_subject(out, ctx, query, hl)?;
        }
        Ok(())
    }

    /// `# BLAST processed N queries` for `-outfmt 7` (PrintNumProcessed); nothing otherwise.
    pub fn write_epilog(&self, out: &mut Vec<u8>, num_queries: usize) {
        if self.commented {
            out.extend_from_slice(format!("# BLAST processed {} queries\n", num_queries).as_bytes());
        }
    }

    /// Port of CBlastTabularInfo::PrintHeader.
    fn write_header(&self, out: &mut Vec<u8>, ctx: &TabularContext, query: &Query, result: &QueryResult) {
        out.extend_from_slice(b"# ");
        out.extend_from_slice(ctx.program_version.as_bytes());
        out.extend_from_slice(b"\n# Query: ");
        out.extend_from_slice(query.title.trim_matches(|c: char| c.is_ascii_whitespace()).as_bytes());
        out.extend_from_slice(b"\n# Database: ");
        match ctx.subjects.report_info() {
            crate::db::DbReportInfo::Database { name, .. } => out.extend_from_slice(name.as_bytes()),
            crate::db::DbReportInfo::Subjects { input, .. } => {
                out.extend_from_slice(format!("User specified sequence set (Input: {})", input).as_bytes())
            }
        }
        out.push(b'\n');
        let num_hits: usize = result.hits.iter().map(|h| h.hsps.len()).sum();
        if num_hits != 0 {
            self.write_field_names(out);
        }
        out.extend_from_slice(format!("# {} hits found\n", num_hits).as_bytes());
    }

    /// Port of CBlastTabularInfo::x_PrintFieldNames.
    fn write_field_names(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(b"# Fields: ");
        for (i, f) in self.fields.iter().enumerate() {
            if i > 0 {
                out.extend_from_slice(b", ");
            }
            let name = match f {
                Field::QuerySeqId => "query id",
                Field::QueryGi => "query gi",
                Field::QueryAccession => "query acc.",
                Field::QueryAccessionVersion => "query acc.ver",
                Field::QueryLength => "query length",
                Field::SubjectSeqId => "subject id",
                Field::SubjectAllSeqIds => "subject ids",
                Field::SubjectGi => "subject gi",
                Field::SubjectAllGis => "subject gis",
                Field::SubjectAccession => "subject acc.",
                Field::SubjAccessionVersion => "subject acc.ver",
                Field::SubjectAllAccessions => "subject accs.",
                Field::SubjectLength => "subject length",
                Field::QueryStart => "q. start",
                Field::QueryEnd => "q. end",
                Field::SubjectStart => "s. start",
                Field::SubjectEnd => "s. end",
                Field::QuerySeq => "query seq",
                Field::SubjectSeq => "subject seq",
                Field::Evalue => "evalue",
                Field::BitScore => "bit score",
                Field::Score => "score",
                Field::AlignmentLength => "alignment length",
                Field::PercentIdentical => "% identity",
                Field::NumIdentical => "identical",
                Field::Mismatches => "mismatches",
                Field::Positives => "positives",
                Field::GapOpenings => "gap opens",
                Field::Gaps => "gaps",
                Field::PercentPositives => "% positives",
                Field::Frames => "query/sbjct frames",
                Field::QueryFrame => "query frame",
                Field::SubjFrame => "sbjct frame",
                Field::Btop => "BTOP",
                Field::SubjectTaxIds => "subject tax ids",
                Field::SubjectSciNames => "subject sci names",
                Field::SubjectCommonNames => "subject com names",
                Field::SubjectBlastNames => "subject blast names",
                Field::SubjectSuperKingdoms => "subject super kingdoms",
                Field::SubjectTaxId => "subject tax id",
                Field::SubjectSciName => "subject sci name",
                Field::SubjectCommonName => "subject com names",
                Field::SubjectBlastName => "subject blast name",
                Field::SubjectSuperKingdom => "subject super kingdom",
                Field::SubjectTitle => "subject title",
                Field::SubjectAllTitles => "subject titles",
                Field::SubjectStrand => "subject strand",
                Field::QueryCovSubject => "% query coverage per subject",
                Field::QueryCovUniqSubject => "% query coverage per uniq subject",
                Field::QueryCovSeqalign => "% query coverage per hsp",
            };
            out.extend_from_slice(name.as_bytes());
        }
        out.push(b'\n');
    }

    fn write_subject(&self, out: &mut Vec<u8>, ctx: &TabularContext, query: &Query, hl: &HspList) -> Result<(), String> {
        let src = ctx.subjects;
        let dl = src.defline(hl.oid)?;
        let subj_seq = src.seq(hl.oid);
        let is_db = dl.set.is_some();
        let subj = SubjectInfo::new(&dl, is_db);
        let qlen = query.seq.len() as i32;
        let qcovs = if self.requested(Field::QueryCovSubject) { master_coverage_pct(hl, qlen) } else { -1 };
        for hsp in &hl.hsps {
            let rows = AlnRows::new(hsp, &query.seq, subj_seq);
            let (len, gaps, opens) = rows.lengths();
            let (mut nident, mut npos) = (0, 0);
            let mut btop: Vec<u8> = Vec::new();
            let mut run = 0;
            for (&a, &b) in rows.query.iter().zip(&rows.subject) {
                if a == b {
                    nident += 1;
                    npos += 1;
                    run += 1;
                } else {
                    if run > 0 {
                        btop.extend_from_slice(run.to_string().as_bytes());
                        run = 0;
                    }
                    btop.push(a);
                    btop.push(b);
                    if ctx.matrix.get(a, b) > 0 {
                        npos += 1;
                    }
                }
            }
            if run > 0 {
                btop.extend_from_slice(run.to_string().as_bytes());
            }
            let (mut evalue, bits) = score_strings(hsp.evalue, hsp.bit_score);
            if hsp.evalue >= 1.0e-180 && hsp.evalue < 0.0009 {
                evalue = fmt_e(hsp.evalue, 2);
            }
            for (i, f) in self.fields.iter().enumerate() {
                if i > 0 {
                    out.extend_from_slice(&self.delimiter);
                }
                let v: Vec<u8> = match f {
                    Field::QuerySeqId | Field::QueryAccession | Field::QueryAccessionVersion => query.id.as_bytes().to_vec(),
                    Field::QueryGi => b"0".to_vec(),
                    Field::QueryLength => qlen.to_string().into_bytes(),
                    Field::SubjectSeqId => seqid_list_string(&subj.ids, IdKind::Full),
                    Field::SubjectGi => seqid_list_string(&subj.ids, IdKind::Gi),
                    Field::SubjectAccession => seqid_list_string(&subj.ids, IdKind::Acc),
                    Field::SubjAccessionVersion => seqid_list_string(&subj.ids, IdKind::AccVer),
                    Field::SubjectAllSeqIds => join_lists(&subj.all_ids, IdKind::Full),
                    Field::SubjectAllGis => join_lists(&subj.all_ids, IdKind::Gi),
                    Field::SubjectAllAccessions => join_lists(&subj.all_ids, IdKind::Acc),
                    Field::SubjectLength => subj_seq.len().to_string().into_bytes(),
                    Field::QueryStart => (rows.q_start + 1).to_string().into_bytes(),
                    Field::QueryEnd => (rows.q_stop + 1).to_string().into_bytes(),
                    Field::SubjectStart => (rows.s_start + 1).to_string().into_bytes(),
                    Field::SubjectEnd => (rows.s_stop + 1).to_string().into_bytes(),
                    Field::QuerySeq => rows.query.clone(),
                    Field::SubjectSeq => rows.subject.clone(),
                    Field::Evalue => evalue.clone().into_bytes(),
                    Field::BitScore => bits.clone().into_bytes(),
                    Field::Score => hsp.score.to_string().into_bytes(),
                    Field::AlignmentLength => len.to_string().into_bytes(),
                    Field::PercentIdentical => {
                        let p = if len > 0 { nident as f64 / len as f64 * 100.0 } else { 0.0 };
                        format!("{:.3}", p).into_bytes()
                    }
                    Field::NumIdentical => nident.to_string().into_bytes(),
                    Field::Mismatches => (len - nident - gaps).to_string().into_bytes(),
                    Field::Positives => npos.to_string().into_bytes(),
                    Field::GapOpenings => opens.to_string().into_bytes(),
                    Field::Gaps => gaps.to_string().into_bytes(),
                    Field::PercentPositives => {
                        let p = if len > 0 { npos as f64 / len as f64 * 100.0 } else { 0.0 };
                        format!("{:.2}", p).into_bytes()
                    }
                    Field::Frames => b"1/1".to_vec(),
                    Field::QueryFrame | Field::SubjFrame => b"1".to_vec(),
                    Field::Btop => btop.clone(),
                    Field::SubjectTaxId => match subj.taxid {
                        0 => NA.as_bytes().to_vec(),
                        t => t.to_string().into_bytes(),
                    },
                    Field::SubjectTaxIds => {
                        if subj.taxids.is_empty() {
                            NA.as_bytes().to_vec()
                        } else {
                            let v: Vec<String> = subj.taxids.iter().map(|t| t.to_string()).collect();
                            v.join(";").into_bytes()
                        }
                    }
                    Field::SubjectSciNames | Field::SubjectCommonNames => {
                        if self.requested(Field::SubjectTaxIds) && !subj.taxids.is_empty() {
                            vec![NA; subj.taxids.len()].join(";").into_bytes()
                        } else {
                            NA.as_bytes().to_vec()
                        }
                    }
                    Field::SubjectSciName
                    | Field::SubjectCommonName
                    | Field::SubjectBlastName
                    | Field::SubjectSuperKingdom
                    | Field::SubjectBlastNames
                    | Field::SubjectSuperKingdoms
                    | Field::SubjectStrand
                    | Field::QueryCovUniqSubject => NA.as_bytes().to_vec(),
                    Field::SubjectTitle => match &dl.set {
                        Some(set) if !set.is_empty() => title_or_na(&set[0]),
                        _ => NA.as_bytes().to_vec(),
                    },
                    Field::SubjectAllTitles => match &dl.set {
                        Some(set) if !set.is_empty() => {
                            let mut v = Vec::new();
                            for (i, d) in set.iter().enumerate() {
                                if i > 0 {
                                    v.extend_from_slice(b"<>");
                                }
                                v.extend_from_slice(&title_or_na(d));
                            }
                            v
                        }
                        _ => NA.as_bytes().to_vec(),
                    },
                    Field::QueryCovSubject => {
                        if qcovs < 0 {
                            NA.as_bytes().to_vec()
                        } else {
                            qcovs.to_string().into_bytes()
                        }
                    }
                    Field::QueryCovSeqalign => hsp_coverage_pct(hsp.query.end - hsp.query.offset, qlen).to_string().into_bytes(),
                };
                out.extend_from_slice(&v);
            }
            out.push(b'\n');
        }
        Ok(())
    }
}

fn title_or_na(d: &BlastDefLine) -> Vec<u8> {
    match &d.title {
        Some(t) if !t.is_empty() => t.as_bytes().to_vec(),
        _ => NA.as_bytes().to_vec(),
    }
}

/// Subject identifiers as CBlastTabularInfo sees them.
struct SubjectInfo {
    /// SetSubjectId.
    ids: Vec<SeqId>,
    /// x_SetSubjectIds (one list per Blast-def-line).
    all_ids: Vec<Vec<SeqId>>,
    /// x_SetTaxInfo.
    taxid: i64,
    /// x_SetTaxInfoAll (std::set order).
    taxids: Vec<i64>,
}

impl SubjectInfo {
    fn new(dl: &Defline, is_db: bool) -> SubjectInfo {
        let generated = generate_defline(&dl.ids, &dl.title);
        let ids: Vec<SeqId> = dl
            .ids
            .iter()
            .map(|id| replace_local_id(id, &dl.title, is_db))
            .collect();
        let ids = seq_id_list(&ids, &generated);
        let mut all_ids = Vec::new();
        let mut taxid = 0;
        let mut taxids: Vec<i64> = Vec::new();
        match &dl.set {
            Some(set) if !set.is_empty() => {
                for d in set {
                    all_ids.push(seq_id_list(&d.seqids, &generated));
                }
                for d in set {
                    if let Some(t) = d.taxid {
                        if t != 0 {
                            taxid = t;
                            break;
                        }
                    }
                }
                for d in set {
                    if let Some(t) = d.taxid {
                        if t != 0 && !taxids.contains(&t) {
                            taxids.push(t);
                        }
                    }
                }
                taxids.sort_unstable();
            }
            _ => {
                all_ids.push(dl.ids.iter().map(|id| replace_local_id(id, &dl.title, false)).collect());
            }
        }
        SubjectInfo { ids, all_ids, taxid, taxids }
    }
}

/// Port of s_ReplaceLocalId (tabular.cpp): a local id becomes the first token of the title
/// (CAlignFormatUtil::GetTitle) unless `parse_local` or the title is empty.
fn replace_local_id(id: &SeqId, title: &str, parse_local: bool) -> SeqId {
    match id {
        SeqId::Local(o) => {
            let full = format!("{} ", title);
            let mut token = if title.is_empty() { String::new() } else { full.split(' ').next().unwrap().to_string() };
            if token.is_empty() || parse_local {
                token = o.as_string();
            }
            SeqId::Local(ObjectId::Str(token))
        }
        _ => id.clone(),
    }
}

/// Port of CShowBlastDefline::GetSeqIdList: `gnl|BL_ORD_ID` and `lcl|Subject_` ids become local
/// ids holding the first token of the generated defline.
fn seq_id_list(ids: &[SeqId], generated: &[u8]) -> Vec<SeqId> {
    ids.iter()
        .map(|id| {
            let fasta = id.as_fasta();
            if (matches!(id, SeqId::General { .. }) && fasta.contains("gnl|BL_ORD_ID")) || fasta.contains("lcl|Subject_") {
                let tok = generated.split(|&c| c == b' ').next().unwrap_or(b"");
                if !tok.is_empty() {
                    return SeqId::Local(ObjectId::Str(String::from_utf8_lossy(tok).into_owned()));
                }
            }
            id.clone()
        })
        .collect()
}

#[derive(Clone, Copy)]
enum IdKind {
    Full,
    Acc,
    AccVer,
    Gi,
}

/// Port of s_GetSeqIdListString (tabular.cpp) / CShowBlastDefline::GetSeqIdListString.
fn seqid_list_string(ids: &[SeqId], kind: IdKind) -> Vec<u8> {
    let s = match kind {
        IdKind::Full => {
            let mut s = String::new();
            let mut found_gi = false;
            if let Some(gi) = ids.iter().find(|i| i.is_gi()) {
                s.push_str(&gi.as_fasta());
                found_gi = true;
            }
            if let Some(best) = best_by_text_score(ids) {
                if !best.is_gi() {
                    if found_gi {
                        s.push('|');
                    }
                    if best.is_local() {
                        s.push_str(&best.label_content(false));
                    } else {
                        s.push_str(&best.as_fasta());
                    }
                }
            }
            s
        }
        IdKind::Acc => best_by_text_score(ids).map(|b| b.label_content(false)).unwrap_or_default(),
        IdKind::AccVer => best_by_text_score(ids).map(|b| b.label_content(true)).unwrap_or_default(),
        IdKind::Gi => find_gi(ids).to_string(),
    };
    if s.is_empty() {
        b"Unknown".to_vec()
    } else {
        s.into_bytes()
    }
}

fn join_lists(lists: &[Vec<SeqId>], kind: IdKind) -> Vec<u8> {
    let mut v = Vec::new();
    for (i, l) in lists.iter().enumerate() {
        if i > 0 {
            v.push(b';');
        }
        v.extend_from_slice(&seqid_list_string(l, kind));
    }
    v
}

/// Port of Blast_HSPGetQueryCoverage followed by the (int) cast of x_SetQueryCovSeqalign.
pub fn hsp_coverage_pct(query_span: i32, query_len: i32) -> i32 {
    if query_len <= 0 {
        return 0;
    }
    let mut pct = 100.0 * query_span as f64 / query_len as f64;
    if pct < 99.0 {
        pct += 0.5;
    }
    pct as i32
}

/// Port of CAlignFormatUtil::GetMasterCoverage + the seq_percent_coverage computation of
/// CBlastFormatUtil::InsertSubjectScores.
pub fn master_coverage_pct(hl: &HspList, query_len: i32) -> i32 {
    let mut ranges: Vec<(i32, i32)> = hl.hsps.iter().map(|h| (h.query.offset, h.query.end - 1)).collect();
    ranges.sort_by_key(|r| r.0);
    let mut merged: Vec<(i32, i32)> = Vec::new();
    for r in ranges {
        match merged.last_mut() {
            Some(prev) if prev.0 <= r.1 && r.0 <= prev.1 => {
                *prev = (prev.0.min(r.0), prev.1.max(r.1));
            }
            _ => merged.push(r),
        }
    }
    let covered: i32 = merged.iter().map(|r| r.1 - r.0 + 1).sum();
    if covered == 0 || query_len <= 0 {
        return -1;
    }
    let mut pct = 100.0 * covered as f64 / query_len as f64;
    if pct < 99.0 {
        pct += 0.5;
    }
    pct as i32
}
