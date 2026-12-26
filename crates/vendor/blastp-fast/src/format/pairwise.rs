//! `-outfmt 0` pairwise report: ports of CBlastFormat::PrintProlog / PrintOneResultSet /
//! PrintEpilog, CShowBlastDefline (descriptions) and CDisplaySeqalign (alignments).

use super::aln::{AlnRows, DisplayMatrix};
use super::defline::generate_defline;
use super::printf::{fmt_g_alt, percent_match, score_strings, with_commas};
use super::wrap::{write_wrapped, write_wrapped_60};
use crate::db::{best_by_text_score, DbReportInfo, Defline, SeqId, SubjectSource};
use crate::types::{Hsp, HspList, Query, QueryResult};

/// kFormatLineLength (blast_format.hpp).
const LINE_LEN: usize = 68;
/// CDisplaySeqalign line length (m_LineLen default).
const ALN_LINE_LEN: usize = 60;

const REFERENCES: &str = "Reference: Stephen F. Altschul, Thomas L. Madden, Alejandro A.
Schaffer, Jinghui Zhang, Zheng Zhang, Webb Miller, and David J.
Lipman (1997), \"Gapped BLAST and PSI-BLAST: a new generation of
protein database search programs\", Nucleic Acids Res. 25:3389-3402.


Reference for composition-based statistics: Alejandro A. Schaffer,
L. Aravind, Thomas L. Madden, Sergei Shavirin, John L. Spouge, Yuri
I. Wolf, Eugene V. Koonin, and Stephen F. Altschul (2001),
\"Improving the accuracy of PSI-BLAST protein database searches with
composition-based statistics and other refinements\", Nucleic Acids
Res. 29:2994-3005.
";

/// Blast_GumbelBlk fields printed in the footer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Gumbel {
    pub a: f64,
    pub alpha: f64,
    pub sigma: f64,
    pub a_un: f64,
    pub alpha_un: f64,
}

/// Search parameters echoed by the pairwise report.
pub struct PairwiseParams<'a> {
    /// "BLASTP 2.9.0+".
    pub program_version: &'a str,
    pub matrix_name: &'a str,
    pub matrix: &'a DisplayMatrix,
    pub gapped: bool,
    pub gap_open: i32,
    pub gap_extend: i32,
    pub threshold: i32,
    pub window_size: i32,
    /// `-num_descriptions` (default 500).
    pub num_descriptions: usize,
    /// `-num_alignments` (default 250).
    pub num_alignments: usize,
    /// Gumbel parameters (None hides the a / alpha / sigma columns).
    pub gumbel: Option<Gumbel>,
}

fn push(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(s.as_bytes());
}

fn spaces(out: &mut Vec<u8>, n: i64) {
    for _ in 0..n.max(0) {
        out.push(b' ');
    }
}

/// Port of CBlastFormat::PrintProlog (version, references, database summary).
pub fn write_prolog(out: &mut Vec<u8>, params: &PairwiseParams, info: &DbReportInfo) {
    push(out, params.program_version);
    push(out, "\n\n\n");
    push(out, REFERENCES);
    push(out, "\n\n\n");
    let (title, nseq, total) = match info {
        DbReportInfo::Database { title, num_seqs, total_length, .. } => (title.clone(), *num_seqs, *total_length),
        DbReportInfo::Subjects { input, num_seqs, total_length } => {
            (format!("User specified sequence set (Input: {}).", input), *num_seqs, *total_length as i32 as i64)
        }
    };
    push(out, "Database: ");
    write_wrapped(out, title.as_bytes(), LINE_LEN);
    spaces(out, 11);
    push(out, &format!("{} sequences; {} total letters\n\n", with_commas(nseq), with_commas(total)));
}

/// Port of CBlastFormat::PrintEpilog for the pairwise report.
pub fn write_epilog(out: &mut Vec<u8>, params: &PairwiseParams, info: &DbReportInfo) {
    push(out, "\n\n");
    let (def, date, nseq, total) = match info {
        DbReportInfo::Database { title, date, num_seqs, total_length, .. } => {
            (title.clone(), date.clone(), *num_seqs, *total_length)
        }
        DbReportInfo::Subjects { input, num_seqs, total_length } => (
            format!("User specified sequence set (Input: {}).", input),
            "Unknown".to_string(),
            *num_seqs,
            *total_length as i32 as i64,
        ),
    };
    push(out, "  Database: ");
    write_wrapped(out, def.as_bytes(), LINE_LEN);
    push(out, &format!("    Posted date:  {}\n", date));
    push(out, &format!("  Number of letters in database: {}\n", with_commas(total)));
    push(out, &format!("  Number of sequences in database:  {}\n", with_commas(nseq as i32 as i64)));
    push(out, "\n");
    push(out, &format!("\n\nMatrix: {}\n", params.matrix_name));
    if params.gapped {
        push(out, &format!("Gap Penalties: Existence: {}, Extension: {}\n", params.gap_open, params.gap_extend));
    }
    if params.threshold != 0 {
        push(out, &format!("Neighboring words threshold: {}\n", params.threshold));
    }
    if params.window_size != 0 {
        push(out, &format!("Window for multiple hits: {}\n", params.window_size));
    }
}

/// Port of CAlignFormatUtil::PrintKAParameters.
fn write_ka(out: &mut Vec<u8>, lambda: f64, k: f64, h: f64, gapped: bool, gumbel: Option<&Gumbel>) {
    if gapped {
        push(out, "Gapped\n");
    }
    push(out, "Lambda      K        H");
    if gumbel.is_some() {
        push(out, if gapped { "        a         alpha    sigma" } else { "        a         alpha" });
    }
    push(out, "\n");
    let mut vals = vec![lambda, k, h];
    if let Some(g) = gumbel {
        if gapped {
            vals.extend([g.a, g.alpha, g.sigma]);
        } else {
            vals.extend([g.a_un, g.alpha_un]);
        }
    }
    for v in vals {
        push(out, &fmt_g_alt(v, 8, 3));
        push(out, " ");
    }
    push(out, "\n");
}

/// Port of CBlastFormat::x_PrintOneQueryFooter.
fn write_query_footer(out: &mut Vec<u8>, params: &PairwiseParams, result: &QueryResult) {
    let s = &result.stats;
    push(out, "\n");
    write_ka(out, s.ungapped_lambda, s.ungapped_k, s.ungapped_h, false, params.gumbel.as_ref());
    push(out, "\n");
    if params.gapped {
        write_ka(out, s.gapped_lambda, s.gapped_k, s.gapped_h, true, params.gumbel.as_ref());
    }
    push(out, "\n");
    push(out, &format!("Effective search space used: {}\n", s.eff_searchsp));
}

/// Report for one query (CBlastFormat::PrintOneResultSet).
pub fn write_query(
    out: &mut Vec<u8>,
    params: &PairwiseParams,
    query: &Query,
    result: &QueryResult,
    subjects: &dyn SubjectSource,
) -> Result<(), String> {
    push(out, "\n\n");
    push(out, "Query= ");
    let title = query.title.trim_matches(|c: char| c.is_ascii_whitespace());
    write_wrapped(out, title.as_bytes(), LINE_LEN);
    push(out, &format!("\nLength={}\n", query.seq.len()));
    if result.hits.is_empty() {
        push(out, "\n\n***** No hits found *****\n\n\n");
        write_query_footer(out, params, result);
        return Ok(());
    }
    write_descriptions(out, params, result, subjects)?;
    push(out, "\n");
    push(out, "\n");
    for hl in result.hits.iter().take(params.num_alignments) {
        let dl = subjects.defline(hl.oid)?;
        let subj = subjects.seq(hl.oid);
        for (i, hsp) in hl.hsps.iter().enumerate() {
            if i == 0 {
                write_alignment_defline(out, &dl, subj.len());
                push(out, "\n");
            }
            write_hsp(out, params, hsp, &query.seq, subj);
            push(out, "\n");
        }
    }
    write_query_footer(out, params, result);
    Ok(())
}

/// Description line data (CShowBlastDefline::SScoreInfo / x_GetScoreInfoForTable).
struct ScoreInfo {
    bits: String,
    evalue: String,
}

/// Port of CAlignFormatUtil::GetSeqAlignSetCalcParams: the HSP with the highest bit score
/// (first one on ties) provides the bit score and E-value.
fn score_info(hl: &HspList) -> ScoreInfo {
    let mut best: Option<&Hsp> = None;
    let mut highest = 0.0f64;
    for h in &hl.hsps {
        if h.bit_score > highest {
            highest = h.bit_score;
            best = Some(h);
        }
    }
    let (evalue, bits) = match best {
        Some(h) => score_strings(h.evalue, h.bit_score),
        None => score_strings(0.0, 0.0),
    };
    ScoreInfo { bits, evalue }
}

/// Port of CShowBlastDefline::x_InitDeflineTable + x_DisplayDefline (plain text, default flags).
fn write_descriptions(out: &mut Vec<u8>, params: &PairwiseParams, result: &QueryResult, subjects: &dyn SubjectSource) -> Result<(), String> {
    let shown: Vec<&HspList> = result.hits.iter().take(params.num_descriptions).collect();
    let infos: Vec<ScoreInfo> = shown.iter().map(|h| score_info(h)).collect();
    let mut max_score_len = "Max score".len();
    let mut max_evalue_len = "Value".len();
    for s in &infos {
        max_score_len = max_score_len.max(s.bits.len());
        max_evalue_len = max_evalue_len.max(s.evalue.len());
    }
    if params.num_descriptions != 0 {
        spaces(out, (LINE_LEN + 2) as i64);
        push(out, "Score");
        spaces(out, max_score_len as i64 - 5);
        spaces(out, 2);
        spaces(out, 2);
        push(out, "E\n");
        let header = "Sequences producing significant alignments:";
        push(out, header);
        spaces(out, LINE_LEN as i64 - header.len() as i64);
        spaces(out, 1);
        push(out, "(Bits)");
        spaces(out, max_score_len as i64 - 6);
        spaces(out, 2);
        push(out, "Value\n");
        push(out, "\n");
    }
    for (hl, info) in shown.iter().zip(&infos) {
        let dl = subjects.defline(hl.oid)?;
        let mut line_length: i64 = 0;
        if let Some(id) = display_id(&dl) {
            let fasta = id.as_fasta();
            if !(fasta.contains("gnl|BL_ORD_ID") || fasta.contains("lcl|Subject_")) {
                let mut id_str = format!("{} ", id.bare_id());
                if id_str.starts_with("lcl|") {
                    id_str = fasta[4..].to_string();
                }
                push(out, &id_str);
                line_length += id_str.len() as i64;
            }
        }
        let comp = generate_defline(&dl.ids, &dl.title);
        let avail = LINE_LEN as i64 - line_length;
        let shown_comp: Vec<u8> = if comp.len() as i64 + line_length > LINE_LEN as i64 {
            let n = avail - 3;
            let mut v = if n < 0 { comp.clone() } else { comp[..(n as usize).min(comp.len())].to_vec() };
            v.extend_from_slice(b"...");
            v
        } else {
            let n = if avail < 0 { comp.len() } else { (avail as usize).min(comp.len()) };
            comp[..n].to_vec()
        };
        out.extend_from_slice(&shown_comp);
        line_length += shown_comp.len() as i64;
        spaces(out, LINE_LEN as i64 - line_length);
        push(out, "  ");
        push(out, &info.bits);
        spaces(out, max_score_len as i64 - info.bits.len() as i64);
        push(out, "  ");
        push(out, &info.evalue);
        spaces(out, max_evalue_len as i64 - info.evalue.len() as i64);
        push(out, "\n");
    }
    Ok(())
}

/// CAlignFormatUtil::GetDisplayIds: best (CSeq_id::WorstRank) id of the Blast-def-line holding
/// the alignment id (the first one), or of the Bioseq ids when there is no def-line set.
fn display_id(dl: &Defline) -> Option<&SeqId> {
    match &dl.set {
        Some(set) if !set.is_empty() => best_by_text_score(&set[0].seqids),
        _ => best_by_text_score(&dl.ids),
    }
}

/// Port of CAlignFormatUtil::GetLabel(id, eContent) for the `lcl|` branch of x_PrintDefLine.
fn local_label(id: &SeqId) -> String {
    id.label_content(false)
}

/// Port of CDisplaySeqalign::x_PrintDefLine (plain text, default flags).
fn write_alignment_defline(out: &mut Vec<u8>, dl: &Defline, subject_len: usize) {
    let start = out.len();
    match &dl.set {
        Some(set) if !set.is_empty() => {
            for (i, d) in set.iter().enumerate() {
                push(out, if i == 0 { ">" } else { " " });
                if let Some(id) = best_by_text_score(&d.seqids) {
                    let fasta = id.as_fasta();
                    if !fasta.contains("gnl|BL_ORD_ID") || fasta.contains("lcl|Subject_") {
                        if fasta.starts_with("lcl|") {
                            push(out, &local_label(id));
                        } else {
                            push(out, &id.bare_id());
                        }
                    }
                }
                if out.len() - start > 1 {
                    push(out, " ");
                }
                let title: Vec<u8> = match &d.title {
                    Some(t) if !t.is_empty() => t.as_bytes().to_vec(),
                    _ => generate_defline(&dl.ids, &dl.title),
                };
                if !title.is_empty() {
                    write_wrapped_60(out, &title);
                }
                push(out, "\n");
            }
        }
        _ => {
            push(out, ">");
            if let Some(id) = best_by_text_score(&dl.ids) {
                let fasta = id.as_fasta();
                if !(fasta.contains("gnl|BL_ORD_ID") || fasta.contains("lcl|Subject_")) {
                    if fasta.starts_with("lcl|") {
                        push(out, &local_label(id));
                    } else {
                        push(out, &id.bare_id());
                    }
                }
            }
            push(out, " ");
            write_wrapped_60(out, &generate_defline(&dl.ids, &dl.title));
            push(out, "\n");
        }
    }
    push(out, &format!("Length={}\n", subject_len));
}

/// Per-line sequence coordinates of one row (CAlnVec::GetWholeAlnSeqString scrn_lefts/rights,
/// plus-strand rows without end gaps): 0-based (start, stop) for every 60-column line.
fn line_coords(row: &[u8], first: i32, line_len: usize) -> Vec<(i32, i32)> {
    let mut coords = Vec::new();
    let mut pos = first;
    let mut prev_stop = first - 1;
    for chunk in row.chunks(line_len) {
        let n = chunk.iter().filter(|&&c| c != b'-').count() as i32;
        if n > 0 {
            coords.push((pos, pos + n - 1));
            prev_stop = pos + n - 1;
            pos += n;
        } else {
            coords.push((pos, prev_stop));
        }
    }
    coords
}

/// Port of CDisplaySeqalign::x_DisplayAlnvecInfo for one HSP: score line, identities line and
/// the 60-column rows.
fn write_hsp(out: &mut Vec<u8>, params: &PairwiseParams, hsp: &Hsp, query: &[u8], subject: &[u8]) {
    let rows = AlnRows::new(hsp, query, subject);
    let aln_len = rows.len() as i32;
    let mut matches = 0;
    let mut positives = 0;
    let mut middle = rows.subject.clone();
    for (i, slot) in middle.iter_mut().enumerate().take(rows.len()) {
        let (a, b) = (rows.query[i], rows.subject[i]);
        if a == b {
            *slot = b;
            matches += 1;
        } else if params.matrix.get(a, b) > 0 {
            positives += 1;
            *slot = b'+';
        } else {
            *slot = b' ';
        }
    }
    let (_, gaps, _) = rows.lengths();
    let (evalue, bits) = score_strings(hsp.evalue, hsp.bit_score);
    push(out, &format!(" Score = {} bits ({}),  Expect = {}", bits, hsp.score, evalue));
    match hsp.comp_adjustment_method {
        1 => push(out, ", Method: Composition-based stats."),
        2 => push(out, ", Method: Compositional matrix adjust."),
        _ => {}
    }
    push(out, "\n");
    push(
        out,
        &format!(
            " Identities = {}/{} ({}%), Positives = {}/{} ({}%), Gaps = {}/{} ({}%)\n",
            matches,
            aln_len,
            percent_match(matches, aln_len),
            positives + matches,
            aln_len,
            percent_match(positives + matches, aln_len),
            gaps,
            aln_len,
            percent_match(gaps, aln_len)
        ),
    );
    push(out, "\n");

    let max_id_len = 5i64;
    let max_start_len = rows.q_stop.max(rows.s_stop).max(rows.q_start).max(rows.s_start).to_string().len() as i64;
    let qc = line_coords(&rows.query, rows.q_start, ALN_LINE_LEN);
    let sc = line_coords(&rows.subject, rows.s_start, ALN_LINE_LEN);
    let mut prev_stop = [0i32; 2];
    for (li, j) in (0..rows.len()).step_by(ALN_LINE_LEN).enumerate() {
        let end_col = (j + ALN_LINE_LEN).min(rows.len());
        for (r, (label, seq, coords)) in [("Query", &rows.query, &qc), ("Sbjct", &rows.subject, &sc)].into_iter().enumerate() {
            let start = coords[li].0 + 1;
            let end = coords[li].1 + 1;
            push(out, label);
            spaces(out, max_id_len - label.len() as i64 + 2);
            let hide = (j > 0 && end == prev_stop[r]) || (j == 0 && start == 1 && end == 1);
            let start_len = if hide {
                0
            } else {
                let s = start.to_string();
                push(out, &s);
                s.len() as i64
            };
            spaces(out, max_start_len - start_len + 2);
            out.extend_from_slice(&seq[j..end_col]);
            spaces(out, 2);
            if !hide {
                push(out, &end.to_string());
            }
            push(out, "\n");
            if r == 0 {
                spaces(out, max_id_len + 2 + max_start_len + 2);
                out.extend_from_slice(&middle[j..end_col]);
                push(out, "\n");
            }
            prev_stop[r] = end;
        }
        push(out, "\n");
    }
}
