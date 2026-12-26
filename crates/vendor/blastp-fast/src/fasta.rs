//! Query / subject FASTA parsing with blastp 2.9.0 semantics: CBlastFastaInputSource driving
//! CFastaReader with fNoParseID | fDLOptional | fAssumeProt | fHyphensIgnoreAndWarn |
//! fDisableNoResidues | fQuickIDCheck (objtools/readers/fasta.cpp, fasta_reader_utils.cpp).

use crate::alphabet::encode_residue;
use crate::types::Query;

/// kSeqLenThreshold2Guess (blast_input.hpp): shorter sequences are never type-guessed.
const SEQ_LEN_THRESHOLD_2_GUESS: usize = 25;

/// Result of reading a FASTA stream.
#[derive(Debug, Default)]
pub struct ParsedFasta {
    pub queries: Vec<Query>,
    /// Reader warnings, verbatim as blastp prints them on stderr.
    pub warnings: Vec<String>,
}

/// Read a FASTA file as blastp reads `-query` (local ids `Query_N`).
pub fn read_query_file(path: &str) -> Result<ParsedFasta, String> {
    let data = std::fs::read(path).map_err(|e| format!("cannot read {}: {}", path, e))?;
    parse_fasta(&data, "Query_")
}

struct Lines<'a> {
    data: &'a [u8],
    pos: usize,
    line_no: usize,
}

impl<'a> Lines<'a> {
    fn at_eof(&self) -> bool {
        self.pos >= self.data.len()
    }
    fn peek_char(&self) -> u8 {
        self.data[self.pos]
    }
    fn next_line(&mut self) -> &'a [u8] {
        let rest = &self.data[self.pos..];
        let (line, adv) = match rest.iter().position(|&c| c == b'\n') {
            Some(i) => (&rest[..i], i + 1),
            None => (rest, rest.len()),
        };
        self.pos += adv;
        self.line_no += 1;
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        line
    }
}

fn is_space(c: u8) -> bool {
    c == b' ' || (0x09..=0x0d).contains(&c)
}

/// NStr::TruncateSpaces (both ends).
fn trim(s: &[u8]) -> &[u8] {
    let a = s.iter().position(|&c| !is_space(c)).unwrap_or(s.len());
    let b = s.iter().rposition(|&c| !is_space(c)).map(|p| p + 1).unwrap_or(a);
    &s[a..b.max(a)]
}

/// Port of CFastaDeflineReader::ParseDefline (fNoParseID) + CFastaReader::ParseTitle.
fn parse_defline(line: &[u8]) -> Result<String, String> {
    let len = line.len();
    if len <= 1 || line[1..].iter().all(|&c| is_space(c)) {
        return Ok(String::new());
    }
    let mut start = 1;
    while start < len && is_space(line[start]) {
        start += 1;
    }
    if start >= len {
        return Ok(String::new());
    }
    let mut end = start + 1;
    while end < len && line[end] >= b' ' {
        end += 1;
    }
    let title = trim(&line[start..end]);
    String::from_utf8(title.to_vec()).map_err(|_| "FASTA defline is not valid UTF-8".to_string())
}

/// Port of CFastaReader::CheckDataLine for a protein reader that ignores hyphens.
fn check_data_line(s: &[u8], line_no: usize) -> Result<(), String> {
    let len_to_check = s.len().min(70);
    let (mut good, mut bad) = (0usize, 0usize);
    for &c in &s[..len_to_check] {
        if c.is_ascii_alphabetic() || c == b'*' {
            good += 1;
        } else if c == b'-' || is_space(c) || c.is_ascii_digit() {
        } else if c == b';' {
            break;
        } else {
            bad += 1;
        }
    }
    if bad >= good / 3 && (len_to_check > 3 || good == 0 || bad > good) {
        return Err(format!(
            "CFastaReader: Near line {}, there's a line that doesn't look like plausible data, but it's not marked as defline or comment.",
            line_no
        ));
    }
    Ok(())
}

/// Port of CBadResiduesException::SBadResiduePositions::ConvertBadIndexesToString (one line).
fn bad_positions_string(line_no: usize, bad: &[usize]) -> String {
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for &i in bad {
        match ranges.last_mut() {
            Some(r) if i == r.1 + 1 => r.1 += 1,
            _ => ranges.push((i, i)),
        }
    }
    let mut out = format!("On line {}: ", line_no);
    for (k, r) in ranges.iter().enumerate() {
        if k > 0 {
            out.push_str(", ");
        }
        out.push_str(&(r.0 + 1).to_string());
        if r.0 != r.1 {
            out.push('-');
            out.push_str(&(r.1 + 1).to_string());
        }
    }
    out
}

/// Port of CFastaReader::ParseDataLine for proteins (residues are upper-cased; lower case only
/// matters for -lcase_masking, which is not supported).
fn parse_data_line(s: &[u8], line_no: usize, seq: &mut Vec<u8>, warnings: &mut Vec<String>) {
    let mut hyphen = false;
    let mut bad = Vec::new();
    for (pos, &c) in s.iter().enumerate() {
        match c {
            b'A'..=b'Z' | b'*' => seq.push(c),
            b'a'..=b'z' => seq.push(c.to_ascii_uppercase()),
            b'-' => hyphen = true,
            b';' => break,
            b'\t' | b'\n' | 0x0b | 0x0c | b'\r' | b' ' => {}
            _ => bad.push(pos),
        }
    }
    if hyphen {
        warnings.push(format!("CFastaReader: Hyphens are invalid and will be ignored around line {}", line_no));
    }
    if !bad.is_empty() {
        warnings.push(format!(
            "FASTA-Reader: Ignoring invalid residues at position(s): {}",
            bad_positions_string(line_no, &bad)
        ));
    }
}

#[derive(PartialEq, Eq, Debug)]
enum SeqType {
    Nucleotide,
    Protein,
    Undefined,
}

/// Port of CFormatGuess::SequenceType with eST_Default strictness (falls through to strict).
fn guess_sequence_type(s: &[u8]) -> SeqType {
    let (mut main_nuc, mut ambig, mut bad_nuc, mut aa, mut exotic_aa, mut bad_aa) = (0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
    for &c in s {
        let u = c.to_ascii_uppercase();
        let is_main_nuc = b"ACGNTU".contains(&u) || c == b'-';
        let is_ambig = b"BDHKMRSVWY".contains(&u);
        let space_or_digit = is_space(c) || c.is_ascii_digit();
        if is_main_nuc {
            main_nuc += 1;
        } else if is_ambig {
            ambig += 1;
        } else if !space_or_digit {
            bad_nuc += 1;
        }
        let is_prot = b"ACDEFGHIKLMNPQRSTVWYBZX".contains(&u) || c == b'-' || c == b'*';
        if is_prot {
            aa += 1;
        } else if c.is_ascii_alphabetic() {
            exotic_aa += 1;
        } else if !space_or_digit {
            bad_aa += 1;
        }
    }
    if bad_nuc + ambig <= main_nuc / 9 || (bad_nuc + ambig <= main_nuc / 3 && bad_nuc <= (main_nuc + ambig) / 19) {
        return SeqType::Nucleotide;
    } else if bad_aa + exotic_aa <= aa / 9 {
        return SeqType::Protein;
    }
    if bad_nuc == 0 && ambig <= main_nuc / 3 {
        return SeqType::Nucleotide;
    } else if bad_aa == 0 && exotic_aa <= aa / 9 {
        return SeqType::Protein;
    }
    SeqType::Undefined
}

/// Parse FASTA input the way blastp 2.9.0 reads `-query` / `-subject`. `id_prefix` is the local
/// id prefix ("Query_" or "Subject_"); sequences without a title get id `<prefix><ordinal>`.
pub fn parse_fasta(data: &[u8], id_prefix: &str) -> Result<ParsedFasta, String> {
    let mut lines = Lines { data, pos: 0, line_no: 0 };
    let mut out = ParsedFasta::default();
    let mut ordinal = 0usize;
    while !lines.at_eof() {
        let mut need_defline = true;
        let mut title = String::new();
        let mut raw: Vec<u8> = Vec::new();
        while !lines.at_eof() {
            if lines.peek_char() == b'>' {
                let save = (lines.pos, lines.line_no);
                let l = lines.next_line();
                if l.starts_with(b">?") {
                    return Err(format!("FASTA gap lines ('>?') are not supported (line {})", lines.line_no));
                }
                if need_defline {
                    title = parse_defline(l)?;
                    need_defline = false;
                    continue;
                }
                lines.pos = save.0;
                lines.line_no = save.1;
                break;
            }
            let l = trim(lines.next_line());
            if l.is_empty() {
                continue;
            }
            let c = l[0];
            if c == b'!' || c == b'#' || c == b';' {
                continue;
            }
            need_defline = false;
            if l.starts_with(b">?") {
                return Err(format!("FASTA gap lines ('>?') are not supported (line {})", lines.line_no));
            }
            if raw.is_empty() {
                check_data_line(l, lines.line_no)?;
            }
            parse_data_line(l, lines.line_no, &mut raw, &mut out.warnings);
        }
        if need_defline {
            if out.queries.is_empty() {
                return Err(format!("CFastaReader: Expected defline around line {}", lines.line_no));
            }
            break;
        }
        ordinal += 1;
        if raw.len() >= SEQ_LEN_THRESHOLD_2_GUESS {
            let n = raw.len().min(4096);
            if guess_sequence_type(&raw[..n]) == SeqType::Nucleotide {
                return Err("Nucleotide FASTA provided for protein sequence".into());
            }
        }
        let id = match title.split(' ').next() {
            Some(t) if !t.is_empty() => t.to_string(),
            _ => format!("{}{}", id_prefix, ordinal),
        };
        let seq = raw.iter().map(|&c| encode_residue(c)).collect();
        out.queries.push(Query { id, title, seq });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::decode;

    #[test]
    fn blastp_reader_semantics() {
        let input = b">sp|P12345|NAME_HUMAN some protein\nMKVLAAGIVALLLAAGCSSSKEETVTEEKPAETTVEAPTS\n>gi|12345|ref|NP_000001.1| thing\nmkvlaagivalllaagcss\n>  lcl|abc  spaced   title  \nMKV*LAA-GIV 12 ALL\n>tab\there\nMKVLA1AGIV\n>\nMKVLAAGIVALL\nMKVLAAGIVALL\n; comment\n# hash\nMKVL\n>empty\n>after_empty\nMKVLAAGIVAL\n";
        let p = parse_fasta(input, "Query_").unwrap();
        let q = &p.queries;
        assert_eq!(q.len(), 7);
        assert_eq!(q[0].id, "sp|P12345|NAME_HUMAN");
        assert_eq!(q[0].title, "sp|P12345|NAME_HUMAN some protein");
        assert_eq!(decode(&q[1].seq), b"MKVLAAGIVALLLAAGCSS".to_vec());
        assert_eq!(q[2].title, "lcl|abc  spaced   title");
        assert_eq!(q[2].id, "lcl|abc");
        assert_eq!(decode(&q[2].seq), b"MKV*LAAGIVALL".to_vec());
        assert_eq!(q[3].title, "tab");
        assert_eq!(decode(&q[3].seq), b"MKVLAAGIV".to_vec());
        assert_eq!(q[4].id, "Query_5");
        assert_eq!(q[4].title, "");
        assert_eq!(q[4].seq.len(), 28);
        assert_eq!(q[5].seq.len(), 0);
        assert_eq!(q[6].id, "after_empty");
        assert_eq!(
            p.warnings,
            vec![
                "CFastaReader: Hyphens are invalid and will be ignored around line 6".to_string(),
                "FASTA-Reader: Ignoring invalid residues at position(s): On line 6: 13-14".to_string(),
                "FASTA-Reader: Ignoring invalid residues at position(s): On line 8: 6".to_string(),
            ]
        );
    }

    #[test]
    fn nucleotide_rejected_and_headerless() {
        assert!(parse_fasta(b">x\nACGTACGTACGTACGTACGTACGTACGTAC\n", "Query_").is_err());
        let p = parse_fasta(b"MKVLAAGIV\n", "Query_").unwrap();
        assert_eq!(p.queries[0].id, "Query_1");
        assert!(parse_fasta(b"12345\n", "Query_").is_err());
    }
}
