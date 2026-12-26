//! Line wrapping used by the pairwise report.

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Score {
    Forced,
    Punct,
    Comma,
    Space,
    Newline,
}

fn is_space(c: u8) -> bool {
    (0x09..=0x0D).contains(&c) || c == b' '
}

/// Port of NStr::WrapIt with fWrap_FlatFile, no prefixes, no HTML.
pub fn wrap_flat(s: &[u8], width: usize) -> Vec<Vec<u8>> {
    let len = s.len();
    let at = |i: usize| -> u8 { if i < len { s[i] } else { 0 } };
    let mut lines = Vec::new();
    let mut pos = 0usize;
    let mut nl_pos = 0usize;
    while pos < len {
        let mut column = 0usize;
        let column0 = 0usize;
        let mut best_pos: Option<usize> = None;
        let mut best_score = Score::Forced;
        let mut has_backspace = false;
        let mut pos0 = pos;
        if nl_pos <= pos {
            nl_pos = s[pos..].iter().position(|&c| c == b'\n').map_or(len, |p| p + pos);
        }
        if column + (nl_pos - pos) <= width {
            pos0 = nl_pos;
        }
        let mut pos2 = pos0;
        while pos2 < len && column <= width {
            let mut score = Score::Forced;
            let mut score_pos = pos2;
            let c = s[pos2];
            if c == b'\n' {
                best_pos = Some(pos2);
                best_score = Score::Newline;
                break;
            } else if is_space(c) {
                score = Score::Space;
            } else if c == b',' && column < width && score_pos < len - 1 {
                score = Score::Comma;
                score_pos += 1;
            } else if c == b'-' && score_pos < len - 1 && column < width {
                score = Score::Punct;
                score_pos += 1;
            }
            if score >= best_score && score_pos > pos0 {
                best_pos = Some(score_pos);
                best_score = score;
            }
            while pos2 < len - 1 && s[pos2 + 1] == 8 {
                pos2 += 1;
                if column > column0 {
                    column -= 1;
                }
                has_backspace = true;
            }
            pos2 += 1;
            column += 1;
        }
        if best_score != Score::Newline && column <= width && best_pos != Some(len) {
            best_pos = Some(len);
            has_backspace = true;
        }
        let best = best_pos.expect("NStr::Wrap: no break position");
        let mut line: Vec<u8> = Vec::new();
        let mut begin = pos;
        let end = best;
        if has_backspace {
            while let Some(off) = s[begin..end].iter().position(|&c| c == 8) {
                let bs = begin + off;
                if bs != begin {
                    line.extend_from_slice(&s[begin..bs - 1]);
                } else if !line.is_empty() {
                    line.pop();
                }
                begin = bs + 1;
            }
        }
        if begin != end {
            line.extend_from_slice(&s[begin..end]);
        }
        pos = best;
        if best_score == Score::Space {
            while at(pos) == b' ' {
                pos += 1;
            }
            if at(pos) == b'\n' {
                pos += 1;
            }
        }
        if best_score == Score::Newline {
            pos += 1;
        }
        while pos < len && s[pos] == 8 {
            pos += 1;
        }
        lines.push(line);
    }
    lines
}

/// Port of CAlignFormatUtil::x_WrapOutputLine (each wrapped line followed by "\n").
pub fn write_wrapped(out: &mut Vec<u8>, s: &[u8], width: usize) {
    for l in wrap_flat(s, width) {
        out.extend_from_slice(&l);
        out.push(b'\n');
    }
}

/// Port of s_WrapOutputLine (showalign.cpp): break after the first whitespace at or past
/// every 60th character.
pub fn write_wrapped_60(out: &mut Vec<u8>, s: &[u8]) {
    const LINE_LEN: usize = 60;
    if s.len() <= LINE_LEN {
        out.extend_from_slice(s);
        return;
    }
    let mut do_wrap = false;
    for (i, &c) in s.iter().enumerate() {
        if i > 0 && i % LINE_LEN == 0 {
            do_wrap = true;
        }
        out.push(c);
        if do_wrap && is_c_space(c) {
            out.push(b'\n');
            do_wrap = false;
        }
    }
}

/// C `isspace` in the "C" locale.
fn is_c_space(c: u8) -> bool {
    is_space(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flat_wrap_matches_blast_query_line() {
        let s = b"UniRef50_A0A453LAS9 E3 ubiquitin-protein ligase ARIH1-like UBA-like domain-containing protein n=2 Tax=Triticeae TaxID=147389 RepID=A0A453LAS9_AEGTS";
        let lines = wrap_flat(s, 68);
        assert_eq!(lines[0], b"UniRef50_A0A453LAS9 E3 ubiquitin-protein ligase ARIH1-like UBA-like".to_vec());
        assert_eq!(lines[1], b"domain-containing protein n=2 Tax=Triticeae TaxID=147389".to_vec());
        assert_eq!(lines[2], b"RepID=A0A453LAS9_AEGTS".to_vec());
        assert!(wrap_flat(b"", 68).is_empty());
    }
}
