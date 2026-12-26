//! Pairwise alignment rows (the CAlnVec view of a BLAST Dense-seg) and the counts the
//! formatters derive from them.

use crate::alphabet::NCBISTDAA;
use crate::types::{EditOp, Hsp};

/// One HSP laid out as two gapped rows (`-` for gaps), plus the Dense-seg segments.
pub struct AlnRows {
    pub query: Vec<u8>,
    pub subject: Vec<u8>,
    /// 0-based, inclusive.
    pub q_start: i32,
    pub q_stop: i32,
    pub s_start: i32,
    pub s_stop: i32,
    /// Merged segments: (op, length).
    pub segs: Vec<(EditOp, i32)>,
}

impl AlnRows {
    /// Builds the rows from the HSP edit script (Blast_HSPListGetEditScripts / BLAST_GapAlignStructFill
    /// → Dense-seg → CAlnVec::GetWholeAlnSeqString).
    pub fn new(hsp: &Hsp, query: &[u8], subject: &[u8]) -> AlnRows {
        let mut segs: Vec<(EditOp, i32)> = Vec::new();
        match &hsp.gap_info {
            Some(es) => {
                for &(op, n) in &es.ops {
                    if n <= 0 {
                        continue;
                    }
                    match segs.last_mut() {
                        Some((last, len)) if *last == op => *len += n,
                        _ => segs.push((op, n)),
                    }
                }
            }
            None => segs.push((EditOp::Sub, hsp.query.end - hsp.query.offset)),
        }
        let mut q = hsp.query.offset as usize;
        let mut s = hsp.subject.offset as usize;
        let mut qrow = Vec::new();
        let mut srow = Vec::new();
        for &(op, n) in &segs {
            for _ in 0..n {
                match op {
                    EditOp::Sub => {
                        qrow.push(NCBISTDAA[query[q] as usize]);
                        srow.push(NCBISTDAA[subject[s] as usize]);
                        q += 1;
                        s += 1;
                    }
                    EditOp::Del => {
                        qrow.push(b'-');
                        srow.push(NCBISTDAA[subject[s] as usize]);
                        s += 1;
                    }
                    EditOp::Ins => {
                        qrow.push(NCBISTDAA[query[q] as usize]);
                        srow.push(b'-');
                        q += 1;
                    }
                }
            }
        }
        assert!(
            q as i32 == hsp.query.end && s as i32 == hsp.subject.end,
            "edit script does not span the HSP: query {}..{} (script ends {}), subject {}..{} (script ends {})",
            hsp.query.offset,
            hsp.query.end,
            q,
            hsp.subject.offset,
            hsp.subject.end,
            s
        );
        AlnRows {
            query: qrow,
            subject: srow,
            q_start: hsp.query.offset,
            q_stop: hsp.query.end - 1,
            s_start: hsp.subject.offset,
            s_stop: hsp.subject.end - 1,
            segs,
        }
    }

    pub fn len(&self) -> usize {
        self.query.len()
    }

    pub fn is_empty(&self) -> bool {
        self.query.is_empty()
    }

    /// Port of CAlignFormatUtil::GetAlignLengths: (length, gap columns, gap openings).
    pub fn lengths(&self) -> (i32, i32, i32) {
        let mut len = 0;
        let mut gaps = 0;
        let mut opens = 0;
        for &(op, n) in &self.segs {
            len += n;
            if op != EditOp::Sub {
                gaps += n;
                opens += 1;
            }
        }
        (len, gaps, opens)
    }
}

/// GetAsciiProteinMatrix: the display matrix indexed by IUPAC letters (positives, middle line).
pub struct DisplayMatrix {
    m: Vec<i32>,
}

/// k_PSymbol (align_format_util.cpp).
const PSYMBOL: &[u8; 23] = b"ARNDCQEGHILKMFPSTWYVBZX";

impl DisplayMatrix {
    /// Port of CAlignFormatUtil::GetAsciiProteinMatrix; `score(a, b)` takes NCBIstdaa codes and
    /// must return the named standard matrix entries.
    pub fn new(score: impl Fn(u8, u8) -> i32) -> DisplayMatrix {
        let mut m = vec![-1000; 128 * 128];
        let code = |c: u8| NCBISTDAA.iter().position(|&x| x == c).unwrap() as u8;
        for &a in PSYMBOL {
            for &b in PSYMBOL {
                m[a as usize * 128 + b as usize] = score(code(a), code(b));
            }
        }
        for &a in PSYMBOL {
            m[a as usize * 128 + b'*' as usize] = -4;
            m[b'*' as usize * 128 + a as usize] = -4;
        }
        m[b'*' as usize * 128 + b'*' as usize] = 1;
        let cc = m[b'C' as usize * 128 + b'C' as usize];
        m[b'U' as usize * 128 + b'U' as usize] = cc;
        m[b'U' as usize * 128 + b'C' as usize] = cc;
        m[b'C' as usize * 128 + b'U' as usize] = cc;
        DisplayMatrix { m }
    }

    #[inline]
    pub fn get(&self, a: u8, b: u8) -> i32 {
        if a < 128 && b < 128 {
            self.m[a as usize * 128 + b as usize]
        } else {
            -1000
        }
    }
}
