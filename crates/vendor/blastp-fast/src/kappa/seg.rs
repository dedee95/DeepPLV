//! SEG low-complexity masking as blast_kappa.c applies it to subjects
//! (s_DoSegSequenceData: filter string "S 10 1.8 2.1", BlastSetUp_Filter with overlaps on,
//! SeqBufferSeg and Blast_MaskTheResidues). Port of blast_seg.c.

use super::seg_lnfact::LNFACT;

const FENCE_SENTRY: u8 = 201;
const ALPHASIZE: usize = 20;
#[allow(clippy::excessive_precision)]
const LN20: f64 = 2.9957322735539909;
const LN2: f64 = std::f64::consts::LN_2;
const MASK_RESIDUE: u8 = 21;

#[allow(clippy::approx_constant)]
const LOG_WIN10: [f64; 11] = [
    0.0,
    -2.30258509,
    -1.60943791,
    -1.203982804,
    -0.91629073,
    -0.6931478,
    -0.510825623,
    -0.356674944,
    -0.22314355,
    -0.105360515,
    0.0,
];

/// SegParameters.
#[derive(Clone, Copy, Debug)]
pub struct SegParams {
    pub window: i32,
    pub locut: f64,
    pub hicut: f64,
    pub maxtrim: i32,
    pub maxbogus: i32,
    pub overlaps: bool,
}

impl SegParams {
    /// SegParametersNewAa + the overrides of BlastSetUp_Filter for "S 10 1.8 2.1".
    pub fn kappa() -> SegParams {
        SegParams { window: 10, locut: 1.8, hicut: 2.1, maxtrim: 50, maxbogus: 2, overlaps: true }
    }
}

/// s_AA20alphaStd: (alphaflag, alphaindex) for an NCBIstdaa letter.
#[inline]
fn alpha(c: u8) -> (bool, usize) {
    static TABLE: [(bool, u8); 128] = {
        let mut t = [(true, 20u8); 128];
        let mut c = 0usize;
        let mut i = 0u8;
        while c < 128 {
            if c == 1 || (c >= 3 && c <= 20) || c == 22 {
                t[c] = (false, i);
                i += 1;
            }
            c += 1;
        }
        t
    };
    let (f, i) = TABLE[c as usize];
    (f, i as usize)
}

/// SSequence window over the shared buffer.
struct Win {
    base: usize,
    start: i32,
    length: i32,
    parent_len: i32,
    bogus: i32,
    entropy: f64,
    composition: [i32; ALPHASIZE + 1],
    state: [i32; ALPHASIZE + 1],
}

/// Port of s_OpenWin (+ s_StateOn / s_CompOn).
fn open_win(buf: &[u8], parent_base: usize, parent_len: i32, start: i32, length: i32) -> Win {
    assert!(start >= 0 && length >= 0 && start + length <= parent_len, "s_OpenWin out of range");
    let base = parent_base + start as usize;
    let mut w = Win {
        base,
        start,
        length,
        parent_len,
        bogus: 0,
        entropy: -2.0,
        composition: [0; ALPHASIZE + 1],
        state: [0; ALPHASIZE + 1],
    };
    for &letter in &buf[base..base + length as usize] {
        let (flag, idx) = alpha(letter);
        if !flag {
            w.composition[idx] += 1;
        } else {
            w.bogus += 1;
        }
    }
    let mut nel = 0;
    for letter in 0..ALPHASIZE {
        let c = w.composition[letter];
        if c != 0 {
            w.state[nel] = c;
            nel += 1;
        }
    }
    w.state[..nel].sort_unstable_by(|a, b| b.cmp(a));
    w
}

/// Port of s_Entropy.
fn entropy(sv: &[i32; ALPHASIZE + 1]) -> f64 {
    let mut total = 0;
    let mut i = 0;
    while sv[i] != 0 {
        total += sv[i];
        i += 1;
    }
    if total == 0 {
        return 0.0;
    }
    let mut ent = 0.0;
    i = 0;
    if total == 10 {
        while sv[i] != 0 {
            ent += (sv[i] as f64) * LOG_WIN10[sv[i] as usize] / LN2;
            i += 1;
        }
    } else {
        while sv[i] != 0 {
            ent += (sv[i] as f64) * ((sv[i] as f64) / (total as f64)).ln() / LN2;
            i += 1;
        }
    }
    (ent / total as f64).abs()
}

/// Port of s_DecrementSV.
fn decrement_sv(sv: &mut [i32; ALPHASIZE + 1], class: i32) {
    let mut k = 0;
    loop {
        let svi = sv[k];
        k += 1;
        if svi == 0 {
            break;
        }
        if svi == class && sv[k] < class {
            sv[k - 1] = svi - 1;
            break;
        }
    }
}

/// Port of s_IncrementSV.
fn increment_sv(sv: &mut [i32; ALPHASIZE + 1], class: i32) {
    let mut k = 0;
    loop {
        let v = sv[k];
        k += 1;
        if v == class {
            sv[k - 1] += 1;
            break;
        }
    }
}

/// Port of s_ShiftWin1.
fn shift_win1(buf: &[u8], w: &mut Win) -> bool {
    let len = w.length as usize;
    if buf.get(w.base + len).copied().unwrap_or(0) == FENCE_SENTRY {
        return false;
    }
    w.start += 1;
    if w.start + w.length > w.parent_len {
        w.start -= 1;
        return false;
    }
    let (flag, idx) = alpha(buf[w.base]);
    if !flag {
        let c = w.composition[idx];
        w.composition[idx] -= 1;
        decrement_sv(&mut w.state, c);
    } else {
        w.bogus -= 1;
    }
    let (flag, idx) = alpha(buf[w.base + len]);
    w.base += 1;
    if !flag {
        let c = w.composition[idx];
        w.composition[idx] += 1;
        increment_sv(&mut w.state, c);
    } else {
        w.bogus += 1;
    }
    if w.entropy > -2.0 {
        w.entropy = entropy(&w.state);
    }
    true
}

/// Port of s_SeqEntropy.
fn seq_entropy(buf: &[u8], base: usize, len: i32, window: i32, maxbogus: i32) -> Option<Vec<f64>> {
    let downset = (window + 1) / 2 - 1;
    let upset = window - downset;
    if window > len {
        return None;
    }
    let mut h = vec![-1.0f64; len as usize];
    let mut win = open_win(buf, base, len, 0, window);
    win.entropy = entropy(&win.state);
    let first = downset;
    let last = len - upset;
    let mut i = first;
    while i <= last {
        if win.bogus > maxbogus {
            h[i as usize] = -1.0;
        } else {
            h[i as usize] = win.entropy;
        }
        shift_win1(buf, &mut win);
        i += 1;
    }
    Some(h)
}

/// Port of s_FindLow.
fn find_low(i: i32, limit: i32, hicut: f64, h: &[f64]) -> i32 {
    let mut j = i;
    while j >= limit {
        if h[j as usize] == -1.0 || h[j as usize] > hicut {
            break;
        }
        j -= 1;
    }
    j + 1
}

/// Port of s_FindHigh.
fn find_high(i: i32, limit: i32, hicut: f64, h: &[f64]) -> i32 {
    let mut j = i;
    while j <= limit {
        if h[j as usize] == -1.0 || h[j as usize] > hicut {
            break;
        }
        j += 1;
    }
    j - 1
}

/// Port of s_lnfact.
fn lnfact(n: i32) -> f64 {
    if (n as usize) < LNFACT.len() {
        LNFACT[n as usize]
    } else {
        let n = n as f64;
        (n + 0.5) * n.ln() - n + 0.9189385332
    }
}

/// Port of s_LnPerm.
fn ln_perm(sv: &[i32; ALPHASIZE + 1], window_length: i32) -> f64 {
    let mut ans = lnfact(window_length);
    let mut i = 0;
    while sv[i] != 0 {
        ans -= lnfact(sv[i]);
        i += 1;
    }
    ans
}

/// Port of s_LnAss.
fn ln_ass(sv: &[i32; ALPHASIZE + 1], alphasize: i32) -> f64 {
    let mut ans = LNFACT[alphasize as usize];
    if sv[0] == 0 {
        return ans;
    }
    let mut total = alphasize;
    let mut class = 1;
    let mut svi = sv[0];
    let mut svim1 = sv[0];
    let mut idx = 0usize;
    let mut i = 0;
    loop {
        i += 1;
        if i == alphasize {
            ans -= lnfact(class);
            break;
        }
        idx += 1;
        svi = sv[idx];
        if svi == svim1 {
            class += 1;
        } else {
            total -= class;
            ans -= lnfact(class);
            if svi == 0 {
                ans -= lnfact(total);
                break;
            }
            class = 1;
        }
        svim1 = svi;
    }
    let _ = svi;
    ans
}

/// Port of s_GetProb.
fn get_prob(sv: &[i32; ALPHASIZE + 1], total: i32) -> f64 {
    let totseq = (total as f64) * LN20;
    let ans1 = ln_ass(sv, ALPHASIZE as i32);
    let mut ans2 = 0.0;
    if ans1 > -100000.0 && sv[0] != i32::MIN {
        ans2 = ln_perm(sv, total);
    }
    ans1 + ans2 - totseq
}

/// Port of s_Trim. `seq` is the window (base, len) being trimmed.
fn trim(buf: &[u8], base: usize, len: i32, leftend: &mut i32, rightend: &mut i32, p: &SegParams) {
    let mut lend = 0;
    let mut rend = len - 1;
    let mut minlen = 1;
    if len - p.maxtrim > minlen {
        minlen = len - p.maxtrim;
    }
    let mut minprob = 1.0;
    let mut l = len;
    while l > minlen {
        let mut win = open_win(buf, base, len, 0, l);
        let mut i = 0;
        let mut shift = true;
        while shift {
            let prob = get_prob(&win.state, l);
            if prob < minprob {
                minprob = prob;
                lend = i;
                rend = l + i - 1;
            }
            shift = shift_win1(buf, &mut win);
            i += 1;
        }
        l -= 1;
    }
    *leftend += lend;
    *rightend -= len - rend - 1;
}

/// SSeg.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Seg {
    begin: i32,
    end: i32,
}

/// Port of s_SegSeq. `segs` is the C linked list with index 0 as head.
fn seg_seq(buf: &[u8], base: usize, len: i32, p: &SegParams, segs: &mut Vec<Seg>, offset: i32) {
    if p.window <= 0 {
        return;
    }
    let window = p.window;
    let locut = p.locut.max(0.0);
    let hicut = p.hicut.max(0.0);
    let downset = (window + 1) / 2 - 1;
    let upset = window - downset;
    let h = match seq_entropy(buf, base, len, window, p.maxbogus) {
        Some(h) => h,
        None => return,
    };
    let first = downset;
    let last = len - upset;
    let mut lowlim = first;
    let mut i = first;
    while i <= last {
        let hi = h[i as usize];
        if hi <= locut && hi != -1.0 {
            let loi = find_low(i, lowlim, hicut, &h);
            let hii = find_high(i, last, hicut, &h);
            let mut leftend = loi - downset;
            let mut rightend = hii + upset - 1;
            let tlen = rightend - leftend + 1;
            assert!(leftend >= 0 && tlen >= 0 && leftend + tlen <= len, "s_OpenWin out of range");
            trim(buf, base + leftend as usize, tlen, &mut leftend, &mut rightend, p);
            if i + upset - 1 < leftend {
                let lend = loi - downset;
                let rend = leftend - 1;
                let mut leftsegs = Vec::new();
                seg_seq(buf, base + lend as usize, rend - lend + 1, p, &mut leftsegs, offset + lend);
                if let Some(&head) = leftsegs.first() {
                    segs.insert(0, head);
                }
            }
            segs.insert(0, Seg { begin: leftend + offset, end: rightend + offset });
            i = hii.min(rightend + downset);
            lowlim = i + 1;
        }
        i += 1;
    }
}

/// Port of s_MergeSegs (hilenmin = 0).
fn merge_segs(len: i32, segs: &mut Vec<Seg>) {
    if segs.is_empty() {
        return;
    }
    let hilenmin = 0;
    if len - 1 - segs[0].end < hilenmin {
        segs[0].end = len - 1;
    }
    let mut s = 0;
    while s + 1 < segs.len() {
        let next = segs[s + 1];
        if segs[s].begin - next.end - 1 < hilenmin {
            if segs[s].end < next.end {
                segs[s].end = next.end;
            }
            if segs[s].begin > next.begin {
                segs[s].begin = next.begin;
            }
            segs.remove(s + 1);
        } else {
            s += 1;
        }
    }
    if segs[s].begin < hilenmin {
        segs[s].begin = 0;
    }
}

/// SeqBufferSeg: returns the masked (left, right) ranges (inclusive) in BlastSeqLoc order.
pub fn seq_buffer_seg(seq: &[u8], p: &SegParams) -> Vec<(i32, i32)> {
    let mut segs = Vec::new();
    seg_seq(seq, 0, seq.len() as i32, p, &mut segs, 0);
    if p.overlaps {
        merge_segs(seq.len() as i32, &mut segs);
    }
    segs.iter().rev().map(|s| (s.begin, s.end)).collect()
}

/// s_DoSegSequenceData (protein): masks low-complexity residues with X in place and returns
/// whether any mask was found (`is_seq_biased`).
pub fn seg_mask_subject(seq: &mut [u8]) -> bool {
    let locs = seq_buffer_seg(seq, &SegParams::kappa());
    for &(l, r) in &locs {
        for x in &mut seq[l as usize..=r as usize] {
            *x = MASK_RESIDUE;
        }
    }
    !locs.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alphabet::encode;

    #[test]
    fn masks_poly_q_run() {
        let mut s = encode(b"MKTAYIAKQRQISFVKSHFSRQQQQQQQQQQQQQQQQQQQQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWUAAQALLASGRSLLAEN");
        let orig = s.clone();
        assert!(seg_mask_subject(&mut s));
        let masked: Vec<usize> = (0..s.len()).filter(|&i| s[i] != orig[i]).collect();
        assert!(!masked.is_empty());
        assert!(masked.iter().all(|&i| (15..50).contains(&i)));
    }

    #[test]
    fn short_sequence_untouched() {
        let mut s = encode(b"QQQQQQQQ");
        assert!(!seg_mask_subject(&mut s));
    }
}
