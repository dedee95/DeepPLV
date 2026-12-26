//! In-process minus-strand nucleotide self-alignment for TIR detection backed by `blastn-fast`.

use blastn_fast::alphabet::ascii_to_nt;
use blastn_fast::blastdb::SubjectDb;
use blastn_fast::cli::{DeviceMode, SearchOpts, Strand, Task, TemplateType};
use blastn_fast::dust::DustParams;
use blastn_fast::engine::run_search_records;
use blastn_fast::fasta::FastaRecord;
use blastn_fast::output::{OutFmtKind, OutFmtSpec};

#[derive(Debug, Clone)]
pub struct TirPair {
    pub left_start: usize,
    pub left_end: usize,
    pub right_start: usize,
    pub right_end: usize,
    pub tir_length: usize,
    pub insert_size: usize,
    pub tir_identity: f64,
    pub score: f64,
    pub matches: usize,
    pub total: usize,
    pub gaps: usize,
    pub tir_evalue: f64,
}

#[derive(Debug, Clone)]
pub struct Tsd {
    pub sequence_left: String,
    pub sequence_right: String,
    pub length: usize,
    pub mismatches: usize,
    pub identity: f64,
    pub left_shift: usize,
    pub right_shift: usize,
}

/// Run in-memory minus-strand self-BLASTN matching DeepPLV's exact parameters:
/// `-strand minus -task blastn -word_size 7 -reward 1 -penalty -1 -gapopen 2 -gapextend 1
///  -evalue 10.0 -dust no -soft_masking false -max_target_seqs 10000 -num_threads 1`.
pub fn blastn_self_tir(region_dna: &[u8]) -> Result<Vec<TirPair>, String> {
    if region_dna.len() < 14 {
        return Ok(Vec::new());
    }
    let encoded: Vec<u8> = region_dna.iter().map(|&b| ascii_to_nt(b)).collect();
    let rec = FastaRecord {
        id: "candidate".to_string(),
        title: "candidate".to_string(),
        seq: encoded,
    };
    let queries = vec![rec.clone()];
    let subj_db = SubjectDb::from_records("candidate", vec![rec]);

    let opts = SearchOpts {
        task: Task::Blastn,
        query: String::new(),
        db: None,
        subject: None,
        out: String::new(),
        outfmt: OutFmtSpec {
            kind: OutFmtKind::Tabular6,
            cols: Vec::new(),
            need_btop: false,
            need_seqs: false,
        },
        evalue: 10.0,
        max_target_seqs: 10000,
        max_hsps: None,
        perc_identity: 0.0,
        qcov_hsp_perc: 0.0,
        word_size: 7,
        reward: 1,
        penalty: -1,
        gapopen: 2,
        gapextend: 1,
        xdrop_ungap: 20.0,
        xdrop_gap: 30.0,
        xdrop_gap_final: 100.0,
        ungapped: false,
        strand: Strand::Minus,
        dust: DustParams {
            enabled: false,
            level: 20,
            window: 64,
            linker: 1,
        },
        soft_masking: false,
        template_length: 0,
        template_type: TemplateType::Coding,
        dbsize: None,
        searchsp: None,
        num_threads: 1,
        device: DeviceMode::Cpu,
        gpu_id: 0,
        verbose: false,
    };

    let all_hits = run_search_records(&queries, &subj_db, &opts)?;
    let mut pairs = Vec::new();
    if let Some(hsps) = all_hits.into_iter().next() {
        for h in hsps {
            let ls = h.qstart.min(h.qend);
            let le = h.qstart.max(h.qend);
            let rs = h.sstart.min(h.send);
            let re = h.sstart.max(h.send);
            if le >= rs {
                continue;
            }
            let tir_len = le - ls + 1;
            let insert = rs - le - 1;
            pairs.push(TirPair {
                left_start: ls,
                left_end: le,
                right_start: rs,
                right_end: re,
                tir_length: tir_len,
                insert_size: insert,
                tir_identity: h.pident,
                score: h.bitscore,
                matches: h.nident,
                total: h.length,
                gaps: h.gaps,
                tir_evalue: h.evalue,
            });
        }
    }
    Ok(pairs)
}

fn dinucleotide_entropy(seq: &[u8]) -> f64 {
    if seq.len() < 2 {
        return 0.0;
    }
    let mut counts = [0usize; 16];
    let mut total = 0usize;
    let code = |b: u8| -> Option<usize> {
        match b.to_ascii_uppercase() {
            b'A' => Some(0),
            b'C' => Some(1),
            b'G' => Some(2),
            b'T' => Some(3),
            _ => None,
        }
    };
    for w in seq.windows(2) {
        if let (Some(a), Some(b)) = (code(w[0]), code(w[1])) {
            counts[a * 4 + b] += 1;
            total += 1;
        }
    }
    if total == 0 {
        return 0.0;
    }
    let tf = total as f64;
    let mut h = 0.0f64;
    for &c in &counts {
        if c > 0 {
            let p = c as f64 / tf;
            h -= p * p.log2();
        }
    }
    h
}

fn max_kmer_frac(seq: &[u8], k: usize) -> f64 {
    if seq.len() < k {
        return 0.0;
    }
    let mut best = 0.0f64;
    let mut counts: std::collections::HashMap<&[u8], usize> = std::collections::HashMap::new();
    for phase in 0..k {
        counts.clear();
        let mut total = 0usize;
        let mut i = phase;
        while i + k <= seq.len() {
            let sub = &seq[i..i + k];
            if !sub.contains(&b'N') && !sub.contains(&b'n') {
                *counts.entry(sub).or_insert(0) += 1;
                total += 1;
            }
            i += k;
        }
        if total > 0 {
            if let Some(&mx) = counts.values().max() {
                best = best.max(mx as f64 / total as f64);
            }
        }
    }
    best
}

fn max_tandem_period_fraction(seq: &[u8], max_period: usize) -> f64 {
    if seq.len() < 2 {
        return 0.0;
    }
    let lim = max_period.min(seq.len() - 1);
    let mut best = 0.0f64;
    for p in 1..=lim {
        let mut valid = 0usize;
        let mut eq = 0usize;
        for i in 0..(seq.len() - p) {
            let a = seq[i].to_ascii_uppercase();
            let b = seq[i + p].to_ascii_uppercase();
            if a != b'N' && b != b'N' {
                valid += 1;
                if a == b {
                    eq += 1;
                }
            }
        }
        if valid > 0 {
            best = best.max(eq as f64 / valid as f64);
        }
    }
    best
}

pub fn tir_is_low_complexity(
    seq: &[u8],
    min_entropy: f64,
    max_kmer: f64,
    max_tandem_frac: f64,
    max_tandem_period: usize,
) -> bool {
    if seq.is_empty() || dinucleotide_entropy(seq) < min_entropy {
        return true;
    }
    for k in 1..=4 {
        if max_kmer_frac(seq, k) > max_kmer {
            return true;
        }
    }
    max_tandem_period_fraction(seq, max_tandem_period) > max_tandem_frac
}

pub fn find_tsd(
    left_flank: &[u8],
    right_flank: &[u8],
    k_min: usize,
    k_max: usize,
    max_slide: usize,
) -> Option<Tsd> {
    let left: Vec<u8> = left_flank.iter().map(|b| b.to_ascii_uppercase()).collect();
    let right: Vec<u8> = right_flank.iter().map(|b| b.to_ascii_uppercase()).collect();
    let mut best: Option<Tsd> = None;

    for k in (k_min..=k_max).rev() {
        if k > left.len() || k > right.len() {
            continue;
        }
        let max_mm = if k <= 5 {
            0
        } else if k <= 8 {
            1
        } else {
            2
        };
        for sl in 0..=max_slide {
            if k + sl > left.len() {
                break;
            }
            for sr in 0..=max_slide {
                if k + sr > right.len() {
                    break;
                }
                let lk = &left[left.len() - k - sl..left.len() - sl];
                let rk = &right[sr..sr + k];
                if lk.contains(&b'N') || rk.contains(&b'N') {
                    continue;
                }
                let mm = lk.iter().zip(rk.iter()).filter(|(a, b)| a != b).count();
                if mm <= max_mm {
                    let identity = 100.0 * ((k - mm) as f64) / (k as f64);
                    let better = match &best {
                        None => true,
                        Some(b) => (k, identity) > (b.length, b.identity),
                    };
                    if better {
                        best = Some(Tsd {
                            sequence_left: String::from_utf8_lossy(lk).into_owned(),
                            sequence_right: String::from_utf8_lossy(rk).into_owned(),
                            length: k,
                            mismatches: mm,
                            identity,
                            left_shift: sl,
                            right_shift: sr,
                        });
                    }
                }
            }
        }
        if let Some(ref b) = best {
            if b.length == k {
                return best;
            }
        }
    }
    best
}
