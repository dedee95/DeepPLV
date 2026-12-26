//! In-process Prodigal v2.6.3 metagenomic ORF prediction backed by `prodigal-fast`.
//!
//! Matches `pyrodigal.GeneFinder(meta=True).find_genes(seq)` bit-identically.

use prodigal_fast::gene::finish_genes;
use prodigal_fast::pipeline::{
    meta_eval_into, meta_eval_score, meta_plan, raw_multi_into, EvalScratch, Group, MetaModels,
};
use prodigal_fast::sequence::{codon, tables, EncSeq, Record, A, C, G, T};
use std::sync::OnceLock;

static META_MODELS: OnceLock<MetaModels> = OnceLock::new();

fn models() -> &'static MetaModels {
    META_MODELS.get_or_init(MetaModels::load)
}

#[derive(Debug, Clone)]
pub struct PredictedGene {
    /// 1-based inclusive start within the input slice
    pub begin: usize,
    /// 1-based inclusive end within the input slice
    pub end: usize,
    /// +1 or -1
    pub strand: i8,
    pub partial: bool,
    pub protein: String,
}

fn encode_record(ascii: &[u8]) -> Record {
    let mut seq = Vec::with_capacity(ascii.len());
    let mut useq = Vec::with_capacity(ascii.len());
    let mut gc_cont = 0usize;
    for &b in ascii {
        match b {
            b'A' | b'a' => {
                seq.push(A);
                useq.push(0);
            }
            b'G' | b'g' => {
                seq.push(G);
                useq.push(0);
                gc_cont += 1;
            }
            b'C' | b'c' => {
                seq.push(C);
                useq.push(0);
                gc_cont += 1;
            }
            b'T' | b't' => {
                seq.push(T);
                useq.push(0);
            }
            c if c.is_ascii_alphabetic() => {
                seq.push(C);
                useq.push(1);
            }
            _ => {}
        }
    }
    let len = seq.len();
    let gc = if len > 0 {
        gc_cont as f64 / len as f64
    } else {
        0.0
    };
    Record {
        num: 1,
        header: b"seq".to_vec(),
        seq,
        useq,
        gc,
        masks: Vec::new(),
    }
}

fn translate_gene(
    enc: &EncSeq,
    begin: i32,
    end: i32,
    strand: i32,
    start_edge: i32,
    trans_table: i32,
) -> String {
    let slen = enc.slen as i32;
    let tab = tables(trans_table);
    let mut prot = Vec::with_capacity(((end - begin + 1) / 3).max(0) as usize + 1);
    if strand == 1 {
        let mut j = begin;
        while j < end {
            let p0 = (j - 1) as usize;
            let p1 = j as usize;
            let p2 = (j + 1) as usize;
            if enc.useq[p0] != 0 || enc.useq[p1] != 0 || enc.useq[p2] != 0 {
                prot.push(b'X');
            } else {
                let init = j == begin && start_edge == 0;
                let c = codon(&enc.seq, p0);
                prot.push(if init { tab.aa_init[c] } else { tab.aa[c] });
            }
            j += 3;
        }
    } else {
        let mut j = slen + 1 - end;
        let lim = slen + 1 - begin;
        while j < lim {
            let u0 = (slen - j) as usize;
            let u1 = (slen - 1 - j) as usize;
            let u2 = (slen - 2 - j) as usize;
            if enc.useq[u0] != 0 || enc.useq[u1] != 0 || enc.useq[u2] != 0 {
                prot.push(b'X');
            } else {
                let init = j == slen + 1 - end && start_edge == 0;
                let c = codon(&enc.rseq, (j - 1) as usize);
                prot.push(if init { tab.aa_init[c] } else { tab.aa[c] });
            }
            j += 3;
        }
    }
    while prot.last() == Some(&b'*') {
        prot.pop();
    }
    String::from_utf8(prot).unwrap_or_default()
}

/// Predict genes in Prodigal metagenomic mode (`meta=True`, `closed=False`).
pub fn find_genes_meta(ascii_dna: &[u8]) -> Vec<PredictedGene> {
    if ascii_dna.len() < 90 {
        return Vec::new();
    }
    let rec = encode_record(ascii_dna);
    if rec.seq.len() < 90 {
        return Vec::new();
    }
    let mm = models();
    let enc = EncSeq::new(rec.seq.clone(), rec.useq.clone());
    let plan = meta_plan(rec.gc, mm);
    if plan.is_empty() {
        return Vec::new();
    }
    let need_mot = plan.iter().any(|&(m, _)| mm.bins[m].tinf.uses_sd == 0);
    let group_of = |m: usize| if mm.bins[m].tinf.trans_table == 11 { 1 } else { 0 };
    let mut groups: [Option<Group>; 2] = [None, None];
    for &(m, _) in &plan {
        let g = group_of(m);
        if groups[g].is_none() {
            groups[g] = Some(Group::build(
                &enc,
                &rec,
                mm.bins[m].tinf.trans_table,
                false,
                need_mot,
            ));
        }
    }

    let mut scratch = EvalScratch::default();
    let mut max_score = -100.0f64;
    let mut wq = usize::MAX;
    let mut a = 0usize;
    while a < plan.len() {
        let g = group_of(plan[a].0);
        let mut b = a + 1;
        while b < plan.len() && b - a < 8 && group_of(plan[b].0) == g {
            b += 1;
        }
        let grp = groups[g].as_ref().unwrap();
        let mut mids = [0i32; 8];
        let nm = b - a;
        for (lane, q) in (a..b).enumerate() {
            mids[lane] = plan[q].0 as i32;
        }
        raw_multi_into(grp, mm, &mids[..nm], &mut scratch.raw);
        let nn = grp.nodes.len();
        let raw = std::mem::take(&mut scratch.raw);
        for (lane, q) in (a..b).enumerate() {
            let (m, converted) = plan[q];
            let sc = meta_eval_score(
                &enc,
                grp,
                converted,
                &mm.bins[m].tinf,
                &mm.lf[m],
                &mm.rank[m],
                false,
                Some(&raw[lane * nn..(lane + 1) * nn]),
                &mut scratch,
            );
            if sc > max_score {
                max_score = sc;
                wq = q;
            }
        }
        scratch.raw = raw;
        a = b;
    }
    if wq == usize::MAX {
        return Vec::new();
    }

    let (winner, converted) = plan[wq];
    let grp = groups[group_of(winner)].as_ref().unwrap();
    let tinf = &mm.bins[winner].tinf;
    let (_sc, ipath) = meta_eval_into(
        &enc,
        grp,
        converted,
        tinf,
        &mm.lf[winner],
        &mm.rank[winner],
        false,
        None,
        &mut scratch,
    );
    let mut win_nodes = std::mem::take(&mut scratch.nodes);
    let genes = finish_genes(&mut win_nodes, ipath, tinf, rec.num);

    // Recover final node edge info matching upstream meta_finish
    let mut nodes = grp.nodes.clone();
    grp.score(&enc, &mut nodes, false, tinf, &mm.lf[winner], false, &mm.rank[winner]);

    let mut out = Vec::with_capacity(genes.len());
    for g in genes {
        let sn = &nodes[g.start_ndx as usize];
        let st = &nodes[g.stop_ndx as usize];
        let partial = sn.edge == 1 || st.edge == 1;
        let protein = translate_gene(&enc, g.begin, g.end, sn.strand, sn.edge, tinf.trans_table);
        if protein.is_empty() {
            continue;
        }
        out.push(PredictedGene {
            begin: g.begin as usize,
            end: g.end as usize,
            strand: if sn.strand >= 0 { 1 } else { -1 },
            partial,
            protein,
        });
    }
    out
}
