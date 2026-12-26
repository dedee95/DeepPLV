//! Gene list construction and output formatting (port of gene.c).

use crate::cfmt;
use crate::dprog::*;
use crate::node::*;
use crate::sequence::*;
use crate::training::Training;
use std::io::Write;

pub const MAX_GENES: usize = 30000;

#[derive(Clone, Debug, Default)]
pub struct Gene {
    pub begin: i32,
    pub end: i32,
    pub start_ndx: i32,
    pub stop_ndx: i32,
    pub gene_data: Vec<u8>,
    pub score_data: Vec<u8>,
}

/// add_genes port. Returns the gene list.
pub fn add_genes(nod: &[Node], dbeg: i32, out: &mut Vec<Gene>) {
    out.clear();
    if dbeg == -1 {
        return;
    }
    let mut path = dbeg;
    while nod[path as usize].traceb != -1 {
        path = nod[path as usize].traceb;
    }
    let mut cur = Gene::default();
    while path != -1 {
        let p = &nod[path as usize];
        if p.elim == 1 {
            path = p.tracef;
            continue;
        }
        if p.strand == 1 && p.ntype != STOP {
            cur.begin = p.ndx + 1;
            cur.start_ndx = path;
        }
        if p.strand == -1 && p.ntype == STOP {
            cur.begin = p.ndx - 1;
            cur.stop_ndx = path;
        }
        if p.strand == 1 && p.ntype == STOP {
            cur.end = p.ndx + 3;
            cur.stop_ndx = path;
            out.push(cur.clone());
        }
        if p.strand == -1 && p.ntype != STOP {
            cur.end = p.ndx + 1;
            cur.start_ndx = path;
            out.push(cur.clone());
        }
        path = p.tracef;
        if out.len() == MAX_GENES {
            eprint!("warning, max # of genes exceeded, truncating...\n");
            return;
        }
    }
}

pub fn tweak_final_starts(genes: &mut [Gene], nod: &[Node], tinf: &Training) {
    let ng = genes.len();
    let nn = nod.len() as i32;
    let st = tinf.st_wt;
    for i in 0..ng {
        let ndx = genes[i].start_ndx as usize;
        let sc = nod[ndx].sscore + nod[ndx].cscore;
        let mut igm = 0.0f64;
        let s = nod[ndx].strand;
        if i > 0 && s == 1 && nod[genes[i - 1].start_ndx as usize].strand == 1 {
            igm = intergenic_mod(&nod[genes[i - 1].stop_ndx as usize], &nod[ndx], st);
        }
        if i > 0 && s == 1 && nod[genes[i - 1].start_ndx as usize].strand == -1 {
            igm = intergenic_mod(&nod[genes[i - 1].start_ndx as usize], &nod[ndx], st);
        }
        if i + 1 < ng && s == -1 && nod[genes[i + 1].start_ndx as usize].strand == 1 {
            igm = intergenic_mod(&nod[ndx], &nod[genes[i + 1].start_ndx as usize], st);
        }
        if i + 1 < ng && s == -1 && nod[genes[i + 1].start_ndx as usize].strand == -1 {
            igm = intergenic_mod(&nod[ndx], &nod[genes[i + 1].stop_ndx as usize], st);
        }
        let mut maxndx = [-1i32; 2];
        let mut maxsc = [0.0f64; 2];
        let mut maxigm = [0.0f64; 2];
        let ndxi = ndx as i32;
        for j in (ndxi - 100)..(ndxi + 100) {
            if j < 0 || j >= nn || j == ndxi {
                continue;
            }
            let nj = &nod[j as usize];
            if nj.ntype == STOP || nj.stop_val != nod[ndx].stop_val {
                continue;
            }
            let mut tigm = 0.0f64;
            if i > 0 && nj.strand == 1 && nod[genes[i - 1].start_ndx as usize].strand == 1 {
                if nod[genes[i - 1].stop_ndx as usize].ndx - nj.ndx > MAX_SAM_OVLP {
                    continue;
                }
                tigm = intergenic_mod(&nod[genes[i - 1].stop_ndx as usize], nj, st);
            }
            if i > 0 && nj.strand == 1 && nod[genes[i - 1].start_ndx as usize].strand == -1 {
                if nod[genes[i - 1].start_ndx as usize].ndx - nj.ndx >= 0 {
                    continue;
                }
                tigm = intergenic_mod(&nod[genes[i - 1].start_ndx as usize], nj, st);
            }
            if i + 1 < ng && nj.strand == -1 && nod[genes[i + 1].start_ndx as usize].strand == 1 {
                if nj.ndx - nod[genes[i + 1].start_ndx as usize].ndx >= 0 {
                    continue;
                }
                tigm = intergenic_mod(nj, &nod[genes[i + 1].start_ndx as usize], st);
            }
            if i + 1 < ng && nj.strand == -1 && nod[genes[i + 1].start_ndx as usize].strand == -1 {
                if nj.ndx - nod[genes[i + 1].stop_ndx as usize].ndx > MAX_SAM_OVLP {
                    continue;
                }
                tigm = intergenic_mod(nj, &nod[genes[i + 1].stop_ndx as usize], st);
            }
            if maxndx[0] == -1 {
                maxndx[0] = j;
                maxsc[0] = nj.cscore + nj.sscore;
                maxigm[0] = tigm;
            } else if nj.cscore + nj.sscore + tigm > maxsc[0] {
                maxndx[1] = maxndx[0];
                maxsc[1] = maxsc[0];
                maxigm[1] = maxigm[0];
                maxndx[0] = j;
                maxsc[0] = nj.cscore + nj.sscore;
                maxigm[0] = tigm;
            } else if maxndx[1] == -1 || nj.cscore + nj.sscore + tigm > maxsc[1] {
                maxndx[1] = j;
                maxsc[1] = nj.cscore + nj.sscore;
                maxigm[1] = tigm;
            }
        }
        let n0 = &nod[ndx];
        for j in 0..2 {
            let mndx = maxndx[j];
            if mndx == -1 {
                continue;
            }
            let m = &nod[mndx as usize];
            if m.tscore < n0.tscore
                && maxsc[j] - m.tscore >= sc - n0.tscore + st
                && m.rscore > n0.rscore
                && m.uscore > n0.uscore
                && m.cscore > n0.cscore
                && (m.ndx - n0.ndx).abs() > 15
            {
                maxsc[j] += n0.tscore - m.tscore;
            } else if (m.ndx - n0.ndx).abs() <= 15
                && m.rscore + m.tscore > n0.rscore + n0.tscore
                && n0.edge == 0
                && m.edge == 0
            {
                if n0.cscore > m.cscore {
                    maxsc[j] += n0.cscore - m.cscore;
                }
                if n0.uscore > m.uscore {
                    maxsc[j] += n0.uscore - m.uscore;
                }
                if igm > maxigm[j] {
                    maxsc[j] += igm - maxigm[j];
                }
            } else {
                maxsc[j] = -1000.0;
            }
        }
        let mut mndx: i32 = -1;
        for j in 0..2 {
            if maxndx[j] == -1 {
                continue;
            }
            if mndx == -1 && maxsc[j] + maxigm[j] > sc + igm {
                mndx = j as i32;
            } else if mndx >= 0 && maxsc[j] + maxigm[j] > maxsc[mndx as usize] + maxigm[mndx as usize] {
                mndx = j as i32;
            }
        }
        if mndx != -1 && nod[maxndx[mndx as usize] as usize].strand == 1 {
            genes[i].start_ndx = maxndx[mndx as usize];
            genes[i].begin = nod[maxndx[mndx as usize] as usize].ndx + 1;
        } else if mndx != -1 && nod[maxndx[mndx as usize] as usize].strand == -1 {
            genes[i].start_ndx = maxndx[mndx as usize];
            genes[i].end = nod[maxndx[mndx as usize] as usize].ndx + 1;
        }
    }
}

pub const SD_STRING: [&str; 28] = [
    "None", "GGA/GAG/AGG", "3Base/5BMM", "4Base/6BMM", "AGxAG", "AGxAG", "GGA/GAG/AGG", "GGxGG", "GGxGG", "AGxAG",
    "AGGAG(G)/GGAGG", "AGGA/GGAG/GAGG", "AGGA/GGAG/GAGG", "GGA/GAG/AGG", "GGxGG", "AGGA", "GGAG/GAGG",
    "AGxAGG/AGGxGG", "AGxAGG/AGGxGG", "AGxAGG/AGGxGG", "AGGAG/GGAGG", "AGGAG", "AGGAG", "GGAGG", "GGAGG", "AGGAGG",
    "AGGAGG", "AGGAGG",
];
pub const SD_SPACER: [&str; 28] = [
    "None", "3-4bp", "13-15bp", "13-15bp", "11-12bp", "3-4bp", "11-12bp", "11-12bp", "3-4bp", "5-10bp", "13-15bp",
    "3-4bp", "11-12bp", "5-10bp", "5-10bp", "5-10bp", "5-10bp", "11-12bp", "3-4bp", "5-10bp", "11-12bp", "3-4bp",
    "5-10bp", "3-4bp", "5-10bp", "11-12bp", "3-4bp", "5-10bp",
];
pub const TYPE_STRING: [&str; 4] = ["ATG", "GTG", "TTG", "Edge"];

pub fn calculate_confidence(score: f64, start_weight: f64) -> f64 {
    let mut conf;
    if score / start_weight < 41.0 {
        conf = (score / start_weight).exp();
        conf = (conf / (conf + 1.0)) * 100.0;
    } else {
        conf = 99.99;
    }
    if conf <= 50.00 {
        conf = 50.00;
    }
    conf
}

/// RBS motif/spacer description shared by record_gene_data and write_start_file.
pub fn rbs_desc(n: &Node, tinf: &Training) -> (String, String, bool) {
    let rbs1 = tinf.rbs_wt[n.rbs[0] as usize] * tinf.st_wt;
    let rbs2 = tinf.rbs_wt[n.rbs[1] as usize] * tinf.st_wt;
    if tinf.uses_sd == 1 {
        let k = if rbs1 > rbs2 { n.rbs[0] } else { n.rbs[1] } as usize;
        (SD_STRING[k].to_string(), SD_SPACER[k].to_string(), false)
    } else {
        let qt = mer_text(n.mot.len, n.mot.ndx);
        if tinf.no_mot > -0.5 && rbs1 > rbs2 && rbs1 > n.mot.score * tinf.st_wt {
            let k = n.rbs[0] as usize;
            (SD_STRING[k].to_string(), SD_SPACER[k].to_string(), false)
        } else if tinf.no_mot > -0.5 && rbs2 >= rbs1 && rbs2 > n.mot.score * tinf.st_wt {
            let k = n.rbs[1] as usize;
            (SD_STRING[k].to_string(), SD_SPACER[k].to_string(), false)
        } else if n.mot.len == 0 {
            ("None".to_string(), "None".to_string(), true)
        } else {
            (qt, format!("{}bp", n.mot.spacer), true)
        }
    }
}

pub fn record_gene_data(genes: &mut [Gene], nod: &[Node], tinf: &Training, sctr: i32) {
    for (i, g) in genes.iter_mut().enumerate() {
        let ndx = g.start_ndx as usize;
        let sndx = g.stop_ndx as usize;
        let n = &nod[ndx];
        let s = &nod[sndx];
        let partial_left = ((n.edge == 1 && n.strand == 1) || (s.edge == 1 && n.strand == -1)) as u8;
        let partial_right = ((s.edge == 1 && n.strand == 1) || (n.edge == 1 && n.strand == -1)) as u8;
        let st_type = if n.edge == 1 { 3 } else { n.ntype as usize };
        let gd = &mut g.gene_data;
        gd.clear();
        gd.reserve(96);
        let _ = write!(
            gd,
            "ID={}_{};partial={}{};start_type={};",
            sctr,
            i + 1,
            partial_left,
            partial_right,
            TYPE_STRING[st_type]
        );
        let (m, sp, _) = rbs_desc(n, tinf);
        gd.extend_from_slice(b"rbs_motif=");
        gd.extend_from_slice(m.as_bytes());
        gd.extend_from_slice(b";rbs_spacer=");
        gd.extend_from_slice(sp.as_bytes());
        gd.extend_from_slice(b";gc_cont=");
        cfmt::push_into(gd, 3, n.gc_cont);
        let conf = calculate_confidence(n.cscore + n.sscore, tinf.st_wt);
        let sd = &mut g.score_data;
        sd.clear();
        sd.reserve(96);
        sd.extend_from_slice(b"conf=");
        cfmt::push_into(sd, 2, conf);
        sd.extend_from_slice(b";score=");
        cfmt::push_into(sd, 2, n.cscore + n.sscore);
        sd.extend_from_slice(b";cscore=");
        cfmt::push_into(sd, 2, n.cscore);
        sd.extend_from_slice(b";sscore=");
        cfmt::push_into(sd, 2, n.sscore);
        sd.extend_from_slice(b";rscore=");
        cfmt::push_into(sd, 2, n.rscore);
        sd.extend_from_slice(b";uscore=");
        cfmt::push_into(sd, 2, n.uscore);
        sd.extend_from_slice(b";tscore=");
        cfmt::push_into(sd, 2, n.tscore);
        sd.push(b';');
    }
}

fn run_data(is_meta: bool, mdesc: &str, tinf: &Training, version: &str) -> Vec<u8> {
    let mut r = Vec::new();
    if !is_meta {
        r.extend_from_slice(format!("version=Prodigal.v{};run_type=Single;", version).as_bytes());
        r.extend_from_slice(b"model=\"Ab initio\";");
    } else {
        r.extend_from_slice(format!("version=Prodigal.v{};run_type=Metagenomic;", version).as_bytes());
        r.extend_from_slice(format!("model=\"{}\";", mdesc).as_bytes());
    }
    r.extend_from_slice(
        format!("gc_cont={};transl_table={};uses_sd={}", cfmt::f(2, tinf.gc * 100.0), tinf.trans_table, tinf.uses_sd)
            .as_bytes(),
    );
    r
}

fn seq_data(sctr: i32, slen: usize, header: &[u8]) -> Vec<u8> {
    let mut s = format!("seqnum={};seqlen={};seqhdr=\"", sctr, slen).into_bytes();
    s.extend_from_slice(header);
    s.push(b'"');
    s
}

#[allow(clippy::too_many_arguments)]
pub fn print_genes(
    fp: &mut Vec<u8>,
    genes: &[Gene],
    nod: &[Node],
    slen: usize,
    flag: i32,
    sctr: i32,
    is_meta: bool,
    mdesc: &str,
    tinf: &Training,
    header: &[u8],
    short_hdr: &[u8],
    version: &str,
) {
    let sd = seq_data(sctr, slen, header);
    let rd = run_data(is_meta, mdesc, tinf, version);
    if flag == 3 && sctr == 1 {
        fp.extend_from_slice(b"##gff-version  3\n");
    }
    if flag == 0 {
        fp.extend_from_slice(b"DEFINITION  ");
        fp.extend_from_slice(&sd);
        fp.push(b';');
        fp.extend_from_slice(&rd);
        fp.push(b'\n');
        fp.extend_from_slice(b"FEATURES             Location/Qualifiers\n");
    } else if flag != 1 {
        fp.extend_from_slice(b"# Sequence Data: ");
        fp.extend_from_slice(&sd);
        fp.push(b'\n');
        fp.extend_from_slice(b"# Model Data: ");
        fp.extend_from_slice(&rd);
        fp.push(b'\n');
    }
    let slen = slen as i32;
    for (i, g) in genes.iter().enumerate() {
        let n = &nod[g.start_ndx as usize];
        let s = &nod[g.stop_ndx as usize];
        if n.strand == 1 {
            let left = if n.edge == 1 { format!("<{}", g.begin) } else { format!("{}", g.begin) };
            let right = if s.edge == 1 { format!(">{}", g.end) } else { format!("{}", g.end) };
            match flag {
                0 => {
                    let _ = writeln!(fp, "     CDS             {}..{}", left, right);
                    fp.extend_from_slice(b"                     /note=\"");
                    fp.extend_from_slice(&g.gene_data);
                    fp.push(b';');
                    fp.extend_from_slice(&g.score_data);
                    fp.extend_from_slice(b"\"\n");
                }
                1 => {
                    let _ = writeln!(
                        fp,
                        "gene_prodigal={}|1|f|y|y|3|0|{}|{}|{}|{}|-1|-1|1.0",
                        i + 1,
                        g.begin,
                        g.end,
                        g.begin,
                        g.end
                    );
                }
                2 => {
                    let _ = writeln!(fp, ">{}_{}_{}_+", i + 1, g.begin, g.end);
                }
                3 => {
                    fp.extend_from_slice(short_hdr);
                    let _ = write!(
                        fp,
                        "\tProdigal_v{}\tCDS\t{}\t{}\t{}\t+\t0\t",
                        version,
                        g.begin,
                        g.end,
                        cfmt::f(1, n.cscore + n.sscore)
                    );
                    fp.extend_from_slice(&g.gene_data);
                    fp.push(b';');
                    fp.extend_from_slice(&g.score_data);
                    fp.push(b'\n');
                }
                _ => {}
            }
        } else {
            let left = if s.edge == 1 { format!("<{}", g.begin) } else { format!("{}", g.begin) };
            let right = if n.edge == 1 { format!(">{}", g.end) } else { format!("{}", g.end) };
            match flag {
                0 => {
                    let _ = writeln!(fp, "     CDS             complement({}..{})", left, right);
                    fp.extend_from_slice(b"                     /note=\"");
                    fp.extend_from_slice(&g.gene_data);
                    fp.push(b';');
                    fp.extend_from_slice(&g.score_data);
                    fp.extend_from_slice(b"\"\n");
                }
                1 => {
                    let _ = writeln!(
                        fp,
                        "gene_prodigal={}|1|r|y|y|3|0|{}|{}|{}|{}|-1|-1|1.0",
                        i + 1,
                        slen + 1 - g.end,
                        slen + 1 - g.begin,
                        slen + 1 - g.end,
                        slen + 1 - g.begin
                    );
                }
                2 => {
                    let _ = writeln!(fp, ">{}_{}_{}_-", i + 1, g.begin, g.end);
                }
                3 => {
                    fp.extend_from_slice(short_hdr);
                    let _ = write!(
                        fp,
                        "\tProdigal_v{}\tCDS\t{}\t{}\t{}\t-\t0\t",
                        version,
                        g.begin,
                        g.end,
                        cfmt::f(1, n.cscore + n.sscore)
                    );
                    fp.extend_from_slice(&g.gene_data);
                    fp.push(b';');
                    fp.extend_from_slice(&g.score_data);
                    fp.push(b'\n');
                }
                _ => {}
            }
        }
    }
    if flag == 0 {
        fp.extend_from_slice(b"//\n");
    }
}

#[inline(always)]
fn is_n(useq: &[u8], n: i32) -> bool {
    useq[n as usize] != 0
}

pub fn write_translations(
    fh: &mut Vec<u8>,
    genes: &[Gene],
    nod: &[Node],
    enc: &EncSeq,
    tinf: &Training,
    short_hdr: &[u8],
) {
    let slen = enc.slen as i32;
    let tab = tables(tinf.trans_table);
    for (i, g) in genes.iter().enumerate() {
        let sn = &nod[g.start_ndx as usize];
        fh.push(b'>');
        fh.extend_from_slice(short_hdr);
        if sn.strand == 1 {
            let _ = write!(fh, "_{} # {} # {} # 1 # ", i + 1, g.begin, g.end);
            fh.extend_from_slice(&g.gene_data);
            fh.push(b'\n');
            let mut j = g.begin;
            while j < g.end {
                if is_n(&enc.useq, j - 1) || is_n(&enc.useq, j) || is_n(&enc.useq, j + 1) {
                    fh.push(b'X');
                } else {
                    let init = j == g.begin && sn.edge == 0;
                    let c = codon(&enc.seq, (j - 1) as usize);
                    fh.push(if init { tab.aa_init[c] } else { tab.aa[c] });
                }
                if (j - g.begin) % 180 == 177 {
                    fh.push(b'\n');
                }
                j += 3;
            }
            if (j - g.begin) % 180 != 0 {
                fh.push(b'\n');
            }
        } else {
            let _ = write!(fh, "_{} # {} # {} # -1 # ", i + 1, g.begin, g.end);
            fh.extend_from_slice(&g.gene_data);
            fh.push(b'\n');
            let mut j = slen + 1 - g.end;
            while j < slen + 1 - g.begin {
                if is_n(&enc.useq, slen - j) || is_n(&enc.useq, slen - 1 - j) || is_n(&enc.useq, slen - 2 - j) {
                    fh.push(b'X');
                } else {
                    let init = j == slen + 1 - g.end && sn.edge == 0;
                    let c = codon(&enc.rseq, (j - 1) as usize);
                    fh.push(if init { tab.aa_init[c] } else { tab.aa[c] });
                }
                if (j - slen - 1 + g.end) % 180 == 177 {
                    fh.push(b'\n');
                }
                j += 3;
            }
            if (j - slen - 1 + g.end) % 180 != 0 {
                fh.push(b'\n');
            }
        }
    }
}

pub fn write_nucleotide_seqs(fh: &mut Vec<u8>, genes: &[Gene], nod: &[Node], enc: &EncSeq, short_hdr: &[u8]) {
    let slen = enc.slen as i32;
    for (i, g) in genes.iter().enumerate() {
        let sn = &nod[g.start_ndx as usize];
        fh.push(b'>');
        fh.extend_from_slice(short_hdr);
        if sn.strand == 1 {
            let _ = write!(fh, "_{} # {} # {} # 1 # ", i + 1, g.begin, g.end);
            fh.extend_from_slice(&g.gene_data);
            fh.push(b'\n');
            let mut j = g.begin - 1;
            while j < g.end {
                let c = enc.seq[j as usize];
                fh.push(match c {
                    A => b'A',
                    T => b'T',
                    G => b'G',
                    _ => {
                        if enc.useq[j as usize] == 0 {
                            b'C'
                        } else {
                            b'N'
                        }
                    }
                });
                if (j - g.begin + 1) % 70 == 69 {
                    fh.push(b'\n');
                }
                j += 1;
            }
            if (j - g.begin + 1) % 70 != 0 {
                fh.push(b'\n');
            }
        } else {
            let _ = write!(fh, "_{} # {} # {} # -1 # ", i + 1, g.begin, g.end);
            fh.extend_from_slice(&g.gene_data);
            fh.push(b'\n');
            let mut j = slen - g.end;
            while j < slen + 1 - g.begin {
                let c = enc.rseq[j as usize];
                fh.push(match c {
                    A => b'A',
                    T => b'T',
                    G => b'G',
                    _ => {
                        if enc.useq[(slen - 1 - j) as usize] == 0 {
                            b'C'
                        } else {
                            b'N'
                        }
                    }
                });
                if (j - slen + g.end) % 70 == 69 {
                    fh.push(b'\n');
                }
                j += 1;
            }
            if (j - slen + g.end) % 70 != 0 {
                fh.push(b'\n');
            }
        }
    }
}

/// write_start_file port (node list is sorted by stop then restored).
#[allow(clippy::too_many_arguments)]
pub fn write_start_file(
    fh: &mut Vec<u8>,
    nod: &[Node],
    tinf: &Training,
    sctr: i32,
    slen: usize,
    is_meta: bool,
    mdesc: &str,
    version: &str,
    header: &[u8],
) {
    let sd = seq_data(sctr, slen, header);
    let rd = run_data(is_meta, mdesc, tinf, version);
    let mut order: Vec<usize> = (0..nod.len()).collect();
    order.sort_unstable_by(|&a, &b| {
        let (x, y) = (&nod[a], &nod[b]);
        x.stop_val.cmp(&y.stop_val).then(y.strand.cmp(&x.strand)).then(x.ndx.cmp(&y.ndx))
    });
    fh.extend_from_slice(b"# Sequence Data: ");
    fh.extend_from_slice(&sd);
    fh.push(b'\n');
    fh.extend_from_slice(b"# Run Data: ");
    fh.extend_from_slice(&rd);
    fh.extend_from_slice(b"\n\n");
    fh.extend_from_slice(b"Beg\tEnd\tStd\tTotal\tCodPot\tStrtSc\tCodon\tRBSMot\t");
    fh.extend_from_slice(b"Spacer\tRBSScr\tUpsScr\tTypeScr\tGCCont\n");
    let mut prev_stop = -1i32;
    let mut prev_strand = 0i32;
    for &k in &order {
        let n = &nod[k];
        if n.ntype == STOP {
            continue;
        }
        let st_type = if n.edge == 1 { 3 } else { n.ntype as usize };
        if n.stop_val != prev_stop || n.strand != prev_strand {
            prev_stop = n.stop_val;
            prev_strand = n.strand;
            fh.push(b'\n');
        }
        let tot = cfmt::f(2, n.cscore + n.sscore);
        if n.strand == 1 {
            let _ = write!(
                fh,
                "{}\t{}\t+\t{}\t{}\t{}\t{}\t",
                n.ndx + 1,
                n.stop_val + 3,
                tot,
                cfmt::f(2, n.cscore),
                cfmt::f(2, n.sscore),
                TYPE_STRING[st_type]
            );
        }
        if n.strand == -1 {
            let _ = write!(
                fh,
                "{}\t{}\t-\t{}\t{}\t{}\t{}\t",
                n.stop_val - 1,
                n.ndx + 1,
                tot,
                cfmt::f(2, n.cscore),
                cfmt::f(2, n.sscore),
                TYPE_STRING[st_type]
            );
        }
        let (m, sp, _) = rbs_desc(n, tinf);
        let _ = write!(fh, "{}\t{}\t{}\t", m, sp, cfmt::f(2, n.rscore));
        let _ = writeln!(fh, "{}\t{}\t{}", cfmt::f(2, n.uscore), cfmt::f(2, n.tscore), cfmt::f(3, n.gc_cont));
    }
    fh.push(b'\n');
}

/// Convenience: the full single-genome gene finding step for one sequence.
pub struct CallResult {
    pub genes: Vec<Gene>,
}

pub fn finish_genes(nod: &mut [Node], ipath: i32, tinf: &Training, sctr: i32) -> Vec<Gene> {
    eliminate_bad_genes(nod, ipath, tinf);
    let mut genes = Vec::new();
    add_genes(nod, ipath, &mut genes);
    tweak_final_starts(&mut genes, nod, tinf);
    record_gene_data(&mut genes, nod, tinf, sctr);
    genes
}
