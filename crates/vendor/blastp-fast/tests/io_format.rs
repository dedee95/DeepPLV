//! Formatter checks: HSPs recovered from real blastp 2.9.0 runs are formatted and compared byte for
//! byte with blastp's own `-outfmt 0/6/7/10` output.
//!
//! `inline_subject_run` is self-contained. `reference_runs` needs BLASTP_FAST_IO_REFS: a directory
//! with `qx.fasta`, `subj40.fasta`, databases `sp20k` (-parse_seqids) and `sp20k_np`, HSP fixtures
//! `{sp,np,sub}.hsps` and `{sp,np,sub}lim.hsps` (`-max_target_seqs 3` runs) and the blastp outputs `{sp,np,sub}.{o0,o0lim,o6,o7,o10,o6all,o7all,o10c}`.

use blastp_fast::db::{BlastDb, DbReportInfo, Defline, SubjectSet, SubjectSource};
use blastp_fast::fasta::parse_fasta;
use blastp_fast::format::pairwise::{write_epilog, write_prolog, write_query};
use blastp_fast::format::{parse_outfmt, DisplayMatrix, Gumbel, PairwiseParams, Tabular, TabularContext, PROGRAM_VERSION};
use blastp_fast::types::{EditOp, EditScript, Hsp, HspList, Query, QueryResult, QueryStats, Seg};

const BLOSUM62_SYMBOLS: &[u8] = b"ARNDCQEGHILKMFPSTWYVBZX";
const BLOSUM62_ROWS: [&str; 23] = [
    "  4  -1  -2  -2   0  -1  -1   0  -2  -1  -1  -1  -1  -2  -1   1   0  -3  -2   0  -2  -1  -1",
    " -1   5   0  -2  -3   1   0  -2   0  -3  -2   2  -1  -3  -2  -1  -1  -3  -2  -3  -1   0  -1",
    " -2   0   6   1  -3   0   0   0   1  -3  -3   0  -2  -3  -2   1   0  -4  -2  -3   4   0  -1",
    " -2  -2   1   6  -3   0   2  -1  -1  -3  -4  -1  -3  -3  -1   0  -1  -4  -3  -3   4   1  -1",
    "  0  -3  -3  -3   9  -3  -4  -3  -3  -1  -1  -3  -1  -2  -3  -1  -1  -2  -2  -1  -3  -3  -1",
    " -1   1   0   0  -3   5   2  -2   0  -3  -2   1   0  -3  -1   0  -1  -2  -1  -2   0   4  -1",
    " -1   0   0   2  -4   2   5  -2   0  -3  -3   1  -2  -3  -1   0  -1  -3  -2  -2   1   4  -1",
    "  0  -2   0  -1  -3  -2  -2   6  -2  -4  -4  -2  -3  -3  -2   0  -2  -2  -3  -3  -1  -2  -1",
    " -2   0   1  -1  -3   0   0  -2   8  -3  -3  -1  -2  -1  -2  -1  -2  -2   2  -3   0   0  -1",
    " -1  -3  -3  -3  -1  -3  -3  -4  -3   4   2  -3   1   0  -3  -2  -1  -3  -1   3  -3  -3  -1",
    " -1  -2  -3  -4  -1  -2  -3  -4  -3   2   4  -2   2   0  -3  -2  -1  -2  -1   1  -4  -3  -1",
    " -1   2   0  -1  -3   1   1  -2  -1  -3  -2   5  -1  -3  -1   0  -1  -3  -2  -2   0   1  -1",
    " -1  -1  -2  -3  -1   0  -2  -3  -2   1   2  -1   5   0  -2  -1  -1  -1  -1   1  -3  -1  -1",
    " -2  -3  -3  -3  -2  -3  -3  -3  -1   0   0  -3   0   6  -4  -2  -2   1   3  -1  -3  -3  -1",
    " -1  -2  -2  -1  -3  -1  -1  -2  -2  -3  -3  -1  -2  -4   7  -1  -1  -4  -3  -2  -2  -1  -1",
    "  1  -1   1   0  -1   0   0   0  -1  -2  -2   0  -1  -2  -1   4   1  -3  -2  -2   0   0  -1",
    "  0  -1   0  -1  -1  -1  -1  -2  -2  -1  -1  -1  -1  -2  -1   1   5  -2  -2   0  -1  -1  -1",
    " -3  -3  -4  -4  -2  -2  -3  -2  -2  -3  -2  -3  -1   1  -4  -3  -2  11   2  -3  -4  -2  -1",
    " -2  -2  -2  -3  -2  -1  -2  -3   2  -1  -1  -2  -1   3  -3  -2  -2   2   7  -1  -3  -2  -1",
    "  0  -3  -3  -3  -1  -2  -2  -3  -3   3   1  -2   1  -1  -2  -2   0  -3  -1   4  -3  -2  -1",
    " -2  -1   4   4  -3   0   1  -1   0  -3  -4   0  -3  -3  -2   0  -1  -4  -3  -3   4   0  -1",
    " -1   0   0   1  -3   4   4  -2   0  -3  -3   1  -1  -3  -1   0  -1  -2  -2  -2   0   4  -1",
    " -1  -1  -1  -1  -1  -1  -1  -1  -1  -1  -1  -1  -1  -1  -1  -1  -1  -1  -1  -1  -1  -1  -1",
];

/// BLOSUM62 11/1 Gumbel parameters (blast_stat.c tables).
const GUMBEL: Gumbel = Gumbel { a: 1.9, alpha: 42.6028, sigma: 43.6362, a_un: 0.7916, alpha_un: 4.96466 };

const ALL_FIELDS: &str = "qseqid qgi qacc qaccver qlen sseqid sallseqid sgi sallgi sacc saccver sallacc slen qstart qend sstart send qseq sseq evalue bitscore score length pident nident mismatch positive gapopen gaps ppos frames qframe sframe btop staxid ssciname scomname sblastname sskingdom staxids sscinames scomnames sblastnames sskingdoms stitle salltitles sstrand qcovs qcovhsp qcovus";

fn blosum62() -> DisplayMatrix {
    let rows: Vec<Vec<i32>> = BLOSUM62_ROWS
        .iter()
        .map(|r| r.split_whitespace().map(|v| v.parse().unwrap()).collect())
        .collect();
    let stdaa = blastp_fast::alphabet::NCBISTDAA;
    DisplayMatrix::new(|a, b| {
        let ia = BLOSUM62_SYMBOLS.iter().position(|&c| c == stdaa[a as usize]).unwrap();
        let ib = BLOSUM62_SYMBOLS.iter().position(|&c| c == stdaa[b as usize]).unwrap();
        rows[ia][ib]
    })
}

/// Database wrapper that reports the database name as it was typed on the blastp command line.
struct Named<'a> {
    db: &'a BlastDb,
    name: &'a str,
}

impl SubjectSource for Named<'_> {
    fn num_seqs(&self) -> usize {
        self.db.num_seqs()
    }
    fn total_length(&self) -> i64 {
        self.db.total_length()
    }
    fn max_seq_len(&self) -> usize {
        self.db.max_seq_len()
    }
    fn min_seq_len(&self) -> usize {
        self.db.min_seq_len()
    }
    fn seq(&self, oid: u32) -> &[u8] {
        self.db.seq(oid)
    }
    fn seq_len(&self, oid: u32) -> usize {
        self.db.seq_len(oid)
    }
    fn defline(&self, oid: u32) -> Result<Defline, String> {
        self.db.defline(oid)
    }
    fn report_info(&self) -> DbReportInfo {
        match self.db.report_info() {
            DbReportInfo::Database { title, date, num_seqs, total_length, .. } => {
                DbReportInfo::Database { name: self.name.to_string(), title, date, num_seqs, total_length }
            }
            other => other,
        }
    }
}

/// Parse an HSP fixture (see the reference generator): `S` lines carry per-query statistics,
/// `H` lines one HSP each.
fn parse_hsps(text: &str, nqueries: usize) -> Vec<QueryResult> {
    let mut results: Vec<QueryResult> =
        (0..nqueries).map(|i| QueryResult { query_index: i, ..Default::default() }).collect();
    for line in text.lines() {
        let f: Vec<&str> = line.split(' ').collect();
        match f[0] {
            "S" => {
                let q: usize = f[1].parse().unwrap();
                let v: Vec<f64> = f[2..8].iter().map(|x| x.parse().unwrap()).collect();
                results[q].stats = QueryStats {
                    ungapped_lambda: v[0],
                    ungapped_k: v[1],
                    ungapped_h: v[2],
                    gapped_lambda: v[3],
                    gapped_k: v[4],
                    gapped_h: v[5],
                    eff_searchsp: f[8].parse().unwrap(),
                    ..Default::default()
                };
            }
            "H" => {
                let q: usize = f[1].parse().unwrap();
                let oid: u32 = f[2].parse().unwrap();
                let qoff: i32 = f[9].parse().unwrap();
                let soff: i32 = f[10].parse().unwrap();
                let mut ops = Vec::new();
                let (mut qlen, mut slen) = (0, 0);
                for op in f[11].split(',') {
                    let n: i32 = op[1..].parse().unwrap();
                    let e = match &op[..1] {
                        "S" => {
                            qlen += n;
                            slen += n;
                            EditOp::Sub
                        }
                        "D" => {
                            slen += n;
                            EditOp::Del
                        }
                        "I" => {
                            qlen += n;
                            EditOp::Ins
                        }
                        _ => panic!("bad op {}", op),
                    };
                    ops.push((e, n));
                }
                let hsp = Hsp {
                    score: f[3].parse().unwrap(),
                    evalue: f[4].parse().unwrap(),
                    bit_score: f[5].parse().unwrap(),
                    num_ident: f[6].parse().unwrap(),
                    comp_adjustment_method: f[7].parse().unwrap(),
                    num_positives: f[8].parse().unwrap(),
                    query: Seg { offset: qoff, end: qoff + qlen, gapped_start: qoff },
                    subject: Seg { offset: soff, end: soff + slen, gapped_start: soff },
                    context: q as i32,
                    gap_info: Some(EditScript { ops }),
                };
                let hits = &mut results[q].hits;
                match hits.last_mut() {
                    Some(h) if h.oid == oid => h.hsps.push(hsp),
                    _ => hits.push(HspList { oid, query_index: q as u32, hsps: vec![hsp], best_evalue: 0.0 }),
                }
            }
            _ => panic!("bad fixture line {}", line),
        }
    }
    results
}

fn pairwise(queries: &[Query], results: &[QueryResult], subjects: &dyn SubjectSource, ndesc: usize, naln: usize) -> Vec<u8> {
    let matrix = blosum62();
    let params = PairwiseParams {
        program_version: PROGRAM_VERSION,
        matrix_name: "BLOSUM62",
        matrix: &matrix,
        gapped: true,
        gap_open: 11,
        gap_extend: 1,
        threshold: 11,
        window_size: 40,
        num_descriptions: ndesc,
        num_alignments: naln,
        gumbel: Some(GUMBEL),
    };
    let info = subjects.report_info();
    let mut out = Vec::new();
    write_prolog(&mut out, &params, &info);
    for (q, r) in queries.iter().zip(results) {
        write_query(&mut out, &params, q, r, subjects).unwrap();
    }
    write_epilog(&mut out, &params, &info);
    out
}

fn tabular(outfmt: &str, queries: &[Query], results: &[QueryResult], subjects: &dyn SubjectSource) -> Vec<u8> {
    let matrix = blosum62();
    let t = Tabular::new(&parse_outfmt(outfmt).unwrap()).unwrap();
    let ctx = TabularContext { program_version: PROGRAM_VERSION, subjects, matrix: &matrix, hitlist_size: 500 };
    let mut out = Vec::new();
    for (q, r) in queries.iter().zip(results) {
        t.write_query(&mut out, &ctx, q, r).unwrap();
    }
    t.write_epilog(&mut out, queries.len());
    out
}

fn assert_same(got: &[u8], want: &[u8], what: &str) {
    if got == want {
        return;
    }
    let g: Vec<&[u8]> = got.split(|&c| c == b'\n').collect();
    let w: Vec<&[u8]> = want.split(|&c| c == b'\n').collect();
    for i in 0..g.len().max(w.len()) {
        let gl = g.get(i).copied().unwrap_or(b"<EOF>");
        let wl = w.get(i).copied().unwrap_or(b"<EOF>");
        if gl != wl {
            panic!(
                "{}: first difference at line {}\n  got:  {:?}\n  want: {:?}",
                what,
                i + 1,
                String::from_utf8_lossy(gl),
                String::from_utf8_lossy(wl)
            );
        }
    }
    panic!("{}: outputs differ", what);
}

fn check_all(dir: &str, tag: &str, queries: &[Query], subjects: &dyn SubjectSource) {
    let fixture = std::fs::read_to_string(format!("{}/{}.hsps", dir, tag)).unwrap();
    let results = parse_hsps(&fixture, queries.len());
    let want = |ext: &str| std::fs::read(format!("{}/{}.{}", dir, tag, ext)).unwrap();
    assert_same(&pairwise(queries, &results, subjects, 500, 250), &want("o0"), &format!("{} -outfmt 0", tag));
    let lim = std::fs::read_to_string(format!("{}/{}lim.hsps", dir, tag)).unwrap();
    let lim = parse_hsps(&lim, queries.len());
    assert_same(&pairwise(queries, &lim, subjects, 3, 2), &want("o0lim"), &format!("{} -outfmt 0 limited", tag));
    assert_same(&tabular("6", queries, &results, subjects), &want("o6"), &format!("{} -outfmt 6", tag));
    assert_same(&tabular("7", queries, &results, subjects), &want("o7"), &format!("{} -outfmt 7", tag));
    assert_same(&tabular("10", queries, &results, subjects), &want("o10"), &format!("{} -outfmt 10", tag));
    assert_same(&tabular(&format!("6 {}", ALL_FIELDS), queries, &results, subjects), &want("o6all"), &format!("{} all columns", tag));
    assert_same(&tabular(&format!("7 {}", ALL_FIELDS), queries, &results, subjects), &want("o7all"), &format!("{} -outfmt 7 all", tag));
    assert_same(
        &tabular("10 delim=@ qseqid sseqid evalue bitscore std -evalue", queries, &results, subjects),
        &want("o10c"),
        &format!("{} custom delim", tag),
    );
}

#[test]
fn reference_runs() {
    let Ok(dir) = std::env::var("BLASTP_FAST_IO_REFS") else {
        eprintln!("BLASTP_FAST_IO_REFS unset; skipping");
        return;
    };
    let queries = parse_fasta(&std::fs::read(format!("{}/qx.fasta", dir)).unwrap(), "Query_").unwrap().queries;
    let sp = BlastDb::open(&format!("{}/sp20k", dir)).unwrap();
    check_all(&dir, "sp", &queries, &Named { db: &sp, name: "sp20k" });
    let np = BlastDb::open(&format!("{}/sp20k_np", dir)).unwrap();
    check_all(&dir, "np", &queries, &Named { db: &np, name: "sp20k_np" });
    let subj = parse_fasta(&std::fs::read(format!("{}/subj40.fasta", dir)).unwrap(), "Subject_").unwrap().queries;
    check_all(&dir, "sub", &queries, &SubjectSet::new("subj40.fasta", subj));
}


/// `blastp -query q.fa -subject s.fa` (outfmt 0, `7 <all columns>`, and an `-outfmt 11` archive
/// reduced to the HSP fixture). Covers an empty subject title, HTML entities and spacing in a
/// title, a 6-character E-value column, a query title with double spaces and a query without hits.
const INLINE_QUERY: &str = r#">query_one  test protein
MAFSAEDVLKEYDRRRRMEALLLSLYYPNDRKLLDYKEWSVECPKAPVEWNNPPSEKGLIVGHFSGIKYKGEKAQASEVDVNKMCCWVSKFKDAMWWWWRRYQGIQTCKIPGKVLSDLDAKIKAYNLTVEGVEGFVRYSRVTKQHVAAFXKELRHSKQYENVNLIHYILTDKRVDIQHLEKDLVKDFKALVESAHRMRQUHMINVKYILYQLLKKHGHGPDGPDILTVKTGSKGVLYDDSFRKIYTDLGWKFTPL
>nohit
MKVLA
"#;
const INLINE_SUBJECTS: &str = r#">sp|Q6GZX4|001R_FRG3G Putative transcription factor 001R
MAFSAEDVLKEYDRRRRMEALLLSLYYPNDRKLLDYKEWSPPRVQVECPKAPVEWNNPPSEKGLIVGHFSGIKYKGEKAQASEVDVNKMCCWVSKFKDAMRRYQGIQTCKIPGKVLSDLDAKIKAYNLTVEGVEGFVRYSRVTKQHVAAFLKELRHSKQYENVNLIHYILTDKRVDIQHLEKDLVKDFKALVESAHRMRQGHMINVKYILYQLLKKHGHGPDGPDILTVKTGSKGVLYDDSFRKIYTDLGWKFTPL
>
EYDRRRRMEALLLSLYYPNDRKLLDYKEWSPPRVQVECPKAPVEWNNPPSEKGLIVGHFSGIKYKGEKAQASEVDVNKMCCWVSKFKDAMRRYQGIQTCKIPGKVLSDLDAKIKAYNLTVEGVEGFVRYSRVTKQHVAAFLKELRHSKQYENVNLIHYILTDKRVDIQHLEKDLVKDFKALVESAHRMRQ
>x  weird  title &amp; stuff ,, with ( spaces ) and a very long description that keeps going beyond sixty eight columns.
MAFSAEDVLKEYDRRRRMEALLLSLYYPNDRKLLDYKEWSPPRVQVECPKAPVEWNNPPSEKGLIVGHFSGIKYKGEKAQASEVDVNKMCGGGGSGGGGSGGGGSAKIKAYNLTVEGVEGFVRYSRVTKQHVAAFLKELRHSKQYENVNLIHYILTDKRVDIQHLEKDLVKDFKALVESAHRMRQGHMINVKYILYQLLKKHGHGPDGPDILTVK
"#;
const INLINE_HSPS: &str = r#"S 0 0.321 0.137 0.435 0.267 0.0410 0.140 128475
S 1 0.338 0.135 0.313 0.267 0.0410 0.140 3305
H 0 0 1294 0.0 503.056483517099 249 2 249 0 0 S40,D5,S55,I4,S156
H 0 2 960 1.83622621280768e-137 374.399825160703 193 2 196 0 0 S40,D5,S55,I19,S115
H 0 1 947 7.54249907136062e-136 369.392230673778 184 2 184 10 0 S30,D5,S55,I4,S100
"#;
const INLINE_O0: &str = r#"BLASTP 2.9.0+


Reference: Stephen F. Altschul, Thomas L. Madden, Alejandro A.
Schaffer, Jinghui Zhang, Zheng Zhang, Webb Miller, and David J.
Lipman (1997), "Gapped BLAST and PSI-BLAST: a new generation of
protein database search programs", Nucleic Acids Res. 25:3389-3402.


Reference for composition-based statistics: Alejandro A. Schaffer,
L. Aravind, Thomas L. Madden, Sergei Shavirin, John L. Spouge, Yuri
I. Wolf, Eugene V. Koonin, and Stephen F. Altschul (2001),
"Improving the accuracy of PSI-BLAST protein database searches with
composition-based statistics and other refinements", Nucleic Acids
Res. 29:2994-3005.



Database: User specified sequence set (Input: s.fa).
           3 sequences; 661 total letters



Query= query_one  test protein

Length=255
                                                                      Score        E
Sequences producing significant alignments:                          (Bits)     Value

sp|Q6GZX4|001R_FRG3G Putative transcription factor 001R               503        0.0   
x weird title & stuff,, with (spaces) and a very long description...  374        2e-137
unnamed protein product                                               369        8e-136


> sp|Q6GZX4|001R_FRG3G Putative transcription factor 001R
Length=256

 Score = 503 bits (1294),  Expect = 0.0, Method: Compositional matrix adjust.
 Identities = 249/260 (96%), Positives = 249/260 (96%), Gaps = 9/260 (3%)

Query  1    MAFSAEDVLKEYDRRRRMEALLLSLYYPNDRKLLDYKEWS-----VECPKAPVEWNNPPS  55
            MAFSAEDVLKEYDRRRRMEALLLSLYYPNDRKLLDYKEWS     VECPKAPVEWNNPPS
Sbjct  1    MAFSAEDVLKEYDRRRRMEALLLSLYYPNDRKLLDYKEWSPPRVQVECPKAPVEWNNPPS  60

Query  56   EKGLIVGHFSGIKYKGEKAQASEVDVNKMCCWVSKFKDAMWWWWRRYQGIQTCKIPGKVL  115
            EKGLIVGHFSGIKYKGEKAQASEVDVNKMCCWVSKFKDAM    RRYQGIQTCKIPGKVL
Sbjct  61   EKGLIVGHFSGIKYKGEKAQASEVDVNKMCCWVSKFKDAM----RRYQGIQTCKIPGKVL  116

Query  116  SDLDAKIKAYNLTVEGVEGFVRYSRVTKQHVAAFXKELRHSKQYENVNLIHYILTDKRVD  175
            SDLDAKIKAYNLTVEGVEGFVRYSRVTKQHVAAF KELRHSKQYENVNLIHYILTDKRVD
Sbjct  117  SDLDAKIKAYNLTVEGVEGFVRYSRVTKQHVAAFLKELRHSKQYENVNLIHYILTDKRVD  176

Query  176  IQHLEKDLVKDFKALVESAHRMRQUHMINVKYILYQLLKKHGHGPDGPDILTVKTGSKGV  235
            IQHLEKDLVKDFKALVESAHRMRQ HMINVKYILYQLLKKHGHGPDGPDILTVKTGSKGV
Sbjct  177  IQHLEKDLVKDFKALVESAHRMRQGHMINVKYILYQLLKKHGHGPDGPDILTVKTGSKGV  236

Query  236  LYDDSFRKIYTDLGWKFTPL  255
            LYDDSFRKIYTDLGWKFTPL
Sbjct  237  LYDDSFRKIYTDLGWKFTPL  256


> x weird title & stuff,, with (spaces) and a very long description 
that keeps going beyond sixty eight columns
Length=215

 Score = 374 bits (960),  Expect = 2e-137, Method: Compositional matrix adjust.
 Identities = 193/234 (82%), Positives = 193/234 (82%), Gaps = 24/234 (10%)

Query  1    MAFSAEDVLKEYDRRRRMEALLLSLYYPNDRKLLDYKEWS-----VECPKAPVEWNNPPS  55
            MAFSAEDVLKEYDRRRRMEALLLSLYYPNDRKLLDYKEWS     VECPKAPVEWNNPPS
Sbjct  1    MAFSAEDVLKEYDRRRRMEALLLSLYYPNDRKLLDYKEWSPPRVQVECPKAPVEWNNPPS  60

Query  56   EKGLIVGHFSGIKYKGEKAQASEVDVNKMCCWVSKFKDAMWWWWRRYQGIQTCKIPGKVL  115
            EKGLIVGHFSGIKYKGEKAQASEVDVNKMC                              
Sbjct  61   EKGLIVGHFSGIKYKGEKAQASEVDVNKMCGGGGSGGGGS-------------------G  101

Query  116  SDLDAKIKAYNLTVEGVEGFVRYSRVTKQHVAAFXKELRHSKQYENVNLIHYILTDKRVD  175
                AKIKAYNLTVEGVEGFVRYSRVTKQHVAAF KELRHSKQYENVNLIHYILTDKRVD
Sbjct  102  GGGSAKIKAYNLTVEGVEGFVRYSRVTKQHVAAFLKELRHSKQYENVNLIHYILTDKRVD  161

Query  176  IQHLEKDLVKDFKALVESAHRMRQUHMINVKYILYQLLKKHGHGPDGPDILTVK  229
            IQHLEKDLVKDFKALVESAHRMRQ HMINVKYILYQLLKKHGHGPDGPDILTVK
Sbjct  162  IQHLEKDLVKDFKALVESAHRMRQGHMINVKYILYQLLKKHGHGPDGPDILTVK  215


> unnamed protein product
Length=190

 Score = 369 bits (947),  Expect = 8e-136, Method: Compositional matrix adjust.
 Identities = 184/194 (95%), Positives = 184/194 (95%), Gaps = 9/194 (5%)

Query  11   EYDRRRRMEALLLSLYYPNDRKLLDYKEWS-----VECPKAPVEWNNPPSEKGLIVGHFS  65
            EYDRRRRMEALLLSLYYPNDRKLLDYKEWS     VECPKAPVEWNNPPSEKGLIVGHFS
Sbjct  1    EYDRRRRMEALLLSLYYPNDRKLLDYKEWSPPRVQVECPKAPVEWNNPPSEKGLIVGHFS  60

Query  66   GIKYKGEKAQASEVDVNKMCCWVSKFKDAMWWWWRRYQGIQTCKIPGKVLSDLDAKIKAY  125
            GIKYKGEKAQASEVDVNKMCCWVSKFKDAM    RRYQGIQTCKIPGKVLSDLDAKIKAY
Sbjct  61   GIKYKGEKAQASEVDVNKMCCWVSKFKDAM----RRYQGIQTCKIPGKVLSDLDAKIKAY  116

Query  126  NLTVEGVEGFVRYSRVTKQHVAAFXKELRHSKQYENVNLIHYILTDKRVDIQHLEKDLVK  185
            NLTVEGVEGFVRYSRVTKQHVAAF KELRHSKQYENVNLIHYILTDKRVDIQHLEKDLVK
Sbjct  117  NLTVEGVEGFVRYSRVTKQHVAAFLKELRHSKQYENVNLIHYILTDKRVDIQHLEKDLVK  176

Query  186  DFKALVESAHRMRQ  199
            DFKALVESAHRMRQ
Sbjct  177  DFKALVESAHRMRQ  190



Lambda      K        H        a         alpha
   0.321    0.137    0.435    0.792     4.96 

Gapped
Lambda      K        H        a         alpha    sigma
   0.267   0.0410    0.140     1.90     42.6     43.6 

Effective search space used: 128475


Query= nohit

Length=5


***** No hits found *****



Lambda      K        H        a         alpha
   0.338    0.135    0.313    0.792     4.96 

Gapped
Lambda      K        H        a         alpha    sigma
   0.267   0.0410    0.140     1.90     42.6     43.6 

Effective search space used: 3305


  Database: User specified sequence set (Input: s.fa).
    Posted date:  Unknown
  Number of letters in database: 661
  Number of sequences in database:  3



Matrix: BLOSUM62
Gap Penalties: Existence: 11, Extension: 1
Neighboring words threshold: 11
Window for multiple hits: 40
"#;
const INLINE_O7: &str = r#"# BLASTP 2.9.0+
# Query: query_one  test protein
# Database: User specified sequence set (Input: s.fa)
# Fields: query id, query gi, query acc., query acc.ver, query length, subject id, subject ids, subject gi, subject gis, subject acc., subject acc.ver, subject accs., subject length, q. start, q. end, s. start, s. end, query seq, subject seq, evalue, bit score, score, alignment length, % identity, identical, mismatches, positives, gap opens, gaps, % positives, query/sbjct frames, query frame, sbjct frame, BTOP, subject tax id, subject sci name, subject com names, subject blast name, subject super kingdom, subject tax ids, subject sci names, subject com names, subject blast names, subject super kingdoms, subject title, subject titles, subject strand, % query coverage per subject, % query coverage per hsp, % query coverage per uniq subject
# 3 hits found
query_one	0	query_one	query_one	255	sp|Q6GZX4|001R_FRG3G	sp|Q6GZX4|001R_FRG3G	0	0	sp|Q6GZX4|001R_FRG3G	sp|Q6GZX4|001R_FRG3G	sp|Q6GZX4|001R_FRG3G	256	1	255	1	256	MAFSAEDVLKEYDRRRRMEALLLSLYYPNDRKLLDYKEWS-----VECPKAPVEWNNPPSEKGLIVGHFSGIKYKGEKAQASEVDVNKMCCWVSKFKDAMWWWWRRYQGIQTCKIPGKVLSDLDAKIKAYNLTVEGVEGFVRYSRVTKQHVAAFXKELRHSKQYENVNLIHYILTDKRVDIQHLEKDLVKDFKALVESAHRMRQUHMINVKYILYQLLKKHGHGPDGPDILTVKTGSKGVLYDDSFRKIYTDLGWKFTPL	MAFSAEDVLKEYDRRRRMEALLLSLYYPNDRKLLDYKEWSPPRVQVECPKAPVEWNNPPSEKGLIVGHFSGIKYKGEKAQASEVDVNKMCCWVSKFKDAM----RRYQGIQTCKIPGKVLSDLDAKIKAYNLTVEGVEGFVRYSRVTKQHVAAFLKELRHSKQYENVNLIHYILTDKRVDIQHLEKDLVKDFKALVESAHRMRQGHMINVKYILYQLLKKHGHGPDGPDILTVKTGSKGVLYDDSFRKIYTDLGWKFTPL	0.0	503	1294	260	95.769	249	2	249	2	9	95.77	1/1	1	1	40-P-P-R-V-Q55W-W-W-W-50XL49UG55	N/A	N/A	N/A	N/A	N/A	N/A	N/A	N/A	N/A	N/A	N/A	N/A	N/A	100	100	N/A
query_one	0	query_one	query_one	255	x	x	0	0	x	x	x	215	1	229	1	215	MAFSAEDVLKEYDRRRRMEALLLSLYYPNDRKLLDYKEWS-----VECPKAPVEWNNPPSEKGLIVGHFSGIKYKGEKAQASEVDVNKMCCWVSKFKDAMWWWWRRYQGIQTCKIPGKVLSDLDAKIKAYNLTVEGVEGFVRYSRVTKQHVAAFXKELRHSKQYENVNLIHYILTDKRVDIQHLEKDLVKDFKALVESAHRMRQUHMINVKYILYQLLKKHGHGPDGPDILTVK	MAFSAEDVLKEYDRRRRMEALLLSLYYPNDRKLLDYKEWSPPRVQVECPKAPVEWNNPPSEKGLIVGHFSGIKYKGEKAQASEVDVNKMCGGGGSGGGGS-------------------GGGGSAKIKAYNLTVEGVEGFVRYSRVTKQHVAAFLKELRHSKQYENVNLIHYILTDKRVDIQHLEKDLVKDFKALVESAHRMRQGHMINVKYILYQLLKKHGHGPDGPDILTVK	1.84e-137	374	960	234	82.479	193	17	193	2	24	82.48	1/1	1	1	40-P-P-R-V-Q45CGWGVGSGKSFGKGDGAGMSW-W-W-W-R-R-Y-Q-G-I-Q-T-C-K-I-P-G-K-V-LGSGDGLGDS30XL49UG29	N/A	N/A	N/A	N/A	N/A	N/A	N/A	N/A	N/A	N/A	N/A	N/A	N/A	90	90	N/A
query_one	0	query_one	query_one	255	unnamed	Subject_2	0	0	unnamed	unnamed	Subject_2	190	11	199	1	190	EYDRRRRMEALLLSLYYPNDRKLLDYKEWS-----VECPKAPVEWNNPPSEKGLIVGHFSGIKYKGEKAQASEVDVNKMCCWVSKFKDAMWWWWRRYQGIQTCKIPGKVLSDLDAKIKAYNLTVEGVEGFVRYSRVTKQHVAAFXKELRHSKQYENVNLIHYILTDKRVDIQHLEKDLVKDFKALVESAHRMRQ	EYDRRRRMEALLLSLYYPNDRKLLDYKEWSPPRVQVECPKAPVEWNNPPSEKGLIVGHFSGIKYKGEKAQASEVDVNKMCCWVSKFKDAM----RRYQGIQTCKIPGKVLSDLDAKIKAYNLTVEGVEGFVRYSRVTKQHVAAFLKELRHSKQYENVNLIHYILTDKRVDIQHLEKDLVKDFKALVESAHRMRQ	7.54e-136	369	947	194	94.845	184	1	184	2	9	94.85	1/1	1	1	30-P-P-R-V-Q55W-W-W-W-50XL49	N/A	N/A	N/A	N/A	N/A	N/A	N/A	N/A	N/A	N/A	N/A	N/A	N/A	74	74	N/A
# BLASTP 2.9.0+
# Query: nohit
# Database: User specified sequence set (Input: s.fa)
# 0 hits found
# BLAST processed 2 queries
"#;

#[test]
fn inline_subject_run() {
    let queries = parse_fasta(INLINE_QUERY.as_bytes(), "Query_").unwrap().queries;
    let subj = parse_fasta(INLINE_SUBJECTS.as_bytes(), "Subject_").unwrap().queries;
    let subjects = SubjectSet::new("s.fa", subj);
    let results = parse_hsps(INLINE_HSPS, queries.len());
    assert_same(&pairwise(&queries, &results, &subjects, 500, 250), INLINE_O0.as_bytes(), "inline -outfmt 0");
    assert_same(&tabular(&format!("7 {}", ALL_FIELDS), &queries, &results, &subjects), INLINE_O7.as_bytes(), "inline -outfmt 7");
}
