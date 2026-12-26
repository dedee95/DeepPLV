//! Stage timing of the preliminary search on one thread: word finder alone vs full prelim.
//! usage: prof_prelim <query.fasta> <db> [max_queries]
use blastp_fast::db::{BlastDb, SubjectSource};
use blastp_fast::prelim::PrelimSearcher;
use blastp_fast::setup::{QuerySetup, SubjectSource as Src};
use blastp_fast::types::SearchOptions;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let qs = blastp_fast::fasta::read_query_file(&a[1]).unwrap().queries;
    let db = BlastDb::open(&a[2]).unwrap();
    let nmax: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(qs.len());
    let opts = SearchOptions::default();
    let src = Src {
        total_length: db.total_length(),
        num_seqs: db.num_seqs() as i64,
        avg_seq_len: (db.total_length() / db.num_seqs() as i64) as i32,
        min_seq_len: db.min_seq_len() as i32,
        first_seq_len: db.seq_len(0) as i32,
    };
    let (mut tw, mut tf, mut nhits, mut nlists) = (0.0, 0.0, 0usize, 0usize);
    let (mut ts, mut tcells, mut tpv) = (0.0, 0u64, 0u64);
    for q in qs.iter().take(nmax) {
        let s = QuerySetup::with_source(&opts, q, src).unwrap();
        let p = PrelimSearcher::new(&opts, &s, &q.seq).unwrap();
        let mut ws = p.new_workspace();
        let t = Instant::now();
        let lk = &p.lookup;
        let mut cells = 0u64;
        let mut pvhits = 0u64;
        for oid in 0..db.num_seqs() as u32 {
            let sq = db.seq(oid);
            if sq.len() < 3 { continue; }
            let mut idx = ((sq[0] as u32) << 5) | sq[1] as u32;
            for &c in &sq[2..] {
                idx = ((idx << 5) | c as u32) & lk.mask;
                if lk.pv_test(idx) { pvhits += 1; cells += lk.cell(idx).len() as u64; }
            }
        }
        ts += t.elapsed().as_secs_f64();
        tcells += cells; tpv += pvhits;
        let t = Instant::now();
        for oid in 0..db.num_seqs() as u32 {
            nhits += p.word_hits(&mut ws, db.seq(oid)).len();
        }
        tw += t.elapsed().as_secs_f64();
        let t = Instant::now();
        for oid in 0..db.num_seqs() as u32 {
            if p.search_subject(&mut ws, oid, db.seq(oid)).is_some() {
                nlists += 1;
            }
        }
        tf += t.elapsed().as_secs_f64();
    }
    println!("scan_only={ts:.3}s pv_hits={tpv} cell_hits={tcells}");
    println!("word_finder={tw:.3}s full_prelim={tf:.3}s gapped_part={:.3}s init_hits={nhits} lists={nlists}", tf - tw);
}
