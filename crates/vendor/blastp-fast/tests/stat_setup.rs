//! Setup parity against values produced by the NCBI 2.9.0 C core for the same inputs, plus a
//! dump helper: `BLASTP_FAST_STAT_FASTA=q.fa [BLASTP_FAST_STAT_DB=total,num]
//! [BLASTP_FAST_STAT_OPTS="matrix,gapopen,gapextend,cbs,ungapped,dbsize,searchsp"]
//! cargo test --release --test stat_setup dump -- --nocapture` prints every parameter.
use blastp_fast::alphabet::encode;
use blastp_fast::setup::{QuerySetup, SubjectSource};
use blastp_fast::types::{DbStats, Query, SearchOptions};

fn query(seq: &[u8]) -> Query {
    Query { id: "q".into(), title: String::new(), seq: encode(seq) }
}

const SRC: SubjectSource =
    SubjectSource { total_length: 205000000, num_seqs: 575000, avg_seq_len: 356, min_seq_len: 10, first_seq_len: 0 };

#[test]
fn blosum62_default() {
    let s = QuerySetup::with_source(&SearchOptions::default(), &query(b"MKVLAAGIVGLLLAQSAHAETTPAQKLAEALGAKP"), SRC)
        .unwrap();
    assert!(s.is_valid);
    assert_eq!((s.eff_searchsp, s.length_adjustment), (5195450000, 9));
    assert_eq!((s.gap_x_dropoff, s.gap_x_dropoff_final), (38, 64));
    assert_eq!((s.cutoff_score, s.cutoff_score_max, s.prelim_evalue), (46, 46, 50.0));
    assert_eq!((s.x_dropoff_init, s.x_dropoff, s.ungapped_cutoff_score), (16, 16, 42));
    assert_eq!((s.prelim_hitlist_size, s.hsp_num_max), (1050, i32::MAX));
    assert!(s.restricted_align && !s.do_sum_stats);
    assert_eq!(s.gbp.unwrap().db_length, 205000000);
    let st = s.query_stats();
    assert_eq!(st.eff_searchsp, 5195450000);
    assert_eq!(st.gapped_lambda, 0.267);
}

#[test]
fn other_matrices() {
    // (matrix, open, extend, eff_searchsp, length_adjustment, gap_x, gap_x_final, hit cutoff,
    //  word x_dropoff, word cutoff) with comp_based_stats 0.
    let cases = [
        ("BLOSUM45", 14, 2, 6504800000i64, 3, 53, 88, 69, 22, 56),
        ("BLOSUM80", 10, 1, 2902500000, 20, 34, 57, 48, 15, 40),
        ("PAM30", 9, 1, 1906250000, 25, 35, 58, 52, 15, 40),
        ("PAM250", 14, 2, 7175000000, 0, 57, 95, 72, 22, 56),
    ];
    for (m, go, ge, ess, la, gx, gxf, cut, xd, wc) in cases {
        let opts = SearchOptions {
            matrix: m.into(),
            gap_open: go,
            gap_extend: ge,
            comp_based_stats: 0,
            ..SearchOptions::default()
        };
        let s = QuerySetup::with_source(&opts, &query(b"MKVLAAGIVGLLLAQSAHAETTPAQKLAEALGAKP"), SRC).unwrap();
        assert_eq!(
            (s.eff_searchsp, s.length_adjustment, s.gap_x_dropoff, s.gap_x_dropoff_final, s.cutoff_score, s.x_dropoff, s.ungapped_cutoff_score),
            (ess, la, gx, gxf, cut, xd, wc),
            "{}",
            m
        );
        assert_eq!(s.prelim_hitlist_size, 550);
    }
}

#[test]
fn searchsp_disables_fsc_and_identity_resets_cbs() {
    let opts = SearchOptions { searchsp: Some(1000), ..SearchOptions::default() };
    let s = QuerySetup::with_source(&opts, &query(b"MKVLAAGIVGLLLAQSAHAETTPAQKLAEALGAKP"), SRC).unwrap();
    assert!(s.gbp.is_none());
    assert_eq!(s.eff_searchsp, 1000);
    let opts = SearchOptions { matrix: "IDENTITY".into(), gap_open: 15, gap_extend: 2, ..SearchOptions::default() };
    let s = QuerySetup::with_source(&opts, &query(b"MKVLAAGIVGLLLAQSAHAETTPAQKLAEALGAKP"), SRC).unwrap();
    assert_eq!(s.comp_based_stats, 0);
    assert_eq!(s.warnings.len(), 1);
}

#[test]
fn invalid_query_and_bad_gap_costs() {
    let s = QuerySetup::with_source(&SearchOptions::default(), &query(b"XXXXXXXX"), SRC).unwrap();
    assert!(!s.is_valid);
    assert!(s.kbp_gap.is_none());
    assert_eq!((s.cutoff_score, s.cutoff_score_max, s.ungapped_cutoff_score, s.x_dropoff), (i32::MAX, 0, i32::MAX, 0));
    let opts = SearchOptions { gap_open: 12, gap_extend: 3, ..SearchOptions::default() };
    assert!(QuerySetup::with_source(&opts, &query(b"MKV"), SRC).is_err());
}

#[test]
fn subject_sources() {
    let s = SubjectSource::subjects_dbscan(&[100, 5, 300]);
    assert_eq!((s.total_length, s.num_seqs, s.avg_seq_len, s.min_seq_len), (405, 3, 135, 10));
    let s = SubjectSource::seqdb(DbStats { total_length: 209017843, num_seqs: 575748 });
    assert_eq!((s.avg_seq_len, s.min_seq_len), (363, 10));
}

#[test]
fn dump() {
    let Ok(path) = std::env::var("BLASTP_FAST_STAT_FASTA") else {
        eprintln!("BLASTP_FAST_STAT_FASTA unset; skipping setup dump");
        return;
    };
    let db = std::env::var("BLASTP_FAST_STAT_DB").unwrap_or_else(|_| "209017843,575748".into());
    let mut it = db.split(',').map(|v| v.parse::<i64>().unwrap());
    let src = SubjectSource::seqdb(DbStats { total_length: it.next().unwrap(), num_seqs: it.next().unwrap() });
    let mut opts = SearchOptions::default();
    if let Ok(o) = std::env::var("BLASTP_FAST_STAT_OPTS") {
        let f: Vec<&str> = o.split(',').collect();
        opts.matrix = f[0].into();
        opts.gap_open = f[1].parse().unwrap();
        opts.gap_extend = f[2].parse().unwrap();
        opts.comp_based_stats = f[3].parse().unwrap();
        opts.ungapped = f[4] == "1";
        opts.dbsize = f[5].parse().ok().filter(|&v: &i64| v > 0);
        opts.searchsp = f[6].parse().ok().filter(|&v: &i64| v > 0);
    }
    let text = std::fs::read_to_string(path).unwrap();
    for rec in text.split('>').skip(1) {
        let mut lines = rec.lines();
        let id = lines.next().unwrap().split_whitespace().next().unwrap_or("").to_string();
        let seq: String = lines.map(|l| l.trim()).collect();
        let q = Query { id: id.clone(), title: String::new(), seq: encode(seq.as_bytes()) };
        match QuerySetup::with_source(&opts, &q, src) {
            Err(e) => println!("{}\terror\t{:?}", id, e),
            Ok(s) => println!(
                "{}\tvalid={} lambda={} K={} H={} gapped={:?} eff_searchsp={} length_adjustment={} \
                 x_dropoff={} ungapped_cutoff={} gap_x_dropoff={} gap_x_dropoff_final={} \
                 cutoff_score={} cutoff_score_max={} prelim_evalue={} prelim_hitlist_size={}",
                id,
                s.is_valid,
                s.kbp_std.lambda,
                s.kbp_std.k,
                s.kbp_std.h,
                s.kbp_gap.map(|k| (k.lambda, k.k, k.h)),
                s.eff_searchsp,
                s.length_adjustment,
                s.x_dropoff,
                s.ungapped_cutoff_score,
                s.gap_x_dropoff,
                s.gap_x_dropoff_final,
                s.cutoff_score,
                s.cutoff_score_max,
                s.prelim_evalue,
                s.prelim_hitlist_size
            ),
        }
    }
}
