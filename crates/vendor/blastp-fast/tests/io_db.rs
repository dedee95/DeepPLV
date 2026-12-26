//! Database reader checks against the makeblastdb source FASTA and (optionally) blastdbcmd dumps.
//!
//! Needs BLASTP_FAST_TESTDATA (directory with swissprot / swissprot_noparse and swissprot.fasta);
//! skipped when unset. If BLASTP_FAST_IO_DUMPS points at a directory with `dump_sp.tsv` and
//! `dump_np.tsv` (`blastdbcmd -entry all -outfmt '%o\t%i\t%a\t%t\t%l\t%s'`), every OID is compared.

use blastp_fast::alphabet::decode;
use blastp_fast::db::{BlastDb, SeqId, SubjectSource};
use std::io::{BufRead, BufReader};

fn testdata() -> Option<String> {
    match std::env::var("BLASTP_FAST_TESTDATA") {
        Ok(d) => Some(d),
        Err(_) => {
            eprintln!("BLASTP_FAST_TESTDATA unset; skipping");
            None
        }
    }
}

#[test]
fn db_matches_source_fasta() {
    let Some(dir) = testdata() else { return };
    let sp = BlastDb::open(&format!("{}/swissprot", dir)).unwrap();
    let np = BlastDb::open(&format!("{}/swissprot_noparse", dir)).unwrap();
    assert_eq!(sp.num_seqs(), 575_748);
    assert_eq!(sp.total_length(), 209_017_843);
    assert_eq!(sp.max_seq_len(), 35_213);
    assert_eq!(np.num_seqs(), 575_748);
    assert_eq!(np.total_length(), 209_017_843);
    assert_eq!(sp.title(), "swissprot");

    let f = std::fs::File::open(format!("{}/swissprot.fasta", dir)).unwrap();
    let mut oid = 0u32;
    let mut header = String::new();
    let mut seq = Vec::new();
    let check = |header: &str, seq: &[u8], oid: u32| {
        assert_eq!(decode(sp.seq(oid)), seq, "seq oid {}", oid);
        assert_eq!(sp.seq_len(oid), seq.len());
        assert_eq!(np.seq(oid), sp.seq(oid));
        let (id, title) = header.split_once(' ').unwrap_or((header, ""));
        let d = sp.defline(oid).unwrap();
        assert_eq!(d.ids.len(), 1);
        assert_eq!(d.ids[0].as_fasta(), id, "id oid {}", oid);
        assert_eq!(d.title, title);
        let n = np.defline(oid).unwrap();
        assert_eq!(n.title, header);
        assert_eq!(n.ids[0].as_fasta(), format!("gnl|BL_ORD_ID|{}", oid));
        assert_eq!(n.set.unwrap()[0].taxid, Some(0));
    };
    for line in BufReader::new(f).lines() {
        let line = line.unwrap();
        if let Some(h) = line.strip_prefix('>') {
            if !header.is_empty() {
                check(&header, &seq, oid);
                oid += 1;
            }
            header = h.to_string();
            seq.clear();
        } else {
            seq.extend_from_slice(line.trim_end().as_bytes());
        }
    }
    check(&header, &seq, oid);
    assert_eq!(oid as usize + 1, sp.num_seqs());
}

#[test]
fn db_matches_blastdbcmd_dump() {
    let Some(dir) = testdata() else { return };
    let Ok(dumps) = std::env::var("BLASTP_FAST_IO_DUMPS") else {
        eprintln!("BLASTP_FAST_IO_DUMPS unset; skipping");
        return;
    };
    for (db, dump) in [("swissprot", "dump_sp.tsv"), ("swissprot_noparse", "dump_np.tsv")] {
        let d = BlastDb::open(&format!("{}/{}", dir, db)).unwrap();
        let f = std::fs::File::open(format!("{}/{}", dumps, dump)).unwrap();
        let mut n = 0;
        for line in BufReader::new(f).lines() {
            let line = line.unwrap();
            let c: Vec<&str> = line.split('\t').collect();
            let oid: u32 = c[0].parse().unwrap();
            let dl = d.defline(oid).unwrap();
            let best = blastp_fast::db::best_by_text_score(&dl.ids).unwrap();
            assert_eq!(best.as_fasta(), c[1]);
            assert_eq!(best.label_content(false), c[2]);
            assert_eq!(dl.set.as_ref().unwrap()[0].title.as_deref().unwrap_or(""), c[3]);
            assert_eq!(d.seq_len(oid).to_string(), c[4]);
            assert_eq!(decode(d.seq(oid)), c[5].as_bytes());
            n += 1;
        }
        assert_eq!(n, d.num_seqs());
    }
}

#[test]
fn alias_volumes_sorted_and_oids_adjusted() {
    let Some(dir) = testdata() else { return };
    let tmp = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("io_alias");
    std::fs::create_dir_all(&tmp).unwrap();
    let pal = tmp.join("comb.pal");
    std::fs::write(&pal, format!("# test\nDBLIST {d}/swissprot_noparse {d}/swissprot\n", d = dir)).unwrap();
    let db = BlastDb::open(tmp.join("comb").to_str().unwrap()).unwrap();
    assert_eq!(db.title(), "swissprot_noparse; swissprot");
    assert_eq!(db.num_seqs(), 2 * 575_748);
    assert_eq!(db.total_length(), 2 * 209_017_843);
    let vols: Vec<_> = db.volumes().iter().map(|v| v.base.rsplit('/').next().unwrap().to_string()).collect();
    assert_eq!(vols, vec!["swissprot", "swissprot_noparse"]);
    let d = db.defline(575_748 + 3).unwrap();
    assert!(matches!(&d.ids[0], SeqId::General { db, .. } if db == "BL_ORD_ID"));
    assert_eq!(d.ids[0].as_fasta(), format!("gnl|BL_ORD_ID|{}", 575_748 + 3));
    assert_eq!(db.seq(575_748 + 3), db.seq(3));
    std::fs::write(&pal, format!("TITLE t\nLENGTH 5\nDBLIST {d}/swissprot\n", d = dir)).unwrap();
    let db = BlastDb::open(tmp.join("comb").to_str().unwrap()).unwrap();
    assert_eq!(db.title(), "t");
    assert_eq!(db.total_length(), 5);
    std::fs::write(&pal, format!("DBLIST {d}/swissprot\nGILIST x.gil\n", d = dir)).unwrap();
    assert!(BlastDb::open(tmp.join("comb").to_str().unwrap()).is_err());
}
