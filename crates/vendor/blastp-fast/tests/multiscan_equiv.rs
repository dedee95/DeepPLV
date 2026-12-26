//! The group scanner (one subject scan for many queries) must give exactly the per-query
//! preliminary search results. Synthetic data: random queries, random subjects with planted
//! mutated copies of query segments (substitutions and indels), short and empty subjects.
use blastp_fast::alphabet::{decode, encode};
use blastp_fast::db::{SubjectSet, SubjectSource as _};
use blastp_fast::multiscan;
use blastp_fast::prelim::{PrelimCollector, PrelimSearcher};
use blastp_fast::setup::{self, QuerySetup};
use blastp_fast::types::{Query, SearchOptions};

const AA: &[u8] = b"ACDEFGHIKLMNPQRSTVWY";

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn protein(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| AA[self.below(AA.len())]).collect()
    }
}

fn mutate(r: &mut Rng, src: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    for &c in src {
        match r.below(20) {
            0 => {}
            1 => {
                out.push(c);
                let n = 1 + r.below(3);
                out.extend(r.protein(n));
            }
            2..=5 => out.push(AA[r.below(AA.len())]),
            _ => out.push(c),
        }
    }
    out
}

fn sorted_debug(lists: Vec<Vec<blastp_fast::types::HspList>>) -> Vec<String> {
    lists.into_iter().map(|l| format!("{l:?}")).collect()
}

/// The engine's per-query CPU path (no group scan).
fn per_query_cpu(searchers: &[PrelimSearcher], set: &SubjectSet, threads: usize) -> Vec<PrelimCollector> {
    let shared = blastp_fast::prelim::SharedCollectors::new(searchers);
    std::thread::scope(|sc| {
        for t in 0..threads {
            let shared = &shared;
            sc.spawn(move || {
                let mut cols = shared.local();
                for (qi, srch) in searchers.iter().enumerate() {
                    let mut ws = srch.new_workspace();
                    for oid in (t..set.num_seqs()).step_by(threads) {
                        if let Some(l) = srch.search_subject(&mut ws, oid as u32, set.seq(oid as u32)) {
                            cols.add(qi, l);
                        }
                    }
                }
            });
        }
    });
    shared.into_inner()
}

#[test]
fn group_scan_equals_per_query_scan() {
    let mut r = Rng(0x2545F4914F6CDD1D);
    let queries: Vec<Query> = (0..14)
        .map(|i| {
            let len = [8, 15, 40, 120, 300, 700, 1500][i % 7] + r.below(30);
            let seq = encode(&r.protein(len));
            Query { id: format!("q{i}"), title: String::new(), seq }
        })
        .collect();
    let mut subjects = Vec::new();
    for i in 0..1500 {
        let n = [0, 1, 2, 3, 50, 250, 600][i % 7] + r.below(40);
        let mut s = r.protein(n);
        if i % 7 != 0 {
            let q = &queries[r.below(queries.len())].seq;
            if q.len() > 20 {
                let a = r.below(q.len() - 10);
                let b = (a + 10 + r.below(q.len() - a - 10)).min(q.len());
                let letters = decode(&q[a..b]);
                let insert = mutate(&mut r, &letters);
                let at = r.below(s.len() + 1);
                s.splice(at..at, insert);
            }
        }
        subjects.push(Query { id: format!("s{i}"), title: String::new(), seq: encode(&s) });
    }
    let set = SubjectSet::new("synthetic", subjects);
    // Database-sized statistics so that the e-value cutoffs are realistic.
    let src = setup::SubjectSource { total_length: 200_000_000, num_seqs: 500_000, avg_seq_len: 400, min_seq_len: 10, first_seq_len: 0 };
    // max_target_seqs 2: the shared hit lists overflow, so workers drop lists by e-value floor.
    for (cbs, mts) in [(0u8, 500usize), (2, 500), (0, 2), (2, 2)] {
        let opts = SearchOptions { comp_based_stats: cbs, max_target_seqs: mts, ..SearchOptions::default() };
        let setups: Vec<QuerySetup> = queries.iter().map(|q| QuerySetup::with_source(&opts, q, src).unwrap()).collect();
        let searchers: Vec<PrelimSearcher> =
            queries.iter().zip(&setups).map(|(q, s)| PrelimSearcher::new(&opts, s, &q.seq).unwrap()).collect();
        assert!(multiscan::supported(&searchers));

        let mut per_query: Vec<PrelimCollector> =
            searchers.iter().map(|s| PrelimCollector::new(s.setup.prelim_hitlist_size)).collect();
        for (srch, col) in searchers.iter().zip(per_query.iter_mut()) {
            let mut ws = srch.new_workspace();
            for oid in 0..set.num_seqs() as u32 {
                if let Some(l) = srch.search_subject(&mut ws, oid, set.seq(oid)) {
                    col.add(l);
                }
            }
        }
        let want = sorted_debug(per_query.into_iter().map(|c| c.finish(cbs > 0)).collect());
        assert!(want.iter().any(|l| l.len() > 2), "the planted homologs must produce hits");
        for threads in [1, 3, 8] {
            let got = sorted_debug(multiscan::prelim_groups(&searchers, &set, threads).into_iter().map(|c| c.finish(cbs > 0)).collect());
            assert_eq!(got, want, "groups: cbs {cbs} max_target_seqs {mts} threads {threads}");
            let got = sorted_debug(per_query_cpu(&searchers, &set, threads).into_iter().map(|c| c.finish(cbs > 0)).collect());
            assert_eq!(got, want, "per query: cbs {cbs} max_target_seqs {mts} threads {threads}");
        }
    }
}
