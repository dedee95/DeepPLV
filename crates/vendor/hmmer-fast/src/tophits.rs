//! Hit list handling (P7_TOPHITS): sorting, merging, thresholding, width helpers.
//!
//! Port of the bookkeeping parts of HMMER 3.4 `p7_tophits.c` used by hmmsearch/hmmscan.
//! `hits` is kept in ranked order after `sort_by_sortkey()` / `merge()`; the printers in
//! `output.rs` walk it in that order (C walks `th->hit[]`, the sorted pointer array).

use crate::pipeline::{Mode, PliConfig};
use crate::types::{Hit, PipelineStats, IS_DUPLICATE, IS_INCLUDED, IS_REPORTED};
use std::cmp::Ordering;

#[derive(Clone, Debug, Default)]
pub struct TopHits {
    pub hits: Vec<Hit>,
    /// number of targets flagged IS_REPORTED (set by `threshold()`)
    pub nreported: u64,
    /// number of targets flagged IS_INCLUDED (set by `threshold()`)
    pub nincluded: u64,
    is_sorted: bool,
}

/// `hit_sorter_by_sortkey()`: descending sortkey; ties by name (strcmp), then strand
/// (+ first), then ascending dcl[0].iali.
pub fn cmp_by_sortkey(h1: &Hit, h2: &Hit) -> Ordering {
    if h1.sortkey < h2.sortkey {
        return Ordering::Greater;
    }
    if h1.sortkey > h2.sortkey {
        return Ordering::Less;
    }
    match h1.name.as_bytes().cmp(h2.name.as_bytes()) {
        Ordering::Equal => {}
        c => return c,
    }
    let d1 = h1.dcl.first().unwrap_or_else(|| panic!("hit {} has no domains", h1.name));
    let d2 = h2.dcl.first().unwrap_or_else(|| panic!("hit {} has no domains", h2.name));
    let dir1 = if d1.iali < d1.jali { 1 } else { -1 };
    let dir2 = if d2.iali < d2.jali { 1 } else { -1 };
    if dir1 != dir2 {
        // C returns dir2: positive-strand hit goes first
        return if dir2 > 0 { Ordering::Greater } else { Ordering::Less };
    }
    d1.iali.cmp(&d2.iali)
}

impl TopHits {
    pub fn new() -> Self {
        TopHits::default()
    }

    pub fn len(&self) -> usize {
        self.hits.len()
    }

    pub fn is_empty(&self) -> bool {
        self.hits.is_empty()
    }

    pub fn push(&mut self, h: Hit) {
        self.hits.push(h);
        self.is_sorted = false;
    }

    /// p7_tophits_SortBySortkey()
    pub fn sort_by_sortkey(&mut self) {
        if self.is_sorted {
            return;
        }
        self.hits.sort_by(cmp_by_sortkey);
        self.is_sorted = true;
    }

    /// p7_tophits_Merge(): merge `other` into `self`; both are sorted first, ties keep
    /// `self`'s hit ahead of `other`'s. Result is sorted.
    pub fn merge(&mut self, mut other: TopHits) {
        if other.hits.is_empty() {
            return;
        }
        self.sort_by_sortkey();
        other.sort_by_sortkey();
        let a = std::mem::take(&mut self.hits);
        let mut out = Vec::with_capacity(a.len() + other.hits.len());
        let mut ia = a.into_iter().peekable();
        let mut ib = other.hits.into_iter().peekable();
        loop {
            let take_b = match (ia.peek(), ib.peek()) {
                (Some(x), Some(y)) => cmp_by_sortkey(x, y) == Ordering::Greater,
                (Some(_), None) => false,
                (None, Some(_)) => true,
                (None, None) => break,
            };
            out.push(if take_b { ib.next().unwrap() } else { ia.next().unwrap() });
        }
        self.hits = out;
        self.is_sorted = true;
    }

    /// p7_tophits_Threshold(), plus the Z bookkeeping C does in p7_pli_NewSeq/NewModel/Merge:
    /// when Z was not set by option, Z = number of targets searched (nseqs for hmmsearch,
    /// nmodels for hmmscan). When domZ was not set by option, domZ = number of reported targets.
    ///
    /// With model-specific bit cutoffs (--cut_ga/tc/nc) flags must already have been set per
    /// hit by the pipeline (see `flag_by_model_cutoffs`); here they are only counted.
    pub fn threshold(&mut self, pli: &mut PliConfig, stats: &PipelineStats) {
        assert!(self.is_sorted || self.hits.len() < 2, "threshold() on an unsorted hit list");
        if !pli.z_set_by_option {
            pli.z = match pli.mode {
                Mode::Search => stats.nseqs as f64,
                Mode::Scan => stats.nmodels as f64,
            };
        }

        if pli.use_bit_cutoffs.is_none() {
            for h in self.hits.iter_mut() {
                if h.flags & IS_DUPLICATE == 0 && pli.target_reportable(h.score, h.lnp) {
                    h.flags |= IS_REPORTED;
                    if pli.target_includable(h.score, h.lnp) {
                        h.flags |= IS_INCLUDED;
                    }
                }
            }
        }

        self.nreported = 0;
        self.nincluded = 0;
        for h in &self.hits {
            if h.flags & IS_REPORTED != 0 {
                self.nreported += 1;
            }
            if h.flags & IS_INCLUDED != 0 {
                self.nincluded += 1;
            }
        }

        if !pli.domz_set_by_option {
            pli.dom_z = self.nreported as f64;
        }

        if pli.use_bit_cutoffs.is_none() {
            for h in self.hits.iter_mut() {
                if h.flags & IS_REPORTED == 0 {
                    continue;
                }
                let included = h.flags & IS_INCLUDED != 0;
                let nd = ndom(h);
                for d in h.dcl[..nd].iter_mut() {
                    if pli.domain_reportable(d.bitscore, d.lnp) {
                        d.is_reported = true;
                    }
                    if included && pli.domain_includable(d.bitscore, d.lnp) {
                        d.is_included = true;
                    }
                }
            }
        }

        for h in self.hits.iter_mut() {
            let nd = ndom(h);
            h.nreported = h.dcl[..nd].iter().filter(|d| d.is_reported).count() as i32;
            h.nincluded = h.dcl[..nd].iter().filter(|d| d.is_included).count() as i32;
        }

        workaround_bug_h74(self);
    }

    /// p7_tophits_GetMaxNameLength(): over all hits, reported or not.
    pub fn max_name_length(&self) -> usize {
        self.hits.iter().map(|h| h.name.len()).max().unwrap_or(0)
    }

    /// p7_tophits_GetMaxAccessionLength()
    pub fn max_accession_length(&self) -> usize {
        self.hits.iter().map(|h| h.acc.as_deref().map_or(0, str::len)).max().unwrap_or(0)
    }

    /// p7_tophits_GetMaxShownLength(): --acc shows the accession when non-empty, else the name.
    pub fn max_shown_length(&self) -> usize {
        self.hits.iter().map(|h| shown_name(h, true).len()).max().unwrap_or(0)
    }
}

/// Name shown for a hit: the accession under --acc if it has a non-empty one.
pub fn shown_name(h: &Hit, show_acc: bool) -> &str {
    match h.acc.as_deref() {
        Some(a) if show_acc && !a.is_empty() => a,
        _ => &h.name,
    }
}

fn ndom(h: &Hit) -> usize {
    let nd = usize::try_from(h.ndom).unwrap_or_else(|_| panic!("hit {}: negative ndom", h.name));
    assert!(nd <= h.dcl.len(), "hit {}: ndom {} > dcl.len() {}", h.name, nd, h.dcl.len());
    nd
}

/// The bit-cutoff flagging p7_Pipeline() does per hit when --cut_ga/--cut_tc/--cut_nc is on,
/// using the thresholds `pli.new_model_thresholds()` loaded for the hit's model. Call it for
/// each hit as it is created (hmmscan: per target model; hmmsearch: per query model).
pub fn flag_by_model_cutoffs(hit: &mut Hit, pli: &PliConfig) {
    assert!(pli.use_bit_cutoffs.is_some(), "flag_by_model_cutoffs() without --cut_*");
    if pli.target_reportable(hit.score, hit.lnp) {
        hit.flags |= IS_REPORTED;
        if pli.target_includable(hit.score, hit.lnp) {
            hit.flags |= IS_INCLUDED;
        }
    }
    let nd = ndom(hit);
    for d in hit.dcl[..nd].iter_mut() {
        if pli.domain_reportable(d.bitscore, d.lnp) {
            d.is_reported = true;
            if pli.domain_includable(d.bitscore, d.lnp) {
                d.is_included = true;
            }
        }
    }
}

/// workaround_bug_h74(): two envelopes with identical alignment endpoints; show only the
/// higher-scoring one.
fn workaround_bug_h74(th: &mut TopHits) {
    for h in th.hits.iter_mut() {
        if h.noverlaps == 0 {
            continue;
        }
        let nd = ndom(h);
        for d1 in 0..nd {
            for d2 in d1 + 1..nd {
                if h.dcl[d1].iali == h.dcl[d2].iali && h.dcl[d1].jali == h.dcl[d2].jali {
                    let r = if h.dcl[d1].bitscore >= h.dcl[d2].bitscore { d2 } else { d1 };
                    if h.dcl[r].is_reported {
                        h.dcl[r].is_reported = false;
                        h.nreported -= 1;
                    }
                    if h.dcl[r].is_included {
                        h.dcl[r].is_included = false;
                        h.nincluded -= 1;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Domain;

    fn hit(name: &str, sortkey: f64, iali: i64, jali: i64) -> Hit {
        Hit {
            name: name.into(),
            sortkey,
            ndom: 1,
            dcl: vec![Domain { iali, jali, ..Default::default() }],
            ..Default::default()
        }
    }

    #[test]
    fn sort_and_merge_tiebreaks() {
        let mut a = TopHits::new();
        a.push(hit("b", 1.0, 5, 9));
        a.push(hit("a", 1.0, 5, 9));
        a.push(hit("z", 3.0, 1, 2));
        a.push(hit("a", 1.0, 2, 9));
        let mut b = TopHits::new();
        b.push(hit("a", 1.0, 9, 3)); // reverse strand sorts after forward
        b.push(hit("y", 3.0, 1, 2));
        b.push(hit("q", 0.5, 1, 2));
        a.merge(b);
        let got: Vec<(String, i64)> = a.hits.iter().map(|h| (h.name.clone(), h.dcl[0].iali)).collect();
        let want = [("y", 1), ("z", 1), ("a", 2), ("a", 5), ("a", 9), ("b", 5), ("q", 1)];
        let want: Vec<(String, i64)> = want.iter().map(|(n, i)| (n.to_string(), *i)).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn threshold_sets_z_domz_and_flags() {
        let mut pli = PliConfig::new(Mode::Search);
        let mut th = TopHits::new();
        for (i, lnp) in [1e-9f64.ln(), 1e-5f64.ln(), 0.5f64.ln()].iter().enumerate() {
            let mut h = hit(&format!("s{i}"), -lnp, 1, 10);
            h.lnp = *lnp;
            h.dcl[0].lnp = *lnp;
            th.push(h);
        }
        th.sort_by_sortkey();
        let stats = PipelineStats { nseqs: 100, ..Default::default() };
        th.threshold(&mut pli, &stats);
        assert_eq!(pli.z, 100.0);
        // E-values: 1e-7, 1e-3 (both included), 50 (not reported)
        assert_eq!(th.nreported, 2);
        assert_eq!(th.nincluded, 2);
        assert_eq!(pli.dom_z, 2.0);
        assert_eq!(th.hits[2].flags, 0);
        let h = th.hits.iter().find(|h| h.name == "s1").unwrap();
        assert_eq!(h.nreported, 1);
        assert_eq!(h.nincluded, 1);
    }
}
