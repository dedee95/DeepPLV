//! Shared data types crossing module boundaries. Field names mirror the NCBI BLAST core
//! structures (BlastHSP, BlastSeg, GapEditScript, BlastHSPList) so the port stays auditable.

/// User-visible search options (blastp command line). Defaults match `blastp` 2.9.0
/// (task blastp).
#[derive(Clone, Debug)]
pub struct SearchOptions {
    pub matrix: String,
    pub gap_open: i32,
    pub gap_extend: i32,
    pub evalue: f64,
    pub word_size: usize,
    /// Neighbouring-word threshold (BLAST_WORD_THRESHOLD_BLASTP).
    pub threshold: i32,
    /// Two-hit window (BLAST_WINDOW_SIZE_PROT).
    pub window_size: i32,
    /// Ungapped X-drop, bits (BLAST_UNGAPPED_X_DROPOFF_PROT).
    pub xdrop_ungap: f64,
    /// Preliminary gapped X-drop, bits (BLAST_GAP_X_DROPOFF_PROT).
    pub xdrop_gap: f64,
    /// Final (traceback) gapped X-drop, bits (BLAST_GAP_X_DROPOFF_FINAL_PROT).
    pub xdrop_gap_final: f64,
    /// Bit score that triggers gapping (BLAST_GAP_TRIGGER_PROT).
    pub gap_trigger: f64,
    /// 0 = none, 1 = Schaffer 2001, 2 = conditional matrix adjustment (default), 3 = unconditional.
    pub comp_based_stats: u8,
    /// Number of database sequences to keep (hitlist_size). `-max_target_seqs`.
    pub max_target_seqs: usize,
    /// `-max_hsps` (None = unlimited).
    pub max_hsps: Option<usize>,
    /// `-ungapped`
    pub ungapped: bool,
    /// `-use_sw_tback`
    pub use_sw_tback: bool,
    /// `-dbsize` override of the effective database length.
    pub dbsize: Option<i64>,
    /// `-searchsp` override of the effective search space.
    pub searchsp: Option<i64>,
    /// `-culling_limit`
    pub culling_limit: Option<usize>,
}

impl Default for SearchOptions {
    fn default() -> Self {
        SearchOptions {
            matrix: "BLOSUM62".into(),
            gap_open: 11,
            gap_extend: 1,
            evalue: 10.0,
            word_size: 3,
            threshold: 11,
            window_size: 40,
            xdrop_ungap: 7.0,
            xdrop_gap: 15.0,
            xdrop_gap_final: 25.0,
            gap_trigger: 22.0,
            comp_based_stats: 2,
            max_target_seqs: 500,
            max_hsps: None,
            ungapped: false,
            use_sw_tback: false,
            dbsize: None,
            searchsp: None,
            culling_limit: None,
        }
    }
}

/// One query sequence.
#[derive(Clone, Debug)]
pub struct Query {
    /// First whitespace-delimited token of the FASTA defline (without '>').
    pub id: String,
    /// Rest of the defline after the id (may be empty).
    pub title: String,
    /// Residues in NCBIstdaa encoding, no sentinels.
    pub seq: Vec<u8>,
}

/// Database-wide statistics used for effective lengths.
#[derive(Clone, Copy, Debug, Default)]
pub struct DbStats {
    pub total_length: i64,
    pub num_seqs: i64,
}

/// EGapAlignOpType (only the protein-relevant values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum EditOp {
    /// eGapAlignDel = 0: a gap in the query (subject residue consumed).
    Del = 0,
    /// eGapAlignSub = 3: aligned pair.
    Sub = 3,
    /// eGapAlignIns = 6: a gap in the subject (query residue consumed).
    Ins = 6,
}

/// GapEditScript: run-length list of operations, query/subject left to right.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EditScript {
    pub ops: Vec<(EditOp, i32)>,
}

/// BlastSeg.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seg {
    pub offset: i32,
    /// One past the last aligned position.
    pub end: i32,
    pub gapped_start: i32,
}

/// BlastHSP.
#[derive(Clone, Debug, Default)]
pub struct Hsp {
    pub score: i32,
    pub num_ident: i32,
    pub bit_score: f64,
    pub evalue: f64,
    pub query: Seg,
    pub subject: Seg,
    /// Query index within the search (context; always one context per protein query).
    pub context: i32,
    pub gap_info: Option<EditScript>,
    /// Composition adjustment method actually used (blast_kappa), 0 if none.
    pub comp_adjustment_method: i16,
    pub num_positives: i32,
}

/// BlastHSPList: all HSPs for one (query, subject) pair.
#[derive(Clone, Debug, Default)]
pub struct HspList {
    /// Ordinal id of the subject in the database (or index into -subject sequences).
    pub oid: u32,
    pub query_index: u32,
    pub hsps: Vec<Hsp>,
    pub best_evalue: f64,
}

/// Final per-query result handed to the formatters.
#[derive(Clone, Debug, Default)]
pub struct QueryResult {
    pub query_index: usize,
    /// Hit lists in final report order (best first).
    pub hits: Vec<HspList>,
    /// Statistics block for the `-outfmt 0` footer.
    pub stats: QueryStats,
}

/// Karlin-Altschul summary printed in the pairwise report footer.
#[derive(Clone, Copy, Debug, Default)]
pub struct QueryStats {
    pub ungapped_lambda: f64,
    pub ungapped_k: f64,
    pub ungapped_h: f64,
    pub gapped_lambda: f64,
    pub gapped_k: f64,
    pub gapped_h: f64,
    pub alpha: f64,
    pub beta: f64,
    pub alpha_v: f64,
    pub sigma: f64,
    pub length_adjustment: i32,
    pub eff_searchsp: i64,
    pub gap_open: i32,
    pub gap_extend: i32,
}

/// BlastUngappedData: result of an ungapped extension.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UngappedData {
    pub q_start: i32,
    pub s_start: i32,
    pub length: i32,
    pub score: i32,
}

/// BlastInitHSP: an initial (word / ungapped) hit handed to the gapped stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InitHsp {
    pub q_off: i32,
    pub s_off: i32,
    pub ungapped: Option<UngappedData>,
}
