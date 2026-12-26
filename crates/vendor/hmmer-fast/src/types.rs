//! Shared result types mirroring HMMER's P7_HIT / P7_DOMAIN / P7_ALIDISPLAY.

#[derive(Clone, Debug, Default)]
pub struct AliDisplay {
    pub rfline: Option<String>,
    pub mmline: Option<String>,
    pub csline: Option<String>,
    pub model: String,
    pub mline: String,
    pub aseq: String,
    pub ppline: Option<String>,
    pub n: usize,
    pub hmmname: String,
    pub hmmacc: String,
    pub hmmfrom: i32,
    pub hmmto: i32,
    pub m: i32,
    pub sqname: String,
    pub sqacc: String,
    pub sqfrom: i64,
    pub sqto: i64,
    pub l: i64,
}

#[derive(Clone, Debug, Default)]
pub struct Domain {
    pub ienv: i64,
    pub jenv: i64,
    pub iali: i64,
    pub jali: i64,
    /// Forward score in envelope, nats, without null2 correction
    pub envsc: f32,
    /// null2 score for this domain, nats
    pub domcorrection: f32,
    /// FLogsum(0, log(omega)+domcorrection), nats
    pub dombias: f32,
    /// optimal accuracy score (expected # residues correctly aligned)
    pub oasc: f32,
    /// bits, null corrected
    pub bitscore: f32,
    pub lnp: f64,
    pub is_reported: bool,
    pub is_included: bool,
    pub ad: Option<AliDisplay>,
}

pub const IS_INCLUDED: u32 = 1 << 0;
pub const IS_REPORTED: u32 = 1 << 1;
pub const IS_NEW: u32 = 1 << 2;
pub const IS_DROPPED: u32 = 1 << 3;
pub const IS_DUPLICATE: u32 = 1 << 4;

#[derive(Clone, Debug, Default)]
pub struct Hit {
    pub name: String,
    pub acc: Option<String>,
    pub desc: Option<String>,
    pub sortkey: f64,
    pub score: f32,
    pub pre_score: f32,
    pub sum_score: f32,
    pub lnp: f64,
    pub pre_lnp: f64,
    pub sum_lnp: f64,
    pub nexpected: f32,
    pub nregions: i32,
    pub nclustered: i32,
    pub noverlaps: i32,
    pub nenvelopes: i32,
    pub ndom: i32,
    pub flags: u32,
    pub nreported: i32,
    pub nincluded: i32,
    pub best_domain: usize,
    /// target index in input order (hmmsearch: sequence index; hmmscan: model index)
    pub seqidx: i64,
    pub dcl: Vec<Domain>,
}

/// Per-search pipeline accounting (P7_PIPELINE counters).
#[derive(Clone, Debug, Default)]
pub struct PipelineStats {
    pub nmodels: u64,
    pub nseqs: u64,
    pub nres: u64,
    pub nnodes: u64,
    pub n_past_msv: u64,
    pub n_past_bias: u64,
    pub n_past_vit: u64,
    pub n_past_fwd: u64,
    pub n_output: u64,
    pub pos_past_msv: u64,
    pub pos_past_bias: u64,
    pub pos_past_vit: u64,
    pub pos_past_fwd: u64,
    pub pos_output: u64,
}

impl PipelineStats {
    pub fn merge(&mut self, o: &PipelineStats) {
        self.nmodels += o.nmodels;
        self.nseqs += o.nseqs;
        self.nres += o.nres;
        self.nnodes += o.nnodes;
        self.n_past_msv += o.n_past_msv;
        self.n_past_bias += o.n_past_bias;
        self.n_past_vit += o.n_past_vit;
        self.n_past_fwd += o.n_past_fwd;
        self.n_output += o.n_output;
        self.pos_past_msv += o.pos_past_msv;
        self.pos_past_bias += o.pos_past_bias;
        self.pos_past_vit += o.pos_past_vit;
        self.pos_past_fwd += o.pos_past_fwd;
        self.pos_output += o.pos_output;
    }
}
