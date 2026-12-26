//! Pipeline configuration and reporting/inclusion predicates (P7_PIPELINE thresholds).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// hmmsearch: one query model vs many target sequences
    Search,
    /// hmmscan: one query sequence vs many target models
    Scan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitCutoff {
    Ga,
    Tc,
    Nc,
}

#[derive(Clone, Debug)]
pub struct PliConfig {
    pub mode: Mode,
    pub by_e: bool,
    pub e: f64,
    pub t: f64,
    pub dom_by_e: bool,
    pub dom_e: f64,
    pub dom_t: f64,
    pub inc_by_e: bool,
    pub inc_e: f64,
    pub inc_t: f64,
    pub incdom_by_e: bool,
    pub incdom_e: f64,
    pub incdom_t: f64,
    pub use_bit_cutoffs: Option<BitCutoff>,
    /// search space size; 0 while unknown (set from #targets at the end)
    pub z: f64,
    pub dom_z: f64,
    pub z_set_by_option: bool,
    pub domz_set_by_option: bool,
    pub do_max: bool,
    pub do_biasfilter: bool,
    pub do_null2: bool,
    pub f1: f64,
    pub f2: f64,
    pub f3: f64,
    /// RNG seed for stochastic traceback clustering (default 42; reseeded per comparison)
    pub seed: u32,
}

impl PliConfig {
    pub fn new(mode: Mode) -> Self {
        PliConfig {
            mode,
            by_e: true,
            e: 10.0,
            t: 0.0,
            dom_by_e: true,
            dom_e: 10.0,
            dom_t: 0.0,
            inc_by_e: true,
            inc_e: 0.01,
            inc_t: 0.0,
            incdom_by_e: true,
            incdom_e: 0.01,
            incdom_t: 0.0,
            use_bit_cutoffs: None,
            z: 0.0,
            dom_z: 0.0,
            z_set_by_option: false,
            domz_set_by_option: false,
            do_max: false,
            do_biasfilter: true,
            do_null2: true,
            f1: 0.02,
            f2: 1e-3,
            f3: 1e-5,
            seed: 42,
        }
    }

    pub fn set_bit_cutoffs(&mut self, c: BitCutoff) {
        self.t = 0.0;
        self.dom_t = 0.0;
        self.by_e = false;
        self.dom_by_e = false;
        self.inc_t = 0.0;
        self.incdom_t = 0.0;
        self.inc_by_e = false;
        self.incdom_by_e = false;
        self.use_bit_cutoffs = Some(c);
    }

    pub fn set_max(&mut self) {
        self.do_max = true;
        self.do_biasfilter = false;
        self.f2 = 1.0;
        self.f3 = 1.0;
        self.f1 = 1.0;
    }

    /// p7_pli_NewModelThresholds(): load per-model GA/TC/NC bit thresholds.
    pub fn new_model_thresholds(&mut self, cutoff: &[f32; 6], name: &str) -> Result<(), String> {
        use crate::hmm::{GA1, GA2, NC1, NC2, TC1, TC2, UNSET};
        let (a, b, tag) = match self.use_bit_cutoffs {
            None => return Ok(()),
            Some(BitCutoff::Ga) => (GA1, GA2, "GA"),
            Some(BitCutoff::Tc) => (TC1, TC2, "TC"),
            Some(BitCutoff::Nc) => (NC1, NC2, "NC"),
        };
        if cutoff[a] == UNSET {
            return Err(format!("{} bit thresholds unavailable on model {}\n", tag, name));
        }
        self.t = cutoff[a] as f64;
        self.inc_t = cutoff[a] as f64;
        self.dom_t = cutoff[b] as f64;
        self.incdom_t = cutoff[b] as f64;
        Ok(())
    }

    #[inline]
    pub fn target_reportable(&self, score: f32, lnp: f64) -> bool {
        if self.by_e {
            lnp.exp() * self.z <= self.e
        } else {
            score as f64 >= self.t
        }
    }
    #[inline]
    pub fn domain_reportable(&self, dom_score: f32, lnp: f64) -> bool {
        if self.dom_by_e {
            lnp.exp() * self.dom_z <= self.dom_e
        } else {
            dom_score as f64 >= self.dom_t
        }
    }
    #[inline]
    pub fn target_includable(&self, score: f32, lnp: f64) -> bool {
        if self.inc_by_e {
            lnp.exp() * self.z <= self.inc_e
        } else {
            score as f64 >= self.inc_t
        }
    }
    #[inline]
    pub fn domain_includable(&self, dom_score: f32, lnp: f64) -> bool {
        if self.incdom_by_e {
            lnp.exp() * self.dom_z <= self.incdom_e
        } else {
            dom_score as f64 >= self.incdom_t
        }
    }
}
