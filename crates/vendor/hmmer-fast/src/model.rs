//! Per-model search context: generic profile + filter profiles, built once per query model.

use crate::bg::Bg;
use crate::hmm::Hmm;
use crate::msv::{isa_width, MsvProfile};
use crate::post::FbProfile;
use crate::profile::Profile;
use crate::simd::Isa;
use crate::vit::VitProfile;

pub struct ModelCtx {
    pub idx: usize,
    pub gm: Profile,
    pub msv: MsvProfile,
    pub vit: VitProfile,
    /// Forward/Backward odds-ratio profile (cloned per worker: it is length-reconfigured)
    pub fb: FbProfile,
    pub m: usize,
}

impl ModelCtx {
    pub fn new(idx: usize, hmm: &Hmm, isa: Isa) -> Self {
        let bg = Bg::new();
        // hmmsearch/hmmscan configure with L=100 / 400 respectively; every length-dependent
        // parameter is reconfigured per target, so the initial L never matters.
        let gm = Profile::config(hmm, &bg, 100);
        let mut msv = MsvProfile::new(&gm);
        msv.build_tables(isa_width(isa));
        let vit = VitProfile::new(&gm);
        let fb = FbProfile::new(&gm);
        ModelCtx { idx, m: hmm.m, gm, msv, vit, fb }
    }

    /// Approximate resident bytes, for grouping models under a memory budget.
    pub fn approx_bytes(m: usize) -> usize {
        // profile ~264 B/node, FB odds ~150, MSV tables ~90, Viterbi ~240
        m * 1000 + 8192
    }
}
