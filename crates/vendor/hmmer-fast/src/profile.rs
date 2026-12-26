//! Generic search profile (P7_PROFILE), configured exactly as p7_ProfileConfig(..., p7_LOCAL).

use crate::alphabet::{fexpect_sc_vec, K, KP};
use crate::bg::Bg;
use crate::hmm::*;

// p7P transition indices (generic profile order)
pub const P_MM: usize = 0;
pub const P_IM: usize = 1;
pub const P_DM: usize = 2;
pub const P_BM: usize = 3;
pub const P_MD: usize = 4;
pub const P_DD: usize = 5;
pub const P_MI: usize = 6;
pub const P_II: usize = 7;
pub const P_NTRANS: usize = 8;

// special states / transitions
pub const XE: usize = 0;
pub const XN: usize = 1;
pub const XJ: usize = 2;
pub const XC: usize = 3;
pub const LOOP: usize = 0;
pub const MOVE: usize = 1;

const NEG_INF: f32 = f32::NEG_INFINITY;

#[derive(Clone, Debug)]
pub struct Profile {
    pub m: usize,
    /// tsc[k][P_*], k = 0..=M; tsc[k-1][P_BM] is the local entry score into M_k.
    pub tsc: Vec<[f32; P_NTRANS]>,
    /// msc[k][x], k = 0..=M
    pub msc: Vec<[f32; KP]>,
    /// isc[k][x], k = 0..=M
    pub isc: Vec<[f32; KP]>,
    /// xsc[XE|XN|XJ|XC][LOOP|MOVE]
    pub xsc: [[f32; 2]; 4],
    pub nj: f32,
    pub l: usize,
    pub name: String,
    pub acc: Option<String>,
    pub desc: Option<String>,
    pub evparam: [f32; 6],
    pub cutoff: [f32; 6],
    pub compo: [f32; K],
    pub consensus: Vec<u8>,
    pub rf: Option<Vec<u8>>,
    pub mm: Option<Vec<u8>>,
    pub cs: Option<Vec<u8>>,
}

impl Profile {
    #[inline]
    pub fn tsc(&self, k: usize, s: usize) -> f32 {
        self.tsc[k][s]
    }
    #[inline]
    pub fn msc(&self, k: usize, x: usize) -> f32 {
        self.msc[k][x]
    }
    #[inline]
    pub fn isc(&self, k: usize, x: usize) -> f32 {
        self.isc[k][x]
    }

    /// p7_ProfileConfig(hmm, bg, gm, L, p7_LOCAL)  (local, multihit)
    pub fn config(hmm: &Hmm, bg: &Bg, l: usize) -> Profile {
        let m = hmm.m;
        let mut tsc = vec![[NEG_INF; P_NTRANS]; m + 1];
        let mut msc = vec![[NEG_INF; KP]; m + 1];
        let mut isc = vec![[NEG_INF; KP]; m + 1];

        // Local entry: occ[k] / sum_i occ[i] * (M-i+1)
        let occ = calculate_occupancy(hmm);
        let mut z = 0.0f32;
        for k in 1..=m {
            z += occ[k] * ((m - k + 1) as f32);
        }
        for k in 1..=m {
            tsc[k - 1][P_BM] = ((occ[k] / z) as f64).ln() as f32;
        }
        let mut xsc = [[0.0f32; 2]; 4];
        // multihit
        xsc[XE][MOVE] = -(std::f64::consts::LN_2 as f32);
        xsc[XE][LOOP] = -(std::f64::consts::LN_2 as f32);
        let nj = 1.0f32;

        for k in 1..m {
            let t = &hmm.t[k];
            let tp = &mut tsc[k];
            tp[P_MM] = (t[H_MM] as f64).ln() as f32;
            tp[P_MI] = (t[H_MI] as f64).ln() as f32;
            tp[P_MD] = (t[H_MD] as f64).ln() as f32;
            tp[P_IM] = (t[H_IM] as f64).ln() as f32;
            tp[P_II] = (t[H_II] as f64).ln() as f32;
            tp[P_DM] = (t[H_DM] as f64).ln() as f32;
            tp[P_DD] = (t[H_DD] as f64).ln() as f32;
        }

        let mut sc = [0.0f32; KP];
        sc[K] = NEG_INF;
        sc[KP - 2] = NEG_INF;
        sc[KP - 1] = NEG_INF;
        for k in 1..=m {
            for x in 0..K {
                sc[x] = ((hmm.mat[k][x] as f64) / (bg.f[x] as f64)).ln() as f32;
            }
            fexpect_sc_vec(&mut sc, &bg.f);
            msc[k][..KP].copy_from_slice(&sc[..KP]);
        }
        for x in 0..KP {
            for k in 1..m {
                isc[k][x] = 0.0;
            }
            isc[m][x] = NEG_INF;
        }
        for k in 1..=m {
            isc[k][K] = NEG_INF;
            isc[k][KP - 2] = NEG_INF;
            isc[k][KP - 1] = NEG_INF;
        }
        // missing-data and gap codes never score (profile_Create initialisation)
        for k in 0..=m {
            msc[k][K] = NEG_INF;
            msc[k][KP - 1] = NEG_INF;
        }

        let mut gm = Profile {
            m,
            tsc,
            msc,
            isc,
            xsc,
            nj,
            l: 0,
            name: hmm.name.clone(),
            acc: hmm.acc.clone(),
            desc: hmm.desc.clone(),
            evparam: hmm.evparam,
            cutoff: hmm.cutoff,
            compo: hmm.compo,
            consensus: hmm.consensus.clone(),
            rf: hmm.rf.clone(),
            mm: hmm.mm.clone(),
            cs: hmm.cs.clone(),
        };
        gm.reconfig_length(l);
        gm
    }

    /// p7_ReconfigLength()
    pub fn reconfig_length(&mut self, l: usize) {
        let pmove = (2.0f32 + self.nj) / (l as f32 + 2.0f32 + self.nj);
        let ploop = 1.0f32 - pmove;
        let lp = (ploop as f64).ln() as f32;
        let lm = (pmove as f64).ln() as f32;
        for s in [XN, XC, XJ] {
            self.xsc[s][LOOP] = lp;
            self.xsc[s][MOVE] = lm;
        }
        self.l = l;
    }
}

/// p7_hmm_CalculateOccupancy() match occupancies, mixed float/double exactly as C.
pub fn calculate_occupancy(hmm: &Hmm) -> Vec<f32> {
    let m = hmm.m;
    let mut mocc = vec![0.0f32; m + 1];
    mocc[0] = 0.0;
    mocc[1] = hmm.t[0][H_MI] + hmm.t[0][H_MM];
    for k in 2..=m {
        let a = mocc[k - 1] * (hmm.t[k - 1][H_MM] + hmm.t[k - 1][H_MI]); // float
        let b = (1.0f64 - mocc[k - 1] as f64) * hmm.t[k - 1][H_DM] as f64; // double
        mocc[k] = (a as f64 + b) as f32;
    }
    mocc
}
