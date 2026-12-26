//! prodigal-fast: bit-exact native reimplementation of Prodigal v2.6.3
//! (Doug Hyatt et al., BMC Bioinformatics 2010; GPL-3.0).

pub mod capi;
pub mod cfmt;
pub mod dpfast;
pub mod dprog;
pub mod driver;
pub mod gene;
pub mod gpu;
pub mod info;
pub mod meta_run;
pub mod mscore;
pub mod node;
pub mod pipeline;
pub mod pool;
pub mod sequence;
pub mod simd;
pub mod training;
