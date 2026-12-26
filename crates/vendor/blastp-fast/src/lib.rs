//! blastp-fast: native reimplementation of NCBI BLAST+ blastp (2.9.0 semantics).
//!
//! Module ownership and the data flow are described in `docs/ARCHITECTURE.md`.

pub mod alphabet;
pub mod simd;
pub mod types;

// scoring & statistics
pub mod matrix;
pub mod stat;
pub mod setup;

// input / output
pub mod db;
pub mod fasta;
pub mod format;

// composition-based statistics library (port of composition_adjustment/)
pub mod compo;

// alignment primitives & HSP management
pub mod gapalign;
pub mod itree;
pub mod hits;

// preliminary search
pub mod lookup;
pub mod scan;
pub mod ungapped;
pub mod prelim;
pub mod multiscan;

// traceback stage
pub mod traceback;
pub mod kappa;

// orchestration
pub mod engine;
pub mod tb_engine;
pub mod gpu_engine;
pub mod cuda;
pub mod cli;
