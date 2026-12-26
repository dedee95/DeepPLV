//! Report formatters with blastp 2.9.0 byte-for-byte output: `-outfmt 0` (pairwise),
//! `6` / `7` / `10` (tabular, commented tabular, CSV).
//!
//! Formatters write into a `Vec<u8>`: titles are emitted as raw bytes, the way the NCBI
//! formatters truncate and wrap them.

mod aln;
mod defline;
pub mod pairwise;
mod printf;
pub mod tabular;
mod wrap;

pub use aln::{AlnRows, DisplayMatrix};
pub use defline::generate_defline;
pub use pairwise::{Gumbel, PairwiseParams};
pub use tabular::{parse_outfmt, OutFmt, Tabular, TabularContext, TAXDB_WARNING};

/// Program/version banner used by both report styles.
pub const PROGRAM_VERSION: &str = "BLASTP 2.9.0+";
