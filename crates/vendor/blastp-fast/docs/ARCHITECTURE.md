# blastp-fast architecture

Goal: byte-for-byte the same `-outfmt 6` / `-outfmt 0` output as NCBI BLAST+ 2.9.0 `blastp`
(task blastp, defaults: BLOSUM62, gap 11/1, word 3, threshold 11, window 40, ungapped X-drop 7
bits, gapped X-drop 15 bits, final X-drop 25 bits, gap trigger 22 bits, comp_based_stats 2,
evalue 10, max_target_seqs 500, no SEG), but much faster on CPU and GPU.

The CPU reference pipeline is a faithful port of the NCBI C core (`algo/blast/core`,
`algo/blast/composition_adjustment`). Speed comes from the engine around it (GPU seeding,
SIMD, threading, mmap DB, cache-friendly data layout), never from changing what is computed.

## Data flow (per query)

```
query FASTA --fasta--> Query (NCBIstdaa)            db (.pin/.psq/.phr mmap) or -subject FASTA
        |                                                     |
        v                                                     v
 setup::QuerySetup::new(opts, &query, dbstats, avg_subject_len)   (KA params, eff. lengths, cutoffs)
        |
        v
 lookup::AaLookup (neighbourhood words)  --scan + ungapped::two_hit (per subject)--> Vec<InitHsp>
        |                                     (CPU or CUDA kernel; identical results)
        v
 gapalign::get_gapped_score(..)  -> HspList (prelim gapped HSPs, score only)
        |
        v
 prelim:: e-values, reap by prelim e-value, prelim hitlist (prelim_hitlist_size) per query
        |
        v
 traceback (comp_based_stats 0) / kappa::redo_alignment_core (1,2,3) -> final HspLists
        |
        v
 hits:: final sort, max_target_seqs, max_hsps  -> QueryResult -> format::{tabular, pairwise}
```

Sequence slices passed between modules are residues only (no sentinel bytes); index 0 is the
first residue. Where NCBI relies on a sentinel byte being scored, emulate it explicitly.

## Module ownership (one owner per file; others only read)

| Module(s) | Owner | NCBI source |
|---|---|---|
| `alphabet.rs`, `types.rs`, `lib.rs`, `cli.rs`, `main.rs`, `engine.rs`, `cuda.rs`, `cuda/*.cu`, `scripts/` | integrator | blast_engine.c (threading), app/blast |
| `matrix.rs`, `stat.rs`, `setup.rs` | stat | util/tables/sm_*.c, blast_stat.c, blast_parameters.c, blast_setup.c, blast_options.c |
| `db.rs`, `fasta.rs`, `format.rs` (+ `format_*.rs`) | io | objtools/blast/seqdb_reader, objtools/align_format, blastinput |
| `compo/*.rs` | compo | composition_adjustment/*.c |
| `gapalign.rs`, `itree.rs`, `hits.rs` | align | blast_gapalign.c, blast_itree.c, blast_hits.c, gapinfo.c |
| `lookup.rs`, `scan.rs`, `ungapped.rs`, `prelim.rs` | prelim | blast_aalookup.c, blast_aascan.c, aa_ungapped.c, blast_extend.c, blast_engine.c (prelim loop), hspfilter_collector.c |
| `traceback.rs`, `kappa.rs` | traceback | blast_traceback.c, blast_kappa.c |

Shared types live in `types.rs` (integrator). If you need a new shared type, define it in
your own module and `pub use` it; ask the integrator to move it if needed.

## Public APIs (contracts)

Each owner publishes signatures first (bodies may be `unimplemented!()`), then implements.

* `matrix`: `pub struct Matrix { pub name: String, pub s: [[i32; 28]; 28] }` (NCBIstdaa
  order, exactly the values blast uses after `BlastScoreBlkProteinMatrixLoad`, including the
  rows/columns for B, Z, X, U, O, J, `*` and the gap/sentinel 0),
  `pub fn Matrix::load(name: &str) -> Result<Matrix, String>`.
* `stat`: `KarlinBlk { lambda, k, log_k, h }`, ungapped KA from query composition,
  gapped parameter tables for every supported matrix / gap cost (`alpha`, `beta`, ...),
  `compute_length_adjustment`, `cutoffs`, `karlin_s_to_e`, `karlin_e_to_s`, bit score,
  Robinson background frequencies.
* `setup`: `QuerySetup::new(opts, query, db: DbStats, avg_subject_len) -> Result<QuerySetup>`
  holding everything the search needs for one query: matrix, kbp (ungapped, ideal, gapped),
  eff_searchsp, length_adjustment, ungapped x_dropoff / cutoff_score (BlastInitialWordParameters
  New+Update), gap_x_dropoff / gap_x_dropoff_final (BlastExtensionParameters), gapped
  cutoff_score (BlastHitSavingParameters), expect, prelim_evalue, hitlist_size,
  prelim_hitlist_size, and a `subject_update(subject_len)` for anything NCBI recomputes per
  subject (incl. the `-subject` / bl2seq path `BLAST_OneSubjectUpdateParameters`).
  Field doc comments must name the NCBI variable they mirror.
* `db`: `BlastDb::open(path_without_ext) -> Result<BlastDb>` (mmap `.pin/.psq/.phr`, alias
  `.pal` multi-volume), `num_seqs()`, `total_length()`, `seq(oid) -> &[u8]` (NCBIstdaa, no
  sentinels), `seq_len(oid)`, `defline(oid) -> Defline` (seqids + title, enough to print
  `sseqid`, `sacc`, `sallseqid`, `stitle`, `salltitles` and the `-outfmt 0` hit table exactly
  like 2.9.0). Also an in-memory `SubjectSet` for `-subject` FASTA with the same interface
  (trait `SubjectSource`).
* `fasta`: query parsing exactly like blastinput (id/title split, lowercase, invalid
  letters, `*`, gaps, empty sequences) -> `Vec<Query>`.
* `format`: `write_tabular(out, opts, queries, results, db, columns)` for `-outfmt 6` (and
  `7`, `10`) with every 2.9.0 column keyword; `write_pairwise(out, ...)` for `-outfmt 0`
  including header, one-line descriptions, alignments, and the per-query statistics footer.
* `compo`: Rust port of `composition_adjustment` (`Blast_CompositionBasedStats`,
  `Blast_AdjustScores`, `Blast_CompositionWorkspace`, `Blast_OptimizeTargetFrequencies`,
  `Blast_ReadAaComposition`, `Blast_GetJointProbsForMatrix`, `Blast_ChooseMatrixAdjustRule`,
  `Blast_GetCompositionRange`, smith_waterman.c, compo_heap.c, redo_alignment.c helpers).
* `gapalign`: `get_gapped_score(...)` (BLAST_GetGappedScore, protein path: start-point
  selection, containment via itree, `Blast_SemiGappedAlign` score-only), and the traceback
  primitives (`ALIGN_EX`, `BLAST_GappedAlignmentWithTraceback`, `Blast_GetStartForGappedAlignment`).
* `hits`: `Blast_HSPListGetEvalues`, `Blast_HSPListGetBitScores`, `Blast_HSPListReapByEvalue`,
  purge functions, sort comparators, hit-list (heap) update logic, results sorting.
* `lookup` / `scan` / `ungapped`: neighbourhood lookup table, subject scan, two-hit ungapped
  extension producing `Vec<InitHsp>` for one subject in NCBI order.
* `prelim`: per-query preliminary search over all subjects -> prelim hit list.
* `traceback` / `kappa`: final alignments, composition adjustment, final e-values.

## Verification

* Oracle: an instrumented build of the NCBI 2.9.0 C core lives outside the repo
  (`/var/tmp/blastp-fast/oracle`) and can dump intermediate results (setup parameters,
  initial hits, prelim HSP lists, final HSP lists) for differential testing.
* End-to-end: compare `-outfmt 6` against the real `blastp` binary on SwissProt with
  UniRef50 queries, for `-comp_based_stats 0/1/2/3`, `-ungapped`, other matrices.
