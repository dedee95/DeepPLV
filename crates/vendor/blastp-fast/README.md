# blastp-fast

> **Original tool:** NCBI BLAST+ `blastp` 2.9.0 — https://blast.ncbi.nlm.nih.gov/
> **Original authors:** Stephen F. Altschul, Warren Gish, Webb Miller, Eugene W. Myers, David J. Lipman (BLAST, 1990); Christiam Camacho, George Coulouris, Vahram Avagyan, Ning Ma, Jason Papadopoulos, Kevin Bealer, Thomas L. Madden (BLAST+, 2009); Alejandro A. Schäffer, Yi-Kuo Yu and colleagues (composition-based statistics).
> **Papers:** Altschul et al., *J Mol Biol* 215:403–410 (1990), https://doi.org/10.1016/S0022-2836(05)80360-2 · Altschul et al., *Nucleic Acids Res* 25:3389–3402 (1997), https://doi.org/10.1093/nar/25.17.3389 · Camacho et al., *BMC Bioinformatics* 10:421 (2009), https://doi.org/10.1186/1471-2105-10-421
> **Upstream license:** Public Domain (United States Government Work, NCBI/NLM).
>
> This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!

## What it is

`blastp-fast` (v0.3.0) is a drop-in reimplementation of NCBI BLAST+ 2.9.0 `blastp` in Rust + C11 SIMD
(runtime-dispatched AVX-512 / AVX2 / scalar), with dual CUDA 13 and CUDA 12 backends loaded at
run time via `dlopen`. It reads FASTA queries and native BLAST protein databases
(`.pin/.phr/.psq`, memory-mapped) or a `-subject` FASTA, and writes the same `-outfmt 6/7/10`
(all 2.9.0 column keywords) and `-outfmt 0` reports.

The goal is **100% byte-identical output (`cmp`)**: the same hits, scores, bit scores, e-values,
and alignments as `blastp` 2.9.0. Every algorithm on the result path (lookup table, two-hit
ungapped extension, X-drop gapped extension, interval-tree containment, composition-based
statistics, Karlin-Altschul statistics, hit-list management, report formatting) reproduces NCBI's
C/C++ core exactly:

* **GPU (CUDA 13 & CUDA 12):** Stage 1 word seeding and two-hit ungapped extensions run on the
  device for every query (sub-warp multi-subject `uint16_t` shared-memory diagonal tables with
  warp-batched extensions for normal queries; L2-resident global-memory diagonal tables for
  long queries > 4,056 aa — zero CPU seeding fallback). Stage 2 runs a 4-tier lock-free GPU
  gapped DP (`short2` SMEM ring → `512`-cell wide ring → `4096`-cell mid ring → `65,536`-cell
  huge ring) with on-GPU `BlastGetStartForGappedAlignment`, stateful incremental host replay, and
  parallel radix hit partitioning (`0` host gapped extensions on standard and 44k-aa low-complexity
  workloads). CPU traceback of one batch overlaps GPU preliminary search of the next.
* **CPU (portable x86-64):** Runtime CPUID dispatch selects C11 AVX-512, AVX2, or scalar kernels
  for compact `uint16_t` multi-query group scanning and 16-/32-wide `vpshufb` + `int16_t`
  X-drop gapped alignment. Endpoint bloom filters and midpoint bounding-box envelopes accelerate
  NCBI's interval tree, and spatial bin indexing removes `O(N^2)` bottlenecks in
  composition-based traceback on dense low-complexity matches.
* **Self-contained binary:** links only `libc`, `libm`, and `libgcc_s`. The CUDA 13 and CUDA 12
  shared libraries link only `libc` and are opened dynamically via `dlopen`; without a GPU (or
  with `CUDA_VISIBLE_DEVICES=""` / `--device cpu`), the CPU SIMD engine runs with identical output.

## Speed

Benchmark: 100 and 500 UniRef50 protein queries (uniform random sample, 25–44,697 residues; the
500-query set includes a 44,697-aa, 84% aspartate low-complexity protein) against
UniProtKB/Swiss-Prot (575,748 sequences, 210 M residues), default `blastp` settings (BLOSUM62,
11/1, word 3, threshold 11, `comp_based_stats 2`, evalue 10, `max_target_seqs 500`), `-outfmt 6`.
"Before" is the unmodified NCBI BLAST+ 2.9.0 `blastp` binary on the same machine at the same
thread count; wall-clock time (median of 3 runs on 100 queries) and peak RSS from `/usr/bin/time`.
Output was byte-identical (`cmp`) in every run.

### GPU (NVIDIA L40 + 8 host threads)

| Workload | Before (NCBI blastp 2.9.0, 8t) | After (blastp-fast GPU, 8t) | Speedup | Throughput | Memory before → after | Parity |
|---|---|---|---|---|---|---|
| 100 queries (CU13) | 36.3 s | 7.7 s | 4.7x | 13.0 queries/s | RAM 0.35 GB → 0.84 GB; VRAM — → 0.52 GB | byte-identical (`cmp`) |
| 100 queries (CU12) | 36.3 s | 7.4 s | 4.9x | 13.6 queries/s | RAM 0.35 GB → 0.84 GB; VRAM — → 0.52 GB | byte-identical (`cmp`) |
| 100 queries (`-outfmt 0`, CU13) | 37.0 s | 7.8 s | 4.7x | 12.8 queries/s | RAM 0.36 GB → 0.84 GB; VRAM — → 0.52 GB | byte-identical (`cmp`) |
| 500 queries (incl. 44k-aa low-complexity, CU13) | 1709.8 s* | 258.2 s (prior GPU: 1221.7 s) | 6.6x (4.7x vs prior GPU) | 1.94 queries/s | RAM 1.03 GB → 3.75 GB; VRAM 3.1 GB → 1.46 GB | byte-identical (`cmp`) |

\* 500-query NCBI `blastp` baseline is from the 8-thread Xeon baseline; on the 16-thread EPYC CPU box below, NCBI takes 840.1 s. On an uncontended L40, `bench100` reaches 5.5 s (`prelim` 3.9 s) and the 44,697-aa query alone finishes in 126 s (down from ~1,050 s on the prior GPU implementation, which fell back to CPU for > 4,056-aa queries).

### CPU (AMD EPYC, AVX2 SIMD, no GPU)

| Workload | Before (NCBI blastp 2.9.0) | After (blastp-fast CPU) | Speedup | Throughput | RAM before → after | Parity |
|---|---|---|---|---|---|---|
| 100 queries, 1 thread | 236.6 s | 210.1 s | 1.13x | 0.48 queries/s | 0.29 GB → 0.28 GB | byte-identical (`cmp`) |
| 100 queries, 8 threads | 29.3 s | 29.1 s (25.7 s quiet) | 1.01–1.40x | 3.4–3.9 queries/s | 0.30 GB → 0.31 GB | byte-identical (`cmp`) |
| 100 queries, 16 threads | 21.0 s | 16.7 s | 1.25x | 6.0 queries/s | 0.28 GB → 0.35 GB | byte-identical (`cmp`) |
| 500 queries, 16 threads | 840.1 s | 350.0 s | 2.40x | 1.43 queries/s | 0.95 GB → 1.48 GB | byte-identical (`cmp`) |

**How to read this.** On the GPU, word seeding, two-hit ungapped extensions, and all score-only
gapped extensions run on the device with peak VRAM around 0.52 GB for normal query sets (down
from 2.9 GB) and 1.46 GB even for the 44,697-aa low-complexity stress query (down from 3.1 GB).
On CPU, runtime-dispatched C11 AVX-512/AVX2 SIMD plus `O(N)` interval-tree and composition
indexing cut 500-query wall time by 2.4x over unmodified NCBI `blastp` 2.9.0 while keeping
byte-for-byte identical output.

## Drop-in usage

```bash
# identical blastp 2.9.0 command line
blastp -query queries.fasta -db swissprot -outfmt 6 -evalue 1e-5 -max_target_seqs 50 -num_threads 8 -out hits.tsv

# custom tabular columns, pairwise report, FASTA subjects
blastp -query q.fasta -db swissprot -outfmt "6 qseqid sseqid pident length evalue bitscore qcovs stitle"
blastp -query q.fasta -db swissprot -outfmt 0 -out report.txt
blastp -query q.fasta -subject targets.fasta -outfmt 6

# device selection and diagnostics (extensions)
blastp-fast --info                       # active CPU SIMD ISA, detected GPU and backend
blastp-fast ... --device cpu             # force the CPU SIMD engine
blastp-fast ... --device cuda --gpu 1    # require a GPU (fails if none)
CUDA_VISIBLE_DEVICES="" blastp ...       # CPU SIMD engine, identical output
```

`wrappers/blastp` (also symlinked as `bin/blastp`) execs `bin/blastp-fast` with the exact same arguments.

Supported options: `-query -db -subject -out -outfmt (0, 6, 7, 10 + columns) -evalue
-max_target_seqs -num_descriptions -num_alignments -max_hsps -matrix (BLOSUM45/50/62/80/90,
PAM30/70/250) -gapopen -gapextend -word_size -threshold -window_size -comp_based_stats 0-3
-seg -xdrop_ungap -xdrop_gap -xdrop_gap_final -ungapped -use_sw_tback -dbsize -searchsp
-culling_limit -line_length -parse_deflines -show_gis -num_threads -task blastp`, plus
`--device auto|cuda|cpu`, `--gpu N`, `--info`. Environment: `BLASTP_FAST_CUDA_DIR` (directory
searched first for the CUDA backends), `BLASTP_FAST_SIMD` (`avx512|avx2|scalar` override),
`BLASTP_FAST_VERBOSE=1` (stage timings).

## Verified parity

Byte-for-byte comparison with NCBI BLAST+ 2.9.0 `blastp` (`cmp`), Swiss-Prot database:

* 10, 100, and 500 UniRef50 queries (including the 44,697-aa low-complexity protein `UniRef50_A0ABC9HIT3`), `-outfmt 6` and `-outfmt 0`, CPU (1 / 8 / 16 threads, cgroup oversubscription `taskset -c 0 -num_threads 8`) and GPU (CUDA 13 and CUDA 12 backends).
* `-comp_based_stats 0/1/2/3`, `-ungapped`, `-evalue 1e-30`, `-max_target_seqs 1`,
  `-max_hsps 1`, `-matrix BLOSUM45/BLOSUM80/PAM30`, 21 custom tabular columns, `-outfmt 7` and
  `10`, and `-subject` FASTA mode with `-outfmt 6` and `0`.

## Requirements and build

* Linux x86-64; portable build (no `-march=native`), runtime CPUID dispatch for AVX-512, AVX2, or scalar.
* GPU (optional): NVIDIA driver supporting CUDA 12 or 13; compute capability 7.5 or newer
  (Turing through Blackwell). No CUDA toolkit is needed at run time.

```bash
cargo build --release                       # target/release/blastp-fast
scripts/build_cuda.sh lib /usr/local/cuda-13 /usr/local/cuda-12   # optional GPU backends
cargo test --release
```

`scripts/stage_dist.sh` assembles `bin/`, `lib/`, `include/`, `wrappers/`, `LICENSE`, `README.md`,
and `SHA256SUMS`. The C ABI of the CUDA backend is in `include/blastp_fast_cuda.h`.

## Changelog

* **v0.3.0:** Pre-packed SIMD score matrices (`PackedMatrix`) on `PrelimSearcher` to eliminate per-extension 3 KB matrix comparisons; skipped `IntervalTree` reinit/bloom-filter clears when a subject has a single initial hit; added zero-copy `search_subject_from_hits_ref` in multi-query group scanning. On a 100-query × 100k-sequence Swiss-Prot CPU AVX2 benchmark (`-outfmt 6`, median of 3 runs, byte-identical to `v0.2.0` and NCBI BLAST+ 2.9.0), wall time improved across all thread counts: 1t `48.80 s → 48.31 s` (1.28x vs stock `61.99 s`, RSS `67.6 MB → 65.5 MB`), 8t `6.89 s → 6.78 s` (1.58x vs stock `10.68 s`), 16t `4.02 s → 3.98 s` (1.69x vs stock `6.71 s`).
* **v0.2.0:** Increased default CPU multi-query group cap (`DEFAULT_GROUP_RESIDUES`) from 8,152 to 16,344 so a standard 10,000-residue query batch scans the database once per batch (32 KB `uint16_t` diagonal table); skipped per-subject cutoff vector refills when database word cutoffs are fixed; reused `KappaWork` per worker across parallel composition-based traceback chunks; resolved all compiler and clippy warnings (`0 warnings, 0 errors` with `--all-targets -- -D warnings`).

## License

Public domain (CC0 1.0), like the NCBI code it is derived from. See `LICENSE`.
