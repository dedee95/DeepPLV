# prodigal-fast

> - **Original Tool:** [Prodigal](https://github.com/hyattpd/Prodigal) v2.6.3 (PROkaryotic DYnamic programming Gene-finding ALgorithm)
> - **Original Authors:** Doug Hyatt, Gwo-Liang Chen, Philip F. LoCascio, Miriam L. Land, Frank W. Larimer, Loren J. Hauser (Oak Ridge National Laboratory / University of Tennessee)
> - **Paper:** Hyatt D. *et al.* "Prodigal: prokaryotic gene recognition and translation initiation site identification." *BMC Bioinformatics* 11, 119 (2010). [doi:10.1186/1471-2105-11-119](https://doi.org/10.1186/1471-2105-11-119)
> - **Upstream License:** GPL-3.0 (this reimplementation is GPL-3.0-or-later as well)
>
> This native implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!

`prodigal-fast` is a drop-in, bit-exact reimplementation of Prodigal v2.6.3 in
Rust, with C SIMD kernels and an optional CUDA backend. Its gene calls,
coordinates, scores, protein (`-a`) and nucleotide (`-d`) FASTA, start files
(`-s`), training files (`-t`) and GenBank / GFF / SCO output are
byte-for-byte identical to upstream in both `-p single` and `-p meta` mode.
The speed comes from:

* **Multithreading.** Contigs run in parallel. In `-p meta` mode the 50
  metagenomic models of a large contig also run in parallel. Reading,
  computing and writing overlap.
* **Model-independent work done once.** Nodes, hexamer coding chains, RBS
  and upstream-motif candidates, and the DP predecessor plan are computed
  once per contig and translation table. Upstream recomputes them for each
  of the 50 models.
* **An exact, faster dynamic program.** Upstream scans every node pair
  within the overlap window. Here each kind of predecessor gets a monotone
  argmax structure, which picks the same winner, with the same tie-breaking
  and the same floating-point operation order.
* **SIMD.** Model scoring is vectorised across models (AVX-512 → AVX2 →
  scalar, chosen at runtime via CPUID; it never uses `-march=native`).
* **CUDA (optional).** In `-p meta` mode every (contig, model) pair is
  scored and run through the DP on the GPU, and only the winning model is
  finished on the CPU. CPU preparation of the next batch overlaps GPU work
  on the current one. Kernels are built with `-fmad=false` and explicitly
  rounded intrinsics, so GPU scores are bitwise equal to the CPU's.

## Speed & memory (Before → After)

Before = upstream `prodigal` v2.6.3 (single-threaded) on the same machine and input.
After = `prodigal-fast` with the same flags. Every output was compared with `cmp`.

**CPU** (AMD EPYC 7702, AVX2 only, `CUDA_VISIBLE_DEVICES=""`; median of 3 runs; 1- and 64-thread rows):

| Input | Mode | Threads | Speedup | Time Before → After | Throughput After | RAM Before → After | Parity |
|---|---|---|---|---|---|---|---|
| E. coli K-12 MG1655 (4.6 Mbp) | single | 1 | **6x** | 7.02 s → 1.16 s | 4.0 Mbp/s | 116 MB → 129 MB | identical (gbk, faa, fna) |
| E. coli K-12 MG1655 (4.6 Mbp) | single | 64 | **8x** | 7.02 s → 0.83 s | 5.6 Mbp/s | 116 MB → 125 MB | identical (gbk, faa, fna) |
| P. aeruginosa PAO1 (6.3 Mbp) | single | 1 | **7x** | 11.13 s → 1.71 s | 3.7 Mbp/s | 157 MB → 177 MB | identical (gbk, faa, fna) |
| P. aeruginosa PAO1 (6.3 Mbp) | single | 64 | **10x** | 11.13 s → 1.17 s | 5.4 Mbp/s | 157 MB → 172 MB | identical (gbk, faa, fna) |
| S. violaceusniger Tu 4113 (10.7 Mbp, 3 replicons) | single | 1 | **32x** | 95.16 s → 3.02 s | 3.5 Mbp/s | 274 MB → 306 MB | identical (gbk, faa, fna) |
| S. violaceusniger Tu 4113 (10.7 Mbp, 3 replicons) | single | 64 | **46x** | 95.16 s → 2.05 s | 5.2 Mbp/s | 274 MB → 296 MB | identical (gbk, faa, fna) |
| B. cereus ATCC 14579 (5.4 Mbp, 2 replicons) | single | 1 | **6x** | 6.17 s → 0.96 s | 5.6 Mbp/s | 114 MB → 132 MB | identical (gbk, faa, fna) |
| B. cereus ATCC 14579 (5.4 Mbp, 2 replicons) | single | 64 | **9x** | 6.17 s → 0.71 s | 7.6 Mbp/s | 114 MB → 130 MB | identical (gbk, faa, fna) |
| M. genitalium G37 (0.58 Mbp, low GC, no SD) | single | 1 | **6x** | 1.07 s → 0.18 s | 3.2 Mbp/s | 12 MB → 16 MB | identical (gbk, faa, fna) |
| M. genitalium G37 (0.58 Mbp, low GC, no SD) | single | 64 | **7x** | 1.07 s → 0.15 s | 3.9 Mbp/s | 12 MB → 16 MB | identical (gbk, faa, fna) |
| M. leprae TN (3.3 Mbp) | single | 1 | **6x** | 5.67 s → 0.90 s | 3.6 Mbp/s | 84 MB → 96 MB | identical (gbk, faa, fna) |
| M. leprae TN (3.3 Mbp) | single | 64 | **9x** | 5.67 s → 0.65 s | 5.0 Mbp/s | 84 MB → 92 MB | identical (gbk, faa, fna) |
| metagenome mfd20 (3,513 contigs, 43.8 Mbp) | meta | 1 | **25x** | 302.45 s → 12.08 s | 3.6 Mbp/s | 42 MB → 222 MB | identical (gbk, faa, fna) |
| metagenome mfd20 (3,513 contigs, 43.8 Mbp) | meta | 64 | **438x** | 302.45 s → 0.69 s | 63.4 Mbp/s | 42 MB → 438 MB | identical (gbk, faa, fna) |
| metagenome mfd200 (79,115 contigs, 679 Mbp) | meta | 1 | **24x** | 4847.24 s → 203.02 s | 3.3 Mbp/s | 58 MB → 1115 MB | identical (gbk, faa, fna) |
| metagenome mfd200 (79,115 contigs, 679 Mbp) | meta | 64 | **701x** | 4847.24 s → 6.91 s | 98.3 Mbp/s | 58 MB → 1922 MB | identical (gbk, faa, fna) |

**GPU** (NVIDIA RTX A5000, sm_86, half-card slot; host Xeon E5-2680 v4):

| Input | Mode | Threads | Speedup vs upstream | Time Before → After | vs prodigal-fast CPU (same threads) | RAM Before → After / VRAM | Parity |
|---|---|---|---|---|---|---|---|
| metagenome mfd20 (3,513 contigs, 43.8 Mbp) | meta | 16 | **205x** | 393.75 s → 1.92 s | 0.93x (CPU 1.79 s) | 46 MB → 2.3 GB / 1.7 GiB VRAM | identical |
| metagenome mfd20 | meta | 4 | **146x** | 393.75 s → 2.70 s | 1.52x (CPU 4.11 s) | 46 MB → 2.3 GB / 1.7 GiB VRAM | identical |
| metagenome mfd200 (79,115 contigs, 679 Mbp) | meta | 16 | **302x** | 5853.26 s → 19.37 s | 1.56x (CPU 30.26 s) | 65 MB → 4.6 GB / 2.2 GiB VRAM | md5 = upstream |
| metagenome mfd200 | meta | 4 | **206x** | 5853.26 s → 28.35 s | 2.46x (CPU 69.76 s) | 65 MB → 4.0 GB | md5 = upstream |

How to read these numbers:

* Metagenomic mode gains the most: upstream evaluates 50 models per contig
  in sequence, and this version shares most of that work and runs it in
  parallel.
* Single-genome mode on one genome is bounded by its sequential
  training and DP passes. Run several genomes as separate processes for
  more throughput.
* The GPU pays off on large metagenomic inputs and on hosts with few
  cores. On small inputs, or with many CPU cores, the CPU path matches it,
  because the GPU still needs CPU-side preparation plus about 0.3–0.5 s of
  CUDA start-up. `--device auto` (the default) uses a GPU whenever one is
  usable; pass `--device cpu` to opt out.
* Memory: upstream streams one contig at a time (tens of MB).
  `prodigal-fast` holds whole batches of contigs (up to 32 Mbp on the CPU
  path, 16 Mbp on the GPU path, `PF_BATCH_MB` to change) and their
  precomputed tables, trading RAM for speed.

### v0.3.0 vs v0.2.0 (CPU, AMD EPYC 7452 AVX2, `--device cpu`, median of 3 runs)

| Input | Mode | Threads | Stock v2.6.3 | Time v0.2.0 → v0.3.0 | vs v0.2.0 | vs Stock | RAM v0.2.0 → v0.3.0 | Parity |
|---|---|---|---|---|---|---|---|---|
| Synthetic bacterial genome (5.0 Mbp) | single | 1 | 7.59 s | 1.33 s → 0.76 s | **1.75x** | **10.0x** | 141.3 MB → 102.6 MB | bit-exact (`cmp` gff/faa/fna) |
| Synthetic bacterial genome (5.0 Mbp) | single | 8 | 7.59 s | 0.83 s → 0.69 s | **1.20x** | **11.0x** | 140.3 MB → 101.4 MB | bit-exact (`cmp` gff/faa/fna) |
| Synthetic bacterial genome (5.0 Mbp) | single | 16 | 7.59 s | 0.75 s → 0.66 s | **1.14x** | **11.5x** | 140.5 MB → 104.3 MB | bit-exact (`cmp` gff/faa/fna) |
| Synthetic metagenome (1,846 contigs, 20.0 Mbp) | meta | 1 | 163.76 s | 5.79 s → 4.94 s | **1.17x** | **33.1x** | 119.5 MB → 118.1 MB | bit-exact (`cmp` gff/faa/fna) |
| Synthetic metagenome (1,846 contigs, 20.0 Mbp) | meta | 8 | 163.76 s | 0.85 s → 0.72 s | **1.18x** | **227x** | 123.1 MB → 116.5 MB | bit-exact (`cmp` gff/faa/fna) |
| Synthetic metagenome (1,846 contigs, 20.0 Mbp) | meta | 16 | 163.76 s | 0.48 s → 0.41 s | **1.17x** | **399x** | 130.5 MB → 132.5 MB | bit-exact (`cmp` gff/faa/fna) |

Key v0.3.0 changes (all bit-exact vs Prodigal v2.6.3 and v0.2.0):
* `rbs_score` switched to `sd_lut()` + `rbs_rank()` in single-genome mode (`train: rbs_score` 1t: 269.3 ms → 23.1 ms, **11.7x**; `find: score_nodes` 1t: 347.7 ms → 98.9 ms, **3.52x**).
* Replaced 4-buffer `calc_most_gc_frame` with a single-buffer sliding window per reading frame (`train: gc frame+bias`: 92.0 ms → 41.0 ms, **2.24x**; single peak RSS: 141.3 MB → 102.6 MB, **-27%**).
* Replaced microcoded `_mm256_i32gather_pd` in `ups_avx2` and `chain_avx2` with direct L1 scalar loads preserving exact FP addition order (`meta: orf_gc+coding` 1t: 728.9 ms → 483.8 ms, **1.51x**; `meta: start scores` 1t: 1194.0 ms → 810.0 ms, **1.47x**).
* Specialized `dprog_lite_score` transitions eliminating `conn_lite` 10-way dispatch, redundant `range_in` binary search, and repeated `cscore + sscore` additions (`meta: dprog` 1t: 1724.5 ms → 1176.0 ms, **1.47x**).
* Removed `Box<dyn Iterator>` in `train_starts_sd`, skipped zero masks in `rbs_from_masks` (`meta: rbs/motif` 1t: 888.8 ms → 716.3 ms, **1.24x**), and skipped redundant zero-fills in `ups_scores_into` and `raw_multi_into`.
* Zero aligned user-buffer ZMM ops, pure CPU default (`--device cpu`, 0 VRAM, 0 `libcuda`), ELF path-remapped release build.

### v0.2.0 vs v0.1.0 (CPU, AMD EPYC 7452 AVX2, `--device cpu`, median of 3 runs)

| Input | Mode | Threads | Time v0.1.0 → v0.2.0 | Speedup | RAM v0.1.0 → v0.2.0 | Parity |
|---|---|---|---|---|---|---|
| Synthetic bacterial genome (5.0 Mbp) | single | 1 | 1.18 s → 1.14 s | **1.04x** | 132.8 MB → 132.9 MB | bit-exact (`cmp` gff/faa/fna) |
| Synthetic bacterial genome (5.0 Mbp) | single | 16 | 0.84 s → 0.85 s | **1.00x** (profile 0.74 s → 0.71 s) | 130.2 MB → 130.2 MB | bit-exact (`cmp` gff/faa/fna) |
| Synthetic metagenome (2,145 contigs, 20.0 Mbp) | meta | 1 | 5.08 s → 4.92 s | **1.03x** | 127.0 MB → 126.5 MB | bit-exact (`cmp` gff/faa/fna) |
| Synthetic metagenome (2,145 contigs, 20.0 Mbp) | meta | 16 | 0.85 s → 0.85 s | **1.00x** (best 0.68 s → 0.65 s) | 155.1 MB → 154.1 MB | bit-exact (`cmp` gff/faa/fna) |

Key v0.2.0 changes (all bit-exact vs Prodigal v2.6.3 and v0.1.0):
* Hoisted reusable `EvalScratch` / `DpScratch` across metagenomic models and contigs via `pool::par_map_scratch` (meta `copy/reset`: 230.6 ms → 13.0 ms, **17.8x**).
* Compact `dprog_lite_score` / `record_overlapping_starts_lite` avoiding 176-byte `Node` copies during model scoring, stack-allocated `dist_table`, and `OnceLock`-cached `PF_CHECK_DEQUE` / `PF_CHECK_LITE` env checks.
* Single-pass linear `calc_most_gc_frame` (`train: gc frame+bias`: 113.3 ms → 93.5 ms, **1.21x**), stack/rolling `calc_mer_bg6` (`train: dicodon+coding`: 45.6 ms → 35.9 ms, **1.27x**), rolling `hexf`/`hexr` and clone-free `edge_siblings_pair` in `Group::build`, and allocation-free `cfmt::push_into` in `record_gene_data`.
* Zero aligned user-buffer ZMM ops, pure CPU default, ELF path-remapped release build.

## Drop-In Usage

The command line is upstream's, unchanged:

```sh
prodigal-fast -i genome.fna -o genes.gbk -a proteins.faa -d genes.fna
prodigal-fast -p meta -i contigs.fna -f gff -o genes.gff -a proteins.faa -q
prodigal-fast -i genome.fna -t genome.trn            # write a training file
prodigal-fast -i other.fna -t genome.trn -f sco      # ... and use it
zcat contigs.fna.gz | prodigal-fast -p meta -f gff > genes.gff
```

All upstream options work as in v2.6.3: `-a -c -d -f gbk|gff|sco -g -h -i
-m -n -o -p single|meta -q -s -t -v`. The same goes for exit codes and
stderr messages.

Extensions:

| Option | Meaning |
|---|---|
| `--threads N` (also `--cpu N`, `-threads N`) | worker threads (default: all CPUs this process may use; respects affinity/cgroups) |
| `--device auto\|cuda\|cpu` | `auto`: CUDA if usable, else CPU; `cuda` falls back to the CPU with a warning |
| `--info` | print the SIMD level, thread count and GPU/library found, then exit |
| gzip input | `-i x.fna.gz` is read transparently |

`wrappers/prodigal` is a portable drop-in `prodigal` command. Put it next
to `prodigal-fast` (or anywhere with `prodigal-fast` in `../bin` or on
`PATH`) and existing pipelines that call `prodigal …` run unchanged.

C ABI: `libprodigal_fast.so` exports `prodigal_fast_main(argc, argv)`,
`prodigal_fast_version()` and `prodigal_fast_simd_level()`; see
`include/prodigal_fast.h`.

Environment knobs:
* `PF_SIMD=scalar|avx2` caps the SIMD level.
* `PF_CUDA_LIB=/path/lib.so` selects the CUDA backend.
* `PF_BATCH_MB` sets the batch size.
* `PF_PROFILE=1` prints per-stage timings.
* `PF_CHECK_GPU=1`, `PF_CHECK_LITE=1` and `PF_CHECK_DEQUE=1` re-check the
  GPU, the fast scoring path and the fast DP against the literal ports,
  bit for bit.

## Requirements & Build

* Stable Rust (tested with 1.94) and a C compiler. The binary links only `libc`, `libm` and
  `libgcc_s` (glibc ≥ 2.34).
* The upstream v2.6.3 sources, used at build time to extract the 50
  metagenomic models (never committed): `scripts/fetch_upstream.sh`, or
  `PRODIGAL_UPSTREAM_DIR=/path/to/Prodigal`.
* Optional GPU: CUDA 13 and/or CUDA 12 toolkits to build the backends, and
  an NVIDIA driver at run time. The binary never links CUDA; it `dlopen`s
  the first library that works:
  * `libprodigal_fast_cuda13.so`: sm_75/80/86/89/90/120 + compute_120 PTX;
    needs glibc ≥ 2.38 and a CUDA 13 driver.
  * `libprodigal_fast_cuda12.so`: sm_75/80/86/89/90 + compute_90 PTX;
    needs glibc ≥ 2.34.

  They are searched for in `$PF_CUDA_LIB`, then next to the executable,
  `../lib`, `../lib/prodigal-fast`, and next to `libprodigal_fast.so`.

```sh
scripts/fetch_upstream.sh --build      # upstream sources (+ reference binary for the tests)
cargo build --release                  # target/release/prodigal-fast, libprodigal_fast.so
scripts/build_cuda.sh target/release   # optional CUDA backends (CUDA13_HOME / CUDA12_HOME)
cargo test --release                   # self-consistency + byte parity vs upstream
scripts/stage_dist.sh /opt/prodigal-fast   # install tree + ldd / cuobjdump checks
```

`cargo test` generates deterministic synthetic genomes and metagenomes. On
them it checks thread counts, SIMD levels, stdin/gzip input and the
internal fast-path cross-checks. When an upstream binary is available
(`PRODIGAL_UPSTREAM_BIN`, or the one built by `fetch_upstream.sh --build`),
it also compares stdout, every output file and the exit status
byte-for-byte against upstream. The flag matrix covers single/meta mode;
gbk/gff/sco; `-c`, `-m`, `-n`, `-g 4`, `-g 25`; `-t` write/read; stdin;
and error cases.

## License

GPL-3.0-or-later, as upstream Prodigal. Prodigal is © Doug Hyatt and
co-authors; this is an independent reimplementation that keeps its
algorithms and numerical behaviour exactly.
