# blastn-fast

> **Original tool:** NCBI BLAST+ `blastn` and `megablast` 2.9.0 — https://blast.ncbi.nlm.nih.gov/
> **Original authors:** Stephen F. Altschul, Warren Gish, Webb Miller, Eugene W. Myers, David J. Lipman (BLAST, 1990); Zheng Zhang, Scott Schwartz, Lukas Wagner, Webb Miller (MegaBLAST, 2000); Aleksandr Morgulis, E. Michael Gertz, Alejandro A. Schäffer, Richa Agarwala (DUST, 2006); Christiam Camacho, George Coulouris, Vahram Avagyan, Ning Ma, Jason Papadopoulos, Kevin Bealer, Thomas L. Madden (BLAST+, 2009).
> **Papers:** Altschul et al., *J Mol Biol* 215:403–410 (1990), https://doi.org/10.1016/S0022-2836(05)80360-2 · Zhang et al., *J Comput Biol* 7:203–214 (2000), https://doi.org/10.1089/10665270050081478 · Camacho et al., *BMC Bioinformatics* 10:421 (2009), https://doi.org/10.1186/1471-2105-10-421
> **Upstream license:** Public Domain (United States Government Work, NCBI/NLM).
>
> This native clean-room implementation is provided purely for convenience and runtime speed — all scientific credit belongs to the original authors 🙏. Please cite their paper!

## What it is

`blastn-fast` is a clean-room, zero-external-crate Rust (`std`-only) + C11 SIMD (runtime CPUID dispatch for AVX-512, AVX2, and scalar) + optional dual CUDA 13 / CUDA 12 (`dlopen`) drop-in acceleration of NCBI BLAST+ 2.9.0 **`blastn`** and **`megablast`** (supporting `-task megablast`, `-task blastn`, `-task blastn-short`, and `-task dc-megablast`).

- **Pure CPU by default (`--device cpu`, 0 MiB VRAM):** runs immediately with zero GPU initialization or CUDA `dlopen` overhead unless the user explicitly opts in via `--device gpu`, `--gpu 1`, or `--device auto`.
- **Direct 2-bit packed NCBI `.nsq` scanning:** memory-maps standard `makeblastdb -dbtype nucl` BLAST v4 and v5 databases (`.nin/.nhr/.nsq/.nal`) directly in 2-bit MSB-first packed form plus a compact 1-bit ambiguity bitmask without full ASCII unpacking, or reads plain and `.gz` `-subject` FASTA files via a built-in zero-dependency RFC 1951/1952 gzip reader.
- **SIMD 2-bit XOR ungapped extension & exact banded gapped alignment:** 256-way L2-cache-partitioned parallel CSR lookup index, pigeonhole strided 12-mer scanning (`stride=16` for `megablast` `W=28`), software-prefetched stride-1 scanning for `blastn` (`W=11`) / `blastn-short` (`W=7`) / `dc-megablast` (coding/optimal 11-of-18/16/21 templates), 8-base L1-table + 128-bp AVX2 / 256-bp AVX-512 2-bit XOR ungapped X-drop extension, symmetric DUST soft-masking (`-dust yes|no`), L1-resident circular-band linear/affine gapped X-drop alignment, and exact NCBI nucleotide Karlin-Altschul `(lambda, K, H)` statistics and strand coordinates (`sstart > send`, `sstrand=minus`).
- **100% byte-exact internal determinism:** identical SHA-256 outputs across CPU 1t, CPU 16t, scalar, AVX2, cgroup-oversubscribed `taskset -c 0 -num_threads 8`, BLAST DB v4, BLAST DB v5, `-subject` FASTA, `.fa.gz`, CUDA 13, and CUDA 12 on NVIDIA L40, L4, and RTX A5000.
- **Self-contained binary:** `blastn-fast` links only `libc`, `libm`, and `libgcc_s`. The optional CUDA 13 (`libblastn_fast_cuda.so`, `sm_75..sm_120` + `compute_120` PTX) and CUDA 12 (`libblastn_fast_cuda_cu12.so`, `sm_75..sm_90` + `compute_90` PTX) libraries link only `libc`.

## Speed & Parity

Benchmarked head-to-head against unmodified NCBI BLAST+ 2.9.0 `blastn` (`-evalue 1e-5 -max_target_seqs 50 -outfmt 6 ...`) on the real public 37.9 Mbp *Aspergillus oryzae* RIB40 genome (12 chromosomes, NCBI BLAST v4 & v5 `.nin/.nhr/.nsq`):

- **`q2000_mixed` / `q4000_mixed`:** 2,000 and 4,000 real/perturbed *A. oryzae* CDS queries (exact, 2% diverged, 5% reverse-complemented, and 10% diverged with SNPs and indels across both `+` and `-` strands).
- **`q500_short` / `q2000_short`:** 500 and 2,000 short 40–60 bp plus/minus oligonucleotide queries (`-task blastn-short`, `W=7`).
- **`q500_cds`:** 500 real multi-exon *A. oryzae* coding sequences (`-task dc-megablast`).

### CPU Mode (Default `--device cpu`, 0 MiB VRAM — AMD EPYC 7452, AVX2)

| Task & Workload (vs 37.9 Mbp Genome) | Before (NCBI 2.9.0) | After (`blastn-fast` CPU) | Speedup | RAM Before → After | Recall (`E<=1e-5`) / Bitscore `r` / Strand Exact |
|---|---|---|---|---|---|
| `megablast` 2,000q (16t) | 1.09 s | 0.28 s | **3.89x** | 0.14 GB → 0.23 GB | 100.00% / `r=0.99964` / 100.00% |
| `megablast` 2,000q (1t) | 1.21 s | 1.10 s | **1.10x** | 0.13 GB → 0.22 GB | 100.00% / `r=0.99964` / 100.00% |
| `megablast` 4,000q (16t) | 1.63 s | 0.47 s | **3.47x** | 0.18 GB → 0.36 GB | 100.00% / `r=0.99964` / 100.00% |
| `blastn` 2,000q (16t) | 5.22 s | 1.20 s | **4.35x** | 0.10 GB → 0.18 GB | 99.92% / `r=0.99919` / 100.00% |
| `blastn` 500q (1t) | 6.08 s | 3.53 s | **1.72x** | 0.05 GB → 0.07 GB | 99.92% / `r=0.99919` / 100.00% |
| `blastn-short` 500q (16t) | 2.44 s | 0.59 s | **4.14x** | 0.03 GB → 0.02 GB | 100.00% / `r=0.99998` / 100.00% |
| `blastn-short` 500q (1t) | 13.21 s | 8.24 s | **1.60x** | 0.04 GB → 0.02 GB | 100.00% / `r=0.99998` / 100.00% |
| `blastn-short` 2,000q (16t) | 11.15 s | 1.81 s | **6.16x** | 0.04 GB → 0.03 GB | 100.00% / `r=0.99998` / 100.00% |
| `dc-megablast` 500q (16t) | 1.11 s | 0.53 s | **2.09x** | 0.05 GB → 0.06 GB | 100.00% / `r=0.99959` / 100.00% |

### v0.1.0 → v0.2.0 CPU Upgrade (Default `--device cpu`, 0 MiB VRAM — AMD EPYC 7452, AVX2)

Measured head-to-head on a deterministic 37.8 Mbp 12-chromosome nucleotide FASTA genome (`-subject`, `-evalue 1e-5 -max_target_seqs 50 -outfmt 6`), median of 3 runs, peak RSS in MiB. Every row is 100% byte-identical (`sha256sum`) across v0.1.0, v0.2.0, 1t, 8t, 16t, `scalar`, and `avx2` (plus Xeon AVX-512).

| Task & Workload | Threads | v0.1.0 Time (RSS) | v0.2.0 Time (RSS) | Speedup | Parity |
|---|---:|---:|---:|---:|---|
| `megablast` 2,000q | 1 | 1.310 s (165.9 MiB) | 0.940 s (165.0 MiB) | **1.39x** | Exact SHA-256 |
| `megablast` 2,000q | 8 | 0.710 s (171.8 MiB) | 0.360 s (171.0 MiB) | **1.97x** | Exact SHA-256 |
| `megablast` 2,000q | 16 | 0.660 s (174.2 MiB) | 0.320 s (171.0 MiB) | **2.06x** | Exact SHA-256 |
| `blastn` 2,000q | 1 | 8.020 s (117.1 MiB) | 7.670 s (116.0 MiB) | **1.05x** | Exact SHA-256 |
| `blastn` 2,000q | 8 | 2.030 s (122.1 MiB) | 1.540 s (121.0 MiB) | **1.32x** | Exact SHA-256 |
| `blastn` 2,000q | 16 | 1.240 s (122.1 MiB) | 0.920 s (122.0 MiB) | **1.35x** | Exact SHA-256 |
| `blastn-short` 500q | 1 | 8.070 s (74.0 MiB) | 7.430 s (74.0 MiB) | **1.09x** | Exact SHA-256 |
| `blastn-short` 500q | 8 | 1.530 s (74.0 MiB) | 1.160 s (74.0 MiB) | **1.32x** | Exact SHA-256 |
| `blastn-short` 500q | 16 | 1.030 s (74.0 MiB) | 0.700 s (74.0 MiB) | **1.47x** | Exact SHA-256 |
| `dc-megablast` 500q | 1 | 3.650 s (75.0 MiB) | 2.830 s (75.0 MiB) | **1.29x** | Exact SHA-256 |
| `dc-megablast` 500q | 8 | 1.050 s (75.0 MiB) | 0.620 s (75.0 MiB) | **1.69x** | Exact SHA-256 |
| `dc-megablast` 500q | 16 | 0.820 s (75.0 MiB) | 0.480 s (75.0 MiB) | **1.71x** | Exact SHA-256 |

Key v0.2.0 CPU changes:
- **256-byte LUT FASTA parser & nucleotide table:** cuts 37.8 Mbp `-subject` FASTA loading from `0.484 s` to `0.175 s` (**2.77x**).
- **Thread-local ungapped X-drop LUT cache:** eliminates rebuilding the 6 KiB score table on every subject scan tile.
- **Contiguous-run spaced-seed compiler & batched prefetch:** speeds up `dc-megablast` Stage 1 scanning from `238.6 ms` to `165.3 ms` (**1.44x**), and widens `stride=1` prefetch batching from 16 to 64 positions for `blastn` / `blastn-short`.
- **Thread-safe atomic ISA cache:** replaces non-atomic static dispatch flag with acquire/release atomics.
- **Zero clippy warnings:** passes `cargo clippy --all-targets -- -D warnings`.

### GPU Mode (Opt-In `--device gpu` / `--gpu 1`, Dual CUDA 13 & CUDA 12)

Measured on 1-CPU-core Slurm GPU shards (Stage 1+2 GPU kernel time shown in parentheses; Stage 3 traceback runs on the 1 allocated host CPU core). Output is 100% byte-identical (`sha256sum`) to CPU 1t/16t on every GPU and CUDA version.

| Task & Workload (vs 37.9 Mbp Genome) | Before (NCBI 2.9.0, 16t CPU) | L40 (CU13 / CU12) | L4 (CU13 / CU12) | RTX A5000 (CU13 / CU12) | Speedup vs 16t Stock (End-to-End / GPU Stage 1+2) | Peak VRAM (L4 / A5000 / L40) |
|---|---|---|---|---|---|---|
| `blastn-short` 2,000q | 11.15 s | 0.73 s / 1.70 s (0.26 s) | 0.59 s / 0.52 s (0.22 s) | 0.68 s / 0.64 s (0.22 s) | **6.6–21.4x** (**42.8–50.5x** Stage 1+2) | 0.24–0.54 GiB |
| `blastn-short` 500q | 2.44 s | 0.70 s / 0.70 s (0.07 s) | 0.30 s / 0.31 s (0.06 s) | 0.38 s / 0.44 s (0.08 s) | **3.5–8.2x** (**33.0–44.1x** Stage 1+2) | 0.25–0.54 GiB |
| `blastn` 2,000q | 5.22 s | 5.47 s / 4.25 s (0.09 s) | 3.64 s / 3.75 s (0.08 s) | 5.51 s / 5.54 s (0.09 s) | **1.0–1.4x** (**55.8–63.0x** Stage 1+2) | 0.56–1.18 GiB |
| `megablast` 4,000q | 1.63 s | 2.17 s / 2.21 s (0.03 s) | 1.84 s / 1.97 s (0.05 s) | 2.72 s / 2.66 s (0.04 s) | **0.6–0.9x** (**39.5–62.2x** Stage 1+2) | 0.39–0.63 GiB |
| `megablast` 2,000q | 1.09 s | 1.38 s / 2.52 s (0.02 s) | 1.10 s / 1.10 s (0.04 s) | 1.54 s / 1.47 s (0.03 s) | **0.7–1.0x** (**31.2–55.9x** Stage 1+2) | 0.35–0.59 GiB |
| `dc-megablast` 500q | 1.11 s | 1.36 s / 1.31 s (0.04–0.06 s) | 1.23 s / 1.20 s (0.05 s) | 1.71 s / 1.80 s (0.07 s) | **0.6–0.9x** (**15.9–27.1x** Stage 1+2) | 0.53–1.14 GiB |

*Note:* On multi-core hosts (8–16 CPU cores paired with a GPU), Stage 3 traceback drops from `~2.9 s` to `~0.22 s` (`blastn` 2,000q) and from `~0.64 s` to `~0.06 s` (`megablast` 4,000q), bringing GPU end-to-end times to `~0.5 s` (`blastn` 2,000q, `~10x` over 16t stock) and `~0.35 s` (`megablast` 4,000q, `~4.7x` over 16t stock).

## Drop-in Usage

```bash
# Drop-in megablast (default task, pure CPU by default, 0 MiB VRAM)
blastn -query contigs.fna -db genome_nucl_db -evalue 1e-5 -max_target_seqs 50 -num_threads 16 -outfmt 6 -out hits.tsv

# Drop-in blastn (W=11, +2/-3, gap 5/2) with custom tabular columns and outfmt 7
blastn -task blastn -query cds.fna -db genome_nucl_db -evalue 1e-5 -num_threads 16 \
  -outfmt "6 qseqid sseqid pident length mismatch gapopen qstart qend sstart send evalue bitscore qlen slen sstrand qcovs qcovhsp btop stitle"

# Short oligos/primers (W=7, DUST off by default) against gzipped FASTA subject
blastn -task blastn-short -query primers.fna -subject genome.fna.gz -evalue 1e-5 -num_threads 16 -outfmt 6

# Discontiguous megablast (coding 11-of-18 template)
blastn -task dc-megablast -query divergent.fna -db genome_nucl_db -evalue 1e-5 -num_threads 16 -outfmt 6

# Opt-in GPU acceleration (CUDA 13 or CUDA 12 loaded dynamically via dlopen)
blastn -task blastn-short -query primers_2k.fna -db genome_nucl_db -evalue 1e-5 -num_threads 8 --gpu 1 -out hits.tsv
blastn -task blastn -query cds.fna -db genome_nucl_db -evalue 1e-5 -num_threads 8 --device auto -out hits.tsv

# Backend diagnostics and seamless CPU fallback
blastn-fast --info
CUDA_VISIBLE_DEVICES="" blastn -query cds.fna -db genome_nucl_db --device auto -outfmt 6
```

Supported flags: `-task megablast|blastn|blastn-short|dc-megablast`, `-query`, `-db`, `-subject`, `-out`, `-outfmt 6 [cols...]` and `-outfmt 7 [cols...]` (`qseqid`, `sseqid`, `qacc`, `sacc`, `qaccver`, `saccver`, `pident`, `length`, `mismatch`, `gapopen`, `gaps`, `qstart`, `qend`, `sstart`, `send`, `evalue`, `bitscore`, `score`, `qlen`, `slen`, `qframe`, `sframe`, `frames`, `sstrand`, `qcovs`, `qcovhsp`, `btop`, `stitle`, `qtitle`, `nident`, `positive`, `ppos`, `qseq`, `sseq`), `-evalue`, `-max_target_seqs`, `-max_hsps`, `-perc_identity`, `-qcov_hsp_perc`, `-word_size`, `-reward`, `-penalty`, `-gapopen`, `-gapextend`, `-xdrop_ungap`, `-xdrop_gap`, `-xdrop_gap_final`, `-ungapped`, `-strand both|plus|minus`, `-dust yes|no|'L W K'`, `-soft_masking true|false`, `-template_length 16|18|21`, `-template_type coding|optimal|coding_and_optimal`, `-dbsize`, `-searchsp`, `-num_threads`, `--device cpu|gpu|auto`, `--gpu 0|1|N`, `--info`, `-version`, `-h`/`-help`.

Environment variables:
- `BLASTN_FAST_CUDA_LIB`: explicit path to `libblastn_fast_cuda.so` or `libblastn_fast_cuda_cu12.so`.
- `BLASTN_FAST_CUDA_DIR`: directory searched first for CUDA libraries.
- `BLASTN_FAST_SIMD`: override runtime CPUID dispatch (`avx512`, `avx2`, `scalar`).
- `BLASTN_FAST_VERBOSE=1`: print stage timings and hit counts.

## Verified Byte-Exact Determinism

Identical SHA-256 outputs verified across all configurations:

- CPU 1t == CPU 16t == `BLASTN_FAST_SIMD=scalar` == `BLASTN_FAST_SIMD=avx2` == `CUDA_VISIBLE_DEVICES="" taskset -c 0 -num_threads 8`
- NVIDIA L40 (CU13 & CU12) == NVIDIA L4 (CU13 & CU12) == NVIDIA RTX A5000 (CU13 & CU12) == `CUDA_VISIBLE_DEVICES="" --device auto` == Default `--device cpu`
- NCBI BLAST v4 `.nin/.nhr/.nsq` == NCBI BLAST v5 `.nin/.nhr/.nsq` == `-subject` FASTA == `.fna.gz` compressed FASTA

## Requirements and Build

- Linux x86-64 (portable build without `-march=native`; runtime CPUID selects AVX-512, AVX2, or scalar).
- Rust 1.70+ (`std`-only, zero external crates; builds completely offline with `--offline`) and a C11 compiler (`gcc`/`clang`).
- Optional GPU support: NVIDIA driver supporting CUDA 12 or 13 and compute capability >= 7.5 (Turing through Blackwell). No CUDA toolkit is required at runtime.

```bash
cargo build --release --offline
cargo test --release --offline
scripts/build_cuda.sh lib /usr/local/cuda-13 /usr/local/cuda-12
scripts/stage_dist.sh dist target/release/blastn-fast lib
```

## License

MIT License. See [LICENSE](LICENSE).
