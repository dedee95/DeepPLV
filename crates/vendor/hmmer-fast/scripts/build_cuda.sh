#!/bin/bash
# Build the dual CUDA backends (dlopen'ed at runtime by hmmer-fast).
#   libhmmer_fast_cuda.so      : CUDA 13 (sm_75,80,86,89,90,120 + compute_120 PTX)
#   libhmmer_fast_cuda_cu12.so : CUDA 12 (sm_75,80,86,89,90 + compute_90 PTX)
# cudart is linked statically; the only runtime dependency is the NVIDIA driver (libcuda.so.1).
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:?usage: build_cuda.sh <outdir> [cuda13_root] [cuda12_root]}"
cu13="${2:-${CUDA13_HOME:-/usr/local/cuda-13}}"
cu12="${3:-${CUDA12_HOME:-/usr/local/cuda-12}}"
mkdir -p "$out"
src="$here/cuda/hmmer_fast_cuda.cu"
common=(-O3 -std=c++17 --fmad=false --threads 0 -cudart static -Xcompiler -fPIC,-fvisibility=hidden -shared
        -Xlinker --exclude-libs,ALL -Xcompiler -static-libstdc++,-static-libgcc --default-stream per-thread)
"$cu13/bin/nvcc" "${common[@]}" \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
  -gencode arch=compute_120,code=compute_120 \
  -o "$out/libhmmer_fast_cuda.so" "$src"
"$cu12/bin/nvcc" "${common[@]}" \
  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 \
  -o "$out/libhmmer_fast_cuda_cu12.so" "$src"
echo "built: $out/libhmmer_fast_cuda.so $out/libhmmer_fast_cuda_cu12.so"
