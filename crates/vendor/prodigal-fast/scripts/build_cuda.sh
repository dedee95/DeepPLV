#!/usr/bin/env bash
# Build the two dlopen()ed CUDA backends:
#   libprodigal_fast_cuda13.so  CUDA 13: sm_75,80,86,89,90,120 + compute_120 PTX
#   libprodigal_fast_cuda12.so  CUDA 12: sm_75,80,86,89,90     + compute_90 PTX
# Usage: scripts/build_cuda.sh OUTDIR   (toolkits: $CUDA13_HOME / $CUDA12_HOME,
# defaults /usr/local/cuda-13 and /usr/local/cuda-12)
# Flags: -fmad=false keeps every multiply and add separately rounded (bit
# parity with the CPU); the CUDA runtime and C++ runtime are linked
# statically so the libraries depend on libc only (plus the driver at run time).
set -euo pipefail
OUT=${1:?usage: build_cuda.sh OUTDIR}
SRC=$(cd "$(dirname "$0")/.." && pwd)/cuda/prodigal_cuda.cu
CUDA13_HOME=${CUDA13_HOME:-/usr/local/cuda-13}
CUDA12_HOME=${CUDA12_HOME:-/usr/local/cuda-12}
mkdir -p "$OUT"
COMMON=(-O3 -fmad=false -Xcompiler -fPIC -Xcompiler -O2 -shared -cudart static
        -Xcompiler -static-libstdc++ -Xcompiler -static-libgcc)
if [ -x "$CUDA13_HOME/bin/nvcc" ]; then
  "$CUDA13_HOME/bin/nvcc" "${COMMON[@]}" \
    -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 \
    -gencode arch=compute_120,code=compute_120 \
    -o "$OUT/libprodigal_fast_cuda13.so" "$SRC"
  echo "built $OUT/libprodigal_fast_cuda13.so"
else
  echo "skip CUDA 13: $CUDA13_HOME/bin/nvcc not found" >&2
fi
if [ -x "$CUDA12_HOME/bin/nvcc" ]; then
  "$CUDA12_HOME/bin/nvcc" "${COMMON[@]}" \
    -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 -gencode arch=compute_90,code=compute_90 \
    -o "$OUT/libprodigal_fast_cuda12.so" "$SRC"
  echo "built $OUT/libprodigal_fast_cuda12.so"
else
  echo "skip CUDA 12: $CUDA12_HOME/bin/nvcc not found" >&2
fi
