#!/bin/bash
# Stage a self-contained distribution:
#   <dist>/bin/hmmer-fast, <dist>/bin/{hmmsearch,hmmscan,hmmpress} (wrappers),
#   <dist>/lib/libhmmer_fast.so (C ABI), <dist>/lib/libhmmer_fast_cuda{,_cu12}.so (dlopen'ed CUDA backends),
#   <dist>/include/hmmer_fast.h, <dist>/wrappers/, LICENSE, README.md, SHA256SUMS
# usage: stage_dist.sh <dist> <cargo_target_dir> [cuda13_root] [cuda12_root]
# PREBUILT=<dir> skips both builds and takes hmmer-fast, libhmmer_fast.so and the two CUDA
# libraries from <dir> (when Rust and CUDA are built on different hosts).
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
dist="${1:?usage: stage_dist.sh <dist> <cargo_target_dir> [cuda13_root] [cuda12_root]}"
tgt="${2:?cargo target dir}"
mkdir -p "$dist/bin" "$dist/lib" "$dist/include" "$dist/wrappers"
if [ -n "${PREBUILT:-}" ]; then
  install -m 755 "$PREBUILT/hmmer-fast" "$dist/bin/hmmer-fast"
  install -m 755 "$PREBUILT/libhmmer_fast.so" "$PREBUILT/libhmmer_fast_cuda.so" "$PREBUILT/libhmmer_fast_cuda_cu12.so" "$dist/lib/"
else
  (cd "$here" && CARGO_TARGET_DIR="$tgt" cargo build --release)
  install -m 755 "$tgt/release/hmmer-fast" "$dist/bin/hmmer-fast"
  install -m 755 "$tgt/release/libhmmer_fast.so" "$dist/lib/libhmmer_fast.so"
  bash "$here/scripts/build_cuda.sh" "$dist/lib" "${3:-/usr/local/cuda-13}" "${4:-/usr/local/cuda-12}"
fi
for w in hmmsearch hmmscan hmmpress; do
  install -m 755 "$here/wrappers/$w" "$dist/bin/$w"
  install -m 755 "$here/wrappers/$w" "$dist/wrappers/$w"
done
install -m 644 "$here/include/hmmer_fast.h" "$dist/include/hmmer_fast.h"
install -m 644 "$here/LICENSE" "$here/README.md" "$dist/"
(cd "$dist" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
echo "== ldd"; for f in "$dist/bin/hmmer-fast" "$dist"/lib/*.so; do echo "$f:"; ldd "$f" | sed 's/^/   /'; done
