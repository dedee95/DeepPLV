#!/bin/bash
# Stage a self-contained distribution:
#   <dist>/bin/blastp-fast, <dist>/bin/blastp (drop-in wrapper),
#   <dist>/lib/libblastp_fast_cuda{,_cu12}.so (dlopen'ed CUDA backends), <dist>/include/blastp_fast_cuda.h
# usage: stage_dist.sh <dist> <cargo_target_dir> [cuda13_root] [cuda12_root]
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
dist="${1:?usage: stage_dist.sh <dist> <cargo_target_dir> [cuda13_root] [cuda12_root]}"
tgt="${2:?cargo target dir}"
mkdir -p "$dist/bin" "$dist/lib" "$dist/include" "$dist/wrappers"
(cd "$here" && CARGO_TARGET_DIR="$tgt" cargo build --release --locked)
install -m 755 "$tgt/release/blastp-fast" "$dist/bin/blastp-fast"
bash "$here/scripts/build_cuda.sh" "$dist/lib" "${3:-/usr/local/cuda-13}" "${4:-/usr/local/cuda-12}"
install -m 755 "$here/wrappers/blastp" "$dist/wrappers/blastp"
ln -sf ../wrappers/blastp "$dist/bin/blastp"
install -m 644 "$here/include/blastp_fast_cuda.h" "$dist/include/"
install -m 644 "$here/LICENSE" "$here/README.md" "$dist/"
(cd "$dist" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
echo "== ldd"
for f in "$dist/bin/blastp-fast" "$dist"/lib/*.so; do echo "$f:"; ldd "$f" | sed 's/^/   /'; done
