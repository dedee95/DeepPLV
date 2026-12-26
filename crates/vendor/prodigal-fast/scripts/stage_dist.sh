#!/usr/bin/env bash
# Build everything and stage a relocatable install tree, then verify it:
#   DIST/bin/prodigal-fast           native CLI (CPU SIMD dispatch + GPU via dlopen)
#   DIST/bin/prodigal                drop-in wrapper (wrappers/prodigal)
#   DIST/lib/libprodigal_fast.so     C ABI (include/prodigal_fast.h)
#   DIST/lib/libprodigal_fast_cuda13.so, libprodigal_fast_cuda12.so
#   DIST/include/prodigal_fast.h
# Usage: scripts/stage_dist.sh DIST
# Checks: ldd lists only libc/libm/libgcc_s (+ the loader/vdso); cuobjdump
# lists the expected SASS/PTX targets.
set -euo pipefail
DIST=${1:?usage: stage_dist.sh DIST}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TARGET=${CARGO_TARGET_DIR:-$ROOT/target}
die() { echo "stage_dist: $*" >&2; exit 1; }

(cd "$ROOT" && cargo build --release)
mkdir -p "$DIST/bin" "$DIST/lib" "$DIST/include"
"$ROOT/scripts/build_cuda.sh" "$DIST/lib"
install -m 755 "$TARGET/release/prodigal-fast" "$DIST/bin/prodigal-fast"
install -m 755 "$TARGET/release/libprodigal_fast.so" "$DIST/lib/libprodigal_fast.so"
install -m 755 "$ROOT/wrappers/prodigal" "$DIST/bin/prodigal"
install -m 644 "$ROOT/include/prodigal_fast.h" "$DIST/include/prodigal_fast.h"

allowed='^(linux-vdso\.so|libc\.so|libm\.so|libgcc_s\.so|/lib64/ld-linux|ld-linux)'
for f in "$DIST/bin/prodigal-fast" "$DIST/lib/"*.so; do
  bad=$(ldd "$f" | awk '{print $1}' | grep -Ev "$allowed" || true)
  [[ -z $bad ]] || die "$f links unexpected libraries: $bad"
  echo "ldd ok: $f -> $(ldd "$f" | awk '{print $1}' | tr '\n' ' ')"
done
OBJ=${CUOBJDUMP:-$(command -v cuobjdump || echo /usr/local/cuda-13/bin/cuobjdump)}
check_arch() { # lib, expected elf archs, expected ptx arch
  local lib=$1 elfs=$2 ptx=$3 got
  got=$("$OBJ" --list-elf "$lib" | grep -o 'sm_[0-9]*' | sort -u | tr '\n' ' ')
  for a in $elfs; do [[ " $got " == *" $a "* ]] || die "$lib: missing SASS $a (have: $got)"; done
  "$OBJ" --list-ptx "$lib" | grep -q "$ptx" || die "$lib: missing PTX $ptx"
  echo "cuobjdump ok: $(basename "$lib"): SASS $got+ PTX $ptx"
}
[[ -f $DIST/lib/libprodigal_fast_cuda13.so ]] && check_arch "$DIST/lib/libprodigal_fast_cuda13.so" "sm_75 sm_80 sm_86 sm_89 sm_90 sm_120" sm_120
[[ -f $DIST/lib/libprodigal_fast_cuda12.so ]] && check_arch "$DIST/lib/libprodigal_fast_cuda12.so" "sm_75 sm_80 sm_86 sm_89 sm_90" sm_90
"$DIST/bin/prodigal" -v 2>&1 | grep -q "V2.6.3" || die "wrapper does not run"
echo "staged: $DIST"
