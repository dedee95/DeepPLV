#!/usr/bin/env bash
# Populate third_party/prodigal with the upstream Prodigal v2.6.3 sources.
#
# The 50 metagenomic models are extracted from upstream training.c at build
# time (build.rs); they are never committed here. Sources come from either
#   PRODIGAL_SRC=<dir with training.c ...>   (a local upstream checkout), or
#   the v2.6.3 release tarball on GitHub (default).
# With --build, upstream is also compiled (third_party/prodigal/prodigal),
# which the parity tests use as the reference binary.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
dest=$here/third_party/prodigal
url=https://github.com/hyattpd/Prodigal/archive/refs/tags/v2.6.3.tar.gz
tar_sha=89094ad4bff5a8a8732d899f31cec350f5a4c27bcbdd12663f87c9d1f0ec599f
declare -A file_sha=(
  [training.c]=d8b7f3a60e56d053c218b709e7e9b59d5e8aa4c80476d44931d355e31f1a38aa
  [metagenomic.c]=2c0fa7f21e465112a5cd72aca90964b76ac35bccc9248c75df11e99f878dfcca
)
build=0
[[ ${1:-} == --build ]] && build=1

die() { echo "fetch_upstream: $*" >&2; exit 1; }

if [[ -L $dest || -e $dest ]]; then
  [[ -f $dest/training.c ]] || die "$dest exists but has no training.c; remove it first"
else
  mkdir -p "$here/third_party"
  if [[ -n ${PRODIGAL_SRC:-} ]]; then
    [[ -f $PRODIGAL_SRC/training.c ]] || die "PRODIGAL_SRC=$PRODIGAL_SRC has no training.c"
    mkdir -p "$dest"
    cp "$PRODIGAL_SRC"/*.c "$PRODIGAL_SRC"/*.h "$PRODIGAL_SRC"/Makefile "$dest"/
  else
    tmp=$(mktemp -d "${TMPDIR:-/var/tmp}/prodigal-src.XXXXXX")
    trap 'rm -rf "$tmp"' EXIT
    curl -fsSL -o "$tmp/p.tgz" "$url" || die "download failed: $url"
    echo "$tar_sha  $tmp/p.tgz" | sha256sum -c --quiet - || die "tarball checksum mismatch"
    tar xzf "$tmp/p.tgz" -C "$tmp"
    mv "$tmp/Prodigal-2.6.3" "$dest"
  fi
fi

for f in "${!file_sha[@]}"; do
  echo "${file_sha[$f]}  $dest/$f" | sha256sum -c --quiet - || die "$f is not the v2.6.3 source"
done
echo "upstream sources: $dest"

if (( build )); then
  make -C "$dest" -s CC="${CC:-gcc}" >/dev/null
  echo "upstream binary: $dest/prodigal"
fi
