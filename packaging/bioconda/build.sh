#!/usr/bin/env bash
set -euo pipefail

export CARGO_HOME="${BUILD_PREFIX}/.cargo"
export RUST_BACKTRACE=1

cargo build --release --locked --bin DeepPLV
install -d "${PREFIX}/bin"
install -m 0755 target/release/DeepPLV "${PREFIX}/bin/DeepPLV"
