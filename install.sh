#!/usr/bin/env bash
set -euo pipefail

MIN_RUST_MAJOR=1
MIN_RUST_MINOR=88

USE_GPU=0
USE_CN=0
PORTABLE=0
CLEAN_BUILD=0
BIN_DIR=""

usage() {
    cat <<'EOF'
DeepPLV Installer (macOS & Linux)

Usage: ./install.sh [OPTIONS]

Options:
  --gpu             Enable GPU acceleration if compatible hardware/toolkit is available
                    (Apple Metal on macOS; NVIDIA CUDA on Linux if nvcc is installed).
                    Default: CPU-only build (Apple Accelerate on macOS; SIMD on Linux).
  --cn              Use mainland China mirrors (rsproxy.cn) for rustup and crates.io
                    during manual installation (useful behind restricted networks).
  --portable        Build a portable binary without -C target-cpu=native (recommended
                    on heterogeneous HPC clusters where login and compute CPUs differ).
  --bin-dir DIR     Install directory for the DeepPLV binary [default: ~/.cargo/bin]
  --clean           Remove Cargo target/ build cache after installation to save disk space
  -h, --help        Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)
            USE_GPU=1
            shift
            ;;
        --cn)
            USE_CN=1
            shift
            ;;
        --portable)
            PORTABLE=1
            shift
            ;;
        --clean)
            CLEAN_BUILD=1
            shift
            ;;
        --bin-dir)
            if [[ $# -lt 2 ]]; then
                echo "[ERROR] --bin-dir requires a directory path." >&2
                exit 1
            fi
            BIN_DIR="$2"
            shift 2
            ;;
        --bin-dir=*)
            BIN_DIR="${1#*=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

info() { printf '[INFO] %s\n' "$*"; }
warn() { printf '[WARNING] %s\n' "$*" >&2; }
err()  { printf '[ERROR] %s\n' "$*" >&2; }

# 0. Optional mainland China mirrors for rustup & crates.io (manual builds)
configure_cn_mirrors() {
    if [[ "$USE_CN" -eq 0 ]]; then
        return 0
    fi
    export RUSTUP_DIST_SERVER="${RUSTUP_DIST_SERVER:-https://rsproxy.cn}"
    export RUSTUP_UPDATE_ROOT="${RUSTUP_UPDATE_ROOT:-https://rsproxy.cn/rustup}"
    export CARGO_REGISTRIES_CRATES_IO_PROTOCOL="sparse"
    export CARGO_SOURCE_CRATES_IO_REPLACE_WITH="rsproxy-sparse"
    export CARGO_SOURCE_RSPROXY_SPARSE_REGISTRY="sparse+https://rsproxy.cn/index/"
    info "Mainland China mirror enabled | rustup=${RUSTUP_DIST_SERVER} | crates.io=rsproxy.cn"
}

# 1. Check C compiler (required for embedded Prodigal v2.6.3 C kernel)
check_c_compiler() {
    if [[ "$OS_NAME" == "Darwin" ]]; then
        if ! xcode-select -p >/dev/null 2>&1; then
            warn "Xcode Command Line Tools are not installed (required for the C compiler)."
            info "Launching Xcode Command Line Tools installer..."
            xcode-select --install || true
            err "Please finish the Xcode Command Line Tools installation, then re-run ./install.sh."
            exit 1
        fi
    fi

    if command -v cc >/dev/null 2>&1 || command -v clang >/dev/null 2>&1 || command -v gcc >/dev/null 2>&1; then
        return 0
    fi

    err "No C compiler (cc/gcc/clang) was found in PATH."
    if [[ "$OS_NAME" == "Linux" ]]; then
        echo "Install a C compiler first, for example:" >&2
        echo "  Ubuntu/Debian:  sudo apt-get update && sudo apt-get install -y build-essential" >&2
        echo "  RHEL/Rocky/CentOS/Fedora:  sudo dnf install -y gcc" >&2
        echo "  HPC cluster:    module load gcc" >&2
    fi
    exit 1
}

# 2. Check or auto-install/update Rust (>= MIN_RUST_MAJOR.MIN_RUST_MINOR)
rust_version_ok() {
    if ! command -v rustc >/dev/null 2>&1 || ! command -v cargo >/dev/null 2>&1; then
        return 1
    fi
    local ver_str major minor
    ver_str="$(rustc --version | awk '{print $2}')"
    major="$(printf '%s' "$ver_str" | cut -d. -f1)"
    minor="$(printf '%s' "$ver_str" | cut -d. -f2)"
    if [[ -z "$major" || -z "$minor" ]]; then
        return 1
    fi
    if (( major > MIN_RUST_MAJOR )) || (( major == MIN_RUST_MAJOR && minor >= MIN_RUST_MINOR )); then
        return 0
    fi
    return 1
}

install_rustup() {
    local rustup_url="https://sh.rustup.rs"
    if [[ "$USE_CN" -eq 1 ]]; then
        rustup_url="https://rsproxy.cn/rustup-init.sh"
    fi
    info "Installing Rust toolchain via rustup (${rustup_url}, user-space, no sudo required)..."
    if command -v curl >/dev/null 2>&1; then
        curl --proto '=https' --tlsv1.2 -sSf "$rustup_url" | sh -s -- -y --profile minimal
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- "$rustup_url" | sh -s -- -y --profile minimal
    else
        err "Neither curl nor wget is available to download rustup."
        err "Please install Rust (>= ${MIN_RUST_MAJOR}.${MIN_RUST_MINOR}) manually from https://rustup.rs/ and re-run ./install.sh."
        exit 1
    fi
}

ensure_rust() {
    if [[ -f "$HOME/.cargo/env" ]]; then
        # shellcheck disable=SC1091
        source "$HOME/.cargo/env"
    fi
    if [[ -d "$HOME/.cargo/bin" ]]; then
        export PATH="$HOME/.cargo/bin:$PATH"
    fi

    if rust_version_ok; then
        info "Rust toolchain ready | $(rustc --version)"
        return 0
    fi

    if command -v rustc >/dev/null 2>&1; then
        warn "Installed Rust ($(rustc --version)) is older than required minimum (>= ${MIN_RUST_MAJOR}.${MIN_RUST_MINOR})."
        if command -v rustup >/dev/null 2>&1; then
            info "Updating Rust stable toolchain via rustup..."
            rustup update stable
            rustup default stable
        else
            info "System/conda Rust is outdated and rustup is not present; installing user-space rustup..."
            install_rustup
        fi
    else
        info "Rust toolchain not found."
        install_rustup
    fi

    if [[ -f "$HOME/.cargo/env" ]]; then
        # shellcheck disable=SC1091
        source "$HOME/.cargo/env"
    fi
    export PATH="$HOME/.cargo/bin:$PATH"

    if ! rust_version_ok; then
        err "Rust >= ${MIN_RUST_MAJOR}.${MIN_RUST_MINOR} is still unavailable after setup (found: $(rustc --version 2>/dev/null || echo none))."
        exit 1
    fi
    info "Rust toolchain ready | $(rustc --version)"
}

# 3. Determine GPU build flags if --gpu was requested
resolve_build_features() {
    BUILD_FEATURES=()
    BUILD_MODE="CPU"

    if [[ "$USE_GPU" -eq 0 ]]; then
        return 0
    fi

    if [[ "$OS_NAME" == "Darwin" ]]; then
        if [[ "$ARCH_NAME" == "arm64" ]]; then
            BUILD_FEATURES=(--features metal)
            BUILD_MODE="Metal GPU + CPU fallback"
            info "GPU mode requested on Apple Silicon | enabling Metal support"
        else
            warn "Apple Silicon Metal GPU not detected on ${ARCH_NAME}; installing CPU build instead."
        fi
    elif [[ "$OS_NAME" == "Linux" ]]; then
        if command -v nvcc >/dev/null 2>&1; then
            BUILD_FEATURES=(--features cuda)
            BUILD_MODE="NVIDIA CUDA GPU + CPU fallback"
            info "GPU mode requested on Linux | nvcc found ($(nvcc --version | tail -n 1)); enabling CUDA support"
        else
            warn "GPU mode requested on Linux, but NVIDIA CUDA compiler (nvcc) was not found."
            warn "On HPC clusters, run 'module load cuda' before './install.sh --gpu'."
            warn "Falling back to CPU-only build."
        fi
    else
        warn "GPU acceleration is unsupported on ${OS_NAME}; falling back to CPU-only build."
    fi
}

# 4. Ensure BIN_DIR is added to user's shell profile
configure_path() {
    local target_dir="$1"
    local shell_name rc_file export_line

    shell_name="$(basename "${SHELL:-}")"
    case "$shell_name" in
        zsh)
            rc_file="$HOME/.zshrc"
            ;;
        bash)
            if [[ "$OS_NAME" == "Darwin" && -f "$HOME/.bash_profile" ]]; then
                rc_file="$HOME/.bash_profile"
            else
                rc_file="$HOME/.bashrc"
            fi
            ;;
        *)
            rc_file="$HOME/.profile"
            ;;
    esac

    if [[ "$target_dir" == "$HOME/.cargo/bin" ]]; then
        export_line='export PATH="$HOME/.cargo/bin:$PATH"'
    else
        export_line="export PATH=\"${target_dir}:\$PATH\""
    fi

    touch "$rc_file"
    if ! grep -Fq "$target_dir" "$rc_file" && ! grep -Fq '.cargo/bin' "$rc_file"; then
        {
            printf '\n# Added by DeepPLV installer\n'
            printf '%s\n' "$export_line"
        } >> "$rc_file"
        info "Added ${target_dir} to PATH in ${rc_file}"
    else
        info "PATH entry already configured in ${rc_file}"
    fi

    SHELL_RC_FILE="$rc_file"
}

main() {
    info "DeepPLV installer started | platform=${OS_NAME}/${ARCH_NAME}"
    configure_cn_mirrors
    check_c_compiler
    ensure_rust
    resolve_build_features

    if [[ -z "$BIN_DIR" ]]; then
        BIN_DIR="$HOME/.cargo/bin"
    fi
    mkdir -p "$BIN_DIR"

    if [[ -d "${REPO_DIR}/database" ]]; then
        export DEEPPLV_REPO_DB="${REPO_DIR}/database"
        info "Default repository database linked | ${DEEPPLV_REPO_DB}"
    fi

    local cpu_opt="portable"
    if [[ "$PORTABLE" -eq 0 ]]; then
        case " ${RUSTFLAGS:-} " in
            *"target-cpu="*) ;;
            *) export RUSTFLAGS="${RUSTFLAGS:+${RUSTFLAGS} }-C target-cpu=native" ;;
        esac
        cpu_opt="native (host CPU SIMD)"
    fi

    info "Building DeepPLV (${BUILD_MODE}, ${cpu_opt})... this may take 1-3 minutes on first build."
    cd "$REPO_DIR"
    if [[ ${#BUILD_FEATURES[@]} -gt 0 ]]; then
        cargo build --release --locked --bin DeepPLV "${BUILD_FEATURES[@]}"
    else
        cargo build --release --locked --bin DeepPLV
    fi

    local built_bin="${REPO_DIR}/target/release/DeepPLV"
    local installed_bin="${BIN_DIR}/DeepPLV"
    if [[ ! -x "$built_bin" ]]; then
        err "Build finished but binary was not found at ${built_bin}"
        exit 1
    fi

    # Atomic install (safe even if DeepPLV is currently running)
    cp "$built_bin" "${installed_bin}.tmp.$$"
    chmod 0755 "${installed_bin}.tmp.$$"
    mv -f "${installed_bin}.tmp.$$" "$installed_bin"

    if [[ "$CLEAN_BUILD" -eq 1 ]]; then
        info "Cleaning Cargo build cache (--clean)..."
        cargo clean
    fi

    configure_path "$BIN_DIR"

    info "Verification | $("${installed_bin}" -v)"
    printf '\n'
    info "DeepPLV installed successfully!"
    info "Binary     | ${installed_bin}"
    info "Build mode | ${BUILD_MODE} (${cpu_opt})"
    if [[ -n "${DEEPPLV_REPO_DB:-}" ]]; then
        info "Database   | ${DEEPPLV_REPO_DB} (auto-detected when -db is omitted)"
    fi
    case ":${PATH}:" in
        *":${BIN_DIR}:"*)
            info "DeepPLV is ready to use now: run 'DeepPLV -h'"
            ;;
        *)
            info "To use 'DeepPLV' in this terminal, run:"
            printf '  source %s\n' "$SHELL_RC_FILE"
            info "Or open a new terminal window."
            ;;
    esac
}

main
