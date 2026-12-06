#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd -P)"
DEEPPLV_VERSION="${DEEPPLV_VERSION:-1.0.0}"
if [[ -n "${DEEPPLV_DB:-}" ]]; then
    DB_DIR="${DEEPPLV_DB}"
elif [[ -d "${ROOT_DIR}/database" ]]; then
    DB_DIR="${ROOT_DIR}/database"
elif [[ "$(uname -s)" == "Darwin" ]]; then
    DB_DIR="${HOME}/Library/Application Support/DeepPLV/database"
else
    DB_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}/DeepPLV/database"
fi
CORE_ASSET_BASE_URL="${DEEPPLV_ASSET_BASE_URL:-https://raw.githubusercontent.com/dedee95/DeepPLV/v${DEEPPLV_VERSION}/database}"
CORE_ASSET_BASE_URL="${CORE_ASSET_BASE_URL%/}"
PFAM_URL="https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/Pfam-A.hmm.gz"
PGAP_URL="https://ftp.ncbi.nlm.nih.gov/hmm/20.0/hmm_PGAP.HMM.tgz"
PGAP_TSV_URL="https://ftp.ncbi.nlm.nih.gov/hmm/20.0/hmm_PGAP.tsv"
WORK_DIR=""

log() {
    local level="$1"
    shift
    printf '%s [%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$level" "$*"
}

fail() {
    log ERROR "$*"
    exit 1
}

on_error() {
    local status=$?
    log ERROR "Command failed at line ${BASH_LINENO[0]} (exit ${status})"
    exit "$status"
}

cleanup() {
    if [[ -n "${WORK_DIR}" && -d "${WORK_DIR}" ]]; then
        rm -rf "${WORK_DIR}"
    fi
}

trap on_error ERR
trap cleanup EXIT

usage() {
    cat <<'EOF_HELP'
Usage: DeepPLV download [-h|--help]

Download and install the DeepPLV model, Pfam-A and PGAP databases.
EOF_HELP
}

valid_hmm() {
    local file="$1"
    local first_line=""
    [[ -s "$file" ]] || return 1
    IFS= read -r first_line < "$file" || true
    [[ "$first_line" == HMMER3/* ]]
}

valid_pgap_directory() {
    local directory="$1"
    local profile
    local first_line
    local count=0
    [[ -d "$directory" ]] || return 1
    while IFS= read -r -d '' profile; do
        first_line=""
        IFS= read -r first_line < "$profile" || true
        [[ "$first_line" == HMMER3/* ]] || return 1
        count=$((count + 1))
    done < <(find "$directory" -type f -iname '*.hmm' -print0)
    (( count > 0 ))
}

valid_pgap_metadata() {
    local file="$1"
    [[ -s "$file" ]] || return 1
    awk -F '\t' '
        NR == 1 {
            sub(/^#/, "", $1)
            for (i = 1; i <= NF; i++) {
                gsub(/^[[:space:]]+|[[:space:]]+$/, "", $i)
                name = tolower($i)
                if (name == "ncbi_accession") accession = 1
                if (name == "label") label = 1
            }
        }
        NR > 1 { data = 1 }
        END { exit !(accession && label && data) }
    ' "$file"
}

download_file() {
    local url="$1"
    local destination="$2"
    local label="$3"

    log INFO "Downloading ${label}"
    if command -v curl >/dev/null 2>&1; then
        if curl --fail --location --retry 3 --retry-delay 2 --connect-timeout 30 \
            --progress-bar --output "$destination" "$url"; then
            [[ -s "$destination" ]] || fail "Downloaded file is empty: ${label}"
            log INFO "Download complete | ${label}"
            return 0
        fi
        log WARNING "curl could not download ${label}"
        rm -f "$destination"
        if ! command -v wget >/dev/null 2>&1; then
            fail "Unable to download ${label}; check network access or install wget as a fallback"
        fi
        log INFO "Retrying ${label} with wget"
    elif ! command -v wget >/dev/null 2>&1; then
        fail "Neither curl nor wget is available"
    fi

    wget --tries=4 --timeout=30 --output-document="$destination" "$url" || \
        fail "Unable to download ${label} from ${url}"
    [[ -s "$destination" ]] || fail "Downloaded file is empty: ${label}"
    log INFO "Download complete | ${label}"
}

replace_file() {
    local staged="$1"
    local destination="$2"
    local backup="${WORK_DIR}/$(basename "$destination").previous"

    if [[ -e "$destination" ]]; then
        mv "$destination" "$backup"
    fi
    if mv "$staged" "$destination"; then
        rm -rf "$backup"
    else
        [[ ! -e "$backup" ]] || mv "$backup" "$destination"
        fail "Unable to install $(basename "$destination")"
    fi
}

install_core_file() {
    local filename="$1"
    local kind="${2:-file}"
    local destination="${DB_DIR}/${filename}"
    local staged="${WORK_DIR}/${filename}"

    if [[ -s "$destination" ]]; then
        if [[ "$kind" != "hmm" ]] || valid_hmm "$destination"; then
            log INFO "Core database already installed | ${filename}"
            return 0
        fi
        log WARNING "Existing core HMM failed validation; downloading a replacement | ${filename}"
    fi

    download_file "${CORE_ASSET_BASE_URL}/${filename}" "$staged" "$filename"
    if [[ "$kind" == "hmm" ]]; then
        valid_hmm "$staged" || fail "Downloaded HMM failed validation: ${filename}"
    fi
    replace_file "$staged" "$destination"
    log INFO "Core database installed | ${destination}"
}

install_core_assets() {
    log INFO "Installing DeepPLV model and hallmark profiles | version=${DEEPPLV_VERSION}"
    install_core_file "deepplv.pt"
    install_core_file "svm_embedding_mean_max.joblib"
    install_core_file "PLV_hallmarks.hmm" "hmm"
    install_core_file "MCP_nonPLV.hmm" "hmm"
}

install_pgap_pair() {
    local staged_directory="$1"
    local staged_metadata="$2"
    local destination_directory="${DB_DIR}/hmm_PGAP"
    local destination_metadata="${DB_DIR}/hmm_PGAP.tsv"
    local backup_directory="${WORK_DIR}/hmm_PGAP.previous"
    local backup_metadata="${WORK_DIR}/hmm_PGAP.tsv.previous"
    local had_directory=0
    local had_metadata=0

    if [[ -e "$destination_directory" ]]; then
        if ! mv "$destination_directory" "$backup_directory"; then
            fail "Unable to stage the existing PGAP HMM directory"
        fi
        had_directory=1
    fi
    if [[ -e "$destination_metadata" ]]; then
        if ! mv "$destination_metadata" "$backup_metadata"; then
            [[ "$had_directory" -eq 0 ]] || mv "$backup_directory" "$destination_directory"
            fail "Unable to stage the existing PGAP metadata file"
        fi
        had_metadata=1
    fi

    if ! mv "$staged_directory" "$destination_directory"; then
        [[ "$had_directory" -eq 0 ]] || mv "$backup_directory" "$destination_directory"
        [[ "$had_metadata" -eq 0 ]] || mv "$backup_metadata" "$destination_metadata"
        fail "Unable to install PGAP HMM profiles"
    fi

    if ! mv "$staged_metadata" "$destination_metadata"; then
        rm -rf "$destination_directory"
        [[ "$had_directory" -eq 0 ]] || mv "$backup_directory" "$destination_directory"
        [[ "$had_metadata" -eq 0 ]] || mv "$backup_metadata" "$destination_metadata"
        fail "Unable to install PGAP metadata"
    fi

    rm -rf "$backup_directory"
    rm -rf "$backup_metadata"
}

install_pfam() {
    local compressed="${WORK_DIR}/Pfam-A.hmm.gz"
    local staged="${WORK_DIR}/Pfam-A.hmm"
    local destination="${DB_DIR}/Pfam-A.hmm"
    local first_line=""

    if valid_hmm "$destination"; then
        log INFO "Pfam database already installed | Pfam-A.hmm"
        return 0
    fi

    download_file "$PFAM_URL" "$compressed" "Pfam-A.hmm.gz"
    gzip -t "$compressed" || fail "Pfam archive failed gzip integrity validation"
    gzip -dc "$compressed" > "$staged"
    IFS= read -r first_line < "$staged" || true
    [[ "$first_line" == HMMER3/* ]] || fail "Pfam archive did not produce a valid HMMER database"
    replace_file "$staged" "$destination"
    log INFO "Pfam database installed | ${destination}"
}

install_pgap() {
    local archive="${WORK_DIR}/hmm_PGAP.HMM.tgz"
    local metadata="${WORK_DIR}/hmm_PGAP.tsv"
    local extraction="${WORK_DIR}/pgap_extracted"
    local profile_root="${WORK_DIR}/pgap_extracted"
    local staged_directory="${WORK_DIR}/hmm_PGAP"
    local members="${WORK_DIR}/pgap_archive_members.txt"
    local profile
    local relative
    local destination
    local first_line=""
    local profile_count=0

    if valid_pgap_directory "${DB_DIR}/hmm_PGAP" && \
        valid_pgap_metadata "${DB_DIR}/hmm_PGAP.tsv"; then
        profile_count="$(find "${DB_DIR}/hmm_PGAP" -type f -iname '*.hmm' | wc -l | awk '{print $1}')"
        log INFO "PGAP database already installed | profiles=${profile_count}"
        return 0
    fi

    download_file "$PGAP_URL" "$archive" "hmm_PGAP.HMM.tgz"
    download_file "$PGAP_TSV_URL" "$metadata" "hmm_PGAP.tsv"
    valid_pgap_metadata "$metadata" || fail "PGAP metadata is invalid; expected ncbi_accession and label columns"

    tar -tzf "$archive" > "$members" || fail "PGAP archive failed tar integrity validation"
    while IFS= read -r relative; do
        case "$relative" in
            /*|../*|*/../*|*/..|..) fail "Unsafe path found in PGAP archive: ${relative}" ;;
        esac
    done < "$members"

    mkdir -p "$extraction" "$staged_directory"
    tar -xzf "$archive" -C "$extraction"
    if [[ -d "${extraction}/hmm_PGAP.HMM" ]]; then
        profile_root="${extraction}/hmm_PGAP.HMM"
    elif [[ -d "${extraction}/hmm_PGAP" ]]; then
        profile_root="${extraction}/hmm_PGAP"
    fi

    while IFS= read -r -d '' profile; do
        relative="${profile#"${profile_root}/"}"
        case "${profile##*.}" in
            gz|GZ|Gz|gZ) relative="${relative%.*}" ;;
        esac
        destination="${staged_directory}/${relative}"
        mkdir -p "$(dirname "$destination")"
        case "${profile##*.}" in
            gz|GZ|Gz|gZ) gzip -dc "$profile" > "$destination" ;;
            *) cp -p "$profile" "$destination" ;;
        esac
        first_line=""
        IFS= read -r first_line < "$destination" || true
        [[ "$first_line" == HMMER3/* ]] || fail "Invalid PGAP HMM profile: ${relative}"
        profile_count=$((profile_count + 1))
    done < <(find "$profile_root" -type f \( -iname '*.hmm' -o -iname '*.hmm.gz' \) -print0)

    (( profile_count > 0 )) || fail "No .hmm or .hmm.gz profiles were found in the PGAP archive"
    valid_pgap_directory "$staged_directory" || fail "Extracted PGAP profiles failed validation"
    log INFO "PGAP HMM profiles validated | profiles=${profile_count}"

    install_pgap_pair "$staged_directory" "$metadata"
    log INFO "PGAP database installed | ${DB_DIR}/hmm_PGAP"
    log INFO "PGAP metadata installed | ${DB_DIR}/hmm_PGAP.tsv"
}

check_core_database() {
    local -a missing=()
    local file

    for file in PLV_hallmarks.hmm MCP_nonPLV.hmm deepplv.pt svm_embedding_mean_max.joblib; do
        if [[ ! -s "${DB_DIR}/${file}" ]]; then
            missing+=("${file}")
        fi
    done

    if (( ${#missing[@]} > 0 )); then
        log ERROR "Required DeepPLV database files are missing or empty: ${missing[*]}"
        log ERROR "Check network access or manually place the files in ${DB_DIR}"
        return 1
    fi

    valid_hmm "${DB_DIR}/PLV_hallmarks.hmm" || fail "Invalid HMM file: ${DB_DIR}/PLV_hallmarks.hmm"
    valid_hmm "${DB_DIR}/MCP_nonPLV.hmm" || fail "Invalid HMM file: ${DB_DIR}/MCP_nonPLV.hmm"
    log INFO "Core model and hallmark databases validated"
}

check_final_setup() {
    local profile_count
    valid_hmm "${DB_DIR}/Pfam-A.hmm" || fail "Pfam database validation failed"
    valid_pgap_directory "${DB_DIR}/hmm_PGAP" || fail "PGAP HMM profile validation failed"
    valid_pgap_metadata "${DB_DIR}/hmm_PGAP.tsv" || fail "PGAP metadata validation failed"
    check_core_database || return 1

    profile_count="$(find "${DB_DIR}/hmm_PGAP" -type f -iname '*.hmm' | wc -l | awk '{print $1}')"
    log INFO "Database setup is ready"
    log INFO "Database directory | ${DB_DIR}"
    log INFO "Pfam | ${DB_DIR}/Pfam-A.hmm"
    log INFO "PGAP | ${profile_count} HMM profiles | ${DB_DIR}/hmm_PGAP"
    log INFO "PGAP metadata | ${DB_DIR}/hmm_PGAP.tsv"
    log INFO "DeepPLV checkpoint | ${DB_DIR}/deepplv.pt"
    log INFO "Classifier | ${DB_DIR}/svm_embedding_mean_max.joblib"
    log INFO "Hallmark profiles | ${DB_DIR}/PLV_hallmarks.hmm, ${DB_DIR}/MCP_nonPLV.hmm"
}

main() {
    if (( $# > 0 )); then
        if (( $# == 1 )) && [[ "$1" == "-h" || "$1" == "--help" ]]; then
            usage
            return 0
        fi
        log ERROR "DeepPLV download does not accept additional parameters"
        usage >&2
        return 2
    fi

    [[ -n "$DB_DIR" ]] || fail "Database directory could not be resolved"
    mkdir -p "$DB_DIR"
    [[ -w "$DB_DIR" ]] || fail "Database directory is not writable: ${DB_DIR}"
    command -v tar >/dev/null 2>&1 || fail "tar is required"
    command -v gzip >/dev/null 2>&1 || fail "gzip is required"
    command -v find >/dev/null 2>&1 || fail "find is required"
    command -v awk >/dev/null 2>&1 || fail "awk is required"
    command -v mktemp >/dev/null 2>&1 || fail "mktemp is required"
    command -v wc >/dev/null 2>&1 || fail "wc is required"
    command -v cp >/dev/null 2>&1 || fail "cp is required"
    command -v mv >/dev/null 2>&1 || fail "mv is required"
    command -v rm >/dev/null 2>&1 || fail "rm is required"
    command -v mkdir >/dev/null 2>&1 || fail "mkdir is required"
    command -v dirname >/dev/null 2>&1 || fail "dirname is required"

    if ! command -v curl >/dev/null 2>&1 && ! command -v wget >/dev/null 2>&1; then
        fail "Neither curl nor wget is available; install one of them and try again"
    fi

    WORK_DIR="$(mktemp -d "${DB_DIR}/.deepplv_download.XXXXXX")"
    log INFO "DeepPLV database setup started | version=${DEEPPLV_VERSION}"
    log INFO "Database directory | ${DB_DIR}"
    log INFO "Core asset source | ${CORE_ASSET_BASE_URL}"

    install_core_assets
    check_core_database
    install_pfam
    install_pgap
    check_final_setup
    log INFO "DeepPLV database setup completed successfully"
}

main "$@"
