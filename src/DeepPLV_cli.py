#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import importlib.metadata
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from datetime import datetime
from pathlib import Path

VERSION = "1.0.0"
SRC_DIR = Path(__file__).resolve().parent
SOURCE_ROOT = SRC_DIR.parent

PYTHON_REQUIREMENTS = {
    "numpy": ("numpy", "1.24.1"),
    "torch": ("torch", "2.2.0"),
    "pyfastx": ("pyfastx", "2.1.0"),
    "pyhmmer": ("pyhmmer", "0.11.4"),
    "pyrodigal": ("pyrodigal", "3.6.3"),
    "matplotlib": ("matplotlib", "3.8.0"),
    "joblib": ("joblib", "1.4.0"),
    "scikit-learn": ("sklearn", "1.4.2"),
    "scipy": ("scipy", "1.10.0"),
    "platformdirs": ("platformdirs", "4.2.0"),
}

MODULE_REQUIREMENTS = {
    "scan": ("numpy", "torch", "pyfastx", "pyhmmer", "pyrodigal"),
    "plot": ("matplotlib",),
    "classify": ("numpy", "torch", "joblib", "scikit-learn", "scipy", "matplotlib"),
    "download": ("platformdirs",),
}

USAGE = """DeepPLV: A hybrid deep learning and hallmark guided PLV identification in eukaryotic genomes

Usage: DeepPLV <modules> [options]

Modules:
end-to-end   End-to-end robust PLV identification.
scan         Identify PLV in eukaryotic genome assembly.
plot         Generate ORF architecture and synteny plot.
classify     Classify retained PLVs by their lineage.
download     Download and extract additional database.

Use DeepPLV <module> -h for detailed help message of each module.
"""

END_TO_END_USAGE = """Usage: DeepPLV end-to-end <genome.fa> -db <database> [OPTIONS]

Mandatory:
  -db, --db           Database directory containing the PLV HMM profiles and model checkpoint
  genome              Specify eukaryotic genome in FASTA file (.gz is accepted)

Optionals:
  -p, --prefix PREFIX      Output and PLV identifier prefix [default: DeepPLV]
  -o, --outdir DIR         Result directory [default: ./DeepPLV_YYYYMMDD]
  -g, --gff FILE           Host GFF/GFF3/GTF annotation
  -t, --threads INT        Identification CPU/HMMER threads [default: 4]
  -h, --help               Show this help message and exit
"""

DOWNLOAD_USAGE = """Usage: DeepPLV download [-h|--help]

Download and install the DeepPLV model, Pfam-A and PGAP databases.
"""


def version_tuple(value: str) -> tuple[int, ...]:
    match = re.match(r"\s*(\d+(?:\.\d+)*)", value)
    if not match:
        return ()
    return tuple(int(part) for part in match.group(1).split("."))


def version_at_least(installed: str, minimum: str) -> bool:
    left = version_tuple(installed)
    right = version_tuple(minimum)
    width = max(len(left), len(right))
    return left + (0,) * (width - len(left)) >= right + (0,) * (width - len(right))


def check_dependencies(module: str, arguments: list[str] | None = None) -> bool:
    arguments = arguments or []
    if module in ("all", "end-to-end"):
        required = tuple(PYTHON_REQUIREMENTS)
    else:
        required = MODULE_REQUIREMENTS.get(module, ())

    missing: list[str] = []
    if sys.version_info < (3, 10):
        missing.append(f"Python >=3.10 (found {sys.version.split()[0]})")

    for distribution in required:
        import_name, minimum = PYTHON_REQUIREMENTS[distribution]
        try:
            spec = importlib.util.find_spec(import_name)
        except (ImportError, ModuleNotFoundError, ValueError):
            spec = None
        try:
            installed = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        if spec is None or installed is None:
            missing.append(f"{distribution}>={minimum} (not installed)")
        elif not version_at_least(installed, minimum):
            missing.append(f"{distribution}>={minimum} (found {installed})")

    binaries: list[str] = []
    if module in ("all", "end-to-end", "scan"):
        binaries.append("blastn")
    if module == "plot" and any(
        value in ("-s", "--synteny") or value.startswith("--synteny=") or value.startswith("-s=")
        for value in arguments
    ):
        binaries.append("blastp")
    if module == "download":
        binaries.extend(("bash", "tar", "gzip", "find", "awk", "mktemp", "cp", "mv", "rm", "mkdir", "wc"))
        if not shutil.which("curl") and not shutil.which("wget"):
            missing.append("curl or wget (neither is installed)")

    for binary in binaries:
        if shutil.which(binary) is None:
            missing.append(f"executable: {binary}")

    if missing:
        print("[ERROR] Missing or outdated dependencies:", file=sys.stderr)
        for item in missing:
            print(f"  - {item}", file=sys.stderr)
        return False
    return True


def database_directory() -> Path:
    override = os.environ.get("DEEPPLV_DB")
    if override:
        return Path(override).expanduser().resolve()
    if SRC_DIR.name == "src" and (SOURCE_ROOT / "database").is_dir():
        return (SOURCE_ROOT / "database").resolve()
    from platformdirs import user_data_dir
    return (Path(user_data_dir("DeepPLV", appauthor=False)) / "database").expanduser().resolve()


def module_script(name: str) -> Path:
    path = SRC_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Required DeepPLV module not found: {path}")
    return path


def run_python_module(name: str, arguments: list[str]) -> int:
    path = module_script(name)
    return subprocess.run([sys.executable, str(path), *arguments], check=False).returncode


def locate_downloader() -> Path:
    source_path = SRC_DIR / "DeepPLV_download.sh"
    if source_path.is_file():
        return source_path
    installed_path = Path(sysconfig.get_path("scripts")) / "DeepPLV_download.sh"
    if installed_path.is_file():
        return installed_path
    located = shutil.which("DeepPLV_download.sh")
    if located:
        return Path(located).resolve()
    raise FileNotFoundError("DeepPLV_download.sh was not found in the installation")


def run_download(arguments: list[str]) -> int:
    if arguments in (["-h"], ["--help"]):
        print(DOWNLOAD_USAGE, end="")
        return 0
    if arguments:
        print("[ERROR] DeepPLV download does not accept additional parameters.", file=sys.stderr)
        print(DOWNLOAD_USAGE, file=sys.stderr, end="")
        return 2
    if not check_dependencies("download"):
        return 1
    try:
        script = locate_downloader()
        db_dir = database_directory()
    except (FileNotFoundError, ImportError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    environment = os.environ.copy()
    environment["DEEPPLV_DB"] = str(db_dir)
    environment["DEEPPLV_VERSION"] = VERSION
    environment.setdefault(
        "DEEPPLV_ASSET_BASE_URL",
        f"https://raw.githubusercontent.com/dedee95/DeepPLV/v{VERSION}/database",
    )
    return subprocess.run(["bash", str(script)], env=environment, check=False).returncode


def validate_core_database(database: Path) -> None:
    if not database.is_dir():
        raise NotADirectoryError(f"Database directory not found: {database}")
    required = ("deepplv.pt", "PLV_hallmarks.hmm", "MCP_nonPLV.hmm")
    missing = [name for name in required if not (database / name).is_file()]
    svm = database / "svm_embedding_mean_max.joblib"
    if not svm.is_file():
        alternatives = list(database.glob("*embedding_mean_max*.joblib"))
        if len(alternatives) != 1:
            missing.append("svm_embedding_mean_max.joblib")
    if missing:
        raise FileNotFoundError("Missing required database files: " + ", ".join(missing))
    for name in ("PLV_hallmarks.hmm", "MCP_nonPLV.hmm"):
        path = database / name
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            if not handle.readline().startswith("HMMER3/"):
                raise ValueError(f"Invalid HMM database: {path}")


def merge_lineage(summary_path: Path, classified_path: Path) -> None:
    if not summary_path.is_file():
        raise FileNotFoundError(f"Summary file not found: {summary_path}")
    if not classified_path.is_file():
        raise FileNotFoundError(f"Classification file not found: {classified_path}")

    with classified_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or not {"plv_id", "lineage"}.issubset(reader.fieldnames):
            raise ValueError("Classification table must contain plv_id and lineage columns")
        assignments: dict[str, str] = {}
        for row in reader:
            identifier = (row.get("plv_id") or "").strip()
            if not identifier or identifier in assignments:
                raise ValueError(f"Blank or duplicated PLV ID in classification table: {identifier!r}")
            assignments[identifier] = row["lineage"]

    with summary_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = reader.fieldnames or []
        if "plv_name" not in fields or len(fields) != len(set(fields)):
            raise ValueError("Summary table must contain a unique plv_name column")
        rows = list(reader)

    summary_ids = [(row.get("plv_name") or "").strip() for row in rows]
    if any(not identifier for identifier in summary_ids) or len(summary_ids) != len(set(summary_ids)):
        raise ValueError("Summary table contains blank or duplicated plv_name values")
    missing = sorted(set(summary_ids) - set(assignments))
    extra = sorted(set(assignments) - set(summary_ids))
    if missing or extra:
        details = []
        if missing:
            details.append(f"no lineage assignment for {len(missing)} summary PLV(s)")
        if extra:
            details.append(f"{len(extra)} classification ID(s) absent from summary")
        raise ValueError("Cannot merge classification results: " + "; ".join(details))

    fields = [name for name in fields if name != "lineage"]
    fields.insert(fields.index("plv_name") + 1, "lineage")
    for row in rows:
        row["lineage"] = assignments[row["plv_name"].strip()]

    temporary = summary_path.with_name(summary_path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, summary_path)
    finally:
        temporary.unlink(missing_ok=True)


def run_end_to_end(arguments: list[str]) -> int:
    if "-h" in arguments or "--help" in arguments:
        if not check_dependencies("end-to-end"):
            return 1
        print(END_TO_END_USAGE, end="")
        return 0
    if not check_dependencies("end-to-end"):
        return 1

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("genome")
    parser.add_argument("-db", "--db", required=True)
    parser.add_argument("-p", "--prefix", default="DeepPLV")
    parser.add_argument("-o", "--outdir")
    parser.add_argument("-g", "--gff")
    parser.add_argument("-t", "--threads", type=int, default=4)
    try:
        parsed, _ = parser.parse_known_args(arguments)
    except SystemExit as exc:
        return int(exc.code)

    database = Path(parsed.db).expanduser().resolve()
    try:
        validate_core_database(database)
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        print(f"[ERROR] End-to-end database check failed: {exc}", file=sys.stderr)
        return 1

    output_dir = Path(parsed.outdir or f"DeepPLV_{datetime.now():%Y%m%d}").expanduser().resolve()
    prefix = parsed.prefix
    result = run_python_module("DeepPLV.py", arguments)
    if result != 0:
        return result

    summary = output_dir / f"{prefix}.summary.tsv"
    if not summary.is_file() or summary.stat().st_size == 0:
        if (output_dir / "No_PLV.log").is_file():
            print("No retained PLVs or candidate PLVs were found. Plotting and classification were skipped.")
            return 0
        print(f"[ERROR] DeepPLV scan completed without a summary file: {summary}", file=sys.stderr)
        return 1

    result = run_python_module("DeepPLV_plot.py", [str(output_dir), "--prefix", prefix])
    if result != 0:
        return result
    result = run_python_module(
        "DeepPLV_classify.py",
        [str(output_dir), "-db", str(database), "--prefix", prefix],
    )
    if result != 0:
        return result

    classified = output_dir / "classification" / f"{prefix}.classified.tsv"
    try:
        merge_lineage(summary, classified)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"[ERROR] Could not add lineage to summary.tsv: {exc}", file=sys.stderr)
        return 1
    print(f"End-to-end analysis completed. Results: {output_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] in ("-h", "--help"):
        if not check_dependencies("all"):
            return 1
        print(USAGE, end="")
        return 0
    if arguments[0] in ("-v", "--version"):
        print(f"DeepPLV {VERSION}")
        return 0

    module, module_arguments = arguments[0], arguments[1:]
    if module == "end-to-end":
        return run_end_to_end(module_arguments)
    if module == "download":
        return run_download(module_arguments)
    if module in ("scan", "plot", "classify"):
        if not check_dependencies(module, module_arguments):
            return 1
        script = {
            "scan": "DeepPLV.py",
            "plot": "DeepPLV_plot.py",
            "classify": "DeepPLV_classify.py",
        }[module]
        return run_python_module(script, module_arguments)

    print(f"[ERROR] Unknown module or option: {module}", file=sys.stderr)
    print(USAGE, file=sys.stderr, end="")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
