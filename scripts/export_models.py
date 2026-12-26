#!/usr/bin/env python3
"""Export DeepPLV PyTorch (.pt) and scikit-learn SVM (.joblib) models to Safetensors.

Uses only stdlib + torch/joblib/numpy (no external `safetensors` package required).
Produces standard Safetensors files readable by the native Rust DeepPLV binary.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import torch


DTYPE_MAP = {
    np.dtype("float32"): "F32",
    np.dtype("float64"): "F64",
    np.dtype("int32"): "I32",
    np.dtype("int64"): "I64",
    np.dtype("uint8"): "U8",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_safetensors(path: Path, tensors: Dict[str, np.ndarray], metadata: Dict[str, str]) -> None:
    header: dict = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    chunks: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        # Guarantee little-endian storage per Safetensors specification.
        if arr.dtype.byteorder == ">" or (arr.dtype.byteorder == "=" and np.little_endian is False):
            arr = arr.byteswap().view(arr.dtype.newbyteorder("<"))
        st_dtype = DTYPE_MAP.get(arr.dtype.newbyteorder("="))
        if st_dtype is None:
            raise ValueError(f"Unsupported dtype {arr.dtype} for tensor {name}")
        raw = arr.tobytes(order="C")
        end = offset + len(raw)
        header[name] = {
            "dtype": st_dtype,
            "shape": list(arr.shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    # Pad header with spaces to 8-byte alignment for clean aligned memory access.
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad

    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp.open("wb") as fh:
            fh.write(struct.pack("<Q", len(header_bytes)))
            fh.write(header_bytes)
            for chunk in chunks:
                fh.write(chunk)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def export_backbone(pt_path: Path, out_path: Path) -> None:
    state = torch.load(pt_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not isinstance(state.get("model"), dict):
        raise ValueError(f"Invalid checkpoint: {pt_path}")
    cfg = state["config"]
    mcfg, dcfg = cfg["model"], cfg["data"]
    if mcfg.get("architecture") != "cnn_bilstm":
        raise ValueError(f"Unsupported architecture: {mcfg.get('architecture')!r}")
    if dcfg.get("strategy") != "multiclass" or dcfg.get("positive_label") != "PLV":
        raise ValueError("Expected multiclass PLV checkpoint")

    tensors: Dict[str, np.ndarray] = {}
    for name, tensor in state["model"].items():
        tensors[name] = tensor.detach().cpu().to(torch.float32).numpy()

    final_w = tensors.get("head.classifier.3.weight")
    if final_w is None or final_w.ndim != 2 or final_w.shape[0] != 4:
        raise ValueError("Expected four output classes in head.classifier.3.weight")

    metadata = {
        "format": "deepplv_backbone_v1",
        "architecture": str(mcfg["architecture"]),
        "channels": json.dumps([int(c) for c in mcfg["channels"]]),
        "hidden_dim": str(int(mcfg["hidden_dim"])),
        "layers": str(int(mcfg["layers"])),
        "dropout": repr(float(mcfg["dropout"])),
        "max_window": str(int(dcfg["max_window"])),
        "strategy": str(dcfg["strategy"]),
        "positive_label": str(dcfg["positive_label"]),
        "class_names": json.dumps(["NCLDV", "PLV", "Polintoviricetes", "Virophage"]),
        "epoch": str(state.get("epoch", "")),
        "source_sha256": sha256_file(pt_path),
    }
    write_safetensors(out_path, tensors, metadata)
    print(
        f"Exported backbone: {pt_path} ({pt_path.stat().st_size / 1e6:.2f} MB) -> "
        f"{out_path} ({out_path.stat().st_size / 1e6:.2f} MB, {len(tensors)} tensors)"
    )


def export_svm(joblib_path: Path, out_path: Path) -> None:
    bundle = joblib.load(joblib_path)
    scaler = bundle["scaler"]
    svm = bundle["model"]
    raw_names = [str(x).strip() for x in bundle["class_names"]]
    raw_classes = np.asarray(svm.classes_)
    if raw_classes.dtype.kind in "iu" and set(map(int, raw_classes)) == set(range(len(raw_names))):
        name_order = [raw_names[int(v)] for v in raw_classes]
    elif set(map(str, raw_classes)) == set(raw_names):
        name_order = [str(v) for v in raw_classes]
    else:
        raise ValueError("SVM class IDs do not match class_names")

    if svm.kernel != "rbf" or not svm.probability:
        raise ValueError("Expected probability-enabled RBF SVC")

    tensors: Dict[str, np.ndarray] = {
        "scaler.mean": np.asarray(scaler.mean_, dtype=np.float64),
        "scaler.scale": np.asarray(scaler.scale_, dtype=np.float64),
        "svm.support_vectors": np.asarray(svm.support_vectors_, dtype=np.float64),
        "svm.dual_coef": np.asarray(svm.dual_coef_, dtype=np.float64),
        "svm.intercept": np.asarray(svm.intercept_, dtype=np.float64),
        "svm.prob_a": np.asarray(svm._probA, dtype=np.float64),
        "svm.prob_b": np.asarray(svm._probB, dtype=np.float64),
        "svm.n_support": np.asarray(svm.n_support_, dtype=np.int32),
    }
    metadata = {
        "format": "deepplv_svm_v1",
        "feature": str(bundle["feature"]),
        "kernel": str(svm.kernel),
        "gamma": repr(float(svm._gamma)),
        "n_features": str(int(scaler.n_features_in_)),
        "class_names": json.dumps(name_order),
        "source_sha256": sha256_file(joblib_path),
    }
    write_safetensors(out_path, tensors, metadata)
    print(
        f"Exported SVM: {joblib_path} ({joblib_path.stat().st_size / 1e6:.2f} MB) -> "
        f"{out_path} ({out_path.stat().st_size / 1e6:.2f} MB, {len(name_order)} classes)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Export DeepPLV models to Safetensors.")
    parser.add_argument(
        "-db",
        "--db",
        type=Path,
        default=Path("database"),
        help="Database directory containing deepplv.pt and svm_embedding_mean_max.joblib",
    )
    args = parser.parse_args()
    db = args.db.expanduser().resolve()
    export_backbone(db / "deepplv.pt", db / "deepplv.safetensors")
    export_svm(db / "svm_embedding_mean_max.joblib", db / "svm_embedding_mean_max.safetensors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
