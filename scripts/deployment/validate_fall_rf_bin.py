#!/usr/bin/env python3
"""Kiem chung FALLRF-v1 C voi scikit-learn tren TOAN BO Validation (khong dung Test).

Chay tu root repo:
  .venv/bin/python -m scripts.deployment.validate_fall_rf_bin

Can: pack_fall_rf.py, fall_rf_runtime.[ch], verify_fall_rf_bin.c
      nam cung thu muc scripts/deployment/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import joblib
import numpy as np

LOCKED_THRESHOLD = 0.3224545942621212
EXPECTED_VALIDATION = 24600


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def confusion(y: np.ndarray, pred: np.ndarray) -> dict[str, int]:
    return {
        "tn": int(np.sum((y == 0) & (pred == 0))),
        "fp": int(np.sum((y == 0) & (pred == 1))),
        "fn": int(np.sum((y == 1) & (pred == 0))),
        "tp": int(np.sum((y == 1) & (pred == 1))),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path, default=Path.cwd())
    ap.add_argument("--output-dir", type=Path,
                    default=Path("artifacts/deployment/random_forest"))
    ap.add_argument("--cc", default="gcc")
    args = ap.parse_args()
    root = args.project_root.resolve()
    output = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    model_bin = output / "fall_rf_v1.bin"
    manifest_path = output / "fall_rf_v1.manifest.json"
    report_path = output / "fall_rf_v1.validation.json"
    checkpoint = root / "artifacts/random_forest/rf_baseline.joblib"
    original_threshold_file = root / "artifacts/evaluation/validation_threshold_analysis.json"
    scaler = root / "data/processed/m2_w200_s100/scaler.json"
    this_dir = Path(__file__).resolve().parent
    c_files = [this_dir / "fall_rf_runtime.c", this_dir / "verify_fall_rf_bin.c"]
    if report_path.exists():
        raise FileExistsError(f"Khong ghi de report: {report_path}")
    for f in (model_bin, manifest_path, checkpoint, original_threshold_file, scaler, *c_files,
              this_dir / "fall_rf_runtime.h"):
        if not f.exists():
            raise FileNotFoundError(f"Thieu file: {f}")

    protected = {str(p): sha256_file(p) for p in (checkpoint, original_threshold_file, scaler)}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("model_sha256") != sha256_file(model_bin)
            or manifest.get("model_bytes") != model_bin.stat().st_size
            or manifest.get("locked_threshold") != LOCKED_THRESHOLD
            or manifest.get("model_filename") != model_bin.name
            or manifest.get("format") != "FALLRF-v1"
            or manifest.get("checkpoint_sha256") != sha256_file(checkpoint)):
        raise ValueError("Model, manifest, threshold hoac checkpoint SHA256 khong khop")

    from src.feature_engineering import FEATURE_NAMES, extract_features
    from src.final_binary_pipeline import FinalBinaryPipeline, PipelineConfig
    if list(manifest["feature_names"]) != list(FEATURE_NAMES):
        raise ValueError("Thu tu 34 feature khac source M3")
    if manifest["scaler_json_sha256"] != sha256_file(scaler):
        raise ValueError("Scaler khong khop manifest")

    bundle = joblib.load(checkpoint)  # CHI tu checkpoint do chinh ban tao
    model = bundle["model"]
    if list(bundle["feature_names"]) != list(FEATURE_NAMES):
        raise ValueError("Checkpoint khong khop FEATURE_NAMES")
    validation = FinalBinaryPipeline(PipelineConfig.from_project_root(root)).load_split("validation")
    features = extract_features(validation.X)
    if (features.shape != (EXPECTED_VALIDATION, 34) or features.dtype != np.float32
            or not np.isfinite(features).all() or len(validation.y) != EXPECTED_VALIDATION):
        raise ValueError("Feature Validation sai shape/dtype")

    model.n_jobs = 1  # Chi tren object trong RAM, khong luu checkpoint
    python_scores = model.predict_proba(features)[:, list(model.classes_).index(1)]
    python_labels = (python_scores >= LOCKED_THRESHOLD).astype(np.int8)
    if confusion(validation.y, python_labels) != {"tn": 23630, "fp": 243, "fn": 36, "tp": 691}:
        raise ValueError("Validation sklearn khong khop M3.8; dung lai")

    # %.9g dam bao round-trip moi float32 input qua scanf("%f") tren C.
    payload = "".join(" ".join(format(float(v), ".9g") for v in row) + "\n" for row in features)
    with tempfile.TemporaryDirectory(prefix="fallrf-bin-") as tmp:
        executable = Path(tmp) / "fallrf_host"
        compile_cmd = [args.cc, "-std=c99", "-O2", "-Wall", "-Wextra", "-pedantic",
                       *map(str, c_files), "-lm", "-o", str(executable)]
        compilation = subprocess.run(compile_cmd, capture_output=True, text=True, timeout=300)
        if compilation.returncode:
            raise RuntimeError(f"GCC FAIL:\n{compilation.stderr}")
        if compilation.stderr.strip():
            print("Compiler warnings:\n", compilation.stderr)
        result = subprocess.run([str(executable), str(model_bin)], input=payload,
                                capture_output=True, text=True, timeout=300)
        if result.returncode:
            raise RuntimeError(f"C reader FAIL:\n{result.stderr[-3000:]}")

    lines = result.stdout.splitlines()
    if len(lines) != EXPECTED_VALIDATION:
        raise ValueError(f"C tra {len(lines)} dong; can {EXPECTED_VALIDATION}")
    arr = np.array([[float(v) for v in line.split(",")] for line in lines], dtype=np.float64)
    c_scores, c_labels = arr[:, 0], arr[:, 1].astype(np.int8)
    if not np.isfinite(c_scores).all() or not np.all((c_scores >= 0.0) & (c_scores <= 1.0)):
        raise ValueError("C score invalid")
    if not np.array_equal(c_labels, (c_scores >= LOCKED_THRESHOLD).astype(np.int8)):
        raise ValueError("C nhan khong dung threshold")
    errors = np.abs(python_scores - c_scores)
    different = np.flatnonzero(python_labels != c_labels)
    near_mask = np.abs(python_scores - LOCKED_THRESHOLD) <= 0.01
    special = [3123, 12151]
    report = {
        "scope": "M4 bin: Validation only; no Test, no fitting",
        "model_sha256": manifest["model_sha256"],
        "window_count": EXPECTED_VALIDATION,
        "mean_absolute_score_error": float(errors.mean()),
        "max_absolute_score_error": float(errors.max()),
        "label_mismatches": len(different),
        "matching_labels": int(EXPECTED_VALIDATION - len(different)),
        "sklearn_confusion": confusion(validation.y, python_labels),
        "bin_confusion": confusion(validation.y, c_labels),
        "windows_within_0_01_of_threshold": int(near_mask.sum()),
        "mismatches_within_0_01_of_threshold": int((python_labels[near_mask] != c_labels[near_mask]).sum()),
        "old_M4_1_failures": [{"window_index": i, "python_score": float(python_scores[i]),
                               "bin_score": float(c_scores[i]), "same_label": bool(python_labels[i] == c_labels[i])}
                              for i in special],
        "first_mismatch_indices": different[:20].tolist(),
        "pass_on_validation": bool(len(different) == 0 and errors.max() <= 1e-12),
        "note": "PASS tren Validation khong bao dam 100% moi dau vao hoac tren ESP32.",
    }
    if protected != {str(p): sha256_file(p) for p in (checkpoint, original_threshold_file, scaler)}:
        raise ValueError("File M3 da bi thay doi!")
    with report_path.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("Saved:", report_path)
    if not report["pass_on_validation"]:
        raise SystemExit("PARTIAL/FAIL: chua duoc chuyen model len server")


if __name__ == "__main__":
    main()
