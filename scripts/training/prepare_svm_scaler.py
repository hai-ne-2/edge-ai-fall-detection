"""Fit scaler 34 đặc trưng trên Train và kiểm tra transform Validation.

Script không load Test, không huấn luyện SVM và không lưu feature matrix.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import resource
from time import perf_counter

import joblib
import numpy as np
import sklearn
from sklearn.preprocessing import StandardScaler

from src.feature_engineering import FEATURE_NAMES, extract_features
from src.final_binary_pipeline import FinalBinaryPipeline, PipelineConfig


def _require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise ValueError(message)


def _peak_memory_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def prepare_scaler(project_root: Path, output_path: Path) -> dict[str, object]:
    """Fit StandardScaler chỉ trên Train, lưu và kiểm tra reload."""

    if output_path.exists():
        raise FileExistsError(f"Không ghi đè scaler đã tồn tại: {output_path}")

    total_start = perf_counter()
    pipeline = FinalBinaryPipeline(PipelineConfig.from_project_root(project_root))

    train_dataset = pipeline.load_split("train")
    _require(train_dataset.loss_mask.all(), "Train phải giữ toàn bộ window")
    train_subjects = set(train_dataset.metadata["subject_id"])
    y_train_before = train_dataset.y.copy()

    train_feature_start = perf_counter()
    X_train = extract_features(train_dataset.X)
    train_feature_seconds = perf_counter() - train_feature_start
    _require(len(X_train) == len(y_train_before), "Train features lệch số nhãn")
    _require(np.array_equal(train_dataset.y, y_train_before), "Nhãn Train bị thay đổi")
    del train_dataset
    gc.collect()

    scaler = StandardScaler()
    fit_transform_start = perf_counter()
    X_train_scaled = scaler.fit_transform(X_train)
    fit_transform_seconds = perf_counter() - fit_transform_start
    _require(
        int(scaler.n_samples_seen_) == len(X_train),
        "Scaler không được fit trên đúng toàn bộ Train",
    )
    _require(
        scaler.n_features_in_ == len(FEATURE_NAMES),
        "Scaler không có đúng 34 đặc trưng",
    )
    _require(X_train_scaled.shape == X_train.shape, "Shape Train đổi sau scaling")
    _require(np.isfinite(X_train_scaled).all(), "Train scaled chứa NaN hoặc Inf")
    _require(
        np.allclose(scaler.inverse_transform(X_train_scaled), X_train, atol=1e-5),
        "Inverse transform Train không khớp; có thể sai thứ tự window",
    )

    validation_dataset = pipeline.load_split("validation")
    _require(validation_dataset.loss_mask.all(), "Validation phải giữ toàn bộ window")
    validation_subjects = set(validation_dataset.metadata["subject_id"])
    _require(
        not (train_subjects & validation_subjects),
        "Subject leakage giữa Train và Validation",
    )
    y_validation_before = validation_dataset.y.copy()

    validation_feature_start = perf_counter()
    X_validation = extract_features(validation_dataset.X)
    validation_feature_seconds = perf_counter() - validation_feature_start
    _require(
        len(X_validation) == len(y_validation_before),
        "Validation features lệch số nhãn",
    )
    _require(
        np.array_equal(validation_dataset.y, y_validation_before),
        "Nhãn Validation bị thay đổi",
    )
    del validation_dataset
    gc.collect()

    validation_transform_start = perf_counter()
    X_validation_scaled = scaler.transform(X_validation)
    validation_transform_seconds = perf_counter() - validation_transform_start
    _require(
        X_validation_scaled.shape == X_validation.shape,
        "Shape Validation đổi sau scaling",
    )
    _require(
        np.isfinite(X_validation_scaled).all(),
        "Validation scaled chứa NaN hoặc Inf",
    )
    _require(
        np.allclose(
            scaler.inverse_transform(X_validation_scaled),
            X_validation,
            atol=1e-5,
        ),
        "Inverse transform Validation không khớp; có thể sai thứ tự window",
    )

    bundle = {
        "scaler": scaler,
        "feature_names": list(FEATURE_NAMES),
        "fit_split": "train",
        "train_windows": int(len(X_train)),
        "validation_windows": int(len(X_validation)),
        "feature_count": len(FEATURE_NAMES),
        "scikit_learn_version": sklearn.__version__,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path, compress=3)

    loaded_bundle = joblib.load(output_path)
    _require(loaded_bundle["fit_split"] == "train", "Scaler reload sai fit split")
    _require(
        loaded_bundle["feature_names"] == list(FEATURE_NAMES),
        "Scaler reload sai thứ tự feature",
    )
    loaded_scaler = loaded_bundle["scaler"]
    _require(
        int(loaded_scaler.n_samples_seen_) == len(X_train),
        "Scaler reload sai số mẫu fit",
    )
    _require(
        np.array_equal(loaded_scaler.mean_, scaler.mean_)
        and np.array_equal(loaded_scaler.scale_, scaler.scale_),
        "Scaler reload thay đổi tham số",
    )
    _require(
        np.array_equal(loaded_scaler.transform(X_train), X_train_scaled),
        "Scaler reload cho Train không nhất quán",
    )
    _require(
        np.array_equal(
            loaded_scaler.transform(X_validation), X_validation_scaled
        ),
        "Scaler reload cho Validation không nhất quán",
    )

    train_scaled_mean = X_train_scaled.mean(axis=0, dtype=np.float64)
    train_scaled_std = X_train_scaled.std(axis=0, dtype=np.float64, ddof=0)
    result = {
        "artifact_path": str(output_path),
        "artifact_size_bytes": output_path.stat().st_size,
        "feature_count": len(FEATURE_NAMES),
        "train_shape_before": list(X_train.shape),
        "train_shape_after": list(X_train_scaled.shape),
        "validation_shape_before": list(X_validation.shape),
        "validation_shape_after": list(X_validation_scaled.shape),
        "input_dtype": str(X_train.dtype),
        "scaled_dtype": str(X_train_scaled.dtype),
        "train_matrix_mib": X_train.nbytes / (1024**2),
        "validation_matrix_mib": X_validation.nbytes / (1024**2),
        "scaler_fit_samples": int(scaler.n_samples_seen_),
        "zero_variance_features": int(np.sum(scaler.var_ == 0)),
        "max_abs_train_scaled_mean": float(np.max(np.abs(train_scaled_mean))),
        "min_train_scaled_std": float(np.min(train_scaled_std)),
        "max_train_scaled_std": float(np.max(train_scaled_std)),
        "train_feature_seconds": train_feature_seconds,
        "fit_transform_seconds": fit_transform_seconds,
        "validation_feature_seconds": validation_feature_seconds,
        "validation_transform_seconds": validation_transform_seconds,
        "total_seconds": perf_counter() - total_start,
        "peak_rss_mib": _peak_memory_mib(),
        "reload_consistency": True,
        "subject_leakage": False,
        "labels_unchanged": True,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("artifacts/svm/feature_scaler.joblib"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    output_path = args.output_path
    if not output_path.is_absolute():
        output_path = project_root / output_path
    prepare_scaler(project_root, output_path.resolve())


if __name__ == "__main__":
    main()
