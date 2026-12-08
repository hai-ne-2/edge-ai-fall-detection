"""Huấn luyện Linear SVM baseline bằng Train và đánh giá Validation.

Script chỉ transform bằng scaler đã fit trước đó, không load Test và không tối
ưu siêu tham số hoặc decision threshold.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import resource
from time import perf_counter
import warnings

import joblib
import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import LinearSVC

from src.feature_engineering import FEATURE_NAMES, extract_features
from src.final_binary_pipeline import FinalBinaryPipeline, PipelineConfig


MODEL_CONFIG = {
    "C": 1.0,
    "class_weight": "balanced",
    "dual": False,
    "max_iter": 10000,
    "random_state": 42,
}
DECISION_THRESHOLD = 0.0


def _require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise ValueError(message)


def _peak_memory_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def train_and_evaluate(
    project_root: Path,
    scaler_path: Path,
    output_path: Path,
) -> dict[str, object]:
    """Train LinearSVC một lần và lưu bundle model/scaler."""

    if output_path.exists():
        raise FileExistsError(f"Không ghi đè model đã tồn tại: {output_path}")
    if not scaler_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy feature scaler: {scaler_path}")

    total_start = perf_counter()
    scaler_bundle = joblib.load(scaler_path)
    _require(scaler_bundle.get("fit_split") == "train", "Scaler phải fit trên Train")
    _require(
        scaler_bundle.get("feature_names") == list(FEATURE_NAMES),
        "Scaler có sai thứ tự 34 đặc trưng",
    )
    scaler = scaler_bundle["scaler"]
    _require(
        int(scaler.n_samples_seen_) == 104401,
        "Scaler phải được fit trên đúng 104.401 Train window",
    )
    _require(scaler.n_features_in_ == 34, "Scaler phải có đúng 34 đặc trưng")

    pipeline = FinalBinaryPipeline(PipelineConfig.from_project_root(project_root))

    train_dataset = pipeline.load_split("train")
    _require(train_dataset.loss_mask.all(), "Train phải dùng toàn bộ window")
    train_subjects = set(train_dataset.metadata["subject_id"])
    y_train = train_dataset.y.copy()

    train_feature_start = perf_counter()
    X_train = extract_features(train_dataset.X)
    X_train_scaled = scaler.transform(X_train)
    train_feature_seconds = perf_counter() - train_feature_start
    _require(
        X_train_scaled.shape == (len(y_train), len(FEATURE_NAMES)),
        "Sai shape Train scaled features",
    )
    _require(np.isfinite(X_train_scaled).all(), "Train scaled chứa NaN hoặc Inf")
    _require(np.array_equal(train_dataset.y, y_train), "Nhãn Train bị thay đổi")
    del train_dataset, X_train
    gc.collect()

    model = LinearSVC(**MODEL_CONFIG)
    fit_start = perf_counter()
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        model.fit(X_train_scaled, y_train)
    fit_seconds = perf_counter() - fit_start
    convergence_messages = [
        str(item.message)
        for item in caught_warnings
        if issubclass(item.category, ConvergenceWarning)
    ]
    other_warning_messages = [
        str(item.message)
        for item in caught_warnings
        if not issubclass(item.category, ConvergenceWarning)
    ]
    _require(np.array_equal(model.classes_, np.array([0, 1])), "Model classes phải là [0, 1]")
    del X_train_scaled
    gc.collect()

    validation_dataset = pipeline.load_split("validation")
    _require(validation_dataset.loss_mask.all(), "Validation phải giữ toàn bộ window")
    validation_subjects = set(validation_dataset.metadata["subject_id"])
    _require(
        not (train_subjects & validation_subjects),
        "Subject leakage giữa Train và Validation",
    )
    y_validation = validation_dataset.y.copy()

    validation_feature_start = perf_counter()
    X_validation = extract_features(validation_dataset.X)
    X_validation_scaled = scaler.transform(X_validation)
    validation_feature_seconds = perf_counter() - validation_feature_start
    _require(
        X_validation_scaled.shape == (len(y_validation), len(FEATURE_NAMES)),
        "Sai shape Validation scaled features",
    )
    _require(
        np.isfinite(X_validation_scaled).all(),
        "Validation scaled chứa NaN hoặc Inf",
    )
    _require(
        np.array_equal(validation_dataset.y, y_validation),
        "Nhãn Validation bị thay đổi",
    )
    del validation_dataset, X_validation
    gc.collect()

    prediction_start = perf_counter()
    decision_scores = model.decision_function(X_validation_scaled)
    y_predicted = (decision_scores >= DECISION_THRESHOLD).astype(np.int8)
    prediction_seconds = perf_counter() - prediction_start
    _require(
        np.array_equal(y_predicted, model.predict(X_validation_scaled)),
        "Quy tắc score >= 0 không khớp model.predict()",
    )

    tn, fp, fn, tp = confusion_matrix(
        y_validation, y_predicted, labels=[0, 1]
    ).ravel()
    actual_falls = int((y_validation == 1).sum())
    actual_not_falls = int((y_validation == 0).sum())
    metrics = {
        "decision_threshold": DECISION_THRESHOLD,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision_fall": float(
            precision_score(y_validation, y_predicted, pos_label=1, zero_division=0)
        ),
        "recall_fall": float(
            recall_score(y_validation, y_predicted, pos_label=1, zero_division=0)
        ),
        "f1_fall": float(
            f1_score(y_validation, y_predicted, pos_label=1, zero_division=0)
        ),
        "accuracy": float(accuracy_score(y_validation, y_predicted)),
        "average_precision": float(
            average_precision_score(y_validation, decision_scores)
        ),
        "false_positive_rate": float(fp / actual_not_falls),
        "actual_fall_windows": actual_falls,
        "detected_fall_windows": int(tp),
        "missed_fall_windows": int(fn),
        "actual_not_fall_windows": actual_not_falls,
    }

    model_bundle = {
        "model": model,
        "scaler": scaler,
        "feature_names": list(FEATURE_NAMES),
        "model_config": dict(MODEL_CONFIG),
        "decision_threshold": DECISION_THRESHOLD,
        "score_type": "LinearSVC decision_function; not probability",
        "label_mapping": {"NOT_FALL": 0, "FALL": 1},
        "train_windows": int(len(y_train)),
        "validation_windows": int(len(y_validation)),
        "validation_metrics": metrics,
        "scikit_learn_version": sklearn.__version__,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle, output_path, compress=3)

    loaded_bundle = joblib.load(output_path)
    _require(
        loaded_bundle["feature_names"] == list(FEATURE_NAMES),
        "Model bundle sai thứ tự feature",
    )
    loaded_scaler = loaded_bundle["scaler"]
    _require(
        np.array_equal(loaded_scaler.mean_, scaler.mean_)
        and np.array_equal(loaded_scaler.scale_, scaler.scale_),
        "Scaler trong model bundle không nhất quán",
    )
    reloaded_scores = loaded_bundle["model"].decision_function(
        X_validation_scaled
    )
    reloaded_predictions = (
        reloaded_scores >= loaded_bundle["decision_threshold"]
    ).astype(np.int8)
    _require(
        np.array_equal(decision_scores, reloaded_scores),
        "Decision scores thay đổi sau reload",
    )
    _require(
        np.array_equal(y_predicted, reloaded_predictions),
        "Predicted labels thay đổi sau reload",
    )

    n_iter = int(np.max(np.atleast_1d(model.n_iter_)))
    result = {
        "artifact_path": str(output_path),
        "artifact_size_bytes": output_path.stat().st_size,
        "model_config": MODEL_CONFIG,
        "feature_count": len(FEATURE_NAMES),
        "train_shape": [len(y_train), len(FEATURE_NAMES)],
        "validation_shape": [len(y_validation), len(FEATURE_NAMES)],
        "train_feature_and_scale_seconds": train_feature_seconds,
        "fit_seconds": fit_seconds,
        "validation_feature_and_scale_seconds": validation_feature_seconds,
        "prediction_seconds": prediction_seconds,
        "total_seconds": perf_counter() - total_start,
        "peak_rss_mib": _peak_memory_mib(),
        "n_iter": n_iter,
        "converged_without_warning": not convergence_messages,
        "convergence_warnings": convergence_messages,
        "other_warnings": other_warning_messages,
        "reload_consistency": True,
        "metrics": metrics,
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
        "--scaler-path",
        type=Path,
        default=Path("artifacts/svm/feature_scaler.joblib"),
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("artifacts/svm/linear_svm_baseline.joblib"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    scaler_path = args.scaler_path
    output_path = args.output_path
    if not scaler_path.is_absolute():
        scaler_path = project_root / scaler_path
    if not output_path.is_absolute():
        output_path = project_root / output_path
    train_and_evaluate(
        project_root,
        scaler_path.resolve(),
        output_path.resolve(),
    )


if __name__ == "__main__":
    main()
