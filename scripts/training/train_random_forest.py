"""Huấn luyện một Random Forest baseline bằng Train và đánh giá Validation.

Script không đọc Test, không thay đổi M2/M2.6 và không tối ưu threshold hoặc
siêu tham số. Model bundle lưu cả thứ tự 34 đặc trưng để dùng lại an toàn.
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.feature_engineering import FEATURE_NAMES, extract_features
from src.final_binary_pipeline import FinalBinaryPipeline, PipelineConfig


MODEL_CONFIG = {
    "n_estimators": 150,
    "max_depth": 16,
    "min_samples_leaf": 3,
    "class_weight": "balanced",
    "random_state": 42,
    "n_jobs": 2,
}
DECISION_THRESHOLD = 0.5


def _require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise ValueError(message)


def _peak_memory_mib() -> float:
    """Trả về peak RSS của process chính trên Linux, tính theo MiB."""

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def train_and_evaluate(project_root: Path, output_path: Path) -> dict[str, object]:
    """Train RF một lần, đánh giá Validation và lưu model bundle."""

    if output_path.exists():
        raise FileExistsError(f"Không ghi đè model đã tồn tại: {output_path}")

    total_start = perf_counter()
    pipeline = FinalBinaryPipeline(PipelineConfig.from_project_root(project_root))

    train_dataset = pipeline.load_split("train")
    _require(train_dataset.loss_mask.all(), "Train phải dùng toàn bộ window")
    train_subjects = set(train_dataset.metadata["subject_id"])
    y_train = train_dataset.y.copy()

    train_feature_start = perf_counter()
    X_train = extract_features(train_dataset.X)
    train_feature_seconds = perf_counter() - train_feature_start
    _require(X_train.shape == (len(y_train), len(FEATURE_NAMES)), "Sai shape Train features")
    _require(np.isfinite(X_train).all(), "Train features chứa NaN hoặc Inf")
    del train_dataset
    gc.collect()

    model = RandomForestClassifier(**MODEL_CONFIG)
    fit_start = perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = perf_counter() - fit_start
    _require(np.array_equal(model.classes_, np.array([0, 1])), "Model classes phải là [0, 1]")
    del X_train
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
    validation_feature_seconds = perf_counter() - validation_feature_start
    _require(
        X_validation.shape == (len(y_validation), len(FEATURE_NAMES)),
        "Sai shape Validation features",
    )
    _require(np.isfinite(X_validation).all(), "Validation features chứa NaN hoặc Inf")
    del validation_dataset
    gc.collect()

    prediction_start = perf_counter()
    positive_class_index = int(np.flatnonzero(model.classes_ == 1)[0])
    fall_probability = model.predict_proba(X_validation)[:, positive_class_index]
    y_predicted = (fall_probability >= DECISION_THRESHOLD).astype(np.int8)
    prediction_seconds = perf_counter() - prediction_start

    tn, fp, fn, tp = confusion_matrix(
        y_validation, y_predicted, labels=[0, 1]
    ).ravel()
    actual_falls = int((y_validation == 1).sum())
    actual_not_falls = int((y_validation == 0).sum())

    metrics = {
        "threshold": DECISION_THRESHOLD,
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
        "pr_auc_average_precision": float(
            average_precision_score(y_validation, fall_probability)
        ),
        "actual_fall_windows": actual_falls,
        "detected_fall_windows": int(tp),
        "detected_fall_rate": float(tp / actual_falls),
        "actual_not_fall_windows": actual_not_falls,
        "false_alarm_windows": int(fp),
        "false_alarm_rate": float(fp / actual_not_falls),
    }

    model_bundle = {
        "model": model,
        "feature_names": list(FEATURE_NAMES),
        "model_config": dict(MODEL_CONFIG),
        "decision_threshold": DECISION_THRESHOLD,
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
        "Feature names trong model bundle sai thứ tự",
    )
    loaded_model = loaded_bundle["model"]
    reloaded_probability = loaded_model.predict_proba(X_validation)[
        :, positive_class_index
    ]
    reloaded_prediction = (
        reloaded_probability >= loaded_bundle["decision_threshold"]
    ).astype(np.int8)
    _require(
        np.array_equal(y_predicted, reloaded_prediction),
        "Model reload cho nhãn dự đoán không nhất quán",
    )
    _require(
        np.allclose(
            fall_probability,
            reloaded_probability,
            rtol=1e-12,
            atol=1e-12,
        ),
        "Model reload cho xác suất không nhất quán trong tolerance 1e-12",
    )

    result = {
        "artifact_path": str(output_path),
        "artifact_size_bytes": output_path.stat().st_size,
        "model_config": MODEL_CONFIG,
        "feature_count": len(FEATURE_NAMES),
        "train_feature_shape": [len(y_train), len(FEATURE_NAMES)],
        "validation_feature_shape": [len(y_validation), len(FEATURE_NAMES)],
        "train_feature_seconds": train_feature_seconds,
        "validation_feature_seconds": validation_feature_seconds,
        "fit_seconds": fit_seconds,
        "prediction_seconds": prediction_seconds,
        "total_seconds": perf_counter() - total_start,
        "peak_rss_mib": _peak_memory_mib(),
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
        "--output-path",
        type=Path,
        default=Path("artifacts/random_forest/rf_baseline.joblib"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    output_path = args.output_path
    if not output_path.is_absolute():
        output_path = project_root / output_path
    train_and_evaluate(project_root, output_path.resolve())


if __name__ == "__main__":
    main()
