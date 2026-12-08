"""Huấn luyện một RBF SVM local trên toàn bộ Train và đánh giá Validation.

Script chỉ dùng Train/Validation của M2.6, scaler feature đã fit trên Train và
không đọc Test. Khi chạy chính thức, nên bọc lệnh bằng ``timeout 30m``.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import resource
import threading
from time import perf_counter

import joblib
import numpy as np
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.svm import SVC

from src.feature_engineering import FEATURE_NAMES, extract_features
from src.final_binary_pipeline import FinalBinaryPipeline, PipelineConfig


MODEL_CONFIG = {
    "kernel": "rbf",
    "C": 1.0,
    "gamma": "scale",
    "class_weight": "balanced",
    "cache_size": 512,
    "probability": False,
}
DECISION_THRESHOLD = 0.0
EXPECTED_WINDOWS = {"train": 104401, "validation": 24600}
PROCESS_MEMORY_LIMIT_BYTES = 12 * 1024**3
MIN_AVAILABLE_BEFORE_FIT_BYTES = 2 * 1024**3


def _require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise ValueError(message)


def _read_kib_from_proc(path: Path, key: str) -> int:
    """Đọc một giá trị kB từ /proc trên Linux."""

    for line in path.read_text().splitlines():
        if line.startswith(f"{key}:"):
            return int(line.split()[1])
    raise RuntimeError(f"Không tìm thấy {key} trong {path}")


def _available_memory_bytes() -> int:
    return _read_kib_from_proc(Path("/proc/meminfo"), "MemAvailable") * 1024


def _current_rss_bytes() -> int:
    return _read_kib_from_proc(Path("/proc/self/status"), "VmRSS") * 1024


def _peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _apply_process_memory_limit() -> None:
    """Giới hạn address space để process không vượt quá 12 GiB."""

    current_soft, current_hard = resource.getrlimit(resource.RLIMIT_AS)
    hard_limit = (
        PROCESS_MEMORY_LIMIT_BYTES
        if current_hard == resource.RLIM_INFINITY
        else min(current_hard, PROCESS_MEMORY_LIMIT_BYTES)
    )
    soft_limit = min(PROCESS_MEMORY_LIMIT_BYTES, hard_limit)
    resource.setrlimit(resource.RLIMIT_AS, (soft_limit, hard_limit))
    applied_soft, _ = resource.getrlimit(resource.RLIMIT_AS)
    _require(
        applied_soft <= PROCESS_MEMORY_LIMIT_BYTES,
        "Không áp dụng được giới hạn process 12 GiB",
    )


def _validate_scaler_bundle(bundle: dict[str, object]) -> object:
    _require(bundle.get("fit_split") == "train", "Scaler phải fit trên Train")
    _require(
        bundle.get("feature_names") == list(FEATURE_NAMES),
        "Scaler có sai tên hoặc thứ tự 34 feature",
    )
    _require(bundle.get("feature_count") == 34, "Scaler phải có 34 feature")
    _require(
        bundle.get("train_windows") == EXPECTED_WINDOWS["train"],
        "Provenance scaler phải có đúng 104.401 Train window",
    )
    scaler = bundle.get("scaler")
    _require(scaler is not None, "Scaler bundle thiếu object scaler")
    _require(
        int(scaler.n_samples_seen_) == EXPECTED_WINDOWS["train"],
        "Scaler không được fit trên đúng toàn bộ Train",
    )
    _require(scaler.n_features_in_ == 34, "Scaler phải nhận đúng 34 feature")
    return scaler


def _start_memory_monitor() -> tuple[threading.Event, threading.Thread, dict[str, int]]:
    """Lấy mẫu RSS và RAM khả dụng mỗi 0,5 giây trong cùng process."""

    stop_event = threading.Event()
    samples = {
        "peak_rss_bytes": _current_rss_bytes(),
        "minimum_available_bytes": _available_memory_bytes(),
    }

    def monitor() -> None:
        while not stop_event.wait(0.5):
            samples["peak_rss_bytes"] = max(
                samples["peak_rss_bytes"], _current_rss_bytes()
            )
            samples["minimum_available_bytes"] = min(
                samples["minimum_available_bytes"], _available_memory_bytes()
            )

    thread = threading.Thread(target=monitor, name="memory-monitor", daemon=True)
    thread.start()
    return stop_event, thread, samples


def train_and_evaluate(
    project_root: Path,
    scaler_path: Path,
    output_path: Path,
) -> dict[str, object]:
    """Train SVC đúng một lần và lưu bundle sau khi reload consistency PASS."""

    if output_path.exists():
        raise FileExistsError(f"Không ghi đè model đã tồn tại: {output_path}")
    if not scaler_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy feature scaler: {scaler_path}")

    _apply_process_memory_limit()
    total_start = perf_counter()
    stop_monitor, monitor_thread, memory_samples = _start_memory_monitor()
    try:
        scaler_bundle = joblib.load(scaler_path)
        scaler = _validate_scaler_bundle(scaler_bundle)
        pipeline = FinalBinaryPipeline(PipelineConfig.from_project_root(project_root))

        train_dataset = pipeline.load_split("train")
        _require(
            len(train_dataset.X) == EXPECTED_WINDOWS["train"],
            "Train không có đúng 104.401 window",
        )
        _require(train_dataset.loss_mask.all(), "Train phải dùng toàn bộ window")
        train_subjects = set(train_dataset.metadata["subject_id"])
        y_train = train_dataset.y.copy()

        train_feature_start = perf_counter()
        X_train_features = extract_features(train_dataset.X)
        X_train_scaled = scaler.transform(X_train_features).astype(
            np.float32, copy=False
        )
        train_feature_seconds = perf_counter() - train_feature_start
        _require(
            X_train_scaled.shape == (EXPECTED_WINDOWS["train"], 34),
            f"Sai shape Train scaled: {X_train_scaled.shape}",
        )
        _require(np.isfinite(X_train_scaled).all(), "Train scaled chứa NaN/Inf")
        _require(
            np.array_equal(train_dataset.y, y_train),
            "Nhãn hoặc thứ tự Train bị thay đổi",
        )
        _require(
            np.array_equal(np.unique(y_train), np.array([0, 1], dtype=np.int8)),
            "Train phải chứa đúng nhãn 0 và 1",
        )
        del train_dataset, X_train_features
        gc.collect()

        available_before_fit = _available_memory_bytes()
        _require(
            available_before_fit >= MIN_AVAILABLE_BEFORE_FIT_BYTES,
            "RAM khả dụng trước fit thấp hơn 2 GiB; dừng để tránh OOM/swap",
        )

        model = SVC(**MODEL_CONFIG)
        fit_start = perf_counter()
        model.fit(X_train_scaled, y_train)
        fit_seconds = perf_counter() - fit_start
        _require(
            np.array_equal(model.classes_, np.array([0, 1])),
            "Model classes phải theo thứ tự [0, 1]",
        )
        support_vectors = int(model.support_vectors_.shape[0])
        support_by_class = [int(value) for value in model.n_support_]
        del X_train_scaled, y_train
        gc.collect()

        validation_dataset = pipeline.load_split("validation")
        _require(
            len(validation_dataset.X) == EXPECTED_WINDOWS["validation"],
            "Validation không có đúng 24.600 window",
        )
        _require(
            validation_dataset.loss_mask.all(),
            "Validation phải giữ toàn bộ window",
        )
        validation_subjects = set(validation_dataset.metadata["subject_id"])
        _require(
            not (train_subjects & validation_subjects),
            "Subject leakage giữa Train và Validation",
        )
        y_validation = validation_dataset.y.copy()

        validation_feature_start = perf_counter()
        X_validation_features = extract_features(validation_dataset.X)
        X_validation_scaled = scaler.transform(X_validation_features).astype(
            np.float32, copy=False
        )
        validation_feature_seconds = perf_counter() - validation_feature_start
        _require(
            X_validation_scaled.shape == (EXPECTED_WINDOWS["validation"], 34),
            f"Sai shape Validation scaled: {X_validation_scaled.shape}",
        )
        _require(
            np.isfinite(X_validation_scaled).all(),
            "Validation scaled chứa NaN/Inf",
        )
        _require(
            np.array_equal(validation_dataset.y, y_validation),
            "Nhãn hoặc thứ tự Validation bị thay đổi",
        )
        del validation_dataset, X_validation_features
        gc.collect()

        prediction_start = perf_counter()
        decision_scores = model.decision_function(X_validation_scaled)
        y_predicted = (decision_scores >= DECISION_THRESHOLD).astype(np.int8)
        prediction_seconds = perf_counter() - prediction_start
        _require(
            np.array_equal(y_predicted, model.predict(X_validation_scaled)),
            "Quy tắc decision score >= 0 không khớp model.predict()",
        )

        tn, fp, fn, tp = confusion_matrix(
            y_validation, y_predicted, labels=[0, 1]
        ).ravel()
        metrics = {
            "decision_threshold": DECISION_THRESHOLD,
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "precision_fall": float(
                precision_score(y_validation, y_predicted, zero_division=0)
            ),
            "recall_fall": float(
                recall_score(y_validation, y_predicted, zero_division=0)
            ),
            "f1_fall": float(f1_score(y_validation, y_predicted, zero_division=0)),
            "accuracy": float(accuracy_score(y_validation, y_predicted)),
            "average_precision": float(
                average_precision_score(y_validation, decision_scores)
            ),
            "false_positive_rate": float(fp / (tn + fp)),
            "actual_fall_windows": int(np.count_nonzero(y_validation == 1)),
            "actual_not_fall_windows": int(np.count_nonzero(y_validation == 0)),
            "detected_fall_windows": int(tp),
            "missed_fall_windows": int(fn),
        }

        model_bundle = {
            "model": model,
            "scaler": scaler,
            "feature_names": list(FEATURE_NAMES),
            "model_config": dict(MODEL_CONFIG),
            "decision_threshold": DECISION_THRESHOLD,
            "score_type": "SVC decision_function; not probability",
            "label_mapping": {"NOT_FALL": 0, "FALL": 1},
            "train_windows": EXPECTED_WINDOWS["train"],
            "validation_windows": EXPECTED_WINDOWS["validation"],
            "validation_metrics": metrics,
            "scikit_learn_version": sklearn.__version__,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model_bundle, output_path, compress=3)

        loaded_bundle = joblib.load(output_path)
        _require(
            loaded_bundle["feature_names"] == list(FEATURE_NAMES),
            "Model reload sai thứ tự feature",
        )
        loaded_scaler = loaded_bundle["scaler"]
        _require(
            np.array_equal(loaded_scaler.mean_, scaler.mean_)
            and np.array_equal(loaded_scaler.scale_, scaler.scale_),
            "Scaler thay đổi sau reload",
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

        stop_monitor.set()
        monitor_thread.join(timeout=2.0)
        result = {
            "artifact_path": str(output_path),
            "artifact_size_bytes": output_path.stat().st_size,
            "model_config": MODEL_CONFIG,
            "feature_count": len(FEATURE_NAMES),
            "train_shape": [EXPECTED_WINDOWS["train"], 34],
            "validation_shape": [EXPECTED_WINDOWS["validation"], 34],
            "train_feature_and_scale_seconds": train_feature_seconds,
            "fit_seconds": fit_seconds,
            "validation_feature_and_scale_seconds": validation_feature_seconds,
            "prediction_seconds": prediction_seconds,
            "total_seconds": perf_counter() - total_start,
            "support_vectors": support_vectors,
            "support_vectors_by_class": support_by_class,
            "process_memory_limit_gib": PROCESS_MEMORY_LIMIT_BYTES / 1024**3,
            "available_before_fit_gib": available_before_fit / 1024**3,
            "sampled_peak_rss_mib": memory_samples["peak_rss_bytes"] / 1024**2,
            "ru_maxrss_mib": _peak_rss_mib(),
            "minimum_system_available_gib": (
                memory_samples["minimum_available_bytes"] / 1024**3
            ),
            "subject_leakage": False,
            "all_train_windows_used": True,
            "test_loaded": False,
            "reload_consistency": True,
            "metrics": metrics,
        }
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        return result
    finally:
        stop_monitor.set()
        monitor_thread.join(timeout=2.0)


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
        default=Path("artifacts/svm/rbf_svm_local_full.joblib"),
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
    train_and_evaluate(project_root, scaler_path.resolve(), output_path.resolve())


if __name__ == "__main__":
    main()
