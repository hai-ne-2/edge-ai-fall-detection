"""Đánh giá cuối cùng Window/Event-level trên Test bằng cấu hình đã khóa.

Mọi checkpoint, scaler, threshold và quy tắc event được xác minh trước khi
``load_split('test')``. Script không huấn luyện và không lựa chọn threshold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch

from src.evaluation import (
    evaluate_model_events,
    load_scores,
    verify_events_against_annotations,
    verify_window_intervals,
)
from src.feature_engineering import FEATURE_NAMES
from src.final_binary_pipeline import FinalBinaryPipeline, PipelineConfig


EXPECTED_TEST_WINDOWS = 24411
MODEL_NAMES = ("random_forest", "linear_svm", "rbf_svm", "cnn1d")
EVENT_DEFINITION = (
    "Each exact contiguous raw temporal-annotation FALL segment (label 2) "
    "within one record, represented as [start_sample, end_sample)"
)
EVENT_DETECTION_RULE = (
    "An event is detected once if at least one predicted-FALL window in the "
    "same record has positive overlap: window_start < event_end and "
    "window_end > event_start"
)
ALARM_EPISODE_RULE = (
    "Within one record, merge predicted-FALL windows only while intervals "
    "overlap with positive length (next_start < current_end); never merge "
    "across records or subjects"
)
FALSE_ALARM_RULE = (
    "An alarm episode is false only when it overlaps no ground-truth FALL "
    "event in the same record"
)


def _require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise ValueError(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _artifact_paths(project_root: Path) -> dict[str, Path]:
    return {
        "random_forest": project_root / "artifacts/random_forest/rf_baseline.joblib",
        "linear_svm": project_root / "artifacts/svm/linear_svm_baseline.joblib",
        "rbf_svm": project_root / "artifacts/svm/rbf_svm_local_full.joblib",
        "cnn1d": project_root / "artifacts/cnn1d/cnn1d_best.pth",
        "feature_scaler": project_root / "artifacts/svm/feature_scaler.joblib",
        "validation_thresholds": (
            project_root / "artifacts/evaluation/validation_threshold_analysis.json"
        ),
        "validation_events": (
            project_root / "artifacts/evaluation/validation_event_analysis.json"
        ),
    }


def _preflight_locked_protocol(
    project_root: Path,
) -> tuple[
    PipelineConfig,
    dict[str, object],
    dict[str, object],
    dict[str, float],
    dict[str, str],
]:
    """Xác minh toàn bộ lock từ Train/Validation trước khi đọc Test."""

    paths = _artifact_paths(project_root)
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Thiếu locked artifact {name}: {path}")
    hashes = {name: _sha256(path) for name, path in paths.items()}

    threshold_analysis = json.loads(
        paths["validation_thresholds"].read_text(encoding="utf-8")
    )
    validation_events = json.loads(
        paths["validation_events"].read_text(encoding="utf-8")
    )
    _require(
        threshold_analysis["analysis_scope"]
        == "Validation only; no Test; no model training",
        "Threshold artifact không còn đúng phạm vi Validation-only",
    )
    _require(
        validation_events["analysis_scope"]
        == "Validation event-level only; no Test; no training",
        "Event artifact không còn đúng phạm vi Validation-only",
    )
    _require(
        validation_events["event_definition"] == EVENT_DEFINITION
        and validation_events["event_detection_rule"] == EVENT_DETECTION_RULE
        and validation_events["alarm_episode_rule"] == ALARM_EPISODE_RULE
        and validation_events["false_alarm_rule"] == FALSE_ALARM_RULE,
        "Quy tắc event-level M3.9 không khớp protocol đã khóa",
    )
    _require(
        validation_events["threshold_policy"]
        == "M3.8 recall_at_least_95, full-precision JSON values",
        "M3.9 không dùng đúng threshold policy đã khóa",
    )

    thresholds: dict[str, float] = {}
    for model_name in MODEL_NAMES:
        selected = threshold_analysis["models"][model_name]["recall_at_least_95"]
        threshold = float(selected["threshold"])
        _require(
            float(selected["recall_fall"]) >= 0.95,
            f"{model_name}: selected Validation threshold không đạt Recall >=95%",
        )
        _require(
            threshold == float(validation_events["models"][model_name]["threshold"]),
            f"{model_name}: threshold M3.8 và M3.9 khác nhau",
        )
        thresholds[model_name] = threshold

    for model_name in ("random_forest", "linear_svm", "rbf_svm"):
        bundle = joblib.load(paths[model_name])
        _require(bundle["feature_names"] == list(FEATURE_NAMES), f"{model_name}: sai feature order")
        _require(bundle["train_windows"] == 104401, f"{model_name}: sai Train provenance")
        _require(bundle["validation_windows"] == 24600, f"{model_name}: sai Validation provenance")
        _require(bundle["label_mapping"] == {"NOT_FALL": 0, "FALL": 1}, f"{model_name}: sai label mapping")
        _require(
            np.array_equal(bundle["model"].classes_, np.array([0, 1])),
            f"{model_name}: model classes không phải [0,1]",
        )

    scaler_bundle = joblib.load(paths["feature_scaler"])
    _require(scaler_bundle["fit_split"] == "train", "Feature scaler không fit trên Train")
    _require(int(scaler_bundle["scaler"].n_samples_seen_) == 104401, "Feature scaler sai Train count")
    _require(scaler_bundle["feature_names"] == list(FEATURE_NAMES), "Feature scaler sai order")

    cnn = torch.load(paths["cnn1d"], map_location="cpu", weights_only=False)
    _require(cnn["input_shape"] == [200, 6], "CNN1D sai input shape")
    _require(cnn["label_mapping"] == {"NOT_FALL": 0, "FALL": 1}, "CNN1D sai label mapping")
    _require(cnn["best_epoch"] == 10, "CNN1D best epoch khác checkpoint đã nghiệm thu")

    config = PipelineConfig.from_project_root(project_root)
    return config, threshold_analysis, validation_events, thresholds, hashes


def _window_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    predictions = (scores >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision_fall": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall_fall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1_fall": float(f1_score(y_true, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "false_positive_rate": float(fp / (tn + fp)),
        "detected_fall_windows": int(tp),
        "missed_fall_windows": int(fn),
        "false_alarm_windows": int(fp),
    }


def _comparison_with_validation(
    model_name: str,
    test_window: dict[str, float | int],
    test_event: dict[str, object],
    threshold_analysis: dict[str, object],
    validation_events: dict[str, object],
) -> dict[str, object]:
    validation_window = threshold_analysis["models"][model_name]["recall_at_least_95"]
    validation_event = validation_events["models"][model_name]
    metric_deltas = {
        key: float(test_window[key]) - float(validation_window[key])
        for key in (
            "precision_fall",
            "recall_fall",
            "f1_fall",
            "accuracy",
            "average_precision",
            "false_positive_rate",
        )
    }
    return {
        "validation_window": validation_window,
        "test_minus_validation_window_metric_delta": metric_deltas,
        "validation_event": {
            "fall_events_total": validation_event["fall_events_total"],
            "fall_events_detected": validation_event["fall_events_detected"],
            "fall_events_missed": validation_event["fall_events_missed"],
            "event_recall": validation_event["event_recall"],
            "alarm_episodes_total": validation_event["alarm_episodes_total"],
            "false_alarm_episodes": validation_event["false_alarm_episodes"],
        },
        "test_minus_validation_event_recall": (
            float(test_event["event_recall"]) - float(validation_event["event_recall"])
        ),
        "test_minus_validation_false_alarm_episodes": (
            int(test_event["false_alarm_episodes"])
            - int(validation_event["false_alarm_episodes"])
        ),
    }


def evaluate_final_test(project_root: Path, output_path: Path) -> dict[str, object]:
    """Preflight lock, sau đó chạy đúng một đánh giá Test cuối cùng."""

    if output_path.exists():
        raise FileExistsError(f"Không ghi đè kết quả Test đã tồn tại: {output_path}")
    start = perf_counter()

    # Giao thức khóa phải PASS trước dòng đọc Test bên dưới.
    config, threshold_analysis, validation_events, thresholds, hashes_before = (
        _preflight_locked_protocol(project_root)
    )

    pipeline = FinalBinaryPipeline(config)
    test = pipeline.load_split("test")
    _require(len(test.X) == EXPECTED_TEST_WINDOWS, "Test phải có 24.411 window")
    _require(test.loss_mask.all(), "Test phải đánh giá toàn bộ window")
    _require(np.isfinite(test.X).all(), "Test tensor chứa NaN/Inf")
    y_test = test.y.copy()

    split_config = json.loads((config.m2_dir / "split_subjects.json").read_text())
    splits = split_config["splits"]
    train_subjects = set(splits["train"])
    validation_subjects = set(splits["validation"])
    expected_test_subjects = set(splits["test"])
    actual_test_subjects = set(test.metadata["subject_id"])
    _require(actual_test_subjects == expected_test_subjects, "Test subjects sai frozen split")
    _require(
        not (actual_test_subjects & train_subjects)
        and not (actual_test_subjects & validation_subjects),
        "Subject leakage vào Test",
    )

    all_events = pd.read_csv(config.authoritative_dir / "fall_events.csv.gz")
    events = all_events[all_events["split"] == "test"].copy()
    record_manifest = pd.read_csv(config.m2_dir / "records_manifest.csv.gz")
    record_manifest = record_manifest[record_manifest["split"] == "test"].copy()
    _require(
        set(record_manifest["relative_path"]) == set(test.metadata["record_id"]),
        "Test record manifest và window metadata không khớp",
    )
    verify_window_intervals(test.metadata, record_manifest)
    annotation_verification = verify_events_against_annotations(
        project_root, record_manifest, events
    )

    scores = load_scores(
        project_root,
        config,
        test.X,
        expected_windows=EXPECTED_TEST_WINDOWS,
    )
    score_types = {
        "random_forest": "fall_probability",
        "linear_svm": "decision_function",
        "rbf_svm": "decision_function",
        "cnn1d": "fall_probability_from_sigmoid",
    }
    models: dict[str, object] = {}
    for model_name in MODEL_NAMES:
        threshold = thresholds[model_name]
        window_result = _window_metrics(y_test, scores[model_name], threshold)
        event_result = evaluate_model_events(
            test.metadata,
            events,
            scores[model_name],
            threshold,
            expected_window_metrics=None,
        )
        for key in ("tn", "fp", "fn", "tp"):
            _require(
                int(window_result[key]) == int(event_result["window_level"][key]),
                f"{model_name}: Window và Event evaluator lệch {key}",
            )
        models[model_name] = {
            "score_type": score_types[model_name],
            "threshold_source": "M3.8 Validation recall_at_least_95",
            "window_level": window_result,
            "event_level": event_result,
            "comparison_with_validation": _comparison_with_validation(
                model_name,
                window_result,
                event_result,
                threshold_analysis,
                validation_events,
            ),
        }

    paths = _artifact_paths(project_root)
    hashes_after = {name: _sha256(path) for name, path in paths.items()}
    _require(hashes_after == hashes_before, "Locked artifact bị thay đổi trong đánh giá")

    result = {
        "analysis_scope": "Final Test evaluation; thresholds locked on Validation",
        "protocol_preflight_completed_before_test_load": True,
        "test_used_for_selection": False,
        "test_windows": EXPECTED_TEST_WINDOWS,
        "test_positive_windows": int(np.count_nonzero(y_test == 1)),
        "test_negative_windows": int(np.count_nonzero(y_test == 0)),
        "test_subjects": sorted(actual_test_subjects),
        "subject_leakage": False,
        "threshold_policy": "M3.8 recall_at_least_95, full-precision Validation values",
        "locked_thresholds": thresholds,
        "event_definition": EVENT_DEFINITION,
        "event_detection_rule": EVENT_DETECTION_RULE,
        "alarm_episode_rule": ALARM_EPISODE_RULE,
        "false_alarm_rule": FALSE_ALARM_RULE,
        "fall_events_total": int(len(events)),
        "annotation_verification": annotation_verification,
        "postprocessing": "none",
        "models": models,
        "locked_artifact_sha256_before_and_after": hashes_before,
        "elapsed_seconds": perf_counter() - start,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    reloaded = json.loads(output_path.read_text(encoding="utf-8"))
    _require(reloaded == result, "Final Test JSON reload không nhất quán")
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
        default=Path("artifacts/evaluation/final_test_evaluation.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    output_path = args.output_path
    if not output_path.is_absolute():
        output_path = project_root / output_path
    evaluate_final_test(project_root, output_path.resolve())


if __name__ == "__main__":
    main()
