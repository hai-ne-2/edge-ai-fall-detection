"""Phân tích decision threshold của bốn mô hình trên Validation M2.6.

Script chỉ inference từ checkpoint hiện có. Không huấn luyện, không fit scaler
và không đọc Test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix
import torch

from src.evaluation import load_scores
from src.feature_engineering import FEATURE_NAMES
from src.final_binary_pipeline import FinalBinaryPipeline, PipelineConfig


VALIDATION_WINDOWS = 24600
RECALL_TARGET = 0.95


def _require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise ValueError(message)


def _metrics_at_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    average_precision: float,
) -> dict[str, float | int]:
    predictions = (scores >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision_fall": float(precision),
        "recall_fall": float(recall),
        "f1_fall": float(f1),
        "false_positive_rate": float(fp / (tn + fp)),
        "accuracy": float((tp + tn) / len(y_true)),
        "average_precision": float(average_precision),
    }


def _threshold_candidates(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> dict[str, np.ndarray]:
    """Tính metrics tại mọi unique score bằng cumulative sums."""

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = y_true[order].astype(np.int64)
    group_ends = np.flatnonzero(
        np.r_[sorted_scores[:-1] != sorted_scores[1:], True]
    )
    thresholds = sorted_scores[group_ends]
    cumulative_tp = np.cumsum(sorted_labels, dtype=np.int64)[group_ends]
    predicted_positive = group_ends.astype(np.int64) + 1
    fp = predicted_positive - cumulative_tp
    total_positive = int(np.count_nonzero(y_true == 1))
    total_negative = int(np.count_nonzero(y_true == 0))
    fn = total_positive - cumulative_tp
    tn = total_negative - fp
    precision = cumulative_tp / predicted_positive
    recall = cumulative_tp / total_positive
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision, dtype=np.float64),
        where=(precision + recall) > 0,
    )
    return {
        "threshold": thresholds,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": cumulative_tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _candidate_result(
    candidates: dict[str, np.ndarray],
    index: int,
    average_precision: float,
) -> dict[str, float | int]:
    tn = int(candidates["tn"][index])
    fp = int(candidates["fp"][index])
    fn = int(candidates["fn"][index])
    tp = int(candidates["tp"][index])
    return {
        "threshold": float(candidates["threshold"][index]),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision_fall": float(candidates["precision"][index]),
        "recall_fall": float(candidates["recall"][index]),
        "f1_fall": float(candidates["f1"][index]),
        "false_positive_rate": float(fp / (tn + fp)),
        "accuracy": float((tp + tn) / (tp + tn + fp + fn)),
        "average_precision": float(average_precision),
    }


def _select_thresholds(
    y_true: np.ndarray,
    scores: np.ndarray,
    default_threshold: float,
) -> dict[str, object]:
    average_precision = float(average_precision_score(y_true, scores))
    default = _metrics_at_threshold(
        y_true, scores, default_threshold, average_precision
    )
    candidates = _threshold_candidates(y_true, scores)

    max_f1 = float(np.max(candidates["f1"]))
    f1_indices = np.flatnonzero(
        np.isclose(candidates["f1"], max_f1, rtol=0.0, atol=1e-12)
    )
    best_f1_index = min(
        f1_indices.tolist(),
        key=lambda index: (
            int(candidates["fp"][index]),
            int(candidates["fn"][index]),
            -float(candidates["threshold"][index]),
        ),
    )
    best_f1 = _candidate_result(candidates, best_f1_index, average_precision)

    recall_indices = np.flatnonzero(
        candidates["recall"] >= RECALL_TARGET - 1e-12
    )
    _require(len(recall_indices) > 0, "Không có threshold đạt Recall >= 95%")
    recall_index = min(
        recall_indices.tolist(),
        key=lambda index: (
            int(candidates["fp"][index]),
            int(candidates["fn"][index]),
            -float(candidates["threshold"][index]),
        ),
    )
    recall_constrained = _candidate_result(
        candidates, recall_index, average_precision
    )

    for selected in (best_f1, recall_constrained):
        selected["fp_reduction_vs_default"] = int(default["fp"] - selected["fp"])
        selected["fn_increase_vs_default"] = int(selected["fn"] - default["fn"])

    return {
        "score_min": float(np.min(scores)),
        "score_max": float(np.max(scores)),
        "unique_threshold_candidates": int(len(candidates["threshold"])),
        "default": default,
        "best_f1": best_f1,
        "recall_at_least_95": recall_constrained,
    }


def _verify_stored_baseline(
    model_name: str,
    recomputed: dict[str, float | int],
    stored: dict[str, object],
) -> None:
    for key in ("tn", "fp", "fn", "tp"):
        _require(
            int(recomputed[key]) == int(stored[key]),
            f"{model_name}: baseline {key} không khớp checkpoint",
        )
    float_keys = {
        "precision_fall": "precision_fall",
        "recall_fall": "recall_fall",
        "f1_fall": "f1_fall",
        "accuracy": "accuracy",
    }
    for recomputed_key, stored_key in float_keys.items():
        _require(
            np.isclose(
                float(recomputed[recomputed_key]),
                float(stored[stored_key]),
                rtol=1e-10,
                atol=1e-12,
            ),
            f"{model_name}: baseline {recomputed_key} không khớp checkpoint",
        )
    stored_ap_key = (
        "pr_auc_average_precision"
        if "pr_auc_average_precision" in stored
        else "average_precision"
    )
    _require(
        np.isclose(
            float(recomputed["average_precision"]),
            float(stored[stored_ap_key]),
            rtol=1e-10,
            atol=1e-12,
        ),
        f"{model_name}: Average Precision không khớp checkpoint",
    )


def _load_joblib_bundle(path: Path, name: str) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu artifact {name}: {path}")
    bundle = joblib.load(path)
    _require(bundle.get("feature_names") == list(FEATURE_NAMES), f"{name}: sai feature order")
    _require(bundle.get("validation_windows") == VALIDATION_WINDOWS, f"{name}: sai số Validation window")
    _require(bundle.get("label_mapping") == {"NOT_FALL": 0, "FALL": 1}, f"{name}: sai label mapping")
    _require(
        np.array_equal(bundle["model"].classes_, np.array([0, 1])),
        f"{name}: model classes không phải [0, 1]",
    )
    return bundle


def analyze_thresholds(project_root: Path, output_path: Path) -> dict[str, object]:
    """Tạo score và phân tích threshold mà không thay đổi model."""

    if output_path.exists():
        raise FileExistsError(f"Không ghi đè kết quả đã tồn tại: {output_path}")
    start = perf_counter()
    config = PipelineConfig.from_project_root(project_root)
    pipeline = FinalBinaryPipeline(config)
    validation = pipeline.load_split("validation")
    _require(len(validation.X) == VALIDATION_WINDOWS, "Validation phải có 24.600 window")
    _require(validation.loss_mask.all(), "Validation phải giữ toàn bộ window")
    y_validation = validation.y.copy()
    _require(np.isfinite(validation.X).all(), "Validation tensor chứa NaN/Inf")

    split_config = json.loads((config.m2_dir / "split_subjects.json").read_text())
    split_subjects = split_config["splits"]
    train_subjects = set(split_subjects["train"])
    expected_validation_subjects = set(split_subjects["validation"])
    actual_validation_subjects = set(validation.metadata["subject_id"])
    _require(
        actual_validation_subjects == expected_validation_subjects,
        "Validation subjects không khớp frozen split",
    )
    _require(
        not (train_subjects & actual_validation_subjects),
        "Subject leakage giữa Train và Validation",
    )

    artifact_paths = {
        "random_forest": project_root / "artifacts/random_forest/rf_baseline.joblib",
        "linear_svm": project_root / "artifacts/svm/linear_svm_baseline.joblib",
        "rbf_svm": project_root / "artifacts/svm/rbf_svm_local_full.joblib",
        "cnn1d": project_root / "artifacts/cnn1d/cnn1d_best.pth",
    }
    rf_bundle = _load_joblib_bundle(artifact_paths["random_forest"], "Random Forest")
    linear_bundle = _load_joblib_bundle(artifact_paths["linear_svm"], "Linear SVM")
    rbf_bundle = _load_joblib_bundle(artifact_paths["rbf_svm"], "RBF SVM")

    scores = load_scores(project_root, config, validation.X, VALIDATION_WINDOWS)
    cnn_checkpoint = torch.load(
        artifact_paths["cnn1d"], map_location="cpu", weights_only=False
    )

    score_sets = {
        "random_forest": (
            scores["random_forest"],
            float(rf_bundle["decision_threshold"]),
            "fall_probability",
            rf_bundle["validation_metrics"],
        ),
        "linear_svm": (
            scores["linear_svm"],
            float(linear_bundle["decision_threshold"]),
            "decision_function",
            linear_bundle["validation_metrics"],
        ),
        "rbf_svm": (
            scores["rbf_svm"],
            float(rbf_bundle["decision_threshold"]),
            "decision_function",
            rbf_bundle["validation_metrics"],
        ),
        "cnn1d": (
            scores["cnn1d"],
            float(cnn_checkpoint["train_config"]["threshold"]),
            "fall_probability_from_sigmoid",
            cnn_checkpoint["validation_metrics"],
        ),
    }

    models: dict[str, object] = {}
    for model_name, (scores, default_threshold, score_type, stored_metrics) in score_sets.items():
        scores = np.asarray(scores).reshape(-1)
        _require(scores.shape == (VALIDATION_WINDOWS,), f"{model_name}: sai score shape")
        _require(np.isfinite(scores).all(), f"{model_name}: score chứa NaN/Inf")
        analysis = _select_thresholds(y_validation, scores, default_threshold)
        _verify_stored_baseline(
            model_name,
            analysis["default"],
            stored_metrics,
        )
        models[model_name] = {
            "artifact_path": str(artifact_paths[model_name]),
            "score_type": score_type,
            **analysis,
        }

    result = {
        "analysis_scope": "Validation only; no Test; no model training",
        "validation_windows": VALIDATION_WINDOWS,
        "validation_positive_windows": int(np.count_nonzero(y_validation == 1)),
        "validation_negative_windows": int(np.count_nonzero(y_validation == 0)),
        "validation_subjects": sorted(actual_validation_subjects),
        "subject_leakage": False,
        "recall_constraint": RECALL_TARGET,
        "selection_rules": {
            "best_f1": "maximize F1; ties: fewer FP, then fewer FN, then higher threshold",
            "recall_at_least_95": "among Recall >= 0.95, minimize FP; ties: fewer FN, then higher threshold",
        },
        "average_precision_note": "AP is score-ranking based and is unchanged across thresholds",
        "validation_selection_warning": "Thresholds selected on Validation may be optimistic; lock before final Test evaluation",
        "models": models,
        "elapsed_seconds": perf_counter() - start,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    reloaded = json.loads(output_path.read_text(encoding="utf-8"))
    _require(reloaded == result, "JSON reload không nhất quán")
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
        default=Path("artifacts/evaluation/validation_threshold_analysis.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    output_path = args.output_path
    if not output_path.is_absolute():
        output_path = project_root / output_path
    analyze_thresholds(project_root, output_path.resolve())


if __name__ == "__main__":
    main()
