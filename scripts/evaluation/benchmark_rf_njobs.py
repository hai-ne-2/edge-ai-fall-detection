"""So sánh RF n_jobs=1/2 khi dự đoán từng window Validation.

Chỉ đổi thuộc tính n_jobs của model trong RAM; không fit và không lưu checkpoint.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns, process_time_ns
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import sklearn
from threadpoolctl import threadpool_info
import torch

from scripts.evaluation.benchmark_inference import (
    WARMUP_WINDOWS,
    _cpu_details,
    _latency_stats,
    _memory_kib,
    _predict_one,
    _rss_bytes,
)
from src.feature_engineering import FEATURE_NAMES
from src.final_binary_pipeline import FinalBinaryPipeline, PipelineConfig


M314_PATH = "artifacts/evaluation/inference_benchmark.json"
THRESHOLD_PATH = "artifacts/evaluation/validation_threshold_analysis.json"
MODEL_PATH = "artifacts/random_forest/rf_baseline.joblib"
CONFIGS = (1, 2)


def _require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise ValueError(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _selected_windows(root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    """Nạp đúng index đã lưu ở M3.14 và kiểm tra metadata tương ứng."""

    previous = json.loads((root / M314_PATH).read_text(encoding="utf-8"))
    sample = previous["sampling"]
    indices = np.asarray(sample["selected_window_indices"], dtype=np.int64)
    _require(len(indices) == 240 and len(np.unique(indices)) == 240,
             "M3.14 không có đúng 240 window index khác nhau")
    pipeline = FinalBinaryPipeline(PipelineConfig.from_project_root(root))
    validation = pipeline.load_split("validation")
    _require(len(validation.X) == 24600, "Validation không có 24.600 window")
    _require(validation.loss_mask.all() and np.isfinite(validation.X).all(),
             "Validation có NaN/Inf hoặc loss mask sai")
    _require(np.array_equal(validation.metadata["window_index"], np.arange(len(validation.X))),
             "Window index Validation không thẳng hàng")
    _require(np.all((indices >= 0) & (indices < len(validation.X))),
             "M3.14 có window index ngoài Validation")
    split = json.loads((pipeline.config.m2_dir / "split_subjects.json").read_text())["splits"]
    subjects = set(validation.metadata["subject_id"])
    _require(subjects == set(split["validation"]) and not subjects.intersection(split["train"]),
             "Subject Validation sai split hoặc trùng Train")
    metadata = validation.metadata.iloc[indices]
    y = validation.y[indices]
    _require(int(np.count_nonzero(y == 1)) == sample["positive_windows"] and
             int(np.count_nonzero(y == 0)) == sample["negative_windows"],
             "Nhãn của 240 window không khớp M3.14")
    _require(set(metadata["subject_id"]) == set(sample["subjects"]) and
             metadata["record_id"].nunique() == sample["distinct_records"],
             "Subject/record của mẫu khác M3.14")
    for subject, count in sample["windows_by_subject"].items():
        _require(int((metadata["subject_id"] == subject).sum()) == count,
                 f"{subject}: số window khác M3.14")
    return validation.X[indices], y, indices, previous


def _sample_metrics(y: np.ndarray, predictions: np.ndarray) -> dict[str, float | int]:
    tn = int(np.sum((y == 0) & (predictions == 0)))
    fp = int(np.sum((y == 0) & (predictions == 1)))
    fn = int(np.sum((y == 1) & (predictions == 0)))
    tp = int(np.sum((y == 1) & (predictions == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision_fall": precision,
        "recall_fall": recall,
        "f1_fall": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "accuracy": (tp + tn) / len(y),
    }


def _thread_signature(pools: list[dict[str, object]]) -> list[tuple[object, ...]]:
    """So số luồng của từng thư viện, không phụ thuộc thứ tự liệt kê."""

    return sorted(
        (pool["user_api"], pool["internal_api"], pool["prefix"], pool["num_threads"])
        for pool in pools
    )


def run_benchmark(root: Path, output: Path, repeats: int) -> dict[str, object]:
    _require(not output.exists(), f"Không ghi đè kết quả đã tồn tại: {output}")
    _require(repeats >= 5, "Cần ít nhất 5 lượt đo cho mỗi n_jobs")
    _require(sys.platform == "linux", "Đo RAM/CPU hiện hỗ trợ Linux /proc")
    windows, y, indices, previous = _selected_windows(root)
    threshold_json = json.loads((root / THRESHOLD_PATH).read_text(encoding="utf-8"))
    threshold = float(threshold_json["models"]["random_forest"]["recall_at_least_95"]["threshold"])
    _require(threshold == previous["artifacts"]["thresholds"]["random_forest"],
             "Threshold RF khác M3.14")
    path = root / MODEL_PATH
    checkpoint_hash_before = _sha256(path)
    bundle = joblib.load(path)
    model = bundle["model"]
    _require(bundle["feature_names"] == list(FEATURE_NAMES), "Sai thứ tự 34 đặc trưng")
    _require(np.array_equal(model.classes_, [0, 1]), "RF phải có lớp [0,1]")
    _require(len(model.estimators_) == 150 and model.n_jobs == 2,
             "Checkpoint RF không còn 150 cây/n_jobs=2")
    _require(model.n_features_in_ == 34, "RF không nhận 34 đặc trưng")
    _require(_cpu_details()["model"] == previous["environment"]["cpu"]["model"] and
             os.cpu_count() == previous["environment"]["cpu"]["logical_cpus"] and
             np.__version__ == previous["environment"]["numpy"] and
             sklearn.__version__ == previous["environment"]["scikit_learn"] and
             torch.__version__ == previous["environment"]["pytorch"],
             "CPU hoặc phiên bản Python library khác M3.14")
    _require(platform.python_version() == previous["environment"]["python"],
             "Python version khác M3.14")
    _require(_cpu_details()["logical_cpus_in_affinity"] ==
             previous["environment"]["cpu"]["logical_cpus_in_affinity"],
             "CPU affinity khác M3.14")
    _require(_thread_signature(threadpool_info()) ==
             _thread_signature(previous["environment"]["threadpools"]) and
             torch.get_num_threads() == previous["environment"]["pytorch_intraop_threads"] and
             torch.get_num_interop_threads() == previous["environment"]["pytorch_interop_threads"],
             "BLAS/OpenMP/PyTorch thread settings khác M3.14")

    artifacts = {"cnn_device": torch.device("cpu"), "random_forest": model}
    tree_ids = tuple(id(tree) for tree in model.estimators_)
    scores: dict[int, np.ndarray] = {}
    labels: dict[int, np.ndarray] = {}
    for workers in CONFIGS:
        model.n_jobs = workers
        outputs = [_predict_one("random_forest", window, artifacts, threshold) for window in windows]
        scores[workers] = np.asarray([item[0] for item in outputs], dtype=np.float64)
        labels[workers] = np.asarray([item[1] for item in outputs], dtype=np.int8)
    max_score_difference = float(np.max(np.abs(scores[1] - scores[2])))
    _require(np.isfinite(scores[1]).all() and np.isfinite(scores[2]).all(),
             "Score RF có NaN/Inf")
    _require(np.allclose(scores[1], scores[2], rtol=1e-12, atol=1e-12),
             f"Score n_jobs=1/2 khác quá mức làm tròn: {max_score_difference}")
    _require(np.array_equal(labels[1], labels[2]), "Nhãn n_jobs=1/2 khác nhau")
    metrics = {str(workers): _sample_metrics(y, labels[workers]) for workers in CONFIGS}
    _require(metrics["1"] == metrics["2"], "Confusion matrix/metric khác nhau")
    _require(tuple(id(tree) for tree in model.estimators_) == tree_ids,
             "Các cây RF bị thay đổi trong RAM")

    for workers in CONFIGS:
        model.n_jobs = workers
        for window in windows[:WARMUP_WINDOWS]:
            _predict_one("random_forest", window, artifacts, threshold)
    gc.collect()
    measures = {workers: {"feature_ns": [], "model_ns": [], "end_ns": [], "segment_wall_ns": 0,
                          "per_round": []} for workers in CONFIGS}
    rss_start = _rss_bytes()
    cpu_start = process_time_ns()
    session_start = perf_counter_ns()
    load_before = list(os.getloadavg())
    try:
        for repeat in range(repeats):
            order = CONFIGS if repeat % 2 == 0 else tuple(reversed(CONFIGS))
            for workers in order:
                model.n_jobs = workers
                measured = measures[workers]
                round_end_ns: list[int] = []
                segment_start = perf_counter_ns()
                for window in windows:
                    _, _, (feature_ns, model_ns, end_ns) = _predict_one(
                        "random_forest", window, artifacts, threshold
                    )
                    measured["feature_ns"].append(feature_ns)
                    measured["model_ns"].append(model_ns)
                    measured["end_ns"].append(end_ns)
                    round_end_ns.append(end_ns)
                segment_wall_ns = perf_counter_ns() - segment_start
                measured["segment_wall_ns"] += segment_wall_ns
                measured["per_round"].append({
                    "round": repeat + 1,
                    "order": list(order),
                    "end_to_end_mean_ms": _latency_stats(round_end_ns)["mean_ms"],
                    "segment_wall_seconds": segment_wall_ns / 1e9,
                })
    finally:
        model.n_jobs = bundle["model_config"]["n_jobs"]
    session_seconds = (perf_counter_ns() - session_start) / 1e9
    cpu_seconds = (process_time_ns() - cpu_start) / 1e9
    rss_end = _rss_bytes()
    _require(model.n_jobs == 2 and tuple(id(tree) for tree in model.estimators_) == tree_ids,
             "Model RF trong RAM không trở về cấu hình gốc")
    checkpoint_hash_after = _sha256(path)
    _require(checkpoint_hash_after == checkpoint_hash_before,
             "Checkpoint RF đã thay đổi trên đĩa")

    results: dict[str, object] = {}
    for workers in CONFIGS:
        m = measures[workers]
        count = len(m["end_ns"])
        _require(count == 240 * repeats, f"n_jobs={workers}: sai số phép đo")
        results[str(workers)] = {
            "n_jobs": workers,
            "measurements": count,
            "feature_engineering": _latency_stats(m["feature_ns"]),
            "predict_proba": _latency_stats(m["model_ns"]),
            "end_to_end": _latency_stats(m["end_ns"]),
            "throughput_batch1_windows_per_second": count / (m["segment_wall_ns"] / 1e9),
            "measured_segment_wall_seconds": m["segment_wall_ns"] / 1e9,
            "per_round": m["per_round"],
            "sample_metrics": metrics[str(workers)],
        }
    env = {
        "os": platform.platform(),
        "cpu": _cpu_details(),
        "system_ram_total_bytes": _memory_kib("MemTotal") * 1024,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "pytorch": torch.__version__,
        "threadpools": threadpool_info(),
        "pytorch_intraop_threads": torch.get_num_threads(),
        "pytorch_interop_threads": torch.get_num_interop_threads(),
        "rf_checkpoint_n_jobs": 2,
        "device": "cpu",
        "thread_policy": "Existing process defaults; only RF model.n_jobs changed in memory",
    }
    result = {
        "benchmark_time": datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).isoformat(),
        "scope": "Random Forest inference n_jobs comparison on Validation only; batch size 1",
        "source_benchmark": M314_PATH,
        "selected_window_indices": indices.tolist(),
        "sample_windows": len(indices),
        "sample_positive_windows": int(np.count_nonzero(y == 1)),
        "sample_negative_windows": int(np.count_nonzero(y == 0)),
        "repeats": repeats,
        "warmup_windows_per_configuration": WARMUP_WINDOWS,
        "order_rule": "Alternate [1,2] and [2,1] each round",
        "latency_definition": {
            "feature_engineering": "extract_features from one normalized (200,6) window",
            "predict_proba": "RF predict_proba on one (1,34) feature vector",
            "end_to_end": "Ready normalized window to locked-threshold binary prediction",
            "excluded": "Disk I/O, checkpoint loading, sensor acquisition and alert I/O",
            "throughput": "Measured window count divided by sum of timed configuration segment wall times; includes loop overhead",
        },
        "environment": env,
        "resources_whole_timed_session": {
            "wall_seconds": session_seconds,
            "process_cpu_seconds": cpu_seconds,
            "process_cpu_percent_of_one_logical_core": 100 * cpu_seconds / session_seconds,
            "rss_start_mib": rss_start / 1024**2,
            "rss_end_mib": rss_end / 1024**2,
            "system_load_average_before": load_before,
            "system_load_average_after": list(os.getloadavg()),
        },
        "checkpoint": {
            "path": MODEL_PATH,
            "size_bytes": path.stat().st_size,
            "sha256_before": checkpoint_hash_before,
            "sha256_after": checkpoint_hash_after,
            "trees_before_after_same_objects": True,
        },
        "threshold": {"source": THRESHOLD_PATH, "value": threshold},
        "correctness": {
            "same_240_window_indices_as_m314": True,
            "same_feature_names": True,
            "max_absolute_score_difference": max_score_difference,
            "scores_all_finite": True,
            "all_predicted_labels_equal": True,
            "sample_metrics_equal": True,
            "sample_metrics": metrics["1"],
            "model_n_jobs_restored_to_2": True,
            "checkpoint_unchanged": True,
        },
        "results": results,
    }
    payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    _require(json.loads(payload) == result, "JSON không serialize nhất quán")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        file.write(payload)
    _require(json.loads(output.read_text(encoding="utf-8")) == result,
             "JSON reload không nhất quán")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/evaluation/rf_njobs_benchmark.json"))
    parser.add_argument("--repeats", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    result = run_benchmark(root, output, args.repeats)
    print(json.dumps({
        "output": str(output),
        "sample_windows": result["sample_windows"],
        "repeats": result["repeats"],
        "max_absolute_score_difference": result["correctness"]["max_absolute_score_difference"],
        "results": {
            key: {
                "mean_ms": value["end_to_end"]["mean_ms"],
                "p50_ms": value["end_to_end"]["p50_ms"],
                "p95_ms": value["end_to_end"]["p95_ms"],
                "throughput_batch1_windows_per_second": value["throughput_batch1_windows_per_second"],
            }
            for key, value in result["results"].items()
        },
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
