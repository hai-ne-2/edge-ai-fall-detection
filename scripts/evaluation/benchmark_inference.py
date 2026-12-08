"""Đo suy luận batch 1 của bốn checkpoint trên cùng window Validation.

Chỉ nạp artifact đã khóa. Không fit, không đọc Test và không đổi pipeline dữ liệu.
Chạy từ thư mục gốc: python -m scripts.evaluation.benchmark_inference
"""

from __future__ import annotations

import argparse
from datetime import datetime
import gc
import json
import os
from pathlib import Path
import platform
import sys
import threading
from time import perf_counter_ns, process_time_ns
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import sklearn
from threadpoolctl import threadpool_info
import torch

from src.cnn1d_model import CNN1DFallDetector, count_trainable_parameters
from src.evaluation import load_scores
from src.feature_engineering import FEATURE_NAMES, extract_features
from src.final_binary_pipeline import FinalBinaryPipeline, PipelineConfig


MODEL_NAMES = ("random_forest", "linear_svm", "rbf_svm", "cnn1d")
CHECKPOINTS = {
    "random_forest": "artifacts/random_forest/rf_baseline.joblib",
    "linear_svm": "artifacts/svm/linear_svm_baseline.joblib",
    "rbf_svm": "artifacts/svm/rbf_svm_local_full.joblib",
    "cnn1d": "artifacts/cnn1d/cnn1d_best.pth",
    "svm_feature_scaler": "artifacts/svm/feature_scaler.joblib",
}
THRESHOLD_FILE = "artifacts/evaluation/validation_threshold_analysis.json"
VALIDATION_EVENT_FILE = "artifacts/evaluation/validation_event_analysis.json"
SAMPLE_WINDOWS = 240
WARMUP_WINDOWS = 20
RSS_SAMPLE_INTERVAL_SECONDS = 0.05


def _require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise ValueError(message)


def _memory_kib(key: str) -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(f"{key}:"):
            return int(line.split()[1])
    raise RuntimeError(f"Không tìm thấy {key} trong /proc/meminfo")


def _rss_bytes() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("Không tìm thấy VmRSS trong /proc/self/status")


def _cpu_details() -> dict[str, object]:
    blocks = Path("/proc/cpuinfo").read_text().strip().split("\n\n")
    first: dict[str, str] = {}
    physical_cores: set[tuple[str, str]] = set()
    for block in blocks:
        fields = dict(
            line.split(":", 1) for line in block.splitlines() if ":" in line
        )
        fields = {key.strip(): value.strip() for key, value in fields.items()}
        if not first:
            first = fields
        if "physical id" in fields and "core id" in fields:
            physical_cores.add((fields["physical id"], fields["core id"]))
    return {
        "model": first.get("model name", platform.processor()),
        "physical_cores_reported": len(physical_cores) or None,
        "logical_cpus": os.cpu_count(),
        "logical_cpus_in_affinity": (
            len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
        ),
    }


def _select_windows(validation: object, seed: int) -> tuple[np.ndarray, dict[str, object]]:
    """Chọn một window từ mỗi record được rút; nhãn chỉ dùng để phân tầng."""

    metadata = validation.metadata
    _require(
        np.array_equal(metadata["window_index"].to_numpy(), np.arange(len(validation.X))),
        "window_index không thẳng hàng với X",
    )
    _require(
        np.array_equal(metadata["y_binary"].to_numpy(), validation.y),
        "Metadata và target Validation khác nhau",
    )
    subjects = sorted(metadata["subject_id"].unique().tolist())
    positive_subjects = sorted(metadata.loc[validation.y == 1, "subject_id"].unique())
    _require(len(subjects) == 6 and len(positive_subjects) == 4, "Subject Validation khác dự kiến")
    # 120 FALL từ bốn subject có FALL; 120 NOT FALL từ cả sáu subject.
    quotas = [(subject, 1, 30) for subject in positive_subjects]
    quotas += [(subject, 0, 20) for subject in subjects]
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    for subject, label, quota in quotas:
        group = metadata[(metadata["subject_id"] == subject) & (validation.y == label)]
        record_ids = sorted(group["record_id"].unique().tolist())
        _require(len(record_ids) >= quota, f"{subject}, nhãn {label}: thiếu record")
        for record_id in rng.choice(record_ids, size=quota, replace=False):
            indices = group.loc[group["record_id"] == record_id, "window_index"].to_numpy()
            chosen.append(int(rng.choice(indices)))
    indices = np.array(sorted(chosen), dtype=np.int64)
    _require(len(indices) == SAMPLE_WINDOWS and len(np.unique(indices)) == SAMPLE_WINDOWS,
             "Mẫu benchmark phải có 240 window khác nhau")
    picked = metadata.iloc[indices]
    return indices, {
        "method": "seeded stratified sampling; one window per chosen record in each subject/class stratum",
        "label_use": "Only for selecting a balanced sample and checking correctness; never an inference input",
        "seed": seed,
        "selected_window_indices": indices.tolist(),
        "windows": len(indices),
        "positive_windows": int(np.count_nonzero(validation.y[indices] == 1)),
        "negative_windows": int(np.count_nonzero(validation.y[indices] == 0)),
        "subjects": subjects,
        "positive_subjects": positive_subjects,
        "distinct_records": int(picked["record_id"].nunique()),
        "windows_by_subject": {
            subject: int((picked["subject_id"] == subject).sum()) for subject in subjects
        },
    }


def _load_artifacts(root: Path, config: PipelineConfig) -> tuple[dict[str, object], dict[str, float], dict[str, object]]:
    paths = {name: root / relative for name, relative in CHECKPOINTS.items()}
    for name, path in paths.items():
        _require(path.is_file(), f"Thiếu checkpoint/scaler {name}: {path}")
    rf = joblib.load(paths["random_forest"])
    linear = joblib.load(paths["linear_svm"])
    rbf = joblib.load(paths["rbf_svm"])
    scaler_bundle = joblib.load(paths["svm_feature_scaler"])
    for name, bundle in (("random_forest", rf), ("linear_svm", linear), ("rbf_svm", rbf)):
        _require(bundle["feature_names"] == list(FEATURE_NAMES), f"{name}: sai feature order")
        _require(np.array_equal(bundle["model"].classes_, [0, 1]), f"{name}: sai class order")
        _require(bundle["model"].n_features_in_ == 34, f"{name}: model không nhận 34 đặc trưng")
    _require(scaler_bundle["fit_split"] == "train", "Scaler SVM không fit trên Train")
    _require(scaler_bundle["feature_names"] == list(FEATURE_NAMES), "Scaler SVM sai feature order")
    scaler = scaler_bundle["scaler"]
    _require(scaler.n_features_in_ == 34 and int(scaler.n_samples_seen_) == 104401,
             "Scaler SVM không fit trên 104.401 vector Train")
    for name, bundle in (("linear_svm", linear), ("rbf_svm", rbf)):
        bundled = bundle["scaler"]
        _require(np.array_equal(bundled.mean_, scaler.mean_) and
                 np.array_equal(bundled.scale_, scaler.scale_),
                 f"{name}: scaler trong checkpoint khác scaler chính thức")
    checkpoint = torch.load(paths["cnn1d"], map_location="cpu", weights_only=False)
    _require(checkpoint["input_shape"] == [200, 6], "CNN1D sai input shape")
    _require(checkpoint["channel_order"] == list(config.channels), "CNN1D sai channel order")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn = CNN1DFallDetector().to(device)
    cnn.load_state_dict(checkpoint["state_dict"])
    cnn.eval()
    _require(count_trainable_parameters(cnn) == 227585, "CNN1D sai số tham số")

    threshold_path = root / THRESHOLD_FILE
    event_path = root / VALIDATION_EVENT_FILE
    threshold_json = json.loads(threshold_path.read_text(encoding="utf-8"))
    event_json = json.loads(event_path.read_text(encoding="utf-8"))
    _require(threshold_json["analysis_scope"] == "Validation only; no Test; no model training",
             "Threshold không đến từ Validation")
    thresholds: dict[str, float] = {}
    for name in MODEL_NAMES:
        selected = threshold_json["models"][name]["recall_at_least_95"]
        threshold = float(selected["threshold"])
        _require(np.isfinite(threshold) and selected["recall_fall"] >= 0.95,
                 f"{name}: threshold Validation không hợp lệ")
        _require(threshold == float(event_json["models"][name]["threshold"]),
                 f"{name}: threshold M3.8/M3.9 không khớp")
        thresholds[name] = threshold
    artifacts = {
        "random_forest": rf["model"],
        "linear_svm": linear["model"],
        "rbf_svm": rbf["model"],
        "cnn1d": cnn,
        "svm_scaler": scaler,
        "cnn_device": device,
    }
    details = {
        "checkpoint_paths": {name: str(path.relative_to(root)) for name, path in paths.items()},
        "checkpoint_sizes_bytes": {name: path.stat().st_size for name, path in paths.items()},
        "threshold_source": THRESHOLD_FILE,
        "thresholds": thresholds,
        "rf_n_jobs": rf["model"].n_jobs,
        "cnn_device": str(device),
        "cnn_device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else _cpu_details()["model"],
    }
    return artifacts, thresholds, details


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _predict_one(name: str, window: np.ndarray, artifacts: dict[str, object], threshold: float) -> tuple[float, int, tuple[int, int, int]]:
    """Trả score, nhãn và thời gian (preprocess, model, end-to-end) ns."""

    device = artifacts["cnn_device"]
    if name == "cnn1d":
        _synchronize(device)
    start = perf_counter_ns()
    if name == "cnn1d":
        tensor = torch.from_numpy(window).unsqueeze(0).to(device)
    else:
        features = extract_features(window[np.newaxis, :, :])
        if name != "random_forest":
            features = artifacts["svm_scaler"].transform(features)
    prepared = perf_counter_ns()
    if name == "random_forest":
        score = float(artifacts[name].predict_proba(features)[0, 1])
    elif name in ("linear_svm", "rbf_svm"):
        score = float(artifacts[name].decision_function(features)[0])
    else:
        with torch.inference_mode():
            probability = torch.sigmoid(artifacts[name](tensor))
            _synchronize(device)
            score = float(probability.item())
    predicted = perf_counter_ns()
    label = int(score >= threshold)
    finished = perf_counter_ns()
    return score, label, (prepared - start, predicted - prepared, finished - start)


def _latency_stats(values_ns: list[int]) -> dict[str, float]:
    values = np.asarray(values_ns, dtype=np.float64) / 1_000_000
    _require(len(values) > 0 and np.isfinite(values).all(), "Latency không hợp lệ")
    return {
        "mean_ms": float(values.mean()),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "min_ms": float(values.min()),
        "max_ms": float(values.max()),
        "std_ms": float(values.std(ddof=0)),
    }


def benchmark(project_root: Path, output_path: Path, seed: int, repeats: int) -> dict[str, object]:
    """Đối chiếu score trước, rồi đo batch 1 và lưu một JSON mới."""

    _require(not output_path.exists(), f"Không ghi đè kết quả đã có: {output_path}")
    _require(repeats >= 2, "Cần ít nhất hai lượt đo")
    _require(sys.platform == "linux", "Đo RAM/CPU hiện hỗ trợ Linux /proc")
    config = PipelineConfig.from_project_root(project_root)
    validation = FinalBinaryPipeline(config).load_split("validation")
    _require(len(validation.X) == 24600, "Validation không có 24.600 window")
    _require(validation.X.shape[1:] == (200, 6), "Sai shape window Validation")
    _require(np.isfinite(validation.X).all() and validation.loss_mask.all(),
             "Validation có NaN/Inf hoặc loss mask không toàn True")
    split = json.loads((config.m2_dir / "split_subjects.json").read_text())["splits"]
    subjects = set(validation.metadata["subject_id"])
    _require(subjects == set(split["validation"]) and not subjects.intersection(split["train"]),
             "Validation sai subject split hoặc trùng Train")
    indices, sample = _select_windows(validation, seed)
    windows = validation.X[indices]
    _require(windows.shape == (SAMPLE_WINDOWS, 200, 6), "Sai shape mẫu benchmark")

    artifacts, thresholds, artifact_details = _load_artifacts(project_root, config)
    # Luồng M3.8/M3.9 dùng load_scores; lần nạp tham chiếu này nằm ngoài phép đo.
    reference = load_scores(project_root, config, windows, len(windows))
    correctness: dict[str, object] = {}
    for name in MODEL_NAMES:
        scores: list[float] = []
        labels: list[int] = []
        for window in windows:
            score, label, _ = _predict_one(name, window, artifacts, thresholds[name])
            scores.append(score)
            labels.append(label)
        actual = np.asarray(scores)
        expected = reference[name]
        expected_labels = (expected >= thresholds[name]).astype(np.int8)
        _require(actual.shape == expected.shape and np.isfinite(actual).all(),
                 f"{name}: score sai shape hoặc chứa NaN/Inf")
        max_error = float(np.max(np.abs(actual - expected)))
        _require(np.allclose(actual, expected, rtol=1e-5, atol=1e-4),
                 f"{name}: score batch 1 khác luồng Validation, max error={max_error}")
        _require(np.array_equal(labels, expected_labels),
                 f"{name}: nhãn batch 1 khác luồng Validation")
        if name in ("random_forest", "cnn1d"):
            _require(np.all((actual >= 0) & (actual <= 1)), f"{name}: xác suất ngoài [0,1]")
        correctness[name] = {
            "windows_compared": len(windows),
            "score_max_absolute_difference": max_error,
            "predicted_labels_match": True,
            "finite_scores": True,
            "reference": "src.evaluation.load_scores on the same selected Validation windows",
        }

    for name in MODEL_NAMES:
        for window in windows[:WARMUP_WINDOWS]:
            _predict_one(name, window, artifacts, thresholds[name])
    gc.collect()
    _synchronize(artifacts["cnn_device"])

    system_ram_available_before = _memory_kib("MemAvailable") * 1024
    rss_at_start = _rss_bytes()
    peak_rss = [rss_at_start]
    stop_monitor = threading.Event()

    def monitor_rss() -> None:
        while not stop_monitor.wait(RSS_SAMPLE_INTERVAL_SECONDS):
            peak_rss[0] = max(peak_rss[0], _rss_bytes())

    monitor = threading.Thread(target=monitor_rss, daemon=True)
    measurements = {
        name: {"preprocessing_ns": [], "model_ns": [], "end_to_end_ns": [], "wall_ns": 0}
        for name in MODEL_NAMES
    }
    load_before = list(os.getloadavg())
    cpu_start = process_time_ns()
    wall_start = perf_counter_ns()
    monitor.start()
    try:
        for repeat in range(repeats):
            order = MODEL_NAMES[repeat % len(MODEL_NAMES):] + MODEL_NAMES[:repeat % len(MODEL_NAMES)]
            for name in order:
                segment_start = perf_counter_ns()
                result = measurements[name]
                for window in windows:
                    score, label, (pre_ns, model_ns, end_ns) = _predict_one(
                        name, window, artifacts, thresholds[name]
                    )
                    result["preprocessing_ns"].append(pre_ns)
                    result["model_ns"].append(model_ns)
                    result["end_to_end_ns"].append(end_ns)
                result["wall_ns"] += perf_counter_ns() - segment_start
    finally:
        stop_monitor.set()
        monitor.join()
    _synchronize(artifacts["cnn_device"])
    wall_seconds = (perf_counter_ns() - wall_start) / 1e9
    cpu_seconds = (process_time_ns() - cpu_start) / 1e9
    peak_rss[0] = max(peak_rss[0], _rss_bytes())

    model_results: dict[str, object] = {}
    for name, values in measurements.items():
        count = len(values["end_to_end_ns"])
        _require(count == SAMPLE_WINDOWS * repeats, f"{name}: thiếu lượt đo")
        wall = values["wall_ns"] / 1e9
        model_results[name] = {
            "measurements": count,
            "preprocessing": _latency_stats(values["preprocessing_ns"]),
            "model_only": _latency_stats(values["model_ns"]),
            "end_to_end": _latency_stats(values["end_to_end_ns"]),
            "throughput_batch1_windows_per_second": count / wall,
            "measured_segment_wall_seconds": wall,
            "checkpoint_path": artifact_details["checkpoint_paths"][name],
            "checkpoint_size_bytes": artifact_details["checkpoint_sizes_bytes"][name],
            "threshold": thresholds[name],
        }

    result = {
        "benchmark_time": datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).isoformat(),
        "scope": "Validation-only, batch size 1, no fitting or Test evaluation",
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "pytorch": torch.__version__,
            "cpu": _cpu_details(),
            "system_ram_total_bytes": _memory_kib("MemTotal") * 1024,
            "system_ram_available_before_bytes": system_ram_available_before,
            "system_ram_available_after_bytes": _memory_kib("MemAvailable") * 1024,
            "threadpools": threadpool_info(),
            "pytorch_intraop_threads": torch.get_num_threads(),
            "pytorch_interop_threads": torch.get_num_interop_threads(),
            "rf_n_jobs": artifact_details["rf_n_jobs"],
            "cnn_device": artifact_details["cnn_device"],
            "cnn_device_name": artifact_details["cnn_device_name"],
            "garbage_collection_enabled": gc.isenabled(),
            "thread_policy": "Existing process defaults; no thread limits changed",
        },
        "sampling": sample,
        "repeats": repeats,
        "batch_size": 1,
        "warmup_windows_per_model": WARMUP_WINDOWS,
        "model_order": "Rotate random_forest, linear_svm, rbf_svm, cnn1d by one position per repeat",
        "latency_definition": {
            "start": "A normalized (200,6) window is already in memory; no disk, sensor, network or alarm I/O",
            "preprocessing": "RF/SVM: add batch dimension and call extract_features; SVM also scaler.transform. CNN: torch.from_numpy, batch dimension and device transfer",
            "model_only": "RF predict_proba; SVM decision_function; CNN forward (including internal permute) and sigmoid, with CUDA synchronization if applicable",
            "end_to_end": "Preprocessing + model score + locked-threshold comparison to obtain binary label",
            "percentile_method": "numpy.percentile default linear interpolation over individual batch-1 calls",
            "throughput": "Measured windows divided by summed wall time of that model's timed segments, including loop overhead; not 1000/P50",
            "interpretation": "Inference latency only; not time to acquire 200 samples or end-to-end detection latency",
        },
        "resource_measurement": {
            "scope": "Whole timed benchmark session across all four models, not per-window or per-model",
            "wall_seconds": wall_seconds,
            "process_cpu_seconds": cpu_seconds,
            "process_cpu_percent_of_one_logical_core": 100 * cpu_seconds / wall_seconds,
            "process_mean_active_cores": cpu_seconds / wall_seconds,
            "rss_start_mib": rss_at_start / 1024**2,
            "rss_after_result_assembly_mib": _rss_bytes() / 1024**2,
            "sampled_peak_rss_mib": peak_rss[0] / 1024**2,
            "rss_sampling_interval_seconds": RSS_SAMPLE_INTERVAL_SECONDS,
            "system_load_average_before": load_before,
            "system_load_average_after": list(os.getloadavg()),
            "note": "Sampled peak is limited to the timed session and may miss brief spikes; post-assembly RSS is outside that session. CPU time includes the sampler and Python overhead",
        },
        "artifacts": artifact_details,
        "correctness": correctness,
        "models": model_results,
    }
    payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    _require(json.loads(payload) == result, "Benchmark không thể serialize nhất quán")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as file:
        file.write(payload)
    _require(json.loads(output_path.read_text(encoding="utf-8")) == result,
             "JSON benchmark không đọc lại nhất quán")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/evaluation/inference_benchmark.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.project_root.resolve()
    output = args.output if args.output.is_absolute() else root / args.output
    result = benchmark(root, output, args.seed, args.repeats)
    print(json.dumps({
        "output": str(output),
        "sample_windows": result["sampling"]["windows"],
        "repeats": result["repeats"],
        "models": {
            name: {
                "mean_ms": values["end_to_end"]["mean_ms"],
                "p95_ms": values["end_to_end"]["p95_ms"],
                "throughput_batch1_windows_per_second": values["throughput_batch1_windows_per_second"],
            }
            for name, values in result["models"].items()
        },
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
