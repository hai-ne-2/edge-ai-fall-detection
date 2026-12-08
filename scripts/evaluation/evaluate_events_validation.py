"""Đánh giá event-level của bốn mô hình trên Validation M2.6.

Script chỉ inference bằng checkpoint và threshold đã khóa trong M3.8. Không
huấn luyện, không thay đổi threshold và không đọc Test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import pandas as pd

from src.evaluation import (
    evaluate_model_events,
    load_scores,
    verify_events_against_annotations,
    verify_window_intervals,
)
from src.fall_detection_data import FS_HZ
from src.final_binary_pipeline import FinalBinaryPipeline, PipelineConfig


VALIDATION_WINDOWS = 24600


def _require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise ValueError(message)


def evaluate_events(project_root: Path, output_path: Path) -> dict[str, object]:
    """Chạy event-level Validation và lưu JSON mới."""

    if output_path.exists():
        raise FileExistsError(f"Không ghi đè kết quả đã tồn tại: {output_path}")
    start = perf_counter()
    config = PipelineConfig.from_project_root(project_root)
    pipeline = FinalBinaryPipeline(config)
    validation = pipeline.load_split("validation")
    _require(len(validation.X) == VALIDATION_WINDOWS, "Validation phải có 24.600 window")
    _require(validation.loss_mask.all(), "Validation phải giữ toàn bộ window")

    metadata = validation.metadata.copy()
    event_path = config.authoritative_dir / "fall_events.csv.gz"
    all_events = pd.read_csv(event_path)
    events = all_events[all_events["split"] == "validation"].copy()
    _require(len(events) > 0, "Validation không có FALL event")
    record_manifest = pd.read_csv(config.m2_dir / "records_manifest.csv.gz")
    record_manifest = record_manifest[record_manifest["split"] == "validation"].copy()
    _require(
        set(record_manifest["relative_path"]) == set(metadata["record_id"]),
        "Record manifest và window metadata Validation không khớp",
    )
    verify_window_intervals(metadata, record_manifest)
    annotation_verification = verify_events_against_annotations(
        project_root, record_manifest, events
    )

    threshold_path = project_root / "artifacts/evaluation/validation_threshold_analysis.json"
    if not threshold_path.is_file():
        raise FileNotFoundError(f"Thiếu kết quả M3.8: {threshold_path}")
    threshold_analysis = json.loads(threshold_path.read_text(encoding="utf-8"))
    _require(
        threshold_analysis["validation_windows"] == VALIDATION_WINDOWS,
        "M3.8 sai số Validation window",
    )
    scores = load_scores(
        project_root,
        config,
        validation.X,
        expected_windows=VALIDATION_WINDOWS,
    )

    model_results: dict[str, object] = {}
    for model_name, model_scores in scores.items():
        selected = threshold_analysis["models"][model_name]["recall_at_least_95"]
        model_results[model_name] = evaluate_model_events(
            metadata,
            events,
            model_scores,
            float(selected["threshold"]),
            selected,
        )

    result = {
        "analysis_scope": "Validation event-level only; no Test; no training",
        "sampling_rate_hz": FS_HZ,
        "window_size_samples": 200,
        "stride_samples": 100,
        "event_definition": (
            "Each exact contiguous raw temporal-annotation FALL segment (label 2) "
            "within one record, represented as [start_sample, end_sample)"
        ),
        "event_detection_rule": (
            "An event is detected once if at least one predicted-FALL window in the "
            "same record has positive overlap: window_start < event_end and "
            "window_end > event_start"
        ),
        "alarm_episode_rule": (
            "Within one record, merge predicted-FALL windows only while intervals "
            "overlap with positive length (next_start < current_end); never merge "
            "across records or subjects"
        ),
        "false_alarm_rule": (
            "An alarm episode is false only when it overlaps no ground-truth FALL "
            "event in the same record"
        ),
        "event_manifest_path": str(event_path),
        "fall_events_total": int(len(events)),
        "records_with_fall_events": int(events["record_id"].nunique()),
        "annotation_verification": annotation_verification,
        "threshold_source": str(threshold_path),
        "threshold_policy": "M3.8 recall_at_least_95, full-precision JSON values",
        "models": model_results,
        "event_coverage_note": (
            "M2.6 stored event coverage uses ground-truth window labels; it is not "
            "model Event Recall"
        ),
        "postprocessing_note": "No smoothing, voting, debounce, or threshold tuning",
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
        default=Path("artifacts/evaluation/validation_event_analysis.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    output_path = args.output_path
    if not output_path.is_absolute():
        output_path = project_root / output_path
    evaluate_events(project_root, output_path.resolve())


if __name__ == "__main__":
    main()
