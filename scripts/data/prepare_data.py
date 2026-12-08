"""CLI tái lập artifact M2 trực tiếp từ SisFall raw và temporal annotations.

Script chỉ điều phối các hàm trong ``src.fall_detection_data``; không chứa bản
sao thuật toán preprocessing. Output phải là một đường dẫn chưa tồn tại.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(DEFAULT_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_PROJECT_ROOT))

from src.fall_detection_data import (  # noqa: E402
    CHANNEL_NAMES,
    FS_HZ,
    ITG3200_LSB_PER_DPS,
    LABEL_NAMES,
    MISMATCHED_PAIR,
    ProjectPaths,
    UNANNOTATED_RECORDS,
    build_record_manifest,
    diagnostic_channel_stats,
    find_project_paths,
    fit_standard_scaler,
    make_subject_split,
    save_window_dataset,
    summarize_binary_baseline,
    summarize_window_config,
    valid_relative_paths,
    verify_pair_lengths,
)


SEED = 42
WINDOW_CONFIGS = ((100, 50), (200, 100), (400, 200))
SELECTED_WINDOW_SIZE = 200
SELECTED_STRIDE = 100
SPLITS = ("train", "validation", "test")


def _require(condition: bool, message: str, error_type: type[Exception] = ValueError) -> None:
    if not bool(condition):
        raise error_type(message)


def _save_paths_for_output(paths: ProjectPaths, output_dir: Path) -> ProjectPaths:
    """Giữ raw paths nhưng chọn root phù hợp cho path trong dataset_summary."""

    try:
        output_dir.relative_to(paths.root)
        summary_root = paths.root
    except ValueError:
        summary_root = output_dir.parent
    return ProjectPaths(summary_root, paths.sensor_root, paths.label_root)


def prepare_m2(project_root: Path, output_dir: Path) -> None:
    """Điều phối raw → M2 bằng đúng các hàm đã nghiệm thu."""

    _require(
        not output_dir.exists(),
        f"Không ghi đè output đã tồn tại: {output_dir}",
        FileExistsError,
    )
    paths = find_project_paths(project_root)
    relative_paths = valid_relative_paths(paths.label_root)
    pair_check = verify_pair_lengths(paths, relative_paths)
    _require(len(relative_paths) == 4499, f"Dự kiến 4.499 cặp, nhận {len(relative_paths)}")
    _require(pair_check["length_match"].all(), "Có cặp sensor–annotation lệch độ dài")
    _require(
        pair_check["relative_path"].nunique() == 4499,
        "Relative path của 4.499 cặp không duy nhất",
    )

    excluded_records = pd.DataFrame(
        [
            {
                "relative_path": str(path),
                "reason": (
                    "Không có temporal annotation; subject trong thư mục và filename "
                    "không khớp"
                ),
            }
            for path in UNANNOTATED_RECORDS
        ]
        + [
            {
                "relative_path": str(MISMATCHED_PAIR),
                "reason": "4.999 mẫu sensor nhưng có 5.000 nhãn",
            }
        ]
    )

    subject_split = make_subject_split(SEED)
    records = build_record_manifest(
        paths, relative_paths, subject_split, verify_lengths=False
    )
    subject_sets = {name: set(values) for name, values in subject_split.items()}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        _require(
            not (subject_sets[left] & subject_sets[right]),
            f"Subject leakage giữa {left} và {right}",
        )
    _require(sum(map(len, subject_sets.values())) == 38, "Frozen split không đủ 38 subject")
    _require(
        records.groupby("subject_id")["split"].nunique().max() == 1,
        "Một subject xuất hiện ở nhiều split",
    )
    record_types = records.groupby(["split", "record_type"]).size().unstack(fill_value=0)
    _require(
        (record_types[["ADL", "Fall"]] > 0).all().all(),
        "Có split thiếu ADL hoặc Fall record",
    )

    train_records = records[records["split"] == "train"]
    scaler_mean, scaler_std, scaler_sample_count = fit_standard_scaler(
        paths, train_records
    )
    channel_diagnostics = diagnostic_channel_stats(
        paths, records, scaler_mean, scaler_std
    )

    window_tables = []
    event_tables = []
    for window_size, stride in WINDOW_CONFIGS:
        window_stats, event_stats = summarize_window_config(
            paths, records, window_size, stride
        )
        window_tables.append(window_stats)
        event_tables.append(event_stats)
    window_comparison = pd.concat(window_tables, ignore_index=True)
    event_coverage = pd.concat(event_tables, ignore_index=True)
    window_comparison["window_seconds"] = window_comparison["window_size"] / FS_HZ
    event_coverage["window_seconds"] = event_coverage["window_size"] / FS_HZ

    output_dir.mkdir(parents=True)
    (output_dir / "split_subjects.json").write_text(
        json.dumps({"seed": SEED, "splits": subject_split}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    records.to_csv(output_dir / "records_manifest.csv.gz", index=False, compression="gzip")
    excluded_records.to_csv(output_dir / "excluded_records.csv", index=False)
    window_comparison.to_csv(output_dir / "window_config_comparison.csv", index=False)
    event_coverage.to_csv(output_dir / "fall_event_coverage.csv", index=False)
    channel_diagnostics.to_csv(output_dir / "channel_diagnostics.csv", index=False)
    np.savez(
        output_dir / "scaler.npz",
        mean=scaler_mean.astype(np.float64),
        std=scaler_std.astype(np.float64),
        channels=np.array(CHANNEL_NAMES),
        fitted_samples=np.array(scaler_sample_count, dtype=np.int64),
    )

    scaler_json = {
        "fit_split": "train",
        "fitted_samples": scaler_sample_count,
        "ddof": 0,
        "channels": list(CHANNEL_NAMES),
        "mean": scaler_mean.tolist(),
        "std": scaler_std.tolist(),
    }
    (output_dir / "scaler.json").write_text(
        json.dumps(scaler_json, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    preprocessing_config = {
        "sampling_rate_hz": FS_HZ,
        "selected_raw_columns_1_based": [1, 2, 3, 4, 5, 6],
        "channels": list(CHANNEL_NAMES),
        "units": ["g", "g", "g", "deg/s", "deg/s", "deg/s"],
        "conversion": {
            "ADXL345": "raw / 256",
            "ITG3200": f"raw / {ITG3200_LSB_PER_DPS} LSB/(deg/s)",
        },
        "ITG3200_nominal_sensitivity_lsb_per_deg_s": ITG3200_LSB_PER_DPS,
        "ITG3200_conversion_source": (
            "TDK/InvenSense ITG-3200 Product Specification, Rev 1.7"
        ),
        "labels_multiclass": LABEL_NAMES,
        "binary_baseline": {
            "BKG": 0,
            "FALL": 1,
            "ALERT_handling": (
                "binary_loss_mask=False cho cửa sổ chứa bất kỳ ALERT"
            ),
        },
        "subject_split_seed": SEED,
        "selected_window_size_samples": SELECTED_WINDOW_SIZE,
        "selected_window_seconds": SELECTED_WINDOW_SIZE / FS_HZ,
        "stride_samples": SELECTED_STRIDE,
        "overlap_fraction": 0.5,
        "window_label_rule": [
            "FALL nếu fall_fraction >= 0.10",
            "nếu không FALL: ALERT nếu alert_fraction > 0.50",
            "còn lại BKG",
        ],
        "padding": False,
        "cross_record_windows": False,
        "scaler": "z-score fit trên từng mẫu gốc của train, ddof=0",
        "clipping_or_outlier_removal": False,
        "excluded_records": excluded_records.to_dict(orient="records"),
    }
    (output_dir / "preprocessing_config.json").write_text(
        json.dumps(preprocessing_config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    save_paths = _save_paths_for_output(paths, output_dir)
    dataset_summaries = []
    for split in SPLITS:
        print(f"Đang tạo split: {split}", flush=True)
        dataset_summaries.append(
            save_window_dataset(
                save_paths,
                records,
                split,
                scaler_mean,
                scaler_std,
                output_dir,
                window_size=SELECTED_WINDOW_SIZE,
                stride=SELECTED_STRIDE,
            )
        )
    pd.DataFrame(dataset_summaries).to_csv(
        output_dir / "dataset_summary.csv", index=False
    )

    binary_mask_summary, binary_event_summary = summarize_binary_baseline(
        paths, records, output_dir, splits=("train", "validation")
    )
    binary_mask_summary.to_csv(output_dir / "binary_loss_mask_summary.csv", index=False)
    binary_event_summary.to_csv(
        output_dir / "binary_fall_event_coverage.csv", index=False
    )

    print(f"Raw → M2: PASS ({output_dir})")


def compare_m2(candidate_dir: Path, reference_dir: Path) -> pd.DataFrame:
    """So sánh logic/nội dung candidate với M2 authoritative."""

    _require(reference_dir.is_dir(), f"Không tìm thấy reference M2: {reference_dir}")
    rows: list[dict[str, object]] = []

    candidate_split = json.loads((candidate_dir / "split_subjects.json").read_text())
    reference_split = json.loads((reference_dir / "split_subjects.json").read_text())
    _require(candidate_split == reference_split, "Danh sách subject split không tương đương")
    rows.append({"component": "subject_split", "equivalent": True, "note": "exact"})

    with np.load(candidate_dir / "scaler.npz") as candidate, np.load(
        reference_dir / "scaler.npz"
    ) as reference:
        for key in ("mean", "std", "channels", "fitted_samples"):
            _require(
                np.array_equal(candidate[key], reference[key]),
                f"Scaler key {key!r} không tương đương",
            )
    rows.append({"component": "scaler", "equivalent": True, "note": "exact arrays"})

    candidate_config = json.loads((candidate_dir / "preprocessing_config.json").read_text())
    reference_config = json.loads((reference_dir / "preprocessing_config.json").read_text())
    _require(candidate_config == reference_config, "preprocessing_config.json khác reference")
    rows.append({"component": "preprocessing_config", "equivalent": True, "note": "exact JSON"})

    csv_files = (
        "records_manifest.csv.gz",
        "excluded_records.csv",
        "window_config_comparison.csv",
        "fall_event_coverage.csv",
        "channel_diagnostics.csv",
        "binary_loss_mask_summary.csv",
        "binary_fall_event_coverage.csv",
    )
    for filename in csv_files:
        candidate = pd.read_csv(candidate_dir / filename)
        reference = pd.read_csv(reference_dir / filename)
        try:
            pd.testing.assert_frame_equal(candidate, reference, check_exact=True)
        except AssertionError as error:
            raise ValueError(f"{filename} không tương đương: {error}") from error
    rows.append({"component": "manifests_and_stats", "equivalent": True, "note": "exact values"})

    summary_columns = [
        "split",
        "windows",
        "bkg_windows",
        "alert_windows",
        "fall_windows",
        "binary_usable_windows",
    ]
    candidate_summary = pd.read_csv(candidate_dir / "dataset_summary.csv")[summary_columns]
    reference_summary = pd.read_csv(reference_dir / "dataset_summary.csv")[summary_columns]
    try:
        pd.testing.assert_frame_equal(candidate_summary, reference_summary, check_exact=True)
    except AssertionError as error:
        raise ValueError(f"dataset_summary logic không tương đương: {error}") from error
    rows.append(
        {
            "component": "dataset_summary",
            "equivalent": True,
            "note": "counts exact; output path/size are location-dependent",
        }
    )

    for split in SPLITS:
        candidate_metadata = pd.read_csv(
            candidate_dir / f"window_metadata_{split}.csv.gz"
        )
        reference_metadata = pd.read_csv(
            reference_dir / f"window_metadata_{split}.csv.gz"
        )
        try:
            pd.testing.assert_frame_equal(
                candidate_metadata, reference_metadata, check_exact=True
            )
        except AssertionError as error:
            raise ValueError(f"Metadata {split} không tương đương: {error}") from error

        with np.load(candidate_dir / f"{split}.npz") as candidate, np.load(
            reference_dir / f"{split}.npz"
        ) as reference:
            _require(
                candidate.files == reference.files,
                f"Danh sách NPZ keys khác nhau ở {split}",
            )
            for key in candidate.files:
                _require(
                    np.array_equal(candidate[key], reference[key]),
                    f"{split}.npz key {key!r} không tương đương",
                )
        rows.append(
            {
                "component": f"split_{split}",
                "equivalent": True,
                "note": "tensor, targets, fractions, positions, metadata exact",
            }
        )

    result = pd.DataFrame(rows)
    print(result.to_string(index=False))
    print("M2 reproducibility comparison: PASS")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=DEFAULT_PROJECT_ROOT,
        help="Project chứa SisFall_dataset/ và SisFall_enhanced/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Thư mục mới để ghi artifact M2; phải chưa tồn tại.",
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        help="Nếu có, so sánh output với M2 authoritative sau khi tạo.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir
    output_dir = output_dir.resolve()
    prepare_m2(project_root, output_dir)
    if args.reference_dir is not None:
        reference_dir = args.reference_dir
        if not reference_dir.is_absolute():
            reference_dir = project_root / reference_dir
        compare_m2(output_dir, reference_dir.resolve())


if __name__ == "__main__":
    main()
