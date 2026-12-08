"""Tạo sidecar nhãn nhị phân cuối cùng cho toàn bộ window SisFall.

Quy tắc duy nhất: FALL khi fall_fraction >= 0.10, ngược lại NOT FALL.
Mọi window được dùng cho loss. Script không sửa M2/M2.5 và không train model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.fall_detection_data import (
    CHANNEL_NAMES,
    FS_HZ,
    ITG3200_LSB_PER_DPS,
    contiguous_fall_segments,
    find_project_paths,
    read_labels,
)


WINDOW_SIZE = 200
STRIDE = 100
FALL_THRESHOLD = 0.10
SPLITS = ("train", "validation", "test")
GROUP_NAMES = {
    0: "pure_bkg",
    1: "alert_no_fall",
    2: "alert_subthreshold_fall",
    3: "subthreshold_fall_no_alert",
    4: "fall_threshold_with_alert",
    5: "fall_threshold_no_alert",
}


def _require(
    condition: bool,
    message: str,
    error_type: type[Exception] = ValueError,
) -> None:
    """Raise a clear validation error without relying on Python ``assert``."""

    if not bool(condition):
        raise error_type(message)


def assign_window_groups(label_fraction: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Gán nhãn binary và sáu nhóm loại trừ nhau từ temporal fractions."""

    bkg = label_fraction[:, 0]
    alert = label_fraction[:, 1]
    fall = label_fraction[:, 2]
    y_binary = (fall >= FALL_THRESHOLD).astype(np.int8)
    contains_alert = alert > 0
    subthreshold_fall = (fall > 0) & (fall < FALL_THRESHOLD)
    pure_bkg = np.isclose(bkg, 1.0, rtol=0.0, atol=1e-7)

    conditions = [
        pure_bkg,
        contains_alert & (fall == 0),
        contains_alert & subthreshold_fall,
        (~contains_alert) & subthreshold_fall,
        contains_alert & (y_binary == 1),
        (~contains_alert) & (y_binary == 1),
    ]
    membership_count = np.sum(np.column_stack(conditions), axis=1)
    if not np.all(membership_count == 1):
        bad = np.flatnonzero(membership_count != 1)[:10]
        raise ValueError(f"Các nhóm window không loại trừ/bao phủ đầy đủ tại index {bad.tolist()}")

    group_code = np.select(conditions, list(GROUP_NAMES), default=-1).astype(np.int8)
    flags = {
        "y_binary": y_binary,
        "final_binary_training_loss_mask": np.ones(len(y_binary), dtype=bool),
        "contains_alert": contains_alert,
        "contains_subthreshold_fall": subthreshold_fall,
        "is_alert_hard_negative": contains_alert & (y_binary == 0),
        "window_group_code": group_code,
    }
    return group_code, flags


def build_event_and_boundary_tables(
    project_root: Path,
    metadata_by_split: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Liên kết positive/boundary window với từng FALL event cùng record."""

    paths = find_project_paths(project_root)
    event_rows: list[dict[str, object]] = []
    boundary_rows: list[dict[str, object]] = []
    global_event_index = 0

    for split in SPLITS:
        metadata = metadata_by_split[split]
        for record_id, windows in metadata.groupby("record_id", sort=False):
            labels = read_labels(paths.label_root / record_id)
            subject_id = windows["subject_id"].iloc[0]
            activity = windows["activity"].iloc[0]
            positive = windows[windows["y_binary"] == 1]
            boundary = windows[windows["contains_subthreshold_fall"]]

            for record_event_index, (event_start, event_end) in enumerate(
                contiguous_fall_segments(labels)
            ):
                positive_overlap = (
                    (positive["start_sample"] < event_end)
                    & (positive["end_sample"] > event_start)
                )
                event_rows.append(
                    {
                        "event_index": global_event_index,
                        "record_event_index": record_event_index,
                        "split": split,
                        "subject_id": subject_id,
                        "record_id": record_id,
                        "activity": activity,
                        "start_sample": event_start,
                        "end_sample": event_end,
                        "start_s": event_start / FS_HZ,
                        "end_s": event_end / FS_HZ,
                        "duration_s": (event_end - event_start) / FS_HZ,
                        "positive_window_count": int(positive_overlap.sum()),
                        "covered_by_positive_window": bool(positive_overlap.any()),
                    }
                )

                overlapping_boundary = boundary[
                    (boundary["start_sample"] < event_end)
                    & (boundary["end_sample"] > event_start)
                ]
                for window in overlapping_boundary.itertuples(index=False):
                    overlap_start = max(window.start_sample, event_start)
                    overlap_end = min(window.end_sample, event_end)
                    if window.start_sample <= event_start and window.end_sample >= event_end:
                        position = "contains_short_event"
                    elif window.start_sample <= event_start:
                        position = "event_entry"
                    elif window.end_sample >= event_end:
                        position = "event_exit"
                    else:
                        position = "inside_event"
                    boundary_rows.append(
                        {
                            "split": split,
                            "window_index": window.window_index,
                            "subject_id": subject_id,
                            "record_id": record_id,
                            "activity": activity,
                            "window_start_sample": window.start_sample,
                            "window_end_sample": window.end_sample,
                            "fall_fraction": window.fall_fraction,
                            "contains_alert": window.contains_alert,
                            "event_index": global_event_index,
                            "record_event_index": record_event_index,
                            "event_start_sample": event_start,
                            "event_end_sample": event_end,
                            "overlap_samples": overlap_end - overlap_start,
                            "window_start_minus_event_start": window.start_sample - event_start,
                            "window_end_minus_event_end": window.end_sample - event_end,
                            "boundary_position": position,
                        }
                    )
                global_event_index += 1

    return pd.DataFrame(event_rows), pd.DataFrame(boundary_rows)


def prepare(
    project_root: Path,
    source_dir: Path,
    previous_a2_dir: Path | None,
    output_dir: Path,
) -> None:
    """Tạo artifact final binary mới và kiểm tra toàn bộ nhãn/window."""

    if output_dir.exists():
        raise FileExistsError(
            f"Không ghi đè output đã tồn tại: {output_dir}. "
            "Hãy dùng --output-dir mới để tái lập song song."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads((source_dir / "preprocessing_config.json").read_text())
    split_manifest = json.loads((source_dir / "split_subjects.json").read_text())
    record_manifest = pd.read_csv(source_dir / "records_manifest.csv.gz")
    record_lengths = record_manifest.set_index("relative_path")["n_samples"]
    with np.load(source_dir / "scaler.npz") as scaler:
        scaler_channels = tuple(scaler["channels"].tolist())
        scaler_mean = scaler["mean"]
        scaler_std = scaler["std"]

    _require(
        split_manifest.get("seed") == 42,
        f"Subject split seed phải là 42, nhận {split_manifest.get('seed')!r}",
    )
    subject_sets = {k: set(v) for k, v in split_manifest["splits"].items()}
    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        overlap = subject_sets[left] & subject_sets[right]
        _require(
            not overlap,
            f"Subject leakage giữa {left} và {right}: {sorted(overlap)}",
        )
    _require(
        len(set.union(*subject_sets.values())) == 38,
        "Frozen split phải có đúng 38 subject",
    )
    _require(
        config.get("sampling_rate_hz") == FS_HZ,
        f"Sampling rate phải là {FS_HZ} Hz, nhận {config.get('sampling_rate_hz')!r}",
    )
    _require(
        config.get("selected_window_size_samples") == WINDOW_SIZE,
        f"Window size phải là {WINDOW_SIZE}, nhận "
        f"{config.get('selected_window_size_samples')!r}",
    )
    _require(
        config.get("stride_samples") == STRIDE,
        f"Stride phải là {STRIDE}, nhận {config.get('stride_samples')!r}",
    )
    gyro_conversion = config.get("conversion", {}).get("ITG3200", "")
    _require(
        gyro_conversion.startswith("raw / 14.375"),
        f"ITG3200 conversion không hợp lệ: {gyro_conversion!r}",
    )
    _require(
        config.get("ITG3200_nominal_sensitivity_lsb_per_deg_s")
        == ITG3200_LSB_PER_DPS,
        "ITG3200 sensitivity phải là 14.375 LSB/(°/s)",
    )
    _require(
        tuple(config.get("channels", ())) == CHANNEL_NAMES == scaler_channels,
        "Thứ tự sáu kênh không khớp giữa config, scaler và generator",
    )
    _require(
        scaler_mean.shape == scaler_std.shape == (6,),
        f"Scaler mean/std phải có shape (6,), nhận {scaler_mean.shape}/{scaler_std.shape}",
    )
    _require(
        np.isfinite(scaler_mean).all() and np.isfinite(scaler_std).all(),
        "Scaler mean/std chứa NaN hoặc Inf",
    )
    _require((scaler_std > 0).all(), "Scaler std phải dương ở mọi kênh")

    summary_rows: list[dict[str, object]] = []
    group_rows: list[dict[str, object]] = []
    verification_rows: list[dict[str, object]] = []
    metadata_by_split: dict[str, pd.DataFrame] = {}

    for split in SPLITS:
        metadata = pd.read_csv(source_dir / f"window_metadata_{split}.csv.gz")
        with np.load(source_dir / f"{split}.npz") as source:
            x = source["X"]
            fractions = source["label_fraction"]
            group_code, targets = assign_window_groups(fractions)
            _require(
                len(metadata) == len(x) == len(group_code),
                f"[{split}] Số metadata/tensor/group không khớp: "
                f"{len(metadata)}/{len(x)}/{len(group_code)}",
            )
            _require(
                x.shape[1:] == (WINDOW_SIZE, 6) and x.dtype == np.float32,
                f"[{split}] X phải có shape (N, {WINDOW_SIZE}, 6), float32; "
                f"nhận {x.shape}, {x.dtype}",
            )
            _require(np.isfinite(x).all(), f"[{split}] X chứa NaN hoặc Inf")
            _require(
                fractions.shape == (len(x), 3),
                f"[{split}] label_fraction phải có shape ({len(x)}, 3), "
                f"nhận {fractions.shape}",
            )
            _require(
                np.isfinite(fractions).all(),
                f"[{split}] label_fraction chứa NaN hoặc Inf",
            )
            _require(
                np.allclose(fractions.sum(axis=1), 1.0, atol=1e-6),
                f"[{split}] Có temporal fractions không có tổng bằng 1",
            )
            _require(
                np.allclose(
                    fractions,
                    metadata[["bkg_fraction", "alert_fraction", "fall_fraction"]],
                    atol=1e-7,
                ),
                f"[{split}] Temporal fractions trong NPZ và metadata không khớp",
            )
            _require(
                np.array_equal(source["y_binary"], targets["y_binary"]),
                f"[{split}] Nhãn binary tính lại không khớp nhãn M2",
            )
            _require(
                targets["final_binary_training_loss_mask"].all(),
                f"[{split}] M2.6 yêu cầu mọi window được bật loss",
            )
            unexpected_subjects = set(metadata["subject_id"]) - subject_sets[split]
            _require(
                not unexpected_subjects,
                f"[{split}] Metadata chứa subject ngoài frozen split: "
                f"{sorted(unexpected_subjects)}",
            )

            end_limit = metadata["record_id"].map(record_lengths)
            valid_boundaries = (
                (metadata["start_sample"] >= 0)
                & (metadata["end_sample"] - metadata["start_sample"] == WINDOW_SIZE)
                & (metadata["start_sample"] % STRIDE == 0)
                & (metadata["end_sample"] <= end_limit)
            )
            _require(
                valid_boundaries.all(),
                f"[{split}] Có window vượt biên record hoặc sai stride/độ dài",
            )

        m2_5_labels_match: bool | None = None
        if previous_a2_dir is not None:
            with np.load(previous_a2_dir / f"a2_targets_{split}.npz") as previous_a2:
                m2_5_labels_match = bool(
                    np.array_equal(previous_a2["y_binary_eval"], targets["y_binary"])
                )
            _require(
                m2_5_labels_match,
                f"[{split}] Nhãn M2.6 không khớp y_binary_eval của M2.5",
            )

        audit = metadata[
            [
                "window_index",
                "subject_id",
                "record_index",
                "record_id",
                "activity",
                "start_sample",
                "end_sample",
                "start_s",
                "end_s",
                "bkg_fraction",
                "alert_fraction",
                "fall_fraction",
            ]
        ].copy()
        audit.insert(0, "split", split)
        for key, values in targets.items():
            audit[key] = values
        audit["window_group"] = pd.Series(group_code).map(GROUP_NAMES).to_numpy()
        metadata_by_split[split] = audit

        np.savez_compressed(
            output_dir / f"final_binary_targets_{split}.npz",
            **targets,
        )
        audit.to_csv(
            output_dir / f"final_binary_window_metadata_{split}.csv.gz",
            index=False,
            compression="gzip",
        )

        for code, name in GROUP_NAMES.items():
            group_rows.append(
                {
                    "split": split,
                    "window_group_code": code,
                    "window_group": name,
                    "windows": int((group_code == code).sum()),
                }
            )
        summary_rows.append(
            {
                "split": split,
                "total_windows": len(audit),
                "negative_windows": int((audit["y_binary"] == 0).sum()),
                "positive_windows": int((audit["y_binary"] == 1).sum()),
                "loss_enabled_windows": int(audit["final_binary_training_loss_mask"].sum()),
                "loss_disabled_windows": int((~audit["final_binary_training_loss_mask"]).sum()),
                "alert_hard_negative_windows": int(audit["is_alert_hard_negative"].sum()),
                "subthreshold_fall_windows": int(audit["contains_subthreshold_fall"].sum()),
            }
        )
        verification_rows.append(
            {
                "split": split,
                "windows_checked": len(audit),
                "all_windows_labeled": bool(audit["y_binary"].notna().all()),
                "all_windows_loss_enabled": bool(audit["final_binary_training_loss_mask"].all()),
                "finite_tensor": True,
                "valid_record_boundaries": True,
                "subjects_match_frozen_split": True,
                "labels_match_m2_temporal_fractions": True,
                "labels_match_m2_5_evaluation_labels": m2_5_labels_match,
            }
        )

    event_table, boundary_table = build_event_and_boundary_tables(
        project_root, metadata_by_split
    )
    expected_boundary_windows = sum(
        int(frame["contains_subthreshold_fall"].sum())
        for frame in metadata_by_split.values()
    )
    _require(
        len(boundary_table) == expected_boundary_windows,
        "Số liên kết boundary window không khớp số window FALL dưới ngưỡng: "
        f"{len(boundary_table)} != {expected_boundary_windows}",
    )
    _require(
        len(boundary_table.drop_duplicates(["split", "window_index"]))
        == expected_boundary_windows,
        "Boundary table chứa window trùng hoặc thiếu window FALL dưới ngưỡng",
    )
    event_summary = (
        event_table.groupby("split", sort=False)
        .agg(
            fall_events=("event_index", "size"),
            covered_events=("covered_by_positive_window", "sum"),
        )
        .reset_index()
    )
    event_summary["uncovered_events"] = event_summary["fall_events"] - event_summary["covered_events"]
    event_summary["coverage_pct"] = 100 * event_summary["covered_events"] / event_summary["fall_events"]
    uncovered = event_summary.loc[
        event_summary["coverage_pct"] != 100.0,
        ["split", "fall_events", "covered_events", "coverage_pct"],
    ]
    _require(
        uncovered.empty,
        "Event coverage không đạt 100%:\n" + uncovered.to_string(index=False),
    )

    all_metadata = pd.concat(metadata_by_split.values(), ignore_index=True)
    activity_summary = (
        all_metadata[all_metadata["activity"].str.startswith("D")]
        .groupby(["split", "activity", "window_group"], sort=True)
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for name in GROUP_NAMES.values():
        if name not in activity_summary:
            activity_summary[name] = 0
    activity_summary["alert_hard_negative_windows"] = (
        activity_summary["alert_no_fall"] + activity_summary["alert_subthreshold_fall"]
    )

    boundary_summary = (
        boundary_table.groupby(["split", "boundary_position"], sort=True)
        .size()
        .rename("window_event_links")
        .reset_index()
    )

    pd.DataFrame(summary_rows).to_csv(output_dir / "final_binary_summary.csv", index=False)
    pd.DataFrame(group_rows).to_csv(output_dir / "window_group_summary.csv", index=False)
    pd.DataFrame(verification_rows).to_csv(output_dir / "final_binary_verification.csv", index=False)
    activity_summary.to_csv(output_dir / "adl_window_groups_by_split.csv", index=False)
    event_table.to_csv(output_dir / "fall_events.csv.gz", index=False, compression="gzip")
    event_summary.to_csv(output_dir / "event_coverage.csv", index=False)
    boundary_table.to_csv(output_dir / "subthreshold_fall_windows.csv.gz", index=False, compression="gzip")
    boundary_summary.to_csv(output_dir / "subthreshold_position_summary.csv", index=False)

    def artifact_path(path: Path | None) -> str | None:
        if path is None:
            return None
        try:
            return str(path.relative_to(project_root))
        except ValueError:
            return str(path)

    final_config = {
        "pipeline": "Binary Fall Detection — final all-window policy",
        "source_artifact_directory": artifact_path(source_dir),
        "previous_a2_sidecar": artifact_path(previous_a2_dir),
        "subject_split_seed": 42,
        "sampling_rate_hz": FS_HZ,
        "channels": list(CHANNEL_NAMES),
        "itg3200_conversion": f"raw / {ITG3200_LSB_PER_DPS}",
        "scaler": "inherited unchanged from M2; fit on Train only",
        "window_size_samples": WINDOW_SIZE,
        "stride_samples": STRIDE,
        "label_rule": "FALL=1 iff fall_fraction >= 0.10; otherwise NOT FALL=0",
        "training_loss_rule": "all windows enabled, including ALERT hard negatives",
        "loss_mask_name": "final_binary_training_loss_mask",
        "validation_test_rule": "evaluate all windows",
        "test_usage": "final evaluation only; never select method or hyperparameters",
        "temporal_annotations_preserved": True,
    }
    (output_dir / "final_binary_config.json").write_text(
        json.dumps(final_config, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("Final binary label preparation: PASS")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print(pd.DataFrame(group_rows).pivot(index="split", columns="window_group", values="windows").to_string())
    print(event_summary.to_string(index=False))
    print(boundary_summary.to_string(index=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--source-dir", type=Path, default=Path("data/processed/m2_w200_s100"))
    parser.add_argument(
        "--previous-a2-dir",
        type=Path,
        default=None,
        help=(
            "Tùy chọn opt-in: sidecar M2.5 dùng cross-check lịch sử; "
            "không tham gia tạo nhãn. Mặc định không đọc M2.5."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/m2_6_final_binary_all_windows_w200_s100"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    root = args.project_root.resolve()
    source = args.source_dir if args.source_dir.is_absolute() else root / args.source_dir
    if args.previous_a2_dir is None:
        previous = None
    else:
        previous = (
            args.previous_a2_dir
            if args.previous_a2_dir.is_absolute()
            else root / args.previous_a2_dir
        ).resolve()
    output = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    prepare(root, source.resolve(), previous, output.resolve())
