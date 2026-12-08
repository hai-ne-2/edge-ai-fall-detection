"""Pipeline dữ liệu authoritative cho Final Binary All-window Policy.

Module này là giao diện Python dự kiến dùng từ M3. Nó ghép tensor/scaler M2 với
target sidecar M2.6, không sử dụng ``binary_loss_mask`` của M2 hoặc
``a2_training_loss_mask`` của M2.5.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd


SPLITS = ("train", "validation", "test")
GROUP_NAMES = {
    0: "pure_bkg",
    1: "alert_no_fall",
    2: "alert_subthreshold_fall",
    3: "subthreshold_fall_no_alert",
    4: "fall_threshold_with_alert",
    5: "fall_threshold_no_alert",
}


def _require(condition: bool, message: str, error_type: type[Exception] = ValueError) -> None:
    """Raise a clear validation error without relying on Python ``assert``."""

    if not bool(condition):
        raise error_type(message)


@dataclass(frozen=True)
class PipelineConfig:
    """Cấu hình bất biến của pipeline M2.6."""

    project_root: Path
    m2_dir: Path
    authoritative_dir: Path
    subject_split_seed: int = 42
    sampling_rate_hz: int = 200
    window_size: int = 200
    stride: int = 100
    fall_fraction_threshold: float = 0.10
    channels: tuple[str, ...] = (
        "ax_g",
        "ay_g",
        "az_g",
        "wx_deg_s",
        "wy_deg_s",
        "wz_deg_s",
    )
    itg3200_lsb_per_deg_s: float = 14.375

    @classmethod
    def from_project_root(
        cls,
        project_root: Path,
        m2_dir: Path | None = None,
        authoritative_dir: Path | None = None,
    ) -> "PipelineConfig":
        root = project_root.resolve()
        resolved_m2 = m2_dir or Path("data/processed/m2_w200_s100")
        resolved_authoritative = authoritative_dir or Path(
            "data/processed/m2_6_final_binary_all_windows_w200_s100"
        )
        if not resolved_m2.is_absolute():
            resolved_m2 = root / resolved_m2
        if not resolved_authoritative.is_absolute():
            resolved_authoritative = root / resolved_authoritative
        return cls(
            project_root=root,
            m2_dir=resolved_m2.resolve(),
            authoritative_dir=resolved_authoritative.resolve(),
        )


@dataclass
class SplitDataset:
    """Một split đã ghép tensor, target cuối và metadata audit."""

    split: str
    X: np.ndarray
    y: np.ndarray
    loss_mask: np.ndarray
    label_fraction: np.ndarray
    metadata: pd.DataFrame


class FinalBinaryPipeline:
    """Loader và verifier tối giản cho policy binary toàn window."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self._validate_static_config()

    @staticmethod
    def labels_from_fractions(
        label_fraction: np.ndarray,
        threshold: float = 0.10,
    ) -> np.ndarray:
        """FALL=1 khi tỷ lệ FALL đạt threshold, còn lại NOT FALL=0."""

        return (label_fraction[:, 2] >= threshold).astype(np.int8)

    @staticmethod
    def groups_from_fractions(
        label_fraction: np.ndarray,
        threshold: float = 0.10,
    ) -> np.ndarray:
        """Tái dựng sáu nhóm window loại trừ nhau từ temporal fractions."""

        bkg = label_fraction[:, 0]
        alert = label_fraction[:, 1]
        fall = label_fraction[:, 2]
        positive = fall >= threshold
        contains_alert = alert > 0
        subthreshold = (fall > 0) & (fall < threshold)
        pure_bkg = np.isclose(bkg, 1.0, rtol=0.0, atol=1e-7)
        conditions = [
            pure_bkg,
            contains_alert & (fall == 0),
            contains_alert & subthreshold,
            (~contains_alert) & subthreshold,
            contains_alert & positive,
            (~contains_alert) & positive,
        ]
        membership = np.sum(np.column_stack(conditions), axis=1)
        if not np.all(membership == 1):
            raise ValueError("Sáu nhóm window không loại trừ hoặc không bao phủ đầy đủ")
        return np.select(conditions, list(GROUP_NAMES), default=-1).astype(np.int8)

    def load_split(self, split: str) -> SplitDataset:
        """Nạp và kiểm tra cơ bản một split mà không dùng mask M2/M2.5."""

        self._validate_split_name(split)
        source_path = self.config.m2_dir / f"{split}.npz"
        target_path = (
            self.config.authoritative_dir / f"final_binary_targets_{split}.npz"
        )
        metadata_path = (
            self.config.authoritative_dir
            / f"final_binary_window_metadata_{split}.csv.gz"
        )
        for path in (source_path, target_path, metadata_path):
            _require(path.is_file(), f"[{split}] Thiếu artifact bắt buộc: {path}", FileNotFoundError)

        with np.load(source_path) as source:
            required_source = {"X", "label_fraction"}
            missing_source = required_source - set(source.files)
            _require(
                not missing_source,
                f"[{split}] Source NPZ thiếu key: {sorted(missing_source)}",
            )
            X = source["X"]
            label_fraction = source["label_fraction"]
        with np.load(target_path) as targets:
            required_targets = {"y_binary", "final_binary_training_loss_mask"}
            missing_targets = required_targets - set(targets.files)
            _require(
                not missing_targets,
                f"[{split}] Target M2.6 thiếu key: {sorted(missing_targets)}",
            )
            y = targets["y_binary"]
            loss_mask = targets["final_binary_training_loss_mask"]
        metadata = pd.read_csv(metadata_path)

        expected_shape = (self.config.window_size, len(self.config.channels))
        _require(
            X.ndim == 3 and X.shape[1:] == expected_shape,
            f"[{split}] X phải có shape (N, {expected_shape[0]}, {expected_shape[1]}), "
            f"nhận được {X.shape}",
        )
        _require(X.dtype == np.float32, f"[{split}] X phải là float32, nhận {X.dtype}")
        _require(np.isfinite(X).all(), f"[{split}] X chứa NaN hoặc Inf")
        _require(
            label_fraction.shape == (len(X), 3),
            f"[{split}] label_fraction phải có shape ({len(X)}, 3), "
            f"nhận {label_fraction.shape}",
        )
        _require(
            np.isfinite(label_fraction).all(),
            f"[{split}] label_fraction chứa NaN hoặc Inf",
        )
        _require(
            np.allclose(label_fraction.sum(axis=1), 1.0, atol=1e-6),
            f"[{split}] Có temporal fractions không có tổng bằng 1",
        )
        _require(
            y.shape == (len(X),),
            f"[{split}] y phải có {len(X)} phần tử, nhận shape {y.shape}",
        )
        _require(y.dtype == np.int8, f"[{split}] y phải là int8, nhận {y.dtype}")
        _require(
            set(np.unique(y).tolist()).issubset({0, 1}),
            f"[{split}] y chứa giá trị ngoài 0/1: {np.unique(y).tolist()}",
        )
        _require(
            loss_mask.shape == (len(X),),
            f"[{split}] loss mask phải có {len(X)} phần tử, nhận {loss_mask.shape}",
        )
        _require(
            loss_mask.dtype == np.bool_,
            f"[{split}] loss mask phải là bool, nhận {loss_mask.dtype}",
        )
        _require(loss_mask.all(), f"[{split}] M2.6 yêu cầu loss mask=True cho mọi window")
        _require(
            len(metadata) == len(X),
            f"[{split}] Metadata có {len(metadata)} dòng nhưng tensor có {len(X)} window",
        )
        required_metadata = {
            "subject_id",
            "record_index",
            "record_id",
            "start_sample",
            "end_sample",
            "bkg_fraction",
            "alert_fraction",
            "fall_fraction",
            "y_binary",
            "final_binary_training_loss_mask",
            "window_group",
        }
        missing_metadata = required_metadata - set(metadata.columns)
        _require(
            not missing_metadata,
            f"[{split}] Metadata thiếu cột: {sorted(missing_metadata)}",
        )
        recomputed_y = self.labels_from_fractions(
            label_fraction, self.config.fall_fraction_threshold
        )
        _require(
            np.array_equal(y, recomputed_y),
            f"[{split}] Target M2.6 không khớp rule fall_fraction >= "
            f"{self.config.fall_fraction_threshold}",
        )
        return SplitDataset(split, X, y, loss_mask, label_fraction, metadata)

    def verify_split(self, split: str) -> dict[str, object]:
        """Đối chiếu refactor với toàn bộ artifact M2.6 của một split."""

        self._validate_split_name(split)
        dataset = self.load_split(split)
        metadata = dataset.metadata
        fractions = dataset.label_fraction
        labels = self.labels_from_fractions(
            fractions, self.config.fall_fraction_threshold
        )
        groups = self.groups_from_fractions(
            fractions, self.config.fall_fraction_threshold
        )

        with np.load(self.config.m2_dir / f"{split}.npz") as source, np.load(
            self.config.authoritative_dir / f"final_binary_targets_{split}.npz"
        ) as reference:
            reference_labels = reference["y_binary"]
            reference_mask = reference["final_binary_training_loss_mask"]
            reference_groups = reference["window_group_code"]

            _require(
                np.allclose(
                    fractions,
                    metadata[["bkg_fraction", "alert_fraction", "fall_fraction"]],
                    atol=1e-7,
                ),
                f"[{split}] Temporal fractions trong NPZ và metadata M2.6 khác nhau",
            )
            _require(
                np.array_equal(labels, reference_labels),
                f"[{split}] Nhãn tính lại không tương đương target M2.6",
            )
            _require(
                np.array_equal(labels, metadata["y_binary"]),
                f"[{split}] Nhãn tính lại không tương đương metadata M2.6",
            )
            _require(
                np.array_equal(groups, reference_groups),
                f"[{split}] Group code tính lại không tương đương M2.6",
            )
            expected_group_names = pd.Series(groups).map(GROUP_NAMES).to_numpy()
            _require(
                np.array_equal(expected_group_names, metadata["window_group"].to_numpy()),
                f"[{split}] Tên sáu nhóm không tương đương metadata M2.6",
            )
            _require(
                reference_mask.dtype == np.bool_ and reference_mask.all(),
                f"[{split}] Reference M2.6 phải có loss mask bool toàn True",
            )
            _require(
                metadata["final_binary_training_loss_mask"].all(),
                f"[{split}] Metadata M2.6 có window bị tắt loss",
            )
            _require(
                np.array_equal(source["record_index"], metadata["record_index"]),
                f"[{split}] record_index không thẳng hàng giữa tensor và metadata",
            )
            _require(
                np.array_equal(source["start_sample"], metadata["start_sample"]),
                f"[{split}] start_sample không thẳng hàng giữa tensor và metadata",
            )
            _require(
                np.array_equal(source["end_sample"], metadata["end_sample"]),
                f"[{split}] end_sample không thẳng hàng giữa tensor và metadata",
            )

        record_manifest = pd.read_csv(self.config.m2_dir / "records_manifest.csv.gz")
        record_lengths = record_manifest.set_index("relative_path")["n_samples"]
        end_limit = metadata["record_id"].map(record_lengths)
        boundaries_ok = bool(
            (
                (metadata["start_sample"] >= 0)
                & (
                    metadata["end_sample"] - metadata["start_sample"]
                    == self.config.window_size
                )
                & (metadata["start_sample"] % self.config.stride == 0)
                & (metadata["end_sample"] <= end_limit)
            ).all()
        )
        _require(boundaries_ok, f"[{split}] Có window vượt biên record hoặc sai stride/độ dài")

        return {
            "split": split,
            "windows": len(metadata),
            "negative_windows": int((labels == 0).sum()),
            "positive_windows": int((labels == 1).sum()),
            "all_windows_loss_enabled": True,
            "finite_tensor": True,
            "valid_record_boundaries": True,
            "labels_equivalent_to_m2_6": True,
            "groups_equivalent_to_m2_6": True,
            "metadata_equivalent_to_m2_6": True,
        }

    def verify_all(self) -> pd.DataFrame:
        """Kiểm tra ba split, leakage và hai cách kiểm tra event coverage."""

        rows = [self.verify_split(split) for split in SPLITS]
        subjects = {}
        for split in SPLITS:
            metadata = pd.read_csv(
                self.config.authoritative_dir
                / f"final_binary_window_metadata_{split}.csv.gz",
                usecols=["subject_id"],
            )
            subjects[split] = set(metadata["subject_id"])
        for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
            overlap = subjects[left] & subjects[right]
            _require(
                not overlap,
                f"Subject leakage giữa {left} và {right}: {sorted(overlap)}",
            )
        all_subjects = set.union(*subjects.values())
        _require(
            len(all_subjects) == 38,
            f"Frozen split phải có 38 subject, nhận {len(all_subjects)}",
        )

        stored = pd.read_csv(self.config.authoritative_dir / "event_coverage.csv")
        required_coverage = {
            "split",
            "fall_events",
            "covered_events",
            "uncovered_events",
            "coverage_pct",
        }
        _require(
            required_coverage.issubset(stored.columns),
            "event_coverage.csv thiếu cột bắt buộc",
        )
        _require(
            set(stored["split"]) == set(SPLITS),
            f"event_coverage.csv phải có {SPLITS}, nhận {stored['split'].tolist()}",
        )
        _require(
            (stored["coverage_pct"] == 100.0).all(),
            "Stored event_coverage.csv không đạt 100% cho mọi split",
        )

        recomputed = self.recompute_event_coverage()
        stored_indexed = stored.set_index("split")
        recomputed_indexed = recomputed.set_index("split")
        for split in SPLITS:
            for stored_column, recomputed_column in (
                ("fall_events", "recomputed_fall_events"),
                ("covered_events", "recomputed_covered_events"),
                ("uncovered_events", "recomputed_uncovered_events"),
            ):
                _require(
                    int(stored_indexed.loc[split, stored_column])
                    == int(recomputed_indexed.loc[split, recomputed_column]),
                    f"[{split}] Stored {stored_column} không khớp phép tính lại độc lập",
                )
            _require(
                float(recomputed_indexed.loc[split, "recomputed_coverage_pct"]) == 100.0,
                f"[{split}] Event coverage tính lại không đạt 100%",
            )

        result = pd.DataFrame(rows)
        result["stored_event_coverage_pct"] = result["split"].map(
            stored_indexed["coverage_pct"]
        )
        result["recomputed_event_coverage_pct"] = result["split"].map(
            recomputed_indexed["recomputed_coverage_pct"]
        )
        return result

    def recompute_event_coverage(self) -> pd.DataFrame:
        """Tính lại coverage từ event manifest và ground-truth window metadata.

        Phép tính này không đọc ``event_coverage.csv`` và không dùng dự đoán mô hình.
        """

        event_path = self.config.authoritative_dir / "fall_events.csv.gz"
        _require(event_path.is_file(), f"Thiếu FALL event manifest: {event_path}", FileNotFoundError)
        events = pd.read_csv(event_path)
        required_event_columns = {
            "event_index",
            "split",
            "record_id",
            "start_sample",
            "end_sample",
            "positive_window_count",
            "covered_by_positive_window",
        }
        missing = required_event_columns - set(events.columns)
        _require(not missing, f"FALL event manifest thiếu cột: {sorted(missing)}")
        _require(set(events["split"]) == set(SPLITS), "FALL event manifest thiếu split")

        rows = []
        for split in SPLITS:
            metadata = pd.read_csv(
                self.config.authoritative_dir
                / f"final_binary_window_metadata_{split}.csv.gz",
                usecols=[
                    "record_id",
                    "start_sample",
                    "end_sample",
                    "fall_fraction",
                ],
            )
            metadata["recomputed_y"] = (
                metadata["fall_fraction"] >= self.config.fall_fraction_threshold
            ).astype(np.int8)
            positive = metadata[metadata["recomputed_y"] == 1]
            positive_by_record = {
                record_id: frame for record_id, frame in positive.groupby("record_id")
            }
            split_events = events[events["split"] == split]
            covered_count = 0
            for event in split_events.itertuples(index=False):
                windows = positive_by_record.get(event.record_id)
                if windows is None:
                    overlap_count = 0
                else:
                    overlap_count = int(
                        (
                            (windows["start_sample"] < event.end_sample)
                            & (windows["end_sample"] > event.start_sample)
                        ).sum()
                    )
                covered = overlap_count > 0
                _require(
                    overlap_count == int(event.positive_window_count),
                    f"[{split}] Event {event.event_index}: positive_window_count "
                    f"stored={event.positive_window_count}, tính lại={overlap_count}",
                )
                _require(
                    covered == bool(event.covered_by_positive_window),
                    f"[{split}] Event {event.event_index}: cờ coverage trong manifest sai",
                )
                covered_count += int(covered)
            total = len(split_events)
            rows.append(
                {
                    "split": split,
                    "recomputed_fall_events": total,
                    "recomputed_covered_events": covered_count,
                    "recomputed_uncovered_events": total - covered_count,
                    "recomputed_coverage_pct": 100 * covered_count / total if total else 0.0,
                }
            )
        return pd.DataFrame(rows)

    def _validate_static_config(self) -> None:
        required_files = [
            self.config.m2_dir / "preprocessing_config.json",
            self.config.m2_dir / "split_subjects.json",
            self.config.m2_dir / "scaler.npz",
            self.config.authoritative_dir / "final_binary_config.json",
        ]
        for path in required_files:
            _require(path.is_file(), f"Thiếu file cấu hình bắt buộc: {path}", FileNotFoundError)
        source_config = json.loads(
            (self.config.m2_dir / "preprocessing_config.json").read_text()
        )
        final_config = json.loads(
            (self.config.authoritative_dir / "final_binary_config.json").read_text()
        )
        split_config = json.loads(
            (self.config.m2_dir / "split_subjects.json").read_text()
        )
        with np.load(self.config.m2_dir / "scaler.npz") as scaler:
            channels = tuple(scaler["channels"].tolist())
            mean = scaler["mean"]
            std = scaler["std"]

        _require(
            split_config.get("seed") == self.config.subject_split_seed,
            "Subject split seed không khớp: "
            f"artifact={split_config.get('seed')}, runtime={self.config.subject_split_seed}",
        )
        _require(
            source_config.get("sampling_rate_hz") == self.config.sampling_rate_hz,
            "Sampling rate không khớp: "
            f"artifact={source_config.get('sampling_rate_hz')}, "
            f"runtime={self.config.sampling_rate_hz}",
        )
        _require(
            source_config.get("selected_window_size_samples") == self.config.window_size,
            "Window size không khớp: "
            f"artifact={source_config.get('selected_window_size_samples')}, "
            f"runtime={self.config.window_size}",
        )
        _require(
            source_config.get("stride_samples") == self.config.stride,
            "Stride không khớp: "
            f"artifact={source_config.get('stride_samples')}, runtime={self.config.stride}",
        )
        _require(
            tuple(source_config.get("channels", ())) == channels == self.config.channels,
            "Thứ tự sáu kênh không khớp giữa config, scaler và runtime",
        )
        gyro_conversion = source_config.get("conversion", {}).get("ITG3200", "")
        _require(
            gyro_conversion.startswith("raw / 14.375"),
            f"ITG3200 conversion không hợp lệ: {gyro_conversion!r}",
        )
        _require(
            self.config.itg3200_lsb_per_deg_s == 14.375,
            "Runtime ITG3200 sensitivity phải là 14.375 LSB/(°/s), nhận "
            f"{self.config.itg3200_lsb_per_deg_s}",
        )
        _require(
            self.config.fall_fraction_threshold == 0.10,
            "Runtime fall_fraction threshold phải là 0.10, nhận "
            f"{self.config.fall_fraction_threshold}",
        )
        _require(
            final_config.get("loss_mask_name") == "final_binary_training_loss_mask",
            "M2.6 config không dùng final_binary_training_loss_mask",
        )
        _require(
            "all windows enabled" in final_config.get("training_loss_rule", ""),
            "M2.6 config không bật loss cho toàn bộ window",
        )
        expected_scaler_shape = (len(self.config.channels),)
        _require(
            mean.shape == std.shape == expected_scaler_shape,
            f"Scaler mean/std phải có shape {expected_scaler_shape}",
        )
        _require(np.isfinite(mean).all(), "Scaler mean chứa NaN hoặc Inf")
        _require(np.isfinite(std).all(), "Scaler std chứa NaN hoặc Inf")
        _require((std > 0).all(), "Scaler std phải dương ở mọi kênh")

    @staticmethod
    def _validate_split_name(split: str) -> None:
        if split not in SPLITS:
            raise ValueError(f"Split phải thuộc {SPLITS}, nhận được {split!r}")
