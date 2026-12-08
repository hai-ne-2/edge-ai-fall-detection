"""Tiện ích đọc SisFall và xây dựng dữ liệu cửa sổ cho M2.

Module này không sửa dữ liệu gốc, không tạo nhãn bằng ngưỡng tín hiệu và không
huấn luyện mô hình. Temporal annotation là nguồn nhãn duy nhất.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


FS_HZ = 200
LABEL_NAMES = {0: "BKG", 1: "ALERT", 2: "FALL"}
CHANNEL_NAMES = ("ax_g", "ay_g", "az_g", "wx_deg_s", "wy_deg_s", "wz_deg_s")
ITG3200_LSB_PER_DPS = 14.375
MISMATCHED_PAIR = Path("SE15/D17_SE15_R01.txt")

# Năm file này có sensor nhưng không có annotation và sai subject trong filename.
UNANNOTATED_RECORDS = tuple(
    Path(f"SA15/D17_SE15_R{trial:02d}.txt") for trial in range(1, 6)
)


@dataclass(frozen=True)
class ProjectPaths:
    """Các đường dẫn dữ liệu trong workspace."""

    root: Path
    sensor_root: Path
    label_root: Path


def find_project_paths(start: Path | None = None) -> ProjectPaths:
    """Tìm project root từ thư mục hiện tại hoặc một thư mục con."""

    start = (start or Path.cwd()).resolve()
    for candidate in (start, *start.parents):
        sensor_root = candidate / "SisFall_dataset" / "SisFall_dataset"
        label_root = candidate / "SisFall_enhanced" / "SisFall_temporally_annotated"
        if sensor_root.is_dir() and label_root.is_dir():
            return ProjectPaths(candidate, sensor_root, label_root)
    raise FileNotFoundError("Không tìm thấy thư mục dữ liệu SisFall trong các thư mục cha")


def read_sensor_raw(path: Path) -> np.ndarray:
    """Đọc một file sensor thành mảng int32 có đúng 9 cột.

    Dòng whitespace cuối file được bỏ qua tự nhiên bởi ``np.fromstring``.
    """

    rows = []
    for line_number, line in enumerate(path.read_text(encoding="ascii").splitlines(), start=1):
        text = line.strip()
        if not text:
            continue
        if not text.endswith(";"):
            raise ValueError(f"{path}:{line_number} thiếu dấu ';' cuối dòng")
        row = text[:-1]
        if row.count(",") != 8:
            raise ValueError(f"{path}:{line_number} không có đúng 9 cột")
        rows.append(row)
    values = np.fromstring(",".join(rows), sep=",", dtype=np.int32)
    if values.size == 0 or values.size % 9 != 0:
        raise ValueError(f"{path}: không thể reshape {values.size} giá trị thành 9 cột")
    return values.reshape(-1, 9)


def convert_six_channels(raw: np.ndarray, dtype=np.float32) -> np.ndarray:
    """Đổi sáu cột đầu sang g và độ/giây.

    - ADXL345: 32 g / 2^13 = 1/256 g mỗi count.
    - ITG3200: raw / 14.375 LSB/(độ/giây), theo datasheet InvenSense.
    """

    if raw.ndim != 2 or raw.shape[1] != 9:
        raise ValueError(f"Sensor phải có shape (n, 9), nhận được {raw.shape}")
    converted = np.empty((len(raw), 6), dtype=dtype)
    converted[:, :3] = raw[:, :3] / 256.0
    converted[:, 3:] = raw[:, 3:6] / ITG3200_LSB_PER_DPS
    return converted


def read_labels(path: Path) -> np.ndarray:
    """Đọc temporal labels và chỉ chấp nhận 0/1/2."""

    labels = np.atleast_1d(np.loadtxt(path, dtype=np.int8))
    unexpected = set(np.unique(labels).tolist()) - {0, 1, 2}
    if unexpected:
        raise ValueError(f"{path}: nhãn không hợp lệ {sorted(unexpected)}")
    return labels


def valid_relative_paths(label_root: Path) -> list[Path]:
    """Trả về đúng 4.499 đường dẫn có annotation và không lệch độ dài theo M0."""

    paths = sorted(label_root.glob("S[AE][0-9][0-9]/*.txt"))
    relative = [path.relative_to(label_root) for path in paths]
    return [path for path in relative if path != MISMATCHED_PAIR]


def verify_pair_lengths(paths: ProjectPaths, relative_paths: Iterable[Path]) -> pd.DataFrame:
    """Kiểm tra số mẫu sensor và annotation cho mọi cặp."""

    rows = []
    for relative_path in relative_paths:
        sensor_count = len(read_sensor_raw(paths.sensor_root / relative_path))
        label_count = len(read_labels(paths.label_root / relative_path))
        rows.append(
            {
                "relative_path": str(relative_path),
                "sensor_samples": sensor_count,
                "label_samples": label_count,
                "length_match": sensor_count == label_count,
            }
        )
    return pd.DataFrame(rows)


def make_subject_split(seed: int = 42) -> dict[str, list[str]]:
    """Chia 38 subject theo nhóm tuổi với tỷ lệ 26/6/6.

    SA được chia 15/4/4 và SE được chia 11/2/2. Việc shuffle hai nhóm riêng
    bảo đảm train/validation/test đều có người trẻ và người lớn tuổi.
    """

    rng = np.random.default_rng(seed)
    young = np.array([f"SA{i:02d}" for i in range(1, 24)])
    elderly = np.array([f"SE{i:02d}" for i in range(1, 16)])
    rng.shuffle(young)
    rng.shuffle(elderly)
    return {
        "train": sorted(young[:15].tolist() + elderly[:11].tolist()),
        "validation": sorted(young[15:19].tolist() + elderly[11:13].tolist()),
        "test": sorted(young[19:].tolist() + elderly[13:].tolist()),
    }


def split_lookup(subject_split: dict[str, list[str]]) -> dict[str, str]:
    """Đổi danh sách split thành subject -> split và kiểm tra không trùng."""

    lookup = {}
    for split, subjects in subject_split.items():
        for subject in subjects:
            if subject in lookup:
                raise ValueError(f"Subject {subject} xuất hiện ở nhiều split")
            lookup[subject] = split
    if len(lookup) != 38:
        raise ValueError(f"Cần 38 subject, nhận được {len(lookup)}")
    return lookup


def build_record_manifest(
    paths: ProjectPaths,
    relative_paths: Iterable[Path],
    subject_split: dict[str, list[str]],
    verify_lengths: bool = True,
) -> pd.DataFrame:
    """Tạo manifest record, gắn split trước khi tạo cửa sổ."""

    lookup = split_lookup(subject_split)
    rows = []
    for record_index, relative_path in enumerate(relative_paths):
        subject = relative_path.parent.name
        labels = read_labels(paths.label_root / relative_path)
        sensor_samples = len(read_sensor_raw(paths.sensor_root / relative_path)) if verify_lengths else len(labels)
        if sensor_samples != len(labels):
            raise ValueError(
                f"{relative_path}: {sensor_samples} sensor != {len(labels)} labels"
            )
        counts = np.bincount(labels, minlength=3)
        activity = relative_path.name[:3]
        rows.append(
            {
                "record_index": record_index,
                "relative_path": str(relative_path),
                "subject_id": subject,
                "activity": activity,
                "record_type": "ADL" if activity.startswith("D") else "Fall",
                "split": lookup[subject],
                "n_samples": len(labels),
                "bkg_samples": int(counts[0]),
                "alert_samples": int(counts[1]),
                "fall_samples": int(counts[2]),
            }
        )
    return pd.DataFrame(rows)


def fit_standard_scaler(
    paths: ProjectPaths,
    train_records: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fit mean/std trên từng mẫu gốc của train, trước khi tạo cửa sổ."""

    total = np.zeros(6, dtype=np.float64)
    total_square = np.zeros(6, dtype=np.float64)
    sample_count = 0
    for relative_path in train_records["relative_path"]:
        raw = read_sensor_raw(paths.sensor_root / relative_path)
        signal = convert_six_channels(raw, dtype=np.float64)
        total += signal.sum(axis=0)
        total_square += np.square(signal).sum(axis=0)
        sample_count += len(signal)
    mean = total / sample_count
    variance = np.maximum(total_square / sample_count - np.square(mean), 0.0)
    std = np.sqrt(variance)
    if np.any(std == 0):
        raise ValueError("Có kênh train có độ lệch chuẩn bằng 0")
    return mean, std, sample_count


def window_label_from_counts(counts: np.ndarray, window_size: int) -> np.ndarray:
    """Gán nhãn cửa sổ theo quy tắc phân cấp của Musci et al.

    1. FALL nếu ít nhất 10% mẫu là FALL.
    2. Nếu không FALL, ALERT khi ALERT chiếm đa số tuyệt đối (>50%).
    3. Các cửa sổ còn lại là BKG.
    """

    if counts.ndim != 2 or counts.shape[1] != 3:
        raise ValueError("counts phải có shape (n_windows, 3)")
    fall_minimum = int(np.ceil(0.10 * window_size))
    labels = np.zeros(len(counts), dtype=np.int8)
    is_fall = counts[:, 2] >= fall_minimum
    is_alert = (~is_fall) & (counts[:, 1] > window_size / 2)
    labels[is_alert] = 1
    labels[is_fall] = 2
    return labels


def window_starts(n_samples: int, window_size: int, stride: int) -> np.ndarray:
    """Tạo start index; không padding và không vượt qua biên record."""

    if n_samples < window_size:
        return np.empty(0, dtype=np.int32)
    return np.arange(0, n_samples - window_size + 1, stride, dtype=np.int32)


def label_counts_for_windows(
    labels: np.ndarray,
    starts: np.ndarray,
    window_size: int,
) -> np.ndarray:
    """Đếm BKG/ALERT/FALL trong mỗi cửa sổ bằng cumulative sums."""

    counts = np.empty((len(starts), 3), dtype=np.int32)
    for label in range(3):
        cumulative = np.r_[0, np.cumsum(labels == label, dtype=np.int64)]
        counts[:, label] = cumulative[starts + window_size] - cumulative[starts]
    return counts


def contiguous_fall_segments(labels: np.ndarray) -> list[tuple[int, int]]:
    """Trả về các đoạn FALL dạng [start, end) trong một record."""

    is_fall = labels == 2
    padded = np.r_[False, is_fall, False]
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(changes[::2].tolist(), changes[1::2].tolist()))


def covered_fall_events(
    segments: list[tuple[int, int]],
    starts: np.ndarray,
    window_labels: np.ndarray,
    window_size: int,
) -> tuple[int, int, int]:
    """Đếm event FALL được ít nhất một cửa sổ FALL bao phủ.

    Trả về ``(total, covered, missed_short)``, trong đó short nghĩa là event
    ngắn hơn ngưỡng 10% của cửa sổ.
    """

    fall_starts = starts[window_labels == 2]
    threshold = int(np.ceil(0.10 * window_size))
    covered = 0
    missed_short = 0
    for event_start, event_end in segments:
        overlaps = (fall_starts < event_end) & (fall_starts + window_size > event_start)
        event_covered = bool(np.any(overlaps))
        covered += event_covered
        if not event_covered and event_end - event_start < threshold:
            missed_short += 1
    return len(segments), covered, missed_short


def summarize_window_config(
    paths: ProjectPaths,
    records: pd.DataFrame,
    window_size: int,
    stride: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tính thống kê cửa sổ và coverage FALL cho từng split."""

    window_rows = []
    event_rows = []
    for row in records.itertuples(index=False):
        labels = read_labels(paths.label_root / row.relative_path)
        starts = window_starts(len(labels), window_size, stride)
        counts = label_counts_for_windows(labels, starts, window_size)
        assigned = window_label_from_counts(counts, window_size)
        majority = np.argmax(counts, axis=1).astype(np.int8)
        mixed = (counts > 0).sum(axis=1) >= 2
        three_labels = (counts > 0).sum(axis=1) == 3
        binary_usable = counts[:, 1] == 0
        window_rows.append(
            {
                "split": row.split,
                "windows": len(starts),
                "bkg_windows": int(np.sum(assigned == 0)),
                "alert_windows": int(np.sum(assigned == 1)),
                "fall_windows": int(np.sum(assigned == 2)),
                "mixed_windows": int(mixed.sum()),
                "three_label_windows": int(three_labels.sum()),
                "binary_usable_windows": int(binary_usable.sum()),
            }
        )
        segments = contiguous_fall_segments(labels)
        total, covered, missed_short = covered_fall_events(
            segments, starts, assigned, window_size
        )
        _, majority_covered, _ = covered_fall_events(
            segments, starts, majority, window_size
        )
        event_rows.append(
            {
                "split": row.split,
                "fall_events": total,
                "covered_events": covered,
                "majority_covered_events": majority_covered,
                "missed_short_events": missed_short,
            }
        )

    windows = pd.DataFrame(window_rows).groupby("split", as_index=False).sum()
    events = pd.DataFrame(event_rows).groupby("split", as_index=False).sum()
    for frame in (windows, events):
        frame.insert(0, "stride", stride)
        frame.insert(0, "window_size", window_size)
    windows["mixed_window_pct"] = 100 * windows["mixed_windows"] / windows["windows"]
    windows["binary_usable_pct"] = 100 * windows["binary_usable_windows"] / windows["windows"]
    events["event_coverage_pct"] = 100 * events["covered_events"] / events["fall_events"]
    events["majority_event_coverage_pct"] = (
        100 * events["majority_covered_events"] / events["fall_events"]
    )
    return windows, events


def diagnostic_channel_stats(
    paths: ProjectPaths,
    records: pd.DataFrame,
    mean: np.ndarray,
    std: np.ndarray,
) -> pd.DataFrame:
    """Kiểm tra min/max, saturation và |z|>6; không xóa hay clip mẫu."""

    # Giới hạn raw theo datasheet của hai sensor được chọn.
    lower = np.array([-4096, -4096, -4096, -32768, -32768, -32768])
    upper = np.array([4095, 4095, 4095, 32767, 32767, 32767])
    rows = []
    for split, group in records.groupby("split"):
        raw_min = np.full(6, np.iinfo(np.int32).max, dtype=np.int64)
        raw_max = np.full(6, np.iinfo(np.int32).min, dtype=np.int64)
        saturation = np.zeros(6, dtype=np.int64)
        extreme_z = np.zeros(6, dtype=np.int64)
        total = 0
        for relative_path in group["relative_path"]:
            raw = read_sensor_raw(paths.sensor_root / relative_path)[:, :6]
            signal = convert_six_channels(
                np.c_[raw, np.zeros((len(raw), 3), dtype=raw.dtype)],
                dtype=np.float64,
            )
            raw_min = np.minimum(raw_min, raw.min(axis=0))
            raw_max = np.maximum(raw_max, raw.max(axis=0))
            saturation += ((raw <= lower) | (raw >= upper)).sum(axis=0)
            extreme_z += (np.abs((signal - mean) / std) > 6).sum(axis=0)
            total += len(raw)
        for i, channel in enumerate(CHANNEL_NAMES):
            scale = 1 / 256.0 if i < 3 else 1 / ITG3200_LSB_PER_DPS
            rows.append(
                {
                    "split": split,
                    "channel": channel,
                    "samples": total,
                    "raw_min": int(raw_min[i]),
                    "raw_max": int(raw_max[i]),
                    "physical_min": raw_min[i] * scale,
                    "physical_max": raw_max[i] * scale,
                    "saturation_samples": int(saturation[i]),
                    "saturation_pct": 100 * saturation[i] / total,
                    "abs_z_gt_6_samples": int(extreme_z[i]),
                    "abs_z_gt_6_pct": 100 * extreme_z[i] / total,
                }
            )
    return pd.DataFrame(rows)


def save_window_dataset(
    paths: ProjectPaths,
    records: pd.DataFrame,
    split: str,
    mean: np.ndarray,
    std: np.ndarray,
    output_dir: Path,
    window_size: int = 200,
    stride: int = 100,
) -> dict[str, int | float | str]:
    """Tạo và lưu một split cửa sổ chuẩn hóa.

    ``X`` chỉ chứa sáu kênh tín hiệu, không chứa subject/record ID. Metadata được
    lưu cả dạng mảng số trong NPZ và CSV gzip để dễ kiểm tra.
    """

    split_records = records[records["split"] == split].sort_values("record_index")
    n_windows = int(
        sum(
            max(0, (int(n) - window_size) // stride + 1)
            for n in split_records["n_samples"]
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    x = np.empty((n_windows, window_size, 6), dtype=np.float32)
    y_multiclass = np.empty(n_windows, dtype=np.int8)
    y_binary = np.empty(n_windows, dtype=np.int8)
    binary_loss_mask = np.empty(n_windows, dtype=bool)
    label_fraction = np.empty((n_windows, 3), dtype=np.float32)
    record_index_array = np.empty(n_windows, dtype=np.int32)
    subject_index_array = np.empty(n_windows, dtype=np.int16)
    start_sample = np.empty(n_windows, dtype=np.int32)
    end_sample = np.empty(n_windows, dtype=np.int32)

    all_subjects = sorted(records["subject_id"].unique())
    subject_to_index = {subject: i for i, subject in enumerate(all_subjects)}
    metadata_parts = []
    offset = 0
    fall_minimum = int(np.ceil(0.10 * window_size))
    mean32 = np.asarray(mean, dtype=np.float32)
    std32 = np.asarray(std, dtype=np.float32)

    for row in split_records.itertuples(index=False):
        relative_path = Path(row.relative_path)
        raw = read_sensor_raw(paths.sensor_root / relative_path)
        labels = read_labels(paths.label_root / relative_path)
        if len(raw) != len(labels):
            raise ValueError(f"{relative_path}: sensor và label lệch độ dài")
        signal = convert_six_channels(raw, dtype=np.float32)
        signal = ((signal - mean32) / std32).astype(np.float32, copy=False)

        starts = window_starts(len(labels), window_size, stride)
        counts = label_counts_for_windows(labels, starts, window_size)
        assigned = window_label_from_counts(counts, window_size)
        usable_binary = counts[:, 1] == 0
        binary = (counts[:, 2] >= fall_minimum).astype(np.int8)
        positions = starts[:, None] + np.arange(window_size, dtype=np.int32)[None, :]
        stop = offset + len(starts)

        x[offset:stop] = signal[positions]
        y_multiclass[offset:stop] = assigned
        y_binary[offset:stop] = binary
        binary_loss_mask[offset:stop] = usable_binary
        label_fraction[offset:stop] = counts / window_size
        record_index_array[offset:stop] = int(row.record_index)
        subject_index_array[offset:stop] = subject_to_index[row.subject_id]
        start_sample[offset:stop] = starts
        end_sample[offset:stop] = starts + window_size

        metadata_parts.append(
            pd.DataFrame(
                {
                    "window_index": np.arange(offset, stop, dtype=np.int64),
                    "subject_id": row.subject_id,
                    "record_index": int(row.record_index),
                    "record_id": row.relative_path,
                    "activity": row.activity,
                    "start_sample": starts,
                    "end_sample": starts + window_size,
                    "start_s": starts / FS_HZ,
                    "end_s": (starts + window_size) / FS_HZ,
                    "bkg_fraction": counts[:, 0] / window_size,
                    "alert_fraction": counts[:, 1] / window_size,
                    "fall_fraction": counts[:, 2] / window_size,
                    "y_multiclass": assigned,
                    "y_binary": binary,
                    "binary_loss_mask": usable_binary,
                }
            )
        )
        offset = stop

    if offset != n_windows:
        raise RuntimeError(f"Đã ghi {offset} window nhưng dự kiến {n_windows}")

    npz_path = output_dir / f"{split}.npz"
    np.savez_compressed(
        npz_path,
        X=x,
        y_multiclass=y_multiclass,
        y_binary=y_binary,
        binary_loss_mask=binary_loss_mask,
        label_fraction=label_fraction,
        record_index=record_index_array,
        subject_index=subject_index_array,
        start_sample=start_sample,
        end_sample=end_sample,
    )
    metadata = pd.concat(metadata_parts, ignore_index=True)
    metadata_path = output_dir / f"window_metadata_{split}.csv.gz"
    metadata.to_csv(metadata_path, index=False, compression="gzip")

    summary = {
        "split": split,
        "windows": n_windows,
        "bkg_windows": int(np.sum(y_multiclass == 0)),
        "alert_windows": int(np.sum(y_multiclass == 1)),
        "fall_windows": int(np.sum(y_multiclass == 2)),
        "binary_usable_windows": int(binary_loss_mask.sum()),
        "npz_path": str(npz_path.relative_to(paths.root)),
        "metadata_path": str(metadata_path.relative_to(paths.root)),
    }

    # Giải phóng mảng lớn trước khi tạo split tiếp theo trong pipeline.
    del x, metadata, metadata_parts
    gc.collect()
    return summary


def summarize_binary_baseline(
    paths: ProjectPaths,
    records: pd.DataFrame,
    output_dir: Path,
    splits: tuple[str, ...] = ("train", "validation"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Thống kê loss mask và coverage FALL event cho baseline nhị phân A.

    Một event được giữ nếu có ít nhất một window ``y_multiclass=FALL`` giao với
    event và ``binary_loss_mask=True``. Hàm chỉ đọc nhãn/metadata, không train.
    """

    mask_rows = []
    event_rows = []
    for split in splits:
        with np.load(output_dir / f"{split}.npz") as data:
            window_labels = data["y_multiclass"]
            loss_mask = data["binary_loss_mask"]
            for label, label_name in LABEL_NAMES.items():
                selected = window_labels == label
                total = int(selected.sum())
                usable = int((selected & loss_mask).sum())
                mask_rows.append(
                    {
                        "split": split,
                        "y_multiclass": label,
                        "label_name": label_name,
                        "total_windows": total,
                        "valid_for_binary_loss": usable,
                        "masked_windows": total - usable,
                        "masked_pct": 100 * (total - usable) / total if total else 0.0,
                    }
                )

        metadata = pd.read_csv(output_dir / f"window_metadata_{split}.csv.gz")
        valid_fall_windows = metadata[
            (metadata["y_multiclass"] == 2) & metadata["binary_loss_mask"]
        ]
        split_records = records[records["split"] == split]
        counters = {
            "all": [0, 0],
            "previous_BKG": [0, 0],
            "previous_ALERT": [0, 0],
        }
        for row in split_records.itertuples(index=False):
            labels = read_labels(paths.label_root / row.relative_path)
            record_windows = valid_fall_windows[
                valid_fall_windows["record_id"] == row.relative_path
            ]
            for event_start, event_end in contiguous_fall_segments(labels):
                previous = int(labels[event_start - 1]) if event_start > 0 else -1
                key = "previous_BKG" if previous == 0 else "previous_ALERT"
                overlaps = (
                    (record_windows["start_sample"] < event_end)
                    & (record_windows["end_sample"] > event_start)
                )
                covered = bool(overlaps.any())
                counters["all"][0] += 1
                counters["all"][1] += covered
                counters[key][0] += 1
                counters[key][1] += covered

        for group, (total_events, covered_events) in counters.items():
            event_rows.append(
                {
                    "split": split,
                    "event_group": group,
                    "fall_events": total_events,
                    "events_with_valid_fall_window": covered_events,
                    "events_without_valid_fall_window": total_events - covered_events,
                    "coverage_pct": 100 * covered_events / total_events if total_events else 0.0,
                }
            )

    return pd.DataFrame(mask_rows), pd.DataFrame(event_rows)

