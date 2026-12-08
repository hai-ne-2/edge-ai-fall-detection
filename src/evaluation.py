"""Các phép tính score và sự kiện dùng chung cho Validation/Test.

Không fit mô hình, không chọn threshold và không ghi artifact.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.cnn1d_model import CNN1DFallDetector, count_trainable_parameters
from src.fall_detection_data import FS_HZ, contiguous_fall_segments, find_project_paths, read_labels
from src.feature_engineering import FEATURE_NAMES, extract_features
from src.final_binary_pipeline import PipelineConfig


def _require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise ValueError(message)


def build_alarm_episodes(
    metadata: pd.DataFrame,
    predictions: np.ndarray,
) -> pd.DataFrame:
    """Gộp predicted-positive windows chồng lấn trong cùng record.

    Khoảng thời gian dùng quy ước nửa mở ``[start_sample, end_sample)``.
    Hai window chỉ được gộp khi ``next_start < current_end``. Vì stride là 100
    và window dài 200, điều này gộp các positive window liên tiếp nhưng không
    nối qua một negative window nằm giữa.
    """

    _require(len(metadata) == len(predictions), "Prediction lệch số window")
    _require(
        set(np.unique(predictions).tolist()).issubset({0, 1}),
        "Prediction phải là nhị phân 0/1",
    )
    positive = metadata.loc[
        predictions.astype(bool),
        ["window_index", "subject_id", "record_id", "start_sample", "end_sample"],
    ].sort_values(["record_id", "start_sample", "end_sample"])

    episodes: list[dict[str, object]] = []
    episode_index = 0
    for record_id, windows in positive.groupby("record_id", sort=False):
        subjects = windows["subject_id"].unique()
        _require(len(subjects) == 1, f"Record {record_id} thuộc nhiều subject")
        subject_id = str(subjects[0])
        current: dict[str, object] | None = None

        for window in windows.itertuples(index=False):
            if current is None or int(window.start_sample) >= int(current["end_sample"]):
                if current is not None:
                    episodes.append(current)
                    episode_index += 1
                current = {
                    "episode_index": episode_index,
                    "subject_id": subject_id,
                    "record_id": record_id,
                    "start_sample": int(window.start_sample),
                    "end_sample": int(window.end_sample),
                    "first_window_index": int(window.window_index),
                    "last_window_index": int(window.window_index),
                    "window_count": 1,
                }
            else:
                current["end_sample"] = max(
                    int(current["end_sample"]), int(window.end_sample)
                )
                current["last_window_index"] = int(window.window_index)
                current["window_count"] = int(current["window_count"]) + 1

        if current is not None:
            episodes.append(current)
            episode_index += 1

    columns = [
        "episode_index",
        "subject_id",
        "record_id",
        "start_sample",
        "end_sample",
        "first_window_index",
        "last_window_index",
        "window_count",
    ]
    episode_frame = pd.DataFrame(episodes, columns=columns)
    if not episode_frame.empty:
        episode_frame["start_s"] = episode_frame["start_sample"] / FS_HZ
        episode_frame["end_s"] = episode_frame["end_sample"] / FS_HZ
    return episode_frame

def match_episodes_to_events(
    episodes: pd.DataFrame,
    events: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ghép episode và event cùng record bằng overlap nửa mở có độ dài dương."""

    event_groups = {
        record_id: group for record_id, group in events.groupby("record_id", sort=False)
    }
    episode_rows: list[dict[str, object]] = []
    event_to_episodes: dict[int, list[int]] = {
        int(event_index): [] for event_index in events["event_index"]
    }

    for episode in episodes.itertuples(index=False):
        record_events = event_groups.get(episode.record_id)
        if record_events is None:
            overlapping_ids: list[int] = []
        else:
            overlap = (
                (record_events["start_sample"] < episode.end_sample)
                & (record_events["end_sample"] > episode.start_sample)
            )
            overlapping_ids = [int(value) for value in record_events.loc[overlap, "event_index"]]
        for event_index in overlapping_ids:
            event_to_episodes[event_index].append(int(episode.episode_index))
        row = episode._asdict()
        row["overlapping_event_indices"] = overlapping_ids
        row["is_false_alarm_episode"] = len(overlapping_ids) == 0
        episode_rows.append(row)

    matched_episodes = pd.DataFrame(episode_rows)
    event_rows: list[dict[str, object]] = []
    for event in events.itertuples(index=False):
        episode_indices = event_to_episodes[int(event.event_index)]
        row = event._asdict()
        row["detected"] = len(episode_indices) > 0
        row["overlapping_episode_indices"] = episode_indices
        event_rows.append(row)
    matched_events = pd.DataFrame(event_rows)
    return matched_episodes, matched_events

def verify_events_against_annotations(
    project_root: Path,
    record_manifest: pd.DataFrame,
    events: pd.DataFrame,
) -> dict[str, object]:
    """Tính lại FALL segments từ annotation gốc và so exact với manifest M2.6."""

    paths = find_project_paths(project_root)
    stored_by_record = {
        record_id: [
            (int(row.start_sample), int(row.end_sample))
            for row in group.sort_values("record_event_index").itertuples(index=False)
        ]
        for record_id, group in events.groupby("record_id", sort=False)
    }
    recomputed_count = 0
    for record in record_manifest.itertuples(index=False):
        labels = read_labels(paths.label_root / record.relative_path)
        _require(
            len(labels) == int(record.n_samples),
            f"{record.relative_path}: annotation lệch record manifest",
        )
        recomputed = contiguous_fall_segments(labels)
        stored = stored_by_record.get(record.relative_path, [])
        _require(
            recomputed == stored,
            f"{record.relative_path}: FALL events không khớp annotation gốc",
        )
        recomputed_count += len(recomputed)

    _require(recomputed_count == len(events), "Tổng event tính lại không khớp manifest")
    _require(not events["event_index"].duplicated().any(), "event_index bị trùng")
    _require(
        (events["end_sample"] > events["start_sample"]).all(),
        "Có event rỗng hoặc âm",
    )
    _require(
        np.allclose(events["start_s"], events["start_sample"] / FS_HZ)
        and np.allclose(events["end_s"], events["end_sample"] / FS_HZ),
        "Timestamp event không khớp sample index/200 Hz",
    )
    return {
        "records_checked": int(len(record_manifest)),
        "events_recomputed": int(recomputed_count),
        "exact_match_with_raw_annotations": True,
    }

def verify_window_intervals(
    metadata: pd.DataFrame,
    record_manifest: pd.DataFrame,
) -> None:
    lengths = record_manifest.set_index("relative_path")["n_samples"]
    end_limit = metadata["record_id"].map(lengths)
    _require(not end_limit.isna().any(), "Window có record ngoài manifest Validation")
    _require(
        (
            (metadata["start_sample"] >= 0)
            & (metadata["end_sample"] - metadata["start_sample"] == 200)
            & (metadata["start_sample"] % 100 == 0)
            & (metadata["end_sample"] <= end_limit)
        ).all(),
        "Window sai length/stride hoặc vượt biên record",
    )
    _require(
        np.allclose(metadata["start_s"], metadata["start_sample"] / FS_HZ)
        and np.allclose(metadata["end_s"], metadata["end_sample"] / FS_HZ),
        "Timestamp window không khớp sample index/200 Hz",
    )
    _require(
        np.array_equal(metadata["window_index"], np.arange(len(metadata))),
        "window_index không thẳng hàng với tensor",
    )

def load_scores(
    project_root: Path,
    config: PipelineConfig,
    X_validation: np.ndarray,
    expected_windows: int,
) -> dict[str, np.ndarray]:
    """Tạo scores từ checkpoint mà không cập nhật model/scaler."""

    rf_bundle = joblib.load(project_root / "artifacts/random_forest/rf_baseline.joblib")
    linear_bundle = joblib.load(project_root / "artifacts/svm/linear_svm_baseline.joblib")
    rbf_bundle = joblib.load(project_root / "artifacts/svm/rbf_svm_local_full.joblib")
    for name, bundle in (
        ("Random Forest", rf_bundle),
        ("Linear SVM", linear_bundle),
        ("RBF SVM", rbf_bundle),
    ):
        _require(bundle["feature_names"] == list(FEATURE_NAMES), f"{name}: sai feature order")
        _require(
            np.array_equal(bundle["model"].classes_, np.array([0, 1])),
            f"{name}: model classes không phải [0, 1]",
        )

    X_features = extract_features(X_validation)
    _require(X_features.shape == (expected_windows, 34), "Sai shape feature")
    rf_model = rf_bundle["model"]
    positive_index = int(np.flatnonzero(rf_model.classes_ == 1)[0])
    rf_scores = rf_model.predict_proba(X_features)[:, positive_index]

    scaler_bundle = joblib.load(project_root / "artifacts/svm/feature_scaler.joblib")
    _require(scaler_bundle["fit_split"] == "train", "SVM scaler không fit trên Train")
    _require(scaler_bundle["feature_names"] == list(FEATURE_NAMES), "SVM scaler sai feature order")
    scaler = scaler_bundle["scaler"]
    for name, bundle in (("Linear SVM", linear_bundle), ("RBF SVM", rbf_bundle)):
        bundled_scaler = bundle["scaler"]
        _require(
            np.array_equal(bundled_scaler.mean_, scaler.mean_)
            and np.array_equal(bundled_scaler.scale_, scaler.scale_),
            f"{name}: scaler không khớp authoritative scaler",
        )
    X_scaled = scaler.transform(X_features)
    linear_scores = linear_bundle["model"].decision_function(X_scaled)
    rbf_scores = rbf_bundle["model"].decision_function(X_scaled)

    checkpoint = torch.load(
        project_root / "artifacts/cnn1d/cnn1d_best.pth",
        map_location="cpu",
        weights_only=False,
    )
    _require(checkpoint["input_shape"] == [200, 6], "CNN1D sai input shape")
    _require(checkpoint["channel_order"] == list(config.channels), "CNN1D sai channel order")
    cnn_model = CNN1DFallDetector()
    cnn_model.load_state_dict(checkpoint["state_dict"])
    _require(count_trainable_parameters(cnn_model) == 227585, "CNN1D sai số tham số")
    cnn_model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_validation)),
        batch_size=512,
        shuffle=False,
        num_workers=0,
    )
    cnn_parts: list[np.ndarray] = []
    with torch.inference_mode():
        for (inputs,) in loader:
            logits = cnn_model(inputs)
            _require(torch.isfinite(logits).all(), "CNN1D logits chứa NaN/Inf")
            cnn_parts.append(torch.sigmoid(logits).numpy().reshape(-1))

    scores = {
        "random_forest": np.asarray(rf_scores).reshape(-1),
        "linear_svm": np.asarray(linear_scores).reshape(-1),
        "rbf_svm": np.asarray(rbf_scores).reshape(-1),
        "cnn1d": np.concatenate(cnn_parts),
    }
    for name, values in scores.items():
        _require(values.shape == (expected_windows,), f"{name}: sai score shape")
        _require(np.isfinite(values).all(), f"{name}: score chứa NaN/Inf")
    return scores

def _episode_distribution(episodes: pd.DataFrame) -> dict[str, object]:
    counts = episodes["window_count"].to_numpy(dtype=np.int64)
    distribution = episodes["window_count"].value_counts().sort_index()
    return {
        "minimum": int(np.min(counts)),
        "maximum": int(np.max(counts)),
        "mean": float(np.mean(counts)),
        "median": float(np.median(counts)),
        "counts_by_window_count": {
            str(int(window_count)): int(episode_count)
            for window_count, episode_count in distribution.items()
        },
    }

def evaluate_model_events(
    metadata: pd.DataFrame,
    events: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    expected_window_metrics: dict[str, object] | None,
) -> dict[str, object]:
    predictions = (scores >= threshold).astype(np.int8)
    actual_window_labels = metadata["y_binary"].to_numpy(dtype=np.int8)
    tp = int(np.sum((predictions == 1) & (actual_window_labels == 1)))
    fp = int(np.sum((predictions == 1) & (actual_window_labels == 0)))
    fn = int(np.sum((predictions == 0) & (actual_window_labels == 1)))
    tn = int(np.sum((predictions == 0) & (actual_window_labels == 0)))
    if expected_window_metrics is not None:
        for key, value in (("tp", tp), ("fp", fp), ("fn", fn), ("tn", tn)):
            _require(value == int(expected_window_metrics[key]), f"Window-level {key} lệch M3.8")

    episodes = build_alarm_episodes(metadata, predictions)
    matched_episodes, matched_events = match_episodes_to_events(episodes, events)
    detected_events = int(matched_events["detected"].sum())
    total_events = len(matched_events)
    false_episodes = matched_episodes[matched_episodes["is_false_alarm_episode"]]
    false_by_subject = false_episodes.groupby("subject_id").size().sort_values(ascending=False)
    false_by_record = false_episodes.groupby("record_id").size().sort_values(ascending=False)
    missed = matched_events[~matched_events["detected"]]

    event_episode_counts = matched_events["overlapping_episode_indices"].map(len)
    episode_event_counts = matched_episodes["overlapping_event_indices"].map(len)
    _require(
        matched_events["event_index"].nunique() == total_events,
        "Event bị đếm trùng",
    )
    _require(
        int(episodes["window_count"].sum()) == int(predictions.sum()),
        "Alarm episodes không bao phủ đúng predicted-positive windows",
    )
    _require(
        not episodes.duplicated(["record_id", "episode_index"]).any(),
        "Alarm episode bị trùng",
    )

    return {
        "threshold": float(threshold),
        "predicted_fall_windows": int(predictions.sum()),
        "window_level": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "fall_events_total": int(total_events),
        "fall_events_detected": detected_events,
        "fall_events_missed": int(total_events - detected_events),
        "event_recall": float(detected_events / total_events),
        "alarm_episodes_total": int(len(matched_episodes)),
        "true_alarm_episodes": int((~matched_episodes["is_false_alarm_episode"]).sum()),
        "false_alarm_episodes": int(len(false_episodes)),
        "false_alarm_episodes_by_subject": {
            str(subject): int(count) for subject, count in false_by_subject.items()
        },
        "false_alarm_episodes_by_record": {
            str(record): int(count) for record, count in false_by_record.items()
        },
        "windows_per_alarm_episode": _episode_distribution(matched_episodes),
        "episodes_overlapping_multiple_events": int((episode_event_counts > 1).sum()),
        "events_detected_by_multiple_episodes": int((event_episode_counts > 1).sum()),
        "missed_events": [
            {
                "event_index": int(row.event_index),
                "subject_id": row.subject_id,
                "record_id": row.record_id,
                "activity": row.activity,
                "start_sample": int(row.start_sample),
                "end_sample": int(row.end_sample),
            }
            for row in missed.itertuples(index=False)
        ],
    }
