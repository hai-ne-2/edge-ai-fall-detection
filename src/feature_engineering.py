"""Trích xuất 34 đặc trưng thống kê từ window cảm biến đã chuẩn hóa.

Module này chỉ biến đổi tensor ``X`` của M2.6. Nó không đọc nhãn, metadata,
temporal fractions hoặc thông tin subject/record.
"""

from __future__ import annotations

import numpy as np


WINDOW_SIZE = 200
CHANNEL_NAMES = ("ax", "ay", "az", "wx", "wy", "wz")

FEATURE_NAMES = [
    f"{channel}_{statistic}"
    for channel in CHANNEL_NAMES
    for statistic in ("mean", "std", "min", "max")
] + [
    "acc_magnitude_mean",
    "acc_magnitude_std",
    "acc_magnitude_max",
    "gyro_magnitude_mean",
    "gyro_magnitude_std",
    "gyro_magnitude_max",
    "acc_change_rate_mean",
    "acc_change_rate_max",
    "gyro_change_rate_mean",
    "gyro_change_rate_max",
]


def _validate_input(
    X: np.ndarray,
    sampling_rate_hz: float,
    batch_size: int,
) -> tuple[float, int]:
    """Kiểm tra shape và tham số, trả về các giá trị đã chuẩn hóa kiểu."""

    if not isinstance(X, np.ndarray):
        raise TypeError(f"X phải là numpy.ndarray, nhận {type(X).__name__}")
    if X.ndim != 3 or X.shape[1:] != (WINDOW_SIZE, len(CHANNEL_NAMES)):
        raise ValueError(
            "X phải có shape (N, 200, 6), "
            f"nhận được {X.shape}"
        )
    if not np.issubdtype(X.dtype, np.number) or np.issubdtype(
        X.dtype, np.complexfloating
    ):
        raise TypeError(f"X phải có dtype số thực, nhận {X.dtype}")

    if isinstance(sampling_rate_hz, (bool, np.bool_)):
        raise TypeError("sampling_rate_hz phải là số dương")
    try:
        sampling_rate = float(sampling_rate_hz)
    except (TypeError, ValueError) as error:
        raise TypeError("sampling_rate_hz phải là số dương") from error
    if not np.isfinite(sampling_rate) or sampling_rate <= 0:
        raise ValueError("sampling_rate_hz phải là số hữu hạn và lớn hơn 0")

    if isinstance(batch_size, (bool, np.bool_)) or not isinstance(
        batch_size, (int, np.integer)
    ):
        raise TypeError("batch_size phải là số nguyên dương")
    normalized_batch_size = int(batch_size)
    if normalized_batch_size <= 0:
        raise ValueError("batch_size phải lớn hơn 0")

    return sampling_rate, normalized_batch_size


def extract_features(
    X: np.ndarray,
    sampling_rate_hz: float = 200,
    batch_size: int = 1024,
) -> np.ndarray:
    """Chuyển tensor ``(N, 200, 6)`` thành ma trận ``(N, 34)`` float32.

    Các phép tính dùng tín hiệu đã chuẩn hóa trong ``X``. Hàm xử lý từng batch,
    giữ nguyên thứ tự window và không thay đổi mảng đầu vào.
    """

    sampling_rate, normalized_batch_size = _validate_input(
        X, sampling_rate_hz, batch_size
    )
    n_windows = len(X)
    features = np.empty((n_windows, len(FEATURE_NAMES)), dtype=np.float32)
    dt = 1.0 / sampling_rate

    for start in range(0, n_windows, normalized_batch_size):
        stop = min(start + normalized_batch_size, n_windows)

        # Tính bằng float64 để giảm sai số tích lũy, sau đó lưu output float32.
        batch = np.asarray(X[start:stop], dtype=np.float64)
        if not np.isfinite(batch).all():
            raise ValueError(f"X chứa NaN hoặc Inf trong batch [{start}:{stop}]")

        channel_statistics = np.stack(
            (
                batch.mean(axis=1),
                batch.std(axis=1, ddof=0),
                batch.min(axis=1),
                batch.max(axis=1),
            ),
            axis=2,
        ).reshape(len(batch), 24)

        acceleration = batch[:, :, :3]
        gyroscope = batch[:, :, 3:]
        acceleration_magnitude = np.linalg.norm(acceleration, axis=2)
        gyroscope_magnitude = np.linalg.norm(gyroscope, axis=2)

        magnitude_statistics = np.column_stack(
            (
                acceleration_magnitude.mean(axis=1),
                acceleration_magnitude.std(axis=1, ddof=0),
                acceleration_magnitude.max(axis=1),
                gyroscope_magnitude.mean(axis=1),
                gyroscope_magnitude.std(axis=1, ddof=0),
                gyroscope_magnitude.max(axis=1),
            )
        )

        acceleration_change_rate = (
            np.linalg.norm(np.diff(acceleration, axis=1), axis=2) / dt
        )
        gyroscope_change_rate = (
            np.linalg.norm(np.diff(gyroscope, axis=1), axis=2) / dt
        )
        change_rate_statistics = np.column_stack(
            (
                acceleration_change_rate.mean(axis=1),
                acceleration_change_rate.max(axis=1),
                gyroscope_change_rate.mean(axis=1),
                gyroscope_change_rate.max(axis=1),
            )
        )

        batch_features = np.column_stack(
            (channel_statistics, magnitude_statistics, change_rate_statistics)
        )
        if not np.isfinite(batch_features).all():
            raise ValueError(
                f"Đặc trưng chứa NaN hoặc Inf trong batch [{start}:{stop}]"
            )
        features[start:stop] = batch_features.astype(np.float32, copy=False)

    if features.shape != (n_windows, 34):
        raise RuntimeError(
            f"Output phải có shape ({n_windows}, 34), nhận {features.shape}"
        )
    return features


__all__ = ["FEATURE_NAMES", "extract_features"]
