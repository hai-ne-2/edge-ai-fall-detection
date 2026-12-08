"""Kiểm thử nhỏ cho module trích xuất 34 đặc trưng."""

from __future__ import annotations

import inspect
import unittest

import numpy as np

from src.feature_engineering import FEATURE_NAMES, extract_features


class FeatureEngineeringTests(unittest.TestCase):
    def test_feature_names_are_unique_and_complete(self) -> None:
        self.assertEqual(len(FEATURE_NAMES), 34)
        self.assertEqual(len(set(FEATURE_NAMES)), 34)
        self.assertEqual(FEATURE_NAMES[:4], ["ax_mean", "ax_std", "ax_min", "ax_max"])
        self.assertEqual(FEATURE_NAMES[-4:], [
            "acc_change_rate_mean",
            "acc_change_rate_max",
            "gyro_change_rate_mean",
            "gyro_change_rate_max",
        ])

    def test_valid_input_returns_expected_shape_and_dtype(self) -> None:
        X = np.zeros((3, 200, 6), dtype=np.float32)
        features = extract_features(X, batch_size=2)
        self.assertEqual(features.shape, (3, 34))
        self.assertEqual(features.dtype, np.float32)
        self.assertTrue(np.isfinite(features).all())

    def test_constant_window_statistics(self) -> None:
        channel_values = np.arange(1, 7, dtype=np.float32)
        X = np.broadcast_to(channel_values, (1, 200, 6)).copy()
        features = extract_features(X)

        expected_channel_statistics = []
        for value in channel_values:
            expected_channel_statistics.extend([value, 0.0, value, value])
        acceleration_magnitude = np.linalg.norm(channel_values[:3])
        gyroscope_magnitude = np.linalg.norm(channel_values[3:])
        expected = np.array(
            expected_channel_statistics
            + [
                acceleration_magnitude,
                0.0,
                acceleration_magnitude,
                gyroscope_magnitude,
                0.0,
                gyroscope_magnitude,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(features[0], expected, rtol=1e-6, atol=1e-6)

    def test_linear_window_change_rate(self) -> None:
        X = np.zeros((1, 200, 6), dtype=np.float32)
        time_index = np.arange(200, dtype=np.float32)
        X[0, :, 0] = time_index
        X[0, :, 3] = 2.0 * time_index

        features = extract_features(X, sampling_rate_hz=200)
        np.testing.assert_allclose(
            features[0, -4:],
            np.array([200.0, 200.0, 400.0, 400.0], dtype=np.float32),
        )

    def test_single_changing_channel_magnitude_and_rate(self) -> None:
        X = np.zeros((1, 200, 6), dtype=np.float32)
        signal = 0.5 * np.arange(200, dtype=np.float32)
        X[0, :, 0] = signal

        features = extract_features(X)
        np.testing.assert_allclose(
            features[0, 24:27],
            np.array([signal.mean(), signal.std(ddof=0), signal.max()]),
            rtol=1e-6,
        )
        np.testing.assert_allclose(features[0, 30:32], [100.0, 100.0])

    def test_batch_sizes_are_numerically_consistent(self) -> None:
        rng = np.random.default_rng(42)
        X = rng.normal(size=(7, 200, 6)).astype(np.float32)
        one_by_one = extract_features(X, batch_size=1)
        all_at_once = extract_features(X, batch_size=len(X))
        np.testing.assert_allclose(one_by_one, all_at_once, rtol=1e-6, atol=1e-6)

    def test_input_is_not_modified(self) -> None:
        rng = np.random.default_rng(7)
        X = rng.normal(size=(4, 200, 6)).astype(np.float32)
        original = X.copy()
        extract_features(X, batch_size=2)
        np.testing.assert_array_equal(X, original)

    def test_window_order_is_preserved(self) -> None:
        X = np.zeros((3, 200, 6), dtype=np.float32)
        X[0] = 3.0
        X[1] = -1.0
        X[2] = 8.0
        features = extract_features(X, batch_size=2)
        np.testing.assert_array_equal(features[:, 0], [3.0, -1.0, 8.0])

    def test_invalid_shape_and_non_finite_input_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "shape"):
            extract_features(np.zeros((2, 100, 6), dtype=np.float32))

        X = np.zeros((1, 200, 6), dtype=np.float32)
        X[0, 5, 2] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN hoặc Inf"):
            extract_features(X)

    def test_api_uses_only_sensor_tensor_and_numeric_parameters(self) -> None:
        parameters = tuple(inspect.signature(extract_features).parameters)
        self.assertEqual(parameters, ("X", "sampling_rate_hz", "batch_size"))


if __name__ == "__main__":
    unittest.main()
