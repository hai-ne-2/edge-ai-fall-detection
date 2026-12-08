"""Mô hình CNN1D baseline nhận trực tiếp window cảm biến (batch, 200, 6)."""

from __future__ import annotations

import torch
from torch import nn


class CNN1DFallDetector(nn.Module):
    """CNN1D bốn lớp tích chập cho bài toán FALL/NOT FALL."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(6, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3200, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Đổi (batch, 200, 6) thành (batch, 6, 200) và trả về logit."""

        if x.ndim != 3 or x.shape[1:] != (200, 6):
            raise ValueError(f"Input phải có shape (batch, 200, 6), nhận {tuple(x.shape)}")
        x = x.permute(0, 2, 1)
        return self.classifier(self.features(x))


def count_trainable_parameters(model: nn.Module) -> int:
    """Đếm số tham số được optimizer cập nhật."""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


__all__ = ["CNN1DFallDetector", "count_trainable_parameters"]
