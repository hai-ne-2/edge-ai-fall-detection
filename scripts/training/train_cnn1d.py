"""Huấn luyện CNN1D baseline trên toàn bộ Train và đánh giá Validation M2.6."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import random
import resource
from time import perf_counter

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from src.cnn1d_model import CNN1DFallDetector, count_trainable_parameters
from src.final_binary_pipeline import FinalBinaryPipeline, PipelineConfig


TRAIN_CONFIG = {
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "weight_decay": 0.0001,
    "batch_size": 64,
    "max_epochs": 30,
    "early_stopping_patience": 5,
    "seed": 42,
    "threshold": 0.5,
    "loss": "BCEWithLogitsLoss",
}
EXPECTED_WINDOWS = {"train": 104401, "validation": 24600}
EXPECTED_PARAMETERS = 227585


def _require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise ValueError(message)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _peak_rss_mib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, float | int]]:
    """Đánh giá không gradient và trả về loss, xác suất, nhãn, metrics."""

    model.eval()
    total_loss = 0.0
    total_samples = 0
    probability_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []

    with torch.inference_mode():
        for inputs, targets in data_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(inputs)
            _require(logits.shape == targets.shape, "Logit và target khác shape")
            _require(torch.isfinite(logits).all(), "Validation logit chứa NaN/Inf")
            loss = criterion(logits, targets)
            _require(torch.isfinite(loss), "Validation loss chứa NaN/Inf")

            batch_size = len(inputs)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            probabilities = torch.sigmoid(logits)
            probability_parts.append(probabilities.cpu().numpy().reshape(-1))
            target_parts.append(targets.cpu().numpy().reshape(-1).astype(np.int8))

    _require(total_samples == len(data_loader.dataset), "Validation bỏ sót window")
    probabilities = np.concatenate(probability_parts)
    targets = np.concatenate(target_parts)
    predictions = (probabilities >= TRAIN_CONFIG["threshold"]).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(targets, predictions, labels=[0, 1]).ravel()
    metrics: dict[str, float | int] = {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "precision_fall": float(
            precision_score(targets, predictions, zero_division=0)
        ),
        "recall_fall": float(recall_score(targets, predictions, zero_division=0)),
        "f1_fall": float(f1_score(targets, predictions, zero_division=0)),
        "accuracy": float(accuracy_score(targets, predictions)),
        "average_precision": float(average_precision_score(targets, probabilities)),
        "false_positive_rate": float(fp / (tn + fp)),
        "missed_fall_windows": int(fn),
        "false_alarm_windows": int(fp),
    }
    return total_loss / total_samples, probabilities, targets, metrics


def train_and_evaluate(project_root: Path, output_path: Path) -> dict[str, object]:
    """Chạy đúng một baseline CNN1D và lưu checkpoint best epoch."""

    if output_path.exists():
        raise FileExistsError(f"Không ghi đè checkpoint đã tồn tại: {output_path}")

    total_start = perf_counter()
    seed = int(TRAIN_CONFIG["seed"])
    _set_seed(seed)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = (
        torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    pipeline = FinalBinaryPipeline(PipelineConfig.from_project_root(project_root))
    train_dataset = pipeline.load_split("train")
    validation_dataset = pipeline.load_split("validation")
    _require(len(train_dataset.X) == EXPECTED_WINDOWS["train"], "Sai số Train window")
    _require(
        len(validation_dataset.X) == EXPECTED_WINDOWS["validation"],
        "Sai số Validation window",
    )
    _require(train_dataset.loss_mask.all(), "Train phải dùng toàn bộ window")
    _require(validation_dataset.loss_mask.all(), "Validation phải dùng toàn bộ window")
    _require(np.isfinite(train_dataset.X).all(), "Train X chứa NaN/Inf")
    _require(np.isfinite(validation_dataset.X).all(), "Validation X chứa NaN/Inf")

    train_subjects = set(train_dataset.metadata["subject_id"])
    validation_subjects = set(validation_dataset.metadata["subject_id"])
    _require(
        not (train_subjects & validation_subjects),
        "Subject leakage giữa Train và Validation",
    )
    y_train = train_dataset.y.copy()
    y_validation = validation_dataset.y.copy()
    negative_count = int(np.count_nonzero(y_train == 0))
    positive_count = int(np.count_nonzero(y_train == 1))
    _require(
        (negative_count, positive_count) == (101495, 2906),
        f"Class counts Train ngoài dự kiến: {(negative_count, positive_count)}",
    )
    pos_weight_value = negative_count / positive_count

    train_tensor_dataset = TensorDataset(
        torch.from_numpy(train_dataset.X),
        torch.from_numpy(y_train.astype(np.float32)).unsqueeze(1),
    )
    validation_tensor_dataset = TensorDataset(
        torch.from_numpy(validation_dataset.X),
        torch.from_numpy(y_validation.astype(np.float32)).unsqueeze(1),
    )
    _require(
        train_tensor_dataset.tensors[0].shape == (104401, 200, 6),
        "Train tensor sai shape",
    )
    _require(
        validation_tensor_dataset.tensors[0].shape == (24600, 200, 6),
        "Validation tensor sai shape",
    )

    generator = torch.Generator().manual_seed(seed)
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_tensor_dataset,
        batch_size=TRAIN_CONFIG["batch_size"],
        shuffle=True,
        drop_last=False,
        num_workers=0,
        pin_memory=pin_memory,
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_tensor_dataset,
        batch_size=TRAIN_CONFIG["batch_size"],
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=pin_memory,
    )

    model = CNN1DFallDetector().to(device)
    parameter_count = count_trainable_parameters(model)
    _require(
        parameter_count == EXPECTED_PARAMETERS,
        f"Số tham số phải là {EXPECTED_PARAMETERS}, nhận {parameter_count}",
    )
    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    _require(
        torch.allclose(criterion.pos_weight, pos_weight),
        "BCEWithLogitsLoss không giữ đúng pos_weight",
    )
    optimizer = Adam(
        model.parameters(),
        lr=TRAIN_CONFIG["learning_rate"],
        weight_decay=TRAIN_CONFIG["weight_decay"],
    )

    history: list[dict[str, float | int]] = []
    best_epoch = 0
    best_validation_loss = float("inf")
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    stopping_reason = "reached_max_epochs"

    _sync_device(device)
    training_start = perf_counter()
    for epoch in range(1, int(TRAIN_CONFIG["max_epochs"]) + 1):
        epoch_start = perf_counter()
        model.train()
        train_loss_sum = 0.0
        train_samples = 0

        for inputs, targets in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            _require(logits.shape == targets.shape, "Train logit và target khác shape")
            _require(torch.isfinite(logits).all(), "Train logit chứa NaN/Inf")
            loss = criterion(logits, targets)
            _require(torch.isfinite(loss), "Train loss chứa NaN/Inf")
            loss.backward()
            optimizer.step()

            batch_size = len(inputs)
            train_loss_sum += float(loss.item()) * batch_size
            train_samples += batch_size

        _require(
            train_samples == EXPECTED_WINDOWS["train"],
            f"Epoch {epoch} không dùng đủ Train window: {train_samples}",
        )
        train_loss = train_loss_sum / train_samples
        validation_loss, _, _, validation_metrics = _evaluate(
            model, validation_loader, criterion, device
        )
        _sync_device(device)
        epoch_seconds = perf_counter() - epoch_start
        epoch_result: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "precision_fall": validation_metrics["precision_fall"],
            "recall_fall": validation_metrics["recall_fall"],
            "f1_fall": validation_metrics["f1_fall"],
            "seconds": epoch_seconds,
        }
        history.append(epoch_result)
        print(json.dumps(epoch_result, ensure_ascii=False), flush=True)

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state_dict = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= int(
                TRAIN_CONFIG["early_stopping_patience"]
            ):
                stopping_reason = (
                    f"early_stopping_after_{epochs_without_improvement}_epochs_"
                    "without_validation_loss_improvement"
                )
                break

    _sync_device(device)
    training_seconds = perf_counter() - training_start
    _require(best_state_dict is not None and best_epoch > 0, "Không có best epoch")
    model.load_state_dict(best_state_dict)

    final_validation_start = perf_counter()
    final_validation_loss, final_probabilities, final_targets, final_metrics = _evaluate(
        model, validation_loader, criterion, device
    )
    _sync_device(device)
    final_validation_seconds = perf_counter() - final_validation_start
    _require(
        np.array_equal(final_targets, y_validation),
        "Thứ tự nhãn Validation thay đổi trong DataLoader",
    )
    _require(
        np.isclose(final_validation_loss, best_validation_loss, rtol=1e-6, atol=1e-7),
        "Validation loss sau load best state không khớp best epoch",
    )

    architecture = [
        "Conv1d(6,32,kernel_size=5,padding=2)+ReLU",
        "Conv1d(32,32,kernel_size=3,padding=1)+ReLU",
        "MaxPool1d(2)",
        "Conv1d(32,64,kernel_size=3,padding=1)+ReLU",
        "Conv1d(64,64,kernel_size=3,padding=1)+ReLU",
        "MaxPool1d(2)",
        "Flatten",
        "Linear(3200,64)+ReLU",
        "Dropout(0.3)",
        "Linear(64,1)",
    ]
    checkpoint = {
        "state_dict": copy.deepcopy(best_state_dict),
        "architecture": architecture,
        "train_config": dict(TRAIN_CONFIG),
        "trainable_parameters": parameter_count,
        "pos_weight": pos_weight_value,
        "best_epoch": best_epoch,
        "best_validation_loss": best_validation_loss,
        "stopping_reason": stopping_reason,
        "training_history": history,
        "validation_metrics": final_metrics,
        "label_mapping": {"NOT_FALL": 0, "FALL": 1},
        "channel_order": list(pipeline.config.channels),
        "input_shape": [200, 6],
        "seed": seed,
        "pytorch_version": torch.__version__,
        "device_used": str(device),
        "device_name": device_name,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output_path)

    loaded_checkpoint = torch.load(output_path, map_location=device, weights_only=False)
    reloaded_model = CNN1DFallDetector().to(device)
    reloaded_model.load_state_dict(loaded_checkpoint["state_dict"])
    reload_loss, reload_probabilities, reload_targets, reload_metrics = _evaluate(
        reloaded_model, validation_loader, criterion, device
    )
    _require(np.array_equal(reload_targets, final_targets), "Reload đổi nhãn Validation")
    _require(
        np.array_equal(reload_probabilities, final_probabilities),
        "Reload model cho xác suất không nhất quán",
    )
    _require(reload_loss == final_validation_loss, "Reload model cho loss khác")
    _require(reload_metrics == final_metrics, "Reload model cho metrics khác")

    gpu_peak_allocated_mib = (
        torch.cuda.max_memory_allocated(device) / 1024**2
        if device.type == "cuda"
        else 0.0
    )
    gpu_peak_reserved_mib = (
        torch.cuda.max_memory_reserved(device) / 1024**2
        if device.type == "cuda"
        else 0.0
    )
    result = {
        "artifact_path": str(output_path),
        "artifact_size_bytes": output_path.stat().st_size,
        "device": str(device),
        "device_name": device_name,
        "pytorch_version": torch.__version__,
        "trainable_parameters": parameter_count,
        "train_windows": EXPECTED_WINDOWS["train"],
        "validation_windows": EXPECTED_WINDOWS["validation"],
        "negative_train_windows": negative_count,
        "positive_train_windows": positive_count,
        "pos_weight": pos_weight_value,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "stopping_reason": stopping_reason,
        "best_validation_loss": best_validation_loss,
        "history": history,
        "training_seconds": training_seconds,
        "final_validation_seconds": final_validation_seconds,
        "total_seconds": perf_counter() - total_start,
        "peak_rss_mib": _peak_rss_mib(),
        "peak_gpu_allocated_mib": gpu_peak_allocated_mib,
        "peak_gpu_reserved_mib": gpu_peak_reserved_mib,
        "subject_leakage": False,
        "all_train_windows_used_each_epoch": True,
        "test_loaded": False,
        "reload_consistency": True,
        "validation_metrics": final_metrics,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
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
        default=Path("artifacts/cnn1d/cnn1d_best.pth"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    output_path = args.output_path
    if not output_path.is_absolute():
        output_path = project_root / output_path
    train_and_evaluate(project_root, output_path.resolve())


if __name__ == "__main__":
    main()
