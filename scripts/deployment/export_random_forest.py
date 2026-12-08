"""Export RF M3 bằng emlearn và đối chiếu score trên toàn bộ Validation.

Chạy từ thư mục gốc bằng ``python -m scripts.deployment.export_random_forest``.
Cần emlearn 0.23.2 trên PYTHONPATH; không cần cài vào .venv của M3.
Không fit mô hình, không đọc Test và không ghi đè output đã tồn tại.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
from time import perf_counter

import joblib
import numpy as np

from src.feature_engineering import FEATURE_NAMES, extract_features
from src.final_binary_pipeline import FinalBinaryPipeline, PipelineConfig


MODEL_NAME = "fall_model"
LOCKED_THRESHOLD = 0.3224545942621212
EXPECTED_VALIDATION_WINDOWS = 24600
EXPECTED_TREES = 150
MAX_SCORE_ERROR_ALLOWED = 0.01
HOST_SOURCE = Path(__file__).with_name("verify_fall_model.c")


def require(condition: bool, message: str) -> None:
    if not bool(condition):
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def protected_hashes(root: Path) -> dict[str, str]:
    """Lưu dấu các artifact đã nghiệm thu; script không được thay đổi chúng."""

    paths = [
        *sorted((root / "artifacts").glob("**/*.joblib")),
        *sorted((root / "artifacts").glob("**/*.pth")),
        *sorted((root / "artifacts/evaluation").glob("*.json")),
        root / "data/processed/m2_w200_s100/scaler.json",
        root / "data/processed/m2_w200_s100/scaler.npz",
        root / "data/processed/m2_6_final_binary_all_windows_w200_s100/final_binary_config.json",
        root / "data/processed/m2_6_final_binary_all_windows_w200_s100/final_binary_targets_validation.npz",
    ]
    return {str(path.relative_to(root)): sha256(path) for path in paths}


def build_input(features: np.ndarray) -> str:
    """Chín chữ số đủ để float32 đi qua văn bản và quay lại đúng giá trị."""

    return "\n".join(
        " ".join(format(float(value), ".9g") for value in row)
        for row in features
    ) + "\n"


def example(metadata, index: int, python_score: float, c_score: float) -> dict[str, object]:
    row = metadata.iloc[index]
    return {
        "window_index": index,
        "subject_id": str(row["subject_id"]),
        "record_id": str(row["record_id"]),
        "start_sample": int(row["start_sample"]),
        "end_sample": int(row["end_sample"]),
        "sklearn_score": python_score,
        "c_score": c_score,
        "absolute_error": abs(python_score - c_score),
        "sklearn_label": int(python_score >= LOCKED_THRESHOLD),
        "c_label": int(c_score >= LOCKED_THRESHOLD),
    }


def run(project_root: Path, output_dir: Path, compiler: str) -> dict[str, object]:
    try:
        import emlearn
    except ImportError as error:
        raise RuntimeError(
            "Thiếu emlearn; cài riêng bằng pip --no-deps --target /tmp/... emlearn==0.23.2 "
            "và đặt thư mục đó trên PYTHONPATH"
        ) from error

    require(emlearn.__version__ == "0.23.2", "Cần emlearn đúng phiên bản 0.23.2")
    require(HOST_SOURCE.is_file(), f"Thiếu chương trình C: {HOST_SOURCE}")
    header_output = output_dir / "fall_model.h"
    json_output = output_dir / "export_validation.json"
    for path in (header_output, json_output):
        if path.exists():
            raise FileExistsError(f"Không ghi đè artifact đã tồn tại: {path}")

    before_hashes = protected_hashes(project_root)
    bundle = joblib.load(project_root / "artifacts/random_forest/rf_baseline.joblib")
    model = bundle["model"]
    require(bundle["feature_names"] == FEATURE_NAMES, "Sai thứ tự 34 feature trong checkpoint")
    require(model.n_features_in_ == len(FEATURE_NAMES) == 34, "Checkpoint không có 34 feature")
    require(len(model.estimators_) == EXPECTED_TREES, "Checkpoint không có 150 cây")
    require(np.array_equal(model.classes_, [0, 1]), "Checkpoint classes_ phải là [0,1]")
    require(bundle["train_windows"] == 104401, "Checkpoint Train window count sai")
    require(bundle["validation_windows"] == EXPECTED_VALIDATION_WINDOWS, "Checkpoint Validation count sai")
    positive_class_index = int(np.flatnonzero(model.classes_ == 1)[0])

    threshold_json = json.loads(
        (project_root / "artifacts/evaluation/validation_threshold_analysis.json")
        .read_text(encoding="utf-8")
    )
    selected_threshold = threshold_json["models"]["random_forest"]["recall_at_least_95"]["threshold"]
    require(selected_threshold == LOCKED_THRESHOLD, "Threshold khóa không khớp JSON Validation")

    split_json = json.loads(
        (project_root / "data/processed/m2_w200_s100/split_subjects.json")
        .read_text(encoding="utf-8")
    )
    train_subjects = set(split_json["splits"]["train"])
    validation_subjects = set(split_json["splits"]["validation"])
    require(not train_subjects.intersection(validation_subjects), "Subject leakage Train/Validation")

    print("Đang export 150 cây với emlearn 0.23.2...", flush=True)
    c_model = emlearn.convert(model, method="inline", dtype="float", leaf_bits=8)
    with tempfile.TemporaryDirectory(prefix="fall-rf-host-") as temporary:
        temp_dir = Path(temporary)
        temp_header = temp_dir / "fall_model.h"
        generated_code = c_model.save(name=MODEL_NAME, file=str(temp_header), include_proba=True)
        signature = re.search(
            r"int fall_model_predict_proba\(const float \*features, "
            r"int32_t features_length, float \*out, int out_length\)",
            generated_code,
        )
        require(signature is not None, "Không tìm thấy API predict_proba(float*) trong mã C")
        require("#include <eml_trees.h>" not in generated_code, "Inline code có dependency emlearn C")

        binary = temp_dir / "verify_fall_model"
        compile_command = [
            compiler, "-std=c99", "-Os", str(HOST_SOURCE),
            "-I", str(temp_dir), "-o", str(binary), "-lm",
        ]
        print("Đang biên dịch chương trình host...", flush=True)
        compile_start = perf_counter()
        compilation = subprocess.run(
            compile_command, capture_output=True, text=True, timeout=300, check=False
        )
        compile_seconds = perf_counter() - compile_start
        if compilation.returncode != 0:
            raise RuntimeError(f"Biên dịch C thất bại:\n{compilation.stderr[-5000:]}")
        compiler_version = subprocess.run(
            [compiler, "--version"], capture_output=True, text=True, check=True
        ).stdout.splitlines()[0]
        size_result = subprocess.run(
            ["size", str(binary)], capture_output=True, text=True, check=False
        )

        print("Đang đối chiếu toàn bộ 24.600 window Validation...", flush=True)
        pipeline = FinalBinaryPipeline(PipelineConfig.from_project_root(project_root))
        validation = pipeline.load_split("validation")
        require(len(validation.X) == EXPECTED_VALIDATION_WINDOWS, "Sai số window Validation")
        require(validation.loss_mask.all(), "Validation phải giữ toàn bộ window")
        require(set(validation.metadata["subject_id"]) == validation_subjects, "Subject Validation sai split")
        features = extract_features(validation.X)
        require(features.shape == (EXPECTED_VALIDATION_WINDOWS, 34), "Sai shape feature Validation")
        require(features.dtype == np.float32 and np.isfinite(features).all(), "Feature không phải float32 hữu hạn")
        python_scores = model.predict_proba(features)[:, positive_class_index]
        require(np.isfinite(python_scores).all(), "Score scikit-learn chứa NaN/Inf")

        host_start = perf_counter()
        host = subprocess.run(
            [str(binary)], input=build_input(features), capture_output=True,
            text=True, timeout=300, check=False,
        )
        host_wall_seconds = perf_counter() - host_start
        if host.returncode != 0:
            raise RuntimeError(f"Chương trình host thất bại:\n{host.stderr[-5000:]}")
        lines = host.stdout.splitlines()
        require(len(lines) == len(python_scores), "Số dòng score C không khớp Validation")
        score_and_label = np.array(
            [line.split(",") for line in lines], dtype=np.float64
        )
        c_scores = score_and_label[:, 0]
        c_labels = score_and_label[:, 1].astype(np.int8)
        require(np.isfinite(c_scores).all(), "Score C chứa NaN/Inf")
        require(np.all((c_scores >= 0.0) & (c_scores <= 1.0)), "Score C ngoài [0,1]")
        require(np.array_equal(c_labels, (c_scores >= LOCKED_THRESHOLD).astype(np.int8)),
                "Nhãn C không khớp score/threshold khóa")
        python_labels = (python_scores >= LOCKED_THRESHOLD).astype(np.int8)
        errors = np.abs(python_scores - c_scores)
        differing = np.flatnonzero(python_labels != c_labels)
        nearest = np.argsort(np.abs(python_scores - LOCKED_THRESHOLD))[:20]

        near_counts = {}
        for distance in (0.001, 0.005, 0.01):
            selected = np.abs(python_scores - LOCKED_THRESHOLD) <= distance
            near_counts[str(distance)] = {
                "windows": int(selected.sum()),
                "changed_labels": int(np.sum(python_labels[selected] != c_labels[selected])),
                "max_absolute_error": float(np.max(errors[selected])) if selected.any() else None,
            }

        model_only_match = re.search(
            r"model_only_seconds=([0-9.]+);windows=([0-9]+)", host.stderr
        )
        require(model_only_match is not None, "Thiếu thống kê thời gian từ chương trình C")
        require(int(model_only_match.group(2)) == EXPECTED_VALIDATION_WINDOWS, "Host đo sai số window")
        model_only_seconds = float(model_only_match.group(1))

        result = {
            "scope": "M4.1 Ubuntu export và đối chiếu Validation; không dùng Test",
            "export": {
                "emlearn_version": emlearn.__version__,
                "method": "inline", "dtype": "float", "leaf_bits": 8,
                "voting": "soft; leaf class proportions quantized to 8 bits",
                "c_probability_signature": signature.group(0),
                "classes": model.classes_.tolist(),
                "fall_class_index": positive_class_index,
                "trees": len(model.estimators_),
                "feature_names": list(FEATURE_NAMES),
                "locked_threshold": LOCKED_THRESHOLD,
                "source_header_bytes": temp_header.stat().st_size,
                "source_header_sha256": sha256(temp_header),
                "c_dependencies": ["stdint.h", "standard C library for host verifier"],
            },
            "host": {
                "compiler": compiler_version,
                "compile_command": compile_command,
                "compile_seconds": compile_seconds,
                "binary_bytes": binary.stat().st_size,
                "size_output": size_result.stdout.strip() if size_result.returncode == 0 else None,
                "model_only_seconds_all_windows": model_only_seconds,
                "model_only_mean_ms_per_window": model_only_seconds * 1000 / len(c_scores),
                "host_wall_seconds_including_text_io": host_wall_seconds,
            },
            "validation": {
                "windows": len(c_scores),
                "mean_absolute_score_error": float(errors.mean()),
                "max_absolute_score_error": float(errors.max()),
                "changed_labels": len(differing),
                "matching_labels": int(len(c_scores) - len(differing)),
                "label_match_fraction": float(1.0 - len(differing) / len(c_scores)),
                "near_threshold_counts": near_counts,
                "closest_to_threshold": [
                    example(validation.metadata, int(i), float(python_scores[i]), float(c_scores[i]))
                    for i in nearest
                ],
                "changed_label_examples": [
                    example(validation.metadata, int(i), float(python_scores[i]), float(c_scores[i]))
                    for i in differing
                ],
            },
            "criteria": {
                "max_absolute_score_error_allowed": MAX_SCORE_ERROR_ALLOWED,
                "zero_changed_labels_required": True,
                "prediction_equivalence_pass": bool(
                    len(differing) == 0 and errors.max() <= MAX_SCORE_ERROR_ALLOWED
                ),
            },
            "protected_artifact_sha256_before_after_equal": before_hashes == protected_hashes(project_root),
        }
        require(result["protected_artifact_sha256_before_after_equal"], "Artifact M2/M3 đã thay đổi")

        output_dir.mkdir(parents=True, exist_ok=True)
        with header_output.open("x", encoding="utf-8") as target:
            target.write(generated_code)
        with json_output.open("x", encoding="utf-8") as target:
            json.dump(result, target, ensure_ascii=False, indent=2)
            target.write("\n")
    print(json.dumps({
        "header": str(header_output), "validation_json": str(json_output),
        "source_bytes": result["export"]["source_header_bytes"],
        "binary_bytes": result["host"]["binary_bytes"],
        "validation": {k: result["validation"][k] for k in (
            "windows", "mean_absolute_score_error", "max_absolute_score_error",
            "changed_labels", "matching_labels")},
        "prediction_equivalence_pass": result["criteria"]["prediction_equivalence_pass"],
    }, ensure_ascii=False, indent=2), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", type=Path,
                        default=Path("artifacts/deployment/random_forest"))
    parser.add_argument("--cc", default="gcc")
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    result = run(root, output, args.cc)
    if not result["criteria"]["prediction_equivalence_pass"]:
        raise SystemExit("Prediction equivalence: FAIL; xem export_validation.json")


if __name__ == "__main__":
    main()
