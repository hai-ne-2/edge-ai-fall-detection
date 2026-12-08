"""Xuất RF M3 sang C với ngưỡng và xác suất lá đầy đủ, kiểm tra trên Validation.

Chạy: .venv/bin/python -B -m scripts.deployment.export_random_forest_faithful
Chỉ đọc checkpoint/Validation; từ chối ghi đè hai artifact M4.1b đã tồn tại.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile
from time import perf_counter

import joblib
import numpy as np

from scripts.deployment.export_random_forest import build_input, protected_hashes, require, sha256
from src.feature_engineering import FEATURE_NAMES, extract_features
from src.final_binary_pipeline import FinalBinaryPipeline, PipelineConfig


TREE_COUNT = 150
FEATURE_COUNT = 34
VALIDATION_COUNT = 24600
THRESHOLD = 0.3224545942621212
OLD_FAILURES = (3123, 12151)
HERE = Path(__file__).resolve().parent


def generate_header(model) -> tuple[str, list[tuple[int, int]], int]:
    """Mỗi node/leaf giữ vị trí riêng; số hex C99 giữ nguyên bit float64.

    Child >= 0 là chỉ số decision node, child < 0 mã hóa -leaf_index-1.
    Input là float32, được nâng lên double trước phép <= như sklearn tree.
    """

    decisions: list[tuple[int, int, int, float] | None] = []
    leaf_probabilities: list[float] = []
    leaf_origins: list[tuple[int, int]] = []
    roots: list[int] = []
    decision_ids: dict[tuple[int, int], int] = {}
    leaf_ids: dict[tuple[int, int], int] = {}

    for tree_index, estimator in enumerate(model.estimators_):
        tree = estimator.tree_
        require(tree.value.shape[1:] == (1, 2), f"Cây {tree_index} không phải binary")
        for node_id in range(tree.node_count):
            if tree.children_left[node_id] == -1:
                require(tree.children_right[node_id] == -1, "Leaf có right child")
                values = tree.value[node_id, 0]
                require(np.isfinite(values).all() and np.all(values >= 0), "Leaf không hợp lệ")
                require(abs(float(values.sum()) - 1.0) < 1e-12, "Leaf chưa chuẩn hóa")
                leaf_ids[tree_index, node_id] = len(leaf_probabilities)
                leaf_probabilities.append(float(values[1]))
                leaf_origins.append((tree_index, node_id))
            else:
                decision_ids[tree_index, node_id] = len(decisions)
                decisions.append(None)

        def child_code(node_id: int) -> int:
            key = (tree_index, node_id)
            if key in decision_ids:
                return decision_ids[key]
            return -leaf_ids[key] - 1

        roots.append(child_code(0))
        for node_id in range(tree.node_count):
            if tree.children_left[node_id] == -1:
                continue
            feature = int(tree.feature[node_id])
            threshold = float(tree.threshold[node_id])
            require(0 <= feature < FEATURE_COUNT and np.isfinite(threshold), "Split không hợp lệ")
            decisions[decision_ids[tree_index, node_id]] = (
                child_code(int(tree.children_left[node_id])),
                child_code(int(tree.children_right[node_id])),
                feature,
                threshold,
            )

    require(len(roots) == TREE_COUNT and all(row is not None for row in decisions), "Xuất thiếu cây/node")
    lines = [
        "/* Sinh từ checkpoint RF M3; không chỉnh sửa thủ công. */",
        "#ifndef FALL_MODEL_FAITHFUL_H",
        "#define FALL_MODEL_FAITHFUL_H",
        "#include <math.h>",
        "#include <stdint.h>",
        f"#define FALL_MODEL_FEATURE_COUNT {FEATURE_COUNT}",
        f"#define FALL_MODEL_TREE_COUNT {TREE_COUNT}",
        "typedef struct { int32_t left; int32_t right; uint8_t feature; double threshold; } FallDecision;",
        f"static const FallDecision fall_decisions[{len(decisions)}] = {{",
    ]
    for row in decisions:
        left, right, feature, threshold = row  # type: ignore[misc]
        lines.append(f"  {{{left}, {right}, {feature}, {threshold.hex()}}},")
    lines += [
        "};",
        f"static const double fall_leaf_probability[{len(leaf_probabilities)}] = {{",
    ]
    lines.extend(f"  {probability.hex()}," for probability in leaf_probabilities)
    lines += [
        "};",
        f"static const int32_t fall_roots[{TREE_COUNT}] = {{",
        "  " + ", ".join(map(str, roots)),
        "};",
        "static inline int32_t fall_model_leaf_index(const float *features, int tree_index) {",
        "  int32_t node_index = fall_roots[tree_index];",
        "  while (node_index >= 0) {",
        "    const FallDecision *node = &fall_decisions[node_index];",
        "    node_index = ((double)features[node->feature] <= node->threshold) ? node->left : node->right;",
        "  }",
        "  return -node_index - 1;",
        "}",
        "static inline double fall_model_predict_proba(const float *features, int32_t length) {",
        f"  if (features == 0 || length != {FEATURE_COUNT}) return NAN;",
        "  double sum = 0.0;",
        f"  for (int tree = 0; tree < {TREE_COUNT}; tree++) {{",
        "    sum += fall_leaf_probability[fall_model_leaf_index(features, tree)];",
        "  }",
        f"  return sum / {TREE_COUNT}.0;",
        "}",
        "static inline int fall_model_leaf_indices(const float *features, int32_t length, int32_t *out) {",
        f"  if (features == 0 || out == 0 || length != {FEATURE_COUNT}) return -1;",
        f"  for (int tree = 0; tree < {TREE_COUNT}; tree++) out[tree] = fall_model_leaf_index(features, tree);",
        "  return 0;",
        "}",
        "#endif",
    ]
    return "\n".join(lines) + "\n", leaf_origins, len(decisions)


def old_quantized_leaf(values: np.ndarray) -> tuple[int, int]:
    """Đúng phép lượng tử hóa trong emlearn 0.23.2, chỉ để audit bản M4.1."""

    return tuple((np.round(values * 254) / 254 * 255).astype(np.uint8).tolist())


def old_leaf_offsets(model) -> tuple[dict[tuple[int, int], int], list[tuple[int, int]]]:
    """Ánh xạ original leaf ID sang offset lá đã deduplicate của emlearn."""

    unique: dict[tuple[int, int], int] = {}
    mapping: dict[tuple[int, int], int] = {}
    for tree_index, estimator in enumerate(model.estimators_):
        tree = estimator.tree_
        for node_id in range(tree.node_count):
            if tree.children_left[node_id] == -1:
                continue
            for child in (int(tree.children_left[node_id]), int(tree.children_right[node_id])):
                if tree.children_left[child] != -1:
                    continue
                quantized = old_quantized_leaf(tree.value[child, 0])
                if quantized not in unique:
                    unique[quantized] = len(unique)
                mapping[tree_index, child] = unique[quantized]
    return mapping, list(unique)


def old_path(tree, features: np.ndarray) -> tuple[int, list[dict[str, object]]]:
    """Mô phỏng đúng literal 6 chữ số và dấu < trong header emlearn M4.1."""

    node_id = 0
    changed_branches = []
    while tree.children_left[node_id] != -1:
        feature = int(tree.feature[node_id])
        original = float(tree.threshold[node_id])
        exported = np.float32(float(f"{original:.6f}"))
        value = float(features[feature])
        sklearn_left = value <= original
        old_c_left = bool(features[feature] < exported)
        if sklearn_left != old_c_left:
            changed_branches.append({
                "node_id": node_id,
                "feature_index": feature,
                "feature_name": FEATURE_NAMES[feature],
                "input_float32": value,
                "sklearn_threshold_float64": original,
                "emlearn_threshold_float32": float(exported),
                "sklearn_go_left": sklearn_left,
                "emlearn_go_left": old_c_left,
            })
        node_id = int(tree.children_left[node_id] if old_c_left else tree.children_right[node_id])
    return node_id, changed_branches


def old_leaf_diagnostic_source() -> str:
    """Chương trình tạm đọc offset lá thật từ 150 hàm C emlearn đã sinh."""

    calls = []
    for tree in range(TREE_COUNT):
        separator = "\\n" if tree == TREE_COUNT - 1 else ","
        calls.append(
            f'    int leaf_{tree} = fall_model_tree_{tree}(features, {FEATURE_COUNT});'
            f' printf("%d:%u{separator}", leaf_{tree}, '
            f'fall_model_leaves[2 * leaf_{tree} + 1]);'
        )
    return "\n".join([
        "#include <stdio.h>", '#include "fall_model.h"',
        "int main(void) {",
        f"  float features[{FEATURE_COUNT}];",
        "  for (int row = 0; row < 2; row++) {",
        f'    for (int i = 0; i < {FEATURE_COUNT}; i++) if (scanf("%f", &features[i]) != 1) return 2;',
        *calls,
        "  }",
        "  return 0;",
        "}",
    ]) + "\n"


def compile_c(compiler: str, source: Path, include_dir: Path, binary: Path, optimize: str = "-Os") -> float:
    command = [compiler, "-std=c99", optimize, str(source), "-I", str(include_dir), "-o", str(binary), "-lm"]
    start = perf_counter()
    result = subprocess.run(command, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(f"Biên dịch {source.name} thất bại:\n{result.stderr[-4000:]}")
    return perf_counter() - start


def read_scores(binary: Path, payload: str, expected: int, measure_rss: bool = False):
    command = [str(binary)]
    if measure_rss:
        command = ["/usr/bin/time", "-f", "peak_rss_kib=%M", str(binary)]
    start = perf_counter()
    result = subprocess.run(command, input=payload, capture_output=True, text=True, timeout=300)
    wall = perf_counter() - start
    if result.returncode != 0:
        raise RuntimeError(f"Host {binary.name} thất bại:\n{result.stderr[-2000:]}")
    lines = result.stdout.splitlines()
    require(len(lines) == expected, f"{binary.name}: số dòng score sai")
    values = np.array([line.split(",") for line in lines], dtype=np.float64)
    scores = values[:, 0]
    labels = values[:, 1].astype(np.int8)
    require(np.isfinite(scores).all() and np.all((0 <= scores) & (scores <= 1)), "Score C không hợp lệ")
    require(np.array_equal(labels, (scores >= THRESHOLD).astype(np.int8)), "C dùng sai threshold")
    rss = re.search(r"peak_rss_kib=(\d+)", result.stderr)
    timing = re.search(r"model_only_seconds=([0-9.]+);windows=(\d+)", result.stderr)
    require(timing is not None and int(timing.group(2)) == expected, "Thống kê host không hợp lệ")
    return scores, labels, wall, float(timing.group(1)), int(rss.group(1)) if rss else None


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    return {
        "tn": int(np.sum((y_true == 0) & (y_pred == 0))),
        "fp": int(np.sum((y_true == 0) & (y_pred == 1))),
        "fn": int(np.sum((y_true == 1) & (y_pred == 0))),
        "tp": int(np.sum((y_true == 1) & (y_pred == 1))),
    }


def section_sizes(binary: Path) -> dict[str, int]:
    result = subprocess.run(["size", "-A", str(binary)], capture_output=True, text=True, check=True)
    sizes = {}
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in (".text", ".rodata", ".data", ".bss"):
            sizes[parts[0]] = int(parts[1])
    require(set(sizes) == {".text", ".rodata", ".data", ".bss"}, "Không đọc đủ section sizes")
    return sizes


def run(root: Path, output_dir: Path, compiler: str) -> dict[str, object]:
    header_output = output_dir / "fall_model_faithful.h"
    json_output = output_dir / "faithful_validation.json"
    for path in (header_output, json_output):
        if path.exists():
            raise FileExistsError(f"Không ghi đè artifact đã tồn tại: {path}")
    before = protected_hashes(root)
    for relative in (
        "artifacts/deployment/random_forest/fall_model.h",
        "artifacts/deployment/random_forest/export_validation.json",
    ):
        before[relative] = sha256(root / relative)

    bundle = joblib.load(root / "artifacts/random_forest/rf_baseline.joblib")
    model = bundle["model"]
    require(bundle["feature_names"] == FEATURE_NAMES, "Sai thứ tự 34 feature")
    require(model.n_features_in_ == FEATURE_COUNT and len(model.estimators_) == TREE_COUNT, "Sai cấu trúc RF")
    require(np.array_equal(model.classes_, [0, 1]), "RF classes_ không phải [0,1]")
    require(bundle["train_windows"] == 104401 and bundle["validation_windows"] == VALIDATION_COUNT,
            "Checkpoint sai số window")
    selected = json.loads((root / "artifacts/evaluation/validation_threshold_analysis.json").read_text())
    require(selected["models"]["random_forest"]["recall_at_least_95"]["threshold"] == THRESHOLD,
            "Threshold không khớp kết quả M3")
    old_report = json.loads((root / "artifacts/deployment/random_forest/export_validation.json").read_text())
    require(sha256(root / "artifacts/deployment/random_forest/fall_model.h")
            == old_report["export"]["source_header_sha256"], "Header M4.1 đã đổi")

    splits = json.loads((root / "data/processed/m2_w200_s100/split_subjects.json").read_text())["splits"]
    require(not (set(splits["train"]) & set(splits["validation"])), "Subject leakage")
    validation = FinalBinaryPipeline(PipelineConfig.from_project_root(root)).load_split("validation")
    require(len(validation.X) == VALIDATION_COUNT and validation.loss_mask.all(), "Validation M2.6 sai")
    require(set(validation.metadata["subject_id"]) == set(splits["validation"]), "Sai subject Validation")
    features = extract_features(validation.X)
    require(features.shape == (VALIDATION_COUNT, FEATURE_COUNT)
            and features.dtype == np.float32 and np.isfinite(features).all(), "Feature Validation sai")

    # Chỉ đổi n_jobs trên object trong RAM; checkpoint trên đĩa không bị ghi lại.
    model.n_jobs = 2
    sklearn_scores = model.predict_proba(features)[:, 1]
    model.n_jobs = 1
    single_thread_scores = model.predict_proba(features)[:, 1]
    model.n_jobs = 2
    require(np.isfinite(sklearn_scores).all() and np.isfinite(single_thread_scores).all(), "Score sklearn sai")
    reference_labels = (sklearn_scores >= THRESHOLD).astype(np.int8)
    reference_confusion = confusion(validation.y, reference_labels)
    selected_metrics = selected["models"]["random_forest"]["recall_at_least_95"]
    require(all(reference_confusion[key] == selected_metrics[key] for key in reference_confusion),
            "Validation sklearn không khớp M3.8")

    code, leaf_origins, decision_count = generate_header(model)
    old_offsets, quantized_leaves = old_leaf_offsets(model)
    print("Đang biên dịch hai bản C và chương trình đối chiếu leaf ID...", flush=True)
    with tempfile.TemporaryDirectory(prefix="fall-m41b-") as temporary:
        temp = Path(temporary)
        temp_header = temp / "fall_model_faithful.h"
        temp_header.write_text(code, encoding="utf-8")
        faithful_binary = temp / "faithful_host"
        old_binary = temp / "emlearn_host"
        old_leaves_c = temp / "old_leaves.c"
        old_leaves_c.write_text(old_leaf_diagnostic_source(), encoding="utf-8")
        old_leaves_binary = temp / "old_leaves"
        faithful_compile_s = compile_c(compiler, HERE / "verify_fall_model_faithful.c", temp, faithful_binary)
        old_dir = root / "artifacts/deployment/random_forest"
        old_compile_s = compile_c(compiler, HERE / "verify_fall_model.c", old_dir, old_binary)
        old_leaves_compile_s = compile_c(compiler, old_leaves_c, old_dir, old_leaves_binary, "-O0")

        payload = build_input(features)
        print("Đang so sánh ba phiên bản trên 24.600 window Validation...", flush=True)
        old_scores, old_labels, old_wall, old_model_s, _ = read_scores(old_binary, payload, VALIDATION_COUNT)
        new_scores, new_labels, new_wall, new_model_s, peak_rss_kib = read_scores(
            faithful_binary, payload, VALIDATION_COUNT, measure_rss=True
        )
        old_errors = np.abs(sklearn_scores - old_scores)
        new_errors = np.abs(sklearn_scores - new_scores)
        old_changed = np.flatnonzero(old_labels != reference_labels)
        new_changed = np.flatnonzero(new_labels != reference_labels)
        require(len(old_changed) == old_report["validation"]["changed_labels"], "M4.1 không tái hiện")
        require(abs(float(old_errors.mean()) - old_report["validation"]["mean_absolute_score_error"]) < 1e-10,
                "MAE M4.1 không tái hiện")
        require(abs(float(old_errors.max()) - old_report["validation"]["max_absolute_score_error"]) < 1e-10,
                "Max error M4.1 không tái hiện")

        special_features = features[list(OLD_FAILURES)]
        special_payload = build_input(special_features)
        faithful_leaves_run = subprocess.run(
            [str(faithful_binary), "--leaves"], input=special_payload,
            capture_output=True, text=True, check=True
        )
        old_leaves_run = subprocess.run(
            [str(old_leaves_binary)], input=special_payload,
            capture_output=True, text=True, check=True
        )
        faithful_leaf_indices = [
            [int(value) for value in line.split(",")]
            for line in faithful_leaves_run.stdout.splitlines()
        ]
        old_leaf_data = [
            [tuple(int(value) for value in pair.split(":")) for pair in line.split(",")]
            for line in old_leaves_run.stdout.splitlines()
        ]
        require(len(faithful_leaf_indices) == len(old_leaf_data) == 2, "Thiếu leaf diagnostics")

        diagnostics = []
        for row_index, window_index in enumerate(OLD_FAILURES):
            tree_rows = []
            changed_tree_ids = []
            for tree_index, estimator in enumerate(model.estimators_):
                tree = estimator.tree_
                sklearn_leaf = int(estimator.apply(special_features[row_index:row_index + 1])[0])
                old_leaf, branch_differences = old_path(tree, special_features[row_index])
                old_offset, old_byte = old_leaf_data[row_index][tree_index]
                expected_offset = old_offsets[tree_index, old_leaf]
                expected_byte = quantized_leaves[old_offset][1]
                require(old_offset == expected_offset and old_byte == expected_byte,
                        f"Leaf emlearn C khác path mô phỏng ở cây {tree_index}")
                new_global_leaf = faithful_leaf_indices[row_index][tree_index]
                require(leaf_origins[new_global_leaf] == (tree_index, sklearn_leaf),
                        f"Leaf faithful C khác sklearn ở cây {tree_index}")
                if old_leaf != sklearn_leaf:
                    changed_tree_ids.append(tree_index)
                tree_rows.append({
                    "tree_index": tree_index,
                    "sklearn_leaf_id": sklearn_leaf,
                    "emlearn_leaf_id_in_original_tree": old_leaf,
                    "emlearn_c_leaf_offset": old_offset,
                    "faithful_c_leaf_id_in_original_tree": leaf_origins[new_global_leaf][1],
                    "sklearn_leaf_p_fall": float(tree.value[sklearn_leaf, 0, 1]),
                    "emlearn_leaf_p_fall_before_quantization": float(tree.value[old_leaf, 0, 1]),
                    "emlearn_leaf_p_fall_after_quantization": old_byte / 255.0,
                    "faithful_c_leaf_p_fall": float(tree.value[leaf_origins[new_global_leaf][1], 0, 1]),
                    "emlearn_changed_branch": branch_differences,
                })
            row = validation.metadata.iloc[window_index]
            diagnostics.append({
                "window_index": window_index,
                "record_id": str(row["record_id"]),
                "start_sample": int(row["start_sample"]),
                "end_sample": int(row["end_sample"]),
                "y_true": int(validation.y[window_index]),
                "sklearn_score": float(sklearn_scores[window_index]),
                "emlearn_c_score": float(old_scores[window_index]),
                "faithful_c_score": float(new_scores[window_index]),
                "changed_leaf_tree_indices_emlearn": changed_tree_ids,
                "changed_leaf_tree_indices_faithful": [],
                "all_150_tree_leaf_details": tree_rows,
            })

        nearest = np.argsort(np.abs(sklearn_scores - THRESHOLD))[:20]
        near = []
        for index in nearest:
            row = validation.metadata.iloc[int(index)]
            near.append({
                "window_index": int(index), "record_id": str(row["record_id"]),
                "start_sample": int(row["start_sample"]), "y_true": int(validation.y[index]),
                "sklearn_score": float(sklearn_scores[index]),
                "emlearn_c_score": float(old_scores[index]),
                "faithful_c_score": float(new_scores[index]),
                "sklearn_label": int(reference_labels[index]),
                "emlearn_c_label": int(old_labels[index]),
                "faithful_c_label": int(new_labels[index]),
            })
        near_counts = {}
        for distance in (0.001, 0.005, 0.01):
            selected_near = np.abs(sklearn_scores - THRESHOLD) <= distance
            near_counts[str(distance)] = {
                "windows": int(selected_near.sum()),
                "emlearn_changed_labels": int(np.sum(old_labels[selected_near] != reference_labels[selected_near])),
                "faithful_changed_labels": int(np.sum(new_labels[selected_near] != reference_labels[selected_near])),
            }

        sections = section_sizes(faithful_binary)
        final_protected = protected_hashes(root)
        for relative in (
            "artifacts/deployment/random_forest/fall_model.h",
            "artifacts/deployment/random_forest/export_validation.json",
        ):
            final_protected[relative] = sha256(root / relative)
        require(before == final_protected, "M2/M3 hoặc artifact M4.1 đã thay đổi")

        result = {
            "scope": "M4.1b; toàn bộ Validation, không đọc Test hoặc fit mô hình",
            "method": {
                "exporter": "mảng tĩnh C99 từ tree_.children_*, feature, threshold và value",
                "trees": TREE_COUNT, "features": FEATURE_COUNT,
                "input": "float32; so sánh sau ép lên double",
                "threshold_literal": "float64.hex() nguyên bit",
                "branch_comparison": "<= như scikit-learn",
                "leaf_probability": "tree_.value[leaf,0,positive_class_index], float64; đã chứa trọng số lớp",
                "voting": "cộng double theo thứ tự cây 0..149, chia cho 150",
                "decision_threshold": THRESHOLD,
                "decision_nodes": decision_count,
                "leaf_count": len(leaf_origins),
                "source_sha256": sha256(temp_header),
            },
            "host": {
                "compiler": subprocess.run([compiler, "--version"], capture_output=True,
                                           text=True, check=True).stdout.splitlines()[0],
                "flags": ["-std=c99", "-Os", "-lm"],
                "faithful_compile_seconds": faithful_compile_s,
                "emlearn_compile_seconds": old_compile_s,
                "emlearn_leaf_diagnostic_compile_seconds": old_leaves_compile_s,
                "faithful_header_bytes": temp_header.stat().st_size,
                "faithful_executable_bytes": faithful_binary.stat().st_size,
                "faithful_sections_bytes": sections,
                "faithful_peak_rss_kib_whole_process": peak_rss_kib,
                "memory_note": "Model dùng mảng const tĩnh, không gọi malloc; RSS gồm cả libc và I/O, không tách riêng heap.",
                "faithful_model_only_seconds_all_windows": new_model_s,
                "faithful_wall_seconds_with_text_io": new_wall,
                "emlearn_model_only_seconds_all_windows": old_model_s,
                "emlearn_wall_seconds_with_text_io": old_wall,
            },
            "validation": {
                "windows": VALIDATION_COUNT,
                "n_jobs_1_vs_2": {
                    "max_absolute_score_error": float(np.max(np.abs(single_thread_scores - sklearn_scores))),
                    "nonidentical_scores": int(np.count_nonzero(single_thread_scores != sklearn_scores)),
                    "changed_labels": int(np.sum((single_thread_scores >= THRESHOLD) != reference_labels)),
                },
                "sklearn": {"confusion_matrix": reference_confusion},
                "emlearn_8bit": {
                    "mean_absolute_score_error": float(old_errors.mean()),
                    "max_absolute_score_error": float(old_errors.max()),
                    "changed_labels": int(len(old_changed)),
                    "confusion_matrix": confusion(validation.y, old_labels),
                },
                "faithful_c": {
                    "mean_absolute_score_error": float(new_errors.mean()),
                    "max_absolute_score_error": float(new_errors.max()),
                    "changed_labels": int(len(new_changed)),
                    "matching_labels": int(VALIDATION_COUNT - len(new_changed)),
                    "confusion_matrix": confusion(validation.y, new_labels),
                },
                "near_threshold_counts": near_counts,
                "closest_to_threshold": near,
                "original_failure_leaf_diagnostics": diagnostics,
            },
            "checks": {
                "export_pass": True,
                "host_compile_pass": True,
                "prediction_equivalence_pass_on_validation": bool(
                    len(new_changed) == 0 and float(new_errors.max()) <= 1e-12
                ),
                "protected_sha256_unchanged": True,
                "note": "0 nhãn khác trên Validation không chứng minh tương đương cho mọi input.",
            },
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        with header_output.open("x", encoding="utf-8") as stream:
            stream.write(code)
        with json_output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/deployment/random_forest"))
    parser.add_argument("--cc", default="gcc")
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    result = run(root, output, args.cc)
    print(json.dumps({
        "artifacts": [str(output / "fall_model_faithful.h"), str(output / "faithful_validation.json")],
        "validation": {key: result["validation"][key] for key in ("sklearn", "emlearn_8bit", "faithful_c")},
        "checks": result["checks"],
    }, ensure_ascii=False, indent=2), flush=True)
    if not result["checks"]["prediction_equivalence_pass_on_validation"]:
        raise SystemExit("Prediction equivalence FAIL; xem faithful_validation.json")


if __name__ == "__main__":
    main()
