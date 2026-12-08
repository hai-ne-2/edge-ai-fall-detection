#!/usr/bin/env python3
"""Dong goi RF M3 (da huan luyen) thanh FALLRF v1 cho ESP32.

Chay tu thu muc goc repository:
  .venv/bin/python -m scripts.deployment.pack_fall_rf

File .bin chi chua du lieu mo hinh, KHONG phai firmware Arduino.
Khong thay doi checkpoint, scaler, feature engineering hay threshold.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

import joblib
import numpy as np

MAGIC = b"FALLRF1\x00"
VERSION = 1
HEADER_SIZE = 128
TREE_COUNT = 150
FEATURE_COUNT = 34
LOCKED_THRESHOLD = 0.3224545942621212
HEADER_FMT = "<8sIIIIIIQQQQd32s24x"  # 128 byte, little-endian
NODE_FMT = "<iiid"  # left:int32, right:int32, feature:int32, threshold:float64 = 20 byte
ROOT_FMT = "<i"   # int32
LEAF_FMT = "<d"   # float64
CHANNEL_ORDER = ["ax", "ay", "az", "wx", "wy", "wz"]

assert struct.calcsize(HEADER_FMT) == HEADER_SIZE
assert struct.calcsize(NODE_FMT) == 20


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect(model):
    """Giong generate_header() M4.1b: duyet tung cay, node ID tang dan theo sklearn."""
    if list(model.classes_) != [0, 1]:
        raise ValueError(f"classes_ khong phai [0,1]: {model.classes_}")
    if len(model.estimators_) != TREE_COUNT or model.n_features_in_ != FEATURE_COUNT:
        raise ValueError("Sai so cay / so feature trong checkpoint")

    decisions: list[tuple[int, int, int, float] | None] = []
    leaves: list[float] = []
    roots: list[int] = []
    for tree_idx, estimator in enumerate(model.estimators_):
        tree = estimator.tree_
        if tree.value.shape[1:] != (1, 2):
            raise ValueError(f"Cay {tree_idx}: tree_.value khong la binary")
        node_to_decision: dict[int, int] = {}
        node_to_leaf: dict[int, int] = {}
        for node_id in range(tree.node_count):
            left = int(tree.children_left[node_id])
            right = int(tree.children_right[node_id])
            if left == -1:
                if right != -1:
                    raise ValueError("Leaf co right child")
                values = tree.value[node_id, 0]
                if (not np.isfinite(values).all() or np.any(values < 0)
                        or abs(float(values.sum()) - 1.0) > 1e-12):
                    raise ValueError(f"Cay {tree_idx}, leaf {node_id}: xac suat khong hop le")
                node_to_leaf[node_id] = len(leaves)
                leaves.append(float(values[1]))
            else:
                if left < 0 or right < 0 or left >= tree.node_count or right >= tree.node_count:
                    raise ValueError("Child node khong hop le")
                node_to_decision[node_id] = len(decisions)
                decisions.append(None)

        def child_code(node_id: int) -> int:
            if node_id in node_to_decision:
                return node_to_decision[node_id]
            return -node_to_leaf[node_id] - 1

        roots.append(child_code(0))
        for node_id in range(tree.node_count):
            if node_id not in node_to_decision:
                continue
            feature = int(tree.feature[node_id])
            split_threshold = float(tree.threshold[node_id])
            if not (0 <= feature < FEATURE_COUNT and math.isfinite(split_threshold)):
                raise ValueError("feature hoac threshold chia khong hop le")
            decisions[node_to_decision[node_id]] = (
                child_code(int(tree.children_left[node_id])),
                child_code(int(tree.children_right[node_id])),
                feature, split_threshold,
            )
    if len(roots) != TREE_COUNT or not all(v is not None for v in decisions):
        raise ValueError("Co node/root chua duoc xuat")
    return roots, decisions, leaves


def pack_binary(model, feature_names: list[str]) -> bytes:
    if len(feature_names) != FEATURE_COUNT or len(set(feature_names)) != FEATURE_COUNT:
        raise ValueError("FEATURE_NAMES khong du 34 ten phan biet")
    roots, decisions, leaves = collect(model)
    root_offset = HEADER_SIZE
    node_offset = root_offset + len(roots) * struct.calcsize(ROOT_FMT)
    leaf_offset = node_offset + len(decisions) * struct.calcsize(NODE_FMT)
    total_bytes = leaf_offset + len(leaves) * struct.calcsize(LEAF_FMT)

    feature_hash = hashlib.sha256("\x00".join(feature_names).encode("utf-8")).digest()
    header = struct.pack(
        HEADER_FMT, MAGIC, VERSION, HEADER_SIZE, TREE_COUNT, FEATURE_COUNT,
        len(decisions), len(leaves), root_offset, node_offset,
        leaf_offset, total_bytes, LOCKED_THRESHOLD, feature_hash,
    )
    payload = bytearray(total_bytes)
    payload[:HEADER_SIZE] = header
    offset = root_offset
    for root in roots:
        struct.pack_into(ROOT_FMT, payload, offset, root)
        offset += struct.calcsize(ROOT_FMT)
    offset = node_offset
    for decision in decisions:
        assert decision is not None
        struct.pack_into(NODE_FMT, payload, offset, *decision)
        offset += struct.calcsize(NODE_FMT)
    offset = leaf_offset
    for probability in leaves:
        struct.pack_into(LEAF_FMT, payload, offset, probability)
        offset += struct.calcsize(LEAF_FMT)
    if offset != total_bytes:
        raise AssertionError("File byte length bi lech")
    return bytes(payload)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project-root", type=Path, default=Path.cwd())
    ap.add_argument("--output-dir", type=Path,
                    default=Path("artifacts/deployment/random_forest"))
    args = ap.parse_args()
    root = args.project_root.resolve()
    output = args.output_dir if args.output_dir.is_absolute() else root / args.output_dir
    checkpoint = root / "artifacts/random_forest/rf_baseline.joblib"
    threshold_json = root / "artifacts/evaluation/validation_threshold_analysis.json"
    scaler = root / "data/processed/m2_w200_s100/scaler.json"
    preprocessing = root / "data/processed/m2_w200_s100/preprocessing_config.json"
    bin_path = output / "fall_rf_v1.bin"
    manifest_path = output / "fall_rf_v1.manifest.json"

    for path in (checkpoint, threshold_json, scaler, preprocessing):
        if not path.is_file():
            raise FileNotFoundError(f"Thieu file chinh thuc: {path}")
    for path in (bin_path, manifest_path):
        if path.exists():
            raise FileExistsError(f"Khong ghi de file da ton tai: {path}")

    reference = json.loads(threshold_json.read_text(encoding="utf-8"))
    stored = reference["models"]["random_forest"]["recall_at_least_95"]["threshold"]
    if stored != LOCKED_THRESHOLD:
        raise ValueError(f"Threshold Validation khac M3: {stored}")

    # CHI nap joblib tu project cua ban, khong nhan checkpoint khong ro nguon.
    bundle = joblib.load(checkpoint)
    names = list(bundle["feature_names"])
    from src.feature_engineering import FEATURE_NAMES
    if names != list(FEATURE_NAMES):
        raise ValueError("Thu tu FEATURE_NAMES khong khop source M3")
    model = bundle["model"]
    if bundle.get("train_windows") != 104401 or bundle.get("validation_windows") != 24600:
        raise ValueError("Thong tin M3 trong checkpoint khong khop")
    blob = pack_binary(model, names)
    roots, decisions, leaves = collect(model)

    manifest = {
        "format": "FALLRF-v1", "version": 1,
        "model_filename": bin_path.name,
        "model_sha256": sha256(blob),
        "model_bytes": len(blob),
        "tree_count": len(roots), "feature_count": FEATURE_COUNT,
        "decision_nodes": len(decisions), "leaf_count": len(leaves),
        "locked_threshold": LOCKED_THRESHOLD,
        "input_dtype": "float32", "threshold_dtype": "float64",
        "leaf_probability_dtype": "float64",
        "node_comparison": "<=", "voting": "mean of 150 FALL probabilities, tree order 0..149",
        "feature_names": names,
        "feature_order_sha256": sha256("\x00".join(names).encode("utf-8")),
        "sensor_channel_order": CHANNEL_ORDER,
        "sample_rate_hz": 200, "window_samples": 200, "stride_samples": 100,
        "scaler_json": json.loads(scaler.read_text(encoding="utf-8")),
        "preprocessing_config_sha256": sha256_file(preprocessing),
        "scaler_json_sha256": sha256_file(scaler),
        "checkpoint_sha256": sha256_file(checkpoint),
        "validation_threshold_json_sha256": sha256_file(threshold_json),
        "note": "Manifest cung model; SHA256 ngan loi tai hong, KHONG xac thuc nha phat hanh. Can HTTPS+chu ky so khi update thuc te.",
    }
    output.mkdir(parents=True, exist_ok=True)
    # binary + manifest duoc tao moi, khong dong toi artifact M3/M4.1b.
    with bin_path.open("xb") as file:
        file.write(blob)
    with manifest_path.open("x", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(json.dumps({
        "bin": str(bin_path), "manifest": str(manifest_path),
        "bytes": len(blob), "sha256": sha256(blob),
        "trees": len(roots), "decision_nodes": len(decisions), "leaves": len(leaves),
        "status": "PACKED (chua kiem chung suy luan .bin)",
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
