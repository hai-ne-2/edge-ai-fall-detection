"""CLI kiểm tra refactor hoàn toàn tương đương artifact M2.6."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.final_binary_pipeline import FinalBinaryPipeline, PipelineConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument(
        "--m2-dir",
        type=Path,
        help="M2 artifact cần verify; mặc định dùng authoritative trong project.",
    )
    parser.add_argument(
        "--authoritative-dir",
        type=Path,
        help="M2.6 sidecar cần verify; mặc định dùng authoritative trong project.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = FinalBinaryPipeline(
        PipelineConfig.from_project_root(
            args.project_root,
            m2_dir=args.m2_dir,
            authoritative_dir=args.authoritative_dir,
        )
    )
    result = pipeline.verify_all()
    print(result.to_string(index=False))
    print("\nRefactor equivalence: PASS")


if __name__ == "__main__":
    main()
