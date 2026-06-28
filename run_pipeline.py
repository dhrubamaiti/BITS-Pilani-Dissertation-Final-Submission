#!/usr/bin/env python3
"""CLI entry point for local or Colab execution."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import PipelineConfig
from src.pipeline import CapstonePipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NL -> Java -> C# CodeGen Capstone")
    parser.add_argument("--dataset", type=Path, default=None, help="Path to JSONL dataset")
    parser.add_argument("--use-mbpp", action="store_true", help="Use MBPP dataset subset")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--mbpp-sample-size", type=int, default=10)
    parser.add_argument("--no-unit-tests", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = PipelineConfig(
        dataset_path=args.dataset or PipelineConfig().dataset_path,
        use_mbpp=args.use_mbpp,
        max_samples=args.max_samples,
        mbpp_sample_size=args.mbpp_sample_size,
        run_unit_tests=not args.no_unit_tests,
    )
    pipeline = CapstonePipeline(config)
    summary = pipeline.run()
    print(json.dumps(summary["aggregate_metrics"], indent=2))
    if "unit_tests" in summary:
        print(json.dumps(summary["unit_tests"], indent=2))


if __name__ == "__main__":
    main()
