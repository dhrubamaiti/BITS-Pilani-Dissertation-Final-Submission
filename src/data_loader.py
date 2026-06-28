"""Dataset loading utilities for NL -> Java -> C# tasks."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional

from src.config import DEFAULT_DATASET, MBPP_DATASET, MBPP_SAMPLE_SIZE, MBPP_SPLIT


@dataclass
class CodeSample:
    """Single evaluation sample with NL prompt and reference code."""

    id: str
    nl_description: str
    java_reference: str
    csharp_reference: str
    java_tests: Optional[List[dict]] = None
    csharp_tests: Optional[List[dict]] = None
    source: str = "custom"


def load_jsonl_dataset(path: Path) -> List[CodeSample]:
    """Load curated JSONL samples."""
    samples: List[CodeSample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            samples.append(
                CodeSample(
                    id=str(row["id"]),
                    nl_description=row["nl_description"],
                    java_reference=row["java_reference"],
                    csharp_reference=row["csharp_reference"],
                    java_tests=row.get("java_tests"),
                    csharp_tests=row.get("csharp_tests"),
                    source=row.get("source", "custom"),
                )
            )
    return samples


def load_mbpp_samples(sample_size: int = MBPP_SAMPLE_SIZE) -> List[CodeSample]:
    """
    Load MBPP (Mostly Basic Programming Problems) as NL->Java proxy tasks.

    MBPP provides Python references; we keep them as semantic targets and
    generate Java/C# from the same NL prompt for case-by-case comparison.
    """
    from datasets import load_dataset

    dataset = load_dataset(MBPP_DATASET, split=MBPP_SPLIT)
    samples: List[CodeSample] = []
    for idx, row in enumerate(dataset):
        if idx >= sample_size:
            break
        samples.append(
            CodeSample(
                id=f"mbpp_{row['task_id']}",
                nl_description=row["text"],
                java_reference=row["code"],
                csharp_reference=row["code"],
                source="mbpp",
            )
        )
    return samples


def load_dataset(
    dataset_path: Optional[Path] = None,
    use_mbpp: bool = False,
    mbpp_sample_size: int = MBPP_SAMPLE_SIZE,
    max_samples: Optional[int] = None,
) -> List[CodeSample]:
    """Load dataset based on configuration."""
    if use_mbpp:
        samples = load_mbpp_samples(mbpp_sample_size)
    else:
        path = dataset_path or DEFAULT_DATASET
        samples = load_jsonl_dataset(path)

    if max_samples is not None:
        samples = samples[:max_samples]
    return samples


def iter_samples(samples: List[CodeSample]) -> Iterator[CodeSample]:
    """Yield samples for pipeline processing."""
    yield from samples
