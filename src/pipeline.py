"""End-to-end NL -> Java -> C# capstone pipeline."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from tqdm import tqdm

from src.config import PipelineConfig, RESULTS_DIR
from src.data_loader import CodeSample, load_dataset
from src.documentation import generate_csharp_documentation, generate_java_documentation
from src.evaluation import MetricScores, aggregate_metrics, evaluate_pair
from src.generators import CodeGenGenerator, generate_csharp, generate_java
from src.unit_tests import run_sample_tests, summarize_unit_tests


@dataclass
class SampleResult:
    id: str
    nl_description: str
    java_generated: str
    java_documented: str
    csharp_generated: str
    csharp_documented: str
    java_metrics: Dict[str, float]
    csharp_metrics: Dict[str, float]
    unit_tests: Optional[Dict] = None


class CapstonePipeline:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.config.ensure_dirs()
        self.generator: Optional[CodeGenGenerator] = None

    def load_model(self) -> None:
        self.generator = CodeGenGenerator(
            model_name=self.config.model_name,
            device=self.config.device,
        )

    def run(self) -> Dict:
        samples = load_dataset(
            dataset_path=self.config.dataset_path,
            use_mbpp=self.config.use_mbpp,
            mbpp_sample_size=self.config.mbpp_sample_size,
            max_samples=self.config.max_samples,
        )
        if self.generator is None:
            self.load_model()

        results: List[SampleResult] = []
        unit_test_rows = []

        for sample in tqdm(samples, desc="Processing samples"):
            result = self._process_sample(sample)
            results.append(result)
            if self.config.run_unit_tests:
                unit_test_rows.append(
                    run_sample_tests(
                        sample.id,
                        result.java_generated,
                        result.csharp_generated,
                        sample.java_tests,
                        sample.csharp_tests,
                    )
                )

        summary = self._build_summary(results, unit_test_rows)
        self._save_outputs(results, summary)
        return summary

    def _process_sample(self, sample: CodeSample) -> SampleResult:
        assert self.generator is not None

        java_code = generate_java(
            self.generator,
            sample.nl_description,
            max_new_tokens=self.config.java_max_new_tokens,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            num_beams=self.config.num_beams,
        )
        java_documented = generate_java_documentation(java_code, sample.nl_description)

        csharp_code = generate_csharp(
            self.generator,
            java_code,
            sample.nl_description,
            max_new_tokens=self.config.csharp_max_new_tokens,
            temperature=self.config.temperature,
            top_p=self.config.top_p,
            num_beams=self.config.num_beams,
        )
        csharp_documented = generate_csharp_documentation(csharp_code, sample.nl_description)

        java_metrics = evaluate_pair(java_code, sample.java_reference, lang="java")
        csharp_metrics = evaluate_pair(csharp_code, sample.csharp_reference, lang="csharp")

        return SampleResult(
            id=sample.id,
            nl_description=sample.nl_description,
            java_generated=java_code,
            java_documented=java_documented,
            csharp_generated=csharp_code,
            csharp_documented=csharp_documented,
            java_metrics=java_metrics.as_dict(),
            csharp_metrics=csharp_metrics.as_dict(),
        )

    def _build_summary(
        self,
        results: List[SampleResult],
        unit_test_rows: List[Dict],
    ) -> Dict:
        java_metric_rows = [r.java_metrics for r in results]
        csharp_metric_rows = [r.csharp_metrics for r in results]
        summary = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": self.config.model_name,
            "num_samples": len(results),
            "aggregate_metrics": {
                "java": aggregate_metrics(java_metric_rows),
                "csharp": aggregate_metrics(csharp_metric_rows),
            },
            "samples": [asdict(r) for r in results],
        }
        if self.config.run_unit_tests:
            summary["unit_tests"] = summarize_unit_tests(unit_test_rows)
        return summary

    def _save_outputs(self, results: List[SampleResult], summary: Dict) -> None:
        run_dir = RESULTS_DIR / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_dir.mkdir(parents=True, exist_ok=True)

        with (run_dir / "summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)

        for result in results:
            sample_dir = run_dir / result.id
            sample_dir.mkdir(exist_ok=True)
            (sample_dir / "java_generated.java").write_text(result.java_generated, encoding="utf-8")
            (sample_dir / "java_documented.java").write_text(result.java_documented, encoding="utf-8")
            (sample_dir / "csharp_generated.cs").write_text(result.csharp_generated, encoding="utf-8")
            (sample_dir / "csharp_documented.cs").write_text(result.csharp_documented, encoding="utf-8")

        latest = RESULTS_DIR / "latest_summary.json"
        with latest.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
