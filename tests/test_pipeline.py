"""Pytest suite for capstone pipeline components."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import PipelineConfig, PROJECT_ROOT
from src.data_loader import CodeSample, load_jsonl_dataset
from src.documentation import generate_csharp_documentation, generate_java_documentation
from src.evaluation import MetricScores, aggregate_metrics, evaluate_pair, normalize_code
from src.generators import build_csharp_prompt, build_java_prompt
from src.unit_tests import _basic_csharp_syntax_ok, _basic_java_syntax_ok, summarize_unit_tests


DATASET = PROJECT_ROOT / "data" / "sample_dataset.jsonl"


class TestDataset:
    def test_load_jsonl_dataset(self):
        samples = load_jsonl_dataset(DATASET)
        assert len(samples) == 10
        assert all(isinstance(s, CodeSample) for s in samples)
        assert samples[0].id == "ex01"
        assert "even" in samples[0].nl_description.lower()


class TestPrompts:
    def test_java_prompt_contains_description(self):
        prompt = build_java_prompt("sum even numbers")
        assert "sum even numbers" in prompt
        assert "public class Solution" in prompt

    def test_csharp_prompt_contains_java_code(self):
        java = "public class Solution { }"
        prompt = build_csharp_prompt(java, "test problem")
        assert java in prompt
        assert "C#:" in prompt


class TestDocumentation:
    def test_java_javadoc_generated(self):
        code = "public class Solution {\n    public static int sumEven(int[] nums) { return 0; }\n}"
        doc = generate_java_documentation(code, "sum evens")
        assert "/**" in doc
        assert "sum evens" in doc

    def test_csharp_xmldoc_generated(self):
        code = "public class Solution {\n    public static int SumEven(int[] nums) { return 0; }\n}"
        doc = generate_csharp_documentation(code, "sum evens")
        assert "/// <summary>" in doc
        assert "sum evens" in doc


class TestEvaluation:
    def test_normalize_code_strips_comments(self):
        code = "int x = 1; // comment"
        assert "comment" not in normalize_code(code)

    def test_evaluate_pair_returns_metrics(self):
        ref = "public class Solution { public static int add(int a,int b){ return a+b; } }"
        pred = "public class Solution { public static int add(int a,int b){ return a+b; } }"
        try:
            scores = evaluate_pair(pred, ref, lang="java")
        except ImportError:
            pytest.skip("Optional metric dependencies not installed")
        assert isinstance(scores, MetricScores)
        assert scores.bleu >= 0.0
        assert scores.codebleu >= 0.0

    def test_aggregate_metrics(self):
        rows = [
            {"bleu": 0.5, "bertscore": 0.6, "codebert": 0.7, "codebleu": 0.4},
            {"bleu": 0.7, "bertscore": 0.8, "codebert": 0.9, "codebleu": 0.6},
        ]
        agg = aggregate_metrics(rows)
        assert agg["bleu"] == pytest.approx(0.6)
        assert agg["codebert"] == pytest.approx(0.8)


class TestUnitTests:
    def test_java_syntax_heuristic(self):
        assert _basic_java_syntax_ok("public class A { }")
        assert not _basic_java_syntax_ok("public class A {")

    def test_csharp_syntax_heuristic(self):
        assert _basic_csharp_syntax_ok("public class A { }")
        assert not _basic_csharp_syntax_ok("public class A {")

    def test_summarize_unit_tests_empty(self):
        summary = summarize_unit_tests([])
        assert summary["java"]["passed"] == 0
        assert summary["csharp"]["passed"] == 0


class TestConfig:
    def test_pipeline_config_defaults(self):
        cfg = PipelineConfig()
        assert "codegen-350M-multi" in cfg.model_name
        assert cfg.metric_names == ("bleu", "bertscore", "codebert", "codebleu")

    def test_dataset_file_valid_jsonl(self):
        with DATASET.open() as handle:
            for line in handle:
                row = json.loads(line)
                assert "nl_description" in row
                assert "java_reference" in row
                assert "csharp_reference" in row
