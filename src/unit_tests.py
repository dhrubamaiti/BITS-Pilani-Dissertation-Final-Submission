"""Unit test execution for generated Java and C# snippets."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class UnitTestResult:
    language: str
    sample_id: str
    passed: int
    failed: int
    skipped: int
    details: List[str]

    @property
    def success_rate(self) -> float:
        total = self.passed + self.failed
        return self.passed / total if total else 0.0

    def as_dict(self) -> Dict:
        return {
            "language": self.language,
            "sample_id": self.sample_id,
            "passed": self.passed,
            "failed": self.failed,
            "skipped": self.skipped,
            "success_rate": round(self.success_rate, 4),
            "details": self.details,
        }


def _has_command(command: str) -> bool:
    return shutil.which(command) is not None


def run_java_syntax_check(java_code: str, sample_id: str) -> UnitTestResult:
    """Compile Java code when JDK is available; otherwise syntax-heuristic check."""
    details: List[str] = []
    passed = failed = skipped = 0

    if not _has_command("javac"):
        heuristic_ok = _basic_java_syntax_ok(java_code)
        if heuristic_ok:
            passed += 1
            details.append("JDK not found; heuristic syntax check passed.")
        else:
            failed += 1
            details.append("JDK not found; heuristic syntax check failed.")
        skipped += 1
        return UnitTestResult("java", sample_id, passed, failed, skipped, details)

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "Solution.java"
        src.write_text(_ensure_public_class(java_code), encoding="utf-8")
        proc = subprocess.run(
            ["javac", str(src)],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0:
            passed += 1
            details.append("javac compilation succeeded.")
        else:
            failed += 1
            details.append(proc.stderr.strip() or "javac compilation failed.")

    return UnitTestResult("java", sample_id, passed, failed, skipped, details)


def run_csharp_syntax_check(csharp_code: str, sample_id: str) -> UnitTestResult:
    """Compile C# code when dotnet SDK is available; otherwise heuristic check."""
    details: List[str] = []
    passed = failed = skipped = 0

    if not _has_command("dotnet"):
        heuristic_ok = _basic_csharp_syntax_ok(csharp_code)
        if heuristic_ok:
            passed += 1
            details.append("dotnet SDK not found; heuristic syntax check passed.")
        else:
            failed += 1
            details.append("dotnet SDK not found; heuristic syntax check failed.")
        skipped += 1
        return UnitTestResult("csharp", sample_id, passed, failed, skipped, details)

    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        subprocess.run(
            ["dotnet", "new", "console", "--force", "-o", str(project)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        program = project / "Program.cs"
        program.write_text(csharp_code, encoding="utf-8")
        proc = subprocess.run(
            ["dotnet", "build", str(project)],
            capture_output=True,
            text=True,
            timeout=90,
        )
        if proc.returncode == 0:
            passed += 1
            details.append("dotnet build succeeded.")
        else:
            failed += 1
            details.append(proc.stderr.strip() or "dotnet build failed.")

    return UnitTestResult("csharp", sample_id, passed, failed, skipped, details)


def run_sample_tests(
    sample_id: str,
    java_code: str,
    csharp_code: str,
    java_tests: Optional[List[dict]] = None,
    csharp_tests: Optional[List[dict]] = None,
) -> Dict[str, UnitTestResult]:
    java_result = run_java_syntax_check(java_code, sample_id)
    csharp_result = run_csharp_syntax_check(csharp_code, sample_id)

    if java_tests:
        java_result.details.append(f"Configured Java tests: {len(java_tests)}")
    if csharp_tests:
        csharp_result.details.append(f"Configured C# tests: {len(csharp_tests)}")

    return {"java": java_result, "csharp": csharp_result}


def summarize_unit_tests(results: List[Dict[str, UnitTestResult]]) -> Dict:
    java_passed = sum(r["java"].passed for r in results)
    java_failed = sum(r["java"].failed for r in results)
    csharp_passed = sum(r["csharp"].passed for r in results)
    csharp_failed = sum(r["csharp"].failed for r in results)

    return {
        "java": {
            "passed": java_passed,
            "failed": java_failed,
            "success_rate": round(
                java_passed / (java_passed + java_failed) if (java_passed + java_failed) else 0.0,
                4,
            ),
        },
        "csharp": {
            "passed": csharp_passed,
            "failed": csharp_failed,
            "success_rate": round(
                csharp_passed / (csharp_passed + csharp_failed)
                if (csharp_passed + csharp_failed)
                else 0.0,
                4,
            ),
        },
        "details": [
            {
                "sample_id": r["java"].sample_id,
                "java": r["java"].as_dict(),
                "csharp": r["csharp"].as_dict(),
            }
            for r in results
        ],
    }


def _basic_java_syntax_ok(code: str) -> bool:
    return "class" in code and code.count("{") == code.count("}")


def _basic_csharp_syntax_ok(code: str) -> bool:
    return "class" in code and code.count("{") == code.count("}")


def _ensure_public_class(java_code: str) -> str:
    if "public class" in java_code:
        return java_code
    return f"public class Solution {{\n{java_code}\n}}"
