# Capstone Report: NL → Java → C# with CodeGen-350M-multi

## 1. Title

**Multilingual Code Generation and Cross-Language Translation using CodeGen-350M-multi**

## 2. Problem statement

Software teams often need to:

1. Generate implementation code from natural-language requirements.
2. Port solutions across languages (Java → C#) while preserving behavior.
3. Produce maintainable documentation automatically.
4. Measure generation quality with standard NLP and code-specific metrics.

This capstone implements an end-to-end pipeline addressing all four goals.

## 3. Objectives

| # | Objective | Deliverable |
|---|-----------|-------------|
| 1 | NL → Java code generation | `src/generators.py` |
| 2 | Java documentation (Javadoc) | `src/documentation.py` |
| 3 | Java → C# translation | `src/generators.py` |
| 4 | C# documentation (XML) | `src/documentation.py` |
| 5 | Evaluation (BLEU, BERTScore, CodeBERT, CodeBLEU) | `src/evaluation.py` |
| 6 | Unit-test validation | `src/unit_tests.py` |
| 7 | Reproducible Colab workflow | `notebooks/codegen_capstone_colab.ipynb` |

## 4. Model

**Salesforce/codegen-350M-multi** (350M parameters)

- Pre-trained on multiple programming languages
- Causal language model suitable for code completion and translation prompts
- Selected for Colab-friendly memory footprint vs. larger CodeGen variants

### Prompting strategy

**Java generation prompt:**
```
# Generate Java code for the following problem.
# Problem: <NL description>
public class Solution {
```

**C# translation prompt:**
```
# Translate the Java solution below into equivalent C# code.
# Problem: <NL description>
# Java:
<java code>
# C#:
using System;
```

## 5. Dataset (case-by-case)

### Option A — Custom JSONL (recommended for Java + C# evaluation)

File: `data/sample_dataset.jsonl`

- 10 curated programming tasks
- Each row: `nl_description`, `java_reference`, `csharp_reference`
- Enables fair per-language metric comparison

### Option B — MBPP (broader NL coverage)

- HuggingFace `mbpp` test split
- Python reference code used as semantic baseline
- Best when evaluating NL understanding breadth

| Use case | Dataset |
|----------|---------|
| Controlled dissertation experiments | Custom JSONL |
| Generalization across problem types | MBPP |
| Fast debugging | `--max-samples 3` |

## 6. Architecture

```
┌─────────────────┐
│  NL Description │
└────────┬────────┘
         ▼
┌─────────────────┐     ┌──────────────────┐
│ CodeGen-350M    │────►│ Java + Javadoc   │
│ (Java prompt)   │     └────────┬─────────┘
└─────────────────┘              ▼
                        ┌─────────────────┐     ┌──────────────────┐
                        │ CodeGen-350M    │────►│ C# + XML docs    │
                        │ (C# prompt)     │     └────────┬─────────┘
                        └─────────────────┘              ▼
                                              ┌──────────────────────┐
                                              │ Metrics + Unit Tests │
                                              └──────────────────────┘
```

## 7. Evaluation metrics

| Metric | Purpose | Implementation |
|--------|---------|----------------|
| **BLEU** | Lexical overlap | SacreBLEU corpus score |
| **BERTScore** | Semantic similarity | `bert-score` F1 (rescaled) |
| **CodeBERT** | Code embedding similarity | `microsoft/codebert-base` cosine |
| **CodeBLEU** | Syntax + data-flow aware | `codebleu` package (token fallback) |

Metrics are computed separately for Java and C# against reference solutions.

## 8. Unit testing methodology

Per sample:

1. **Java:** `javac` compile when JDK available
2. **C#:** `dotnet build` when SDK available
3. **Colab fallback:** brace-balance heuristic with skip flag

Aggregate success rates reported in `summary.json` under `unit_tests`.

## 9. How to run

### Colab

1. GPU runtime
2. Open `notebooks/codegen_capstone_colab.ipynb`
3. Upload project, set `PROJECT_ROOT`
4. Run all cells

### Local CLI

```bash
pip install -r requirements.txt
python run_pipeline.py --max-samples 3
pytest tests/ -v
```

## 10. Expected outputs

```
outputs/results/<timestamp>/
├── summary.json
├── ex01/
│   ├── java_generated.java
│   ├── java_documented.java
│   ├── csharp_generated.cs
│   └── csharp_documented.cs
└── ...
```

`summary.json` contains:

- `aggregate_metrics.java` / `aggregate_metrics.csharp`
- Per-sample generated code and metric scores
- `unit_tests` summary (passed/failed/success_rate)

## 11. Limitations

- CodeGen-350M is small; complex algorithms may be incomplete
- MBPP references are Python, not Java/C#
- Colab may lack JDK/dotnet for full compile validation
- Metrics measure similarity to reference, not functional correctness

## 12. Future work

- Fine-tune CodeGen on Java/C# paired corpus (e.g., CodeSearchNet)
- Add execution-based pass@k evaluation with JUnit/xUnit
- Integrate RAG with API documentation for library-aware generation
- Scale to CodeGen-2B or CodeGen-6B with quantization

## 13. Submission checklist

- [x] Java code generation module
- [x] Java documentation generation
- [x] C# code generation (translation)
- [x] C# documentation generation
- [x] BLEU, BERTScore, CodeBERT, CodeBLEU metrics
- [x] CodeGen-350M-multi integration
- [x] Case-by-case dataset options
- [x] Unit test reporting
- [x] Colab-ready notebook
- [x] Capstone documentation

## 14. References

1. Nijkamp et al., *CodeGen: An Open Large Language Model for Code with Multi-Turn Program Synthesis*, 2022.
2. Austin et al., *Program Synthesis with Large Language Models (MBPP)*, 2021.
3. Ren et al., *CodeBLEU: a Method for Automatic Evaluation of Code Synthesis*, 2020.
4. Feng et al., *CodeBERT: A Pre-Trained Model for Programming and Natural Languages*, 2020.
