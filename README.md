# CodeGen Capstone: NL → Java → C#

Complete capstone package for **natural-language-to-code generation** and **Java-to-C# translation** using **Salesforce CodeGen-350M-multi**, with documentation generation, four evaluation metrics, and unit-test reporting.

## Pipeline

```
Natural Language Description
        │
        ▼
  Java Code Generation  ──►  Javadoc Documentation
        │
        ▼
  C# Code Translation   ──►  XML Documentation
        │
        ▼
  Evaluation Metrics + Unit Tests
```

## Features

| Component | Details |
|-----------|---------|
| **Model** | `Salesforce/codegen-350M-multi` |
| **Java generation** | Prompt-conditioned code synthesis from NL |
| **C# generation** | Java-to-C# translation via CodeGen |
| **Documentation** | Javadoc (Java) and XML docs (C#) |
| **Metrics** | BLEU, BERTScore, CodeBERT similarity, CodeBLEU |
| **Datasets** | Custom JSONL (10 Java/C# pairs) or MBPP subset |
| **Unit tests** | `javac` / `dotnet build` when available; heuristic fallback in Colab |
| **Colab notebook** | Step-by-step notebook in `notebooks/` |

## Quick start (Google Colab)

1. Open `notebooks/codegen_capstone_colab.ipynb` in Colab.
2. **Runtime → Change runtime type → GPU**.
3. Upload this repository as a ZIP and set `PROJECT_ROOT`.
4. Run all cells top to bottom.

## Local setup

```bash
pip install -r requirements.txt
python run_pipeline.py --max-samples 3
```

Full custom dataset (10 samples):

```bash
python run_pipeline.py
```

MBPP mode (case-by-case NL problems):

```bash
python run_pipeline.py --use-mbpp --mbpp-sample-size 10
```

## Project structure

```
├── notebooks/codegen_capstone_colab.ipynb   # Colab-ready step-by-step notebook
├── src/
│   ├── config.py          # Model & pipeline settings
│   ├── data_loader.py     # Custom JSONL + MBPP loaders
│   ├── generators.py      # CodeGen Java/C# generation
│   ├── documentation.py   # Javadoc & XML doc generation
│   ├── evaluation.py      # BLEU, BERTScore, CodeBERT, CodeBLEU
│   ├── unit_tests.py      # Compile/syntax validation
│   └── pipeline.py        # End-to-end orchestration
├── data/sample_dataset.jsonl
├── tests/test_pipeline.py
├── docs/CAPSTONE_REPORT.md
├── run_pipeline.py
└── outputs/results/       # Generated artifacts & metrics JSON
```

## Dataset selection (case-by-case)

| Scenario | Recommended dataset |
|----------|---------------------|
| Dissertation evaluation with Java **and** C# references | `data/sample_dataset.jsonl` |
| Broader NL programming coverage | MBPP (`--use-mbpp`) |
| Quick smoke test | `--max-samples 3` |

## Evaluation metrics

- **BLEU** — n-gram overlap (SacreBLEU)
- **BERTScore** — contextual semantic similarity
- **CodeBERT** — code embedding cosine similarity (`microsoft/codebert-base`)
- **CodeBLEU** — syntax-aware code similarity (with token fallback)

Results are written to `outputs/results/<timestamp>/summary.json` and `outputs/results/latest_summary.json`.

## Unit tests

```bash
pytest tests/ -v
```

Pipeline unit tests validate syntax/compilation per sample. In Colab (no JDK/dotnet), heuristic brace-balance checks are used and reported as skipped compilations.

## Capstone report

See `docs/CAPSTONE_REPORT.md` for methodology, architecture, metric definitions, and submission checklist.

## Requirements

- Python 3.9+
- GPU recommended for CodeGen inference
- Optional: JDK (`javac`) and .NET SDK (`dotnet`) for real compile tests

## License

Academic capstone / dissertation use. Model weights subject to [Salesforce CodeGen license](https://huggingface.co/Salesforce/codegen-350M-multi).
