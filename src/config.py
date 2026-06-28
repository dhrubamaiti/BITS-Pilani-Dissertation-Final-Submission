"""Central configuration for the capstone pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
RESULTS_DIR = OUTPUT_DIR / "results"

MODEL_NAME = "Salesforce/codegen-350M-multi"
DEFAULT_DATASET = DATA_DIR / "sample_dataset.jsonl"
MBPP_DATASET = "mbpp"
MBPP_SPLIT = "test"
MBPP_SAMPLE_SIZE = 10

JAVA_MAX_NEW_TOKENS = 256
CSHARP_MAX_NEW_TOKENS = 256
TEMPERATURE = 0.2
TOP_P = 0.95
NUM_BEAMS = 1

METRIC_NAMES = ("bleu", "bertscore", "codebert", "codebleu")


@dataclass
class PipelineConfig:
    """Runtime settings for generation and evaluation."""

    model_name: str = MODEL_NAME
    dataset_path: Path = DEFAULT_DATASET
    use_mbpp: bool = False
    mbpp_sample_size: int = MBPP_SAMPLE_SIZE
    output_dir: Path = OUTPUT_DIR
    max_samples: Optional[int] = None
    device: Optional[str] = None
    java_max_new_tokens: int = JAVA_MAX_NEW_TOKENS
    csharp_max_new_tokens: int = CSHARP_MAX_NEW_TOKENS
    temperature: float = TEMPERATURE
    top_p: float = TOP_P
    num_beams: int = NUM_BEAMS
    run_unit_tests: bool = True
    metric_names: tuple = field(default_factory=lambda: METRIC_NAMES)

    def ensure_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
