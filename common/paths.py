"""Central filesystem paths.

Every path can be overridden with an environment variable so the same code runs
unchanged on a laptop, on Google Colab and on Kaggle:
    RC_DATA_DIR   -> downloaded / processed data (PDFs, abstracts, chunks)
    RC_OUTPUT_DIR -> everything we want to keep (plots, metrics, checkpoints, adapter)
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("RC_DATA_DIR", ROOT / "data"))
OUT_DIR = Path(os.environ.get("RC_OUTPUT_DIR", ROOT / "outputs"))

# The curated list of corpus papers is versioned together with the code.
CORPUS_LIST = ROOT / "data" / "corpus_papers.json"
BENCHMARK = ROOT / "phase2_rag" / "eval" / "benchmark.json"
DEV_QUESTIONS = ROOT / "phase2_rag" / "eval" / "dev_questions.json"


def ensure(path: Path) -> Path:
    """Create a directory (and parents) if needed and return it."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
