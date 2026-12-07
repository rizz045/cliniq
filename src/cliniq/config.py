"""Project paths and run-time settings.

Paths resolve against the repository root. Set CLINIQ_ROOT to run the
pipeline against a different working directory (e.g. a mounted volume).

Secrets (XAI_API_KEY, GROQ_API_KEY, HF_TOKEN, ...) are read from a local
``.env`` file at the repository root if one exists; variables already set in
the environment take precedence. See ``.env.example``.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(os.environ.get("CLINIQ_ROOT", Path(__file__).resolve().parents[2]))

load_dotenv(ROOT / ".env", override=False)

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CORPUS_DIR = DATA_DIR / "corpus"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
CONFIGS_DIR = ROOT / "configs"
# Local, gitignored caches: LLM responses (makes eval runs resumable and
# re-runs free) and document embeddings.
CACHE_DIR = Path(os.environ.get("CLINIQ_CACHE_DIR", ROOT / ".cache"))

TARGET = "readmitted_30d"
SEED = 42

# Share of discharges a care-management team can contact. The outreach
# threshold is chosen on the validation split so that at most this share of
# patients is flagged.
DEFAULT_FLAG_RATE = 0.20

# Scope rule from the fairness audit: the under-20 age bands have too few test
# readmissions (3 of 133 encounters) to evaluate, so the model is not
# validated for them and results are returned with in_scope=False.
MIN_VALIDATED_AGE = 20
