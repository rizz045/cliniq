"""Test-wide safety settings, applied before any cliniq module is imported.

A developer's .env may select a paid LLM provider for `make serve` or the
evals. Tests must never call a paid API, so the template provider is forced
here; python-dotenv never overrides variables that are already set. The NLI
entailment model is opt-in per test (see the `models` marker) so the default
suite stays fast and offline.
"""

from __future__ import annotations

import os

os.environ["CLINIQ_LLM_PROVIDER"] = "template"
os.environ.pop("CLINIQ_LLM_MODEL", None)
os.environ.setdefault("CLINIQ_ENTAILMENT", "off")
os.environ["CLINIQ_LLM_CACHE"] = "0"
