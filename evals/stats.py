"""Small statistics helpers shared by the evaluators."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from cliniq.config import SEED


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return None
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = SEED
) -> list[float] | None:
    """Percentile bootstrap CI for the mean of independent units (patients or
    queries)."""
    arr = np.asarray([v for v in values if v is not None and not math.isnan(v)], dtype=float)
    if arr.size == 0:
        return None
    if arr.size == 1:
        return [round(float(arr[0]), 3)] * 2
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(n_boot, arr.size))].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return [round(float(lo), 3), round(float(hi), 3)]


def paired_bootstrap_diff(
    a: Sequence[float], b: Sequence[float], n_boot: int = 5000, seed: int = SEED
) -> dict[str, float | list[float] | None]:
    """Mean of (a - b) over paired units, its 95% CI, and a two-sided
    bootstrap p-value for the difference being zero."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if diff.size == 0:
        return {"mean_diff": None, "ci95": None, "p_value": None}
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, diff.size, size=(n_boot, diff.size))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {
        "mean_diff": round(float(diff.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_value": round(float(min(p, 1.0)), 4),
    }


def cohen_kappa(a: Sequence[bool], b: Sequence[bool]) -> float | None:
    """Cohen's kappa for two binary raters. None when undefined (one rater
    constant and the other identical), reported rather than faked as 1.0."""
    if len(a) != len(b) or not a:
        return None
    x, y = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    observed = float((x == y).mean())
    pa, pb = float(x.mean()), float(y.mean())
    expected = pa * pb + (1 - pa) * (1 - pb)
    if math.isclose(expected, 1.0):
        return None
    return round((observed - expected) / (1 - expected), 3)


def percentile(values: Sequence[float], q: float) -> float | None:
    vals = [v for v in values if v is not None]
    return round(float(np.percentile(vals, q)), 3) if vals else None


def rate(flags: Sequence[bool]) -> dict[str, float | int | list[float] | None]:
    """Proportion with its Wilson interval."""
    n, k = len(flags), int(sum(bool(f) for f in flags))
    return {"rate": round(k / n, 3) if n else None, "k": k, "n": n, "ci95": wilson(k, n)}
