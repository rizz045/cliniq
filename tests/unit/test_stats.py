from __future__ import annotations

import pytest

from evals.stats import bootstrap_ci, cohen_kappa, paired_bootstrap_diff, rate, wilson


def test_wilson_interval_bounds():
    assert wilson(0, 0) is None
    lo, hi = wilson(0, 30)
    assert lo == 0.0 and 0.1 < hi < 0.13
    lo, hi = wilson(30, 30)
    assert hi == 1.0 and lo > 0.88


def test_cohen_kappa_known_values():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohen_kappa([True, True, False, False], [True, False, True, False]) == 0.0
    assert cohen_kappa([True, True], [True, True]) is None  # undefined, not faked as 1.0


def test_bootstrap_ci_contains_mean():
    lo, hi = bootstrap_ci([0.0, 1.0] * 20)
    assert lo < 0.5 < hi
    assert bootstrap_ci([]) is None


def test_paired_bootstrap_detects_consistent_improvement():
    result = paired_bootstrap_diff([1.0] * 30, [0.0] * 15 + [1.0] * 15)
    assert result["mean_diff"] == pytest.approx(0.5)
    assert result["p_value"] < 0.01


def test_rate_reports_counts_and_interval():
    r = rate([True, False, True, True])
    assert r["rate"] == 0.75 and r["k"] == 3 and r["n"] == 4 and r["ci95"]
