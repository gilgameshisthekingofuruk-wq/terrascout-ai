"""
Monte Carlo engine tests — pure stochastic simulation.

Run: python -m pytest tests/test_monte_carlo.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


@pytest.fixture(scope="module")
def mc():
    from src import monte_carlo_engine

    return monte_carlo_engine


def test_domain_weights_sum_to_one(mc):
    """All 10 weights should sum to ~1.0."""
    s = sum(mc.DOMAIN_WEIGHTS.values())
    assert abs(s - 1.0) < 0.01


def test_triangular_sample_in_range(mc):
    import random

    random.seed(0)
    for _ in range(100):
        v = mc._triangular_sample(0, 50, 100)
        assert 0 <= v <= 100


def test_triangular_sample_mode_skew(mc):
    """Samples should cluster near mode."""
    import random

    random.seed(0)
    samples = [mc._triangular_sample(0, 80, 100) for _ in range(1000)]
    mean = sum(samples) / len(samples)
    # mode=80, low=0, high=100 → expected mean = (0+80+100)/3 = 60
    assert 55 < mean < 70


def test_percentile_basic(mc):
    sorted_data = list(range(101))  # 0..100
    assert mc._percentile(sorted_data, 50) == pytest.approx(50, abs=1)
    assert mc._percentile(sorted_data, 5) == pytest.approx(5, abs=1)
    assert mc._percentile(sorted_data, 95) == pytest.approx(95, abs=1)


def test_percentile_empty(mc):
    assert mc._percentile([], 50) == 0.0


def test_percentile_single(mc):
    assert mc._percentile([42], 50) == 42


def test_compute_std(mc):
    assert mc._compute_std([10, 10, 10, 10], 10) == 0.0
    sigma = mc._compute_std([0, 10, 20], 10)
    assert sigma > 0


def test_classify_risk_quadrants(mc):
    """4-zone classification by mean × std."""
    assert "LOW" in mc._classify_risk(80, 5)
    assert "MODERATE" in mc._classify_risk(80, 15) or "VOLATILE" in mc._classify_risk(
        80, 15
    )
    assert "MODERATE" in mc._classify_risk(60, 10)
    assert "ELEVATED" in mc._classify_risk(60, 18) or "ELEVATED" in mc._classify_risk(
        60, 20
    )
    assert "HIGH" in mc._classify_risk(40, 10)
    assert "CRITICAL" in mc._classify_risk(20, 30)


def test_weighted_average_uses_weights(mc):
    domain_values = {d: 50.0 for d in mc.DOMAIN_WEIGHTS}
    out = mc._weighted_average(domain_values, mc.DOMAIN_WEIGHTS)
    assert abs(out - 50.0) < 0.5


def test_weighted_average_fallback_equal_weights(mc):
    """Missing weights → equal-weighting fallback."""
    domain_values = {"a": 100.0, "b": 0.0}
    out = mc._weighted_average(domain_values, {})
    assert out == pytest.approx(50.0, abs=0.5)


def test_monte_carlo_simulation_basic(mc):
    """Run a small Monte Carlo and verify output structure."""
    scores = {d: 70.0 for d in mc.DOMAIN_WEIGHTS}
    confidence = 0.7
    result = mc.monte_carlo_risk_simulation(
        scores,
        confidence,
        n_iterations=200,
    )
    assert isinstance(result, dict)
    assert "overall" in result
    overall = result["overall"]
    for key in ["mean", "std", "p5", "p50", "p95"]:
        assert key in overall, f"Missing overall key: {key}"
    assert "domain_distributions" in result
    assert "histogram_bins" in result
    assert result["n_iterations"] == 200
    assert result["confidence_input"] == confidence


def test_monte_carlo_high_confidence_narrow_distribution(mc):
    """High confidence → tighter distribution (smaller std)."""
    scores = {d: 60.0 for d in mc.DOMAIN_WEIGHTS}
    high_conf = mc.monte_carlo_risk_simulation(scores, 0.9, n_iterations=300)
    low_conf = mc.monte_carlo_risk_simulation(scores, 0.3, n_iterations=300)
    # High confidence → smaller spread on the overall.std
    assert high_conf["overall"]["std"] <= low_conf["overall"]["std"] + 0.5


def test_generate_mc_summary_returns_narrative(mc):
    """generate_mc_summary returns a list of narrative strings."""
    scores = {d: 60.0 for d in mc.DOMAIN_WEIGHTS}
    result = mc.monte_carlo_risk_simulation(scores, 0.7, n_iterations=200)
    summary = mc.generate_mc_summary(result)
    assert isinstance(summary, list)
    assert len(summary) >= 1
    for line in summary:
        assert isinstance(line, str)
        assert len(line) > 5
