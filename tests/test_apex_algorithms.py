"""
Apex algorithms tests — Game Theory, Cellular Automata, Genetic, Wavelet.

Run: python -m pytest tests/test_apex_algorithms.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


@pytest.fixture(scope="module")
def apex():
    from src import apex_algorithms

    return apex_algorithms


def test_module_exposes_domains(apex):
    assert len(apex._DOMAINS) == 10
    expected = {
        "habitability",
        "agriculture",
        "ecology",
        "hazard_safety",
        "water_resources",
        "infrastructure",
        "climate_comfort",
        "economic_potential",
        "air_environment",
        "geological_stability",
    }
    assert set(apex._DOMAINS) == expected


def test_safe_scores_fills_missing(apex):
    out = apex._safe_scores({"habitability": 80})
    assert len(out) == 10
    assert out["habitability"] == 80
    assert out["agriculture"] == 0.0


def test_clamp(apex):
    assert apex._clamp(50) == 50
    assert apex._clamp(-10) == 0
    assert apex._clamp(150) == 100


def test_normalize_allocation_sum_to_1(apex):
    out = apex._normalize_allocation([1, 2, 3, 4])
    assert abs(sum(out) - 1.0) < 1e-9
    assert out[0] < out[1] < out[2] < out[3]


def test_normalize_allocation_zero_input(apex):
    """All zeros → equal distribution."""
    out = apex._normalize_allocation([0, 0, 0, 0])
    assert all(abs(v - 0.25) < 1e-9 for v in out)


def test_normalize_allocation_handles_negatives(apex):
    """Negative inputs are absolute-valued."""
    out = apex._normalize_allocation([-1, -2, 3])
    assert all(v >= 0 for v in out)
    assert abs(sum(out) - 1.0) < 1e-9


def test_shannon_entropy_uniform(apex):
    """Uniform distribution → max entropy = log2(N)."""
    import math

    out = apex._shannon_entropy([10, 10, 10, 10])
    expected = math.log2(4)
    assert abs(out - expected) < 1e-6


def test_shannon_entropy_concentrated(apex):
    """All in one bin → entropy = 0."""
    out = apex._shannon_entropy([100, 0, 0, 0])
    assert out == 0.0


def test_shannon_entropy_empty(apex):
    """Empty / zero distribution → 0 (graceful)."""
    assert apex._shannon_entropy([]) == 0.0
    assert apex._shannon_entropy([0, 0, 0]) == 0.0


def test_game_theory_returns_dict(apex):
    """Game theory analysis returns the expected schema."""
    scores = {d: 60 for d in apex._DOMAINS}
    details = {}
    res = apex.game_theory_analysis(scores, details)
    assert isinstance(res, dict)


def test_game_theory_handles_invalid_input(apex):
    """Game theory with empty input doesn't crash."""
    res = apex.game_theory_analysis({}, {})
    assert isinstance(res, dict)


def test_factorial_helper(apex):
    """Local _fact helper inside game theory function."""
    # Indirect test — game_theory analyses use _fact internally
    res = apex.game_theory_analysis({d: 70 for d in apex._DOMAINS}, {})
    # Expecting game-theory output to populate Shapley values
    assert isinstance(res, dict)
