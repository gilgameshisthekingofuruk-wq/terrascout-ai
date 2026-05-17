"""
Advanced algorithms tests — VIKOR, Markov, Entropy, Pareto.

Run: python -m pytest tests/test_advanced_algorithms.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


@pytest.fixture(scope="module")
def alg():
    from src import advanced_algorithms

    return advanced_algorithms


def test_module_exposes_domains(alg):
    assert len(alg._DOMAINS) == 10


def test_vikor_basic_output(alg):
    """VIKOR returns rankings, ideal/anti-ideal, compromise domain."""
    scores = {
        "habitability": 80,
        "agriculture": 60,
        "ecology": 70,
        "hazard_safety": 50,
        "water_resources": 75,
        "infrastructure": 65,
        "climate_comfort": 70,
        "economic_potential": 55,
        "air_environment": 60,
        "geological_stability": 70,
    }
    res = alg.vikor_compromise_ranking(scores)
    assert "rankings" in res
    assert "ideal_solution" in res
    assert "anti_ideal" in res
    assert "compromise_domain" in res
    assert "vikor_v" in res
    assert res["vikor_v"] == 0.5


def test_vikor_rankings_complete(alg):
    """VIKOR ranks all 10 domains."""
    scores = {d: 50 + i * 5 for i, d in enumerate(alg._DOMAINS)}
    res = alg.vikor_compromise_ranking(scores)
    rankings = res["rankings"]
    assert len(rankings) == 10
    for r in rankings:
        assert "domain" in r
        assert "S" in r
        assert "R" in r
        assert "Q" in r
        assert "rank" in r


def test_vikor_rank_uniqueness(alg):
    """VIKOR rank values 1..10 with no duplicates."""
    scores = {d: 50 + i * 5 for i, d in enumerate(alg._DOMAINS)}
    res = alg.vikor_compromise_ranking(scores)
    ranks = [r["rank"] for r in res["rankings"]]
    assert sorted(ranks) == list(range(1, 11))


def test_vikor_handles_invalid_scores(alg):
    """Invalid score dict → graceful empty/default result."""
    res = alg.vikor_compromise_ranking({})
    assert isinstance(res, dict)
    # Should still produce a valid structure
    if res:
        assert "rankings" in res


def test_build_transition_matrix(alg):
    """Transition matrix has 4 states with row sums = 1.

    Note: function returns (P, states, state_counts).
    """
    scores = {d: 50 for d in alg._DOMAINS}
    P, states, state_counts = alg._build_transition_matrix(scores)
    assert len(states) == 4  # CRITICAL, WEAK, MODERATE, STRONG
    assert len(P) == 4
    for row in P:
        assert len(row) == 4
        # Row sum should be ~1.0 (probability)
        assert abs(sum(row) - 1.0) < 0.01


def test_build_transition_state_counts(alg):
    """Score counts add up to 10 (total domains)."""
    scores = {d: 50 for d in alg._DOMAINS}
    _, _, state_counts = alg._build_transition_matrix(scores)
    assert sum(state_counts) == 10


def test_critical_state_assigned_correctly(alg):
    """All scores < 30 → all in CRITICAL state."""
    scores = {d: 20 for d in alg._DOMAINS}
    _, _, state_counts = alg._build_transition_matrix(scores)
    # CRITICAL = state 0
    assert state_counts[0] == 10


def test_strong_state_assigned_correctly(alg):
    """All scores ≥ 70 → all in STRONG state."""
    scores = {d: 80 for d in alg._DOMAINS}
    _, _, state_counts = alg._build_transition_matrix(scores)
    # STRONG = state 3
    assert state_counts[3] == 10
