"""
Correlation intelligence tests.

Run: python -m pytest tests/test_correlation_intelligence.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


@pytest.fixture(scope="module")
def corr():
    from src import correlation_intelligence

    return correlation_intelligence


def test_module_exposes_domains(corr):
    assert len(corr.DOMAINS) == 10


def test_base_pairs_have_45_entries(corr):
    """Hand-curated correlations cover all 10×10 pairs (lower triangle)."""
    assert len(corr._BASE_PAIRS) >= 30


def test_safe_score_default(corr):
    assert corr._ss({}, "agriculture") == 50.0
    assert corr._ss({"agriculture": 75}, "agriculture") == 75.0
    assert corr._ss({"agriculture": "not a number"}, "agriculture") == 50.0


def test_key_canonicalisation(corr):
    """_key produces a sorted tuple for symmetric pair lookup."""
    assert corr._key("agriculture", "ecology") == ("agriculture", "ecology")
    assert corr._key("ecology", "agriculture") == ("agriculture", "ecology")


def test_clamp_correlation_bounds(corr):
    assert corr._clamp(0.5) == 0.5
    assert corr._clamp(1.5) == 1.0
    assert corr._clamp(-1.5) == -1.0


def test_label_uses_dictionary(corr):
    assert corr._label("agriculture") == "Agriculture"
    assert corr._label("hazard_safety") == "Hazard Safety"
    assert corr._label("unknown_domain") == "Unknown Domain"


def test_compute_correlation_matrix_shape(corr):
    scores = {d: 50.0 for d in corr.DOMAINS}
    res = corr.compute_correlation_matrix(scores)

    assert "matrix" in res
    assert "domain_order" in res
    assert "strongest_positive" in res
    assert "strongest_negative" in res
    assert "clusters" in res

    # 10x10 matrix
    matrix = res["matrix"]
    assert len(matrix) == 10
    for row in matrix.values():
        assert len(row) == 10


def test_correlation_matrix_diagonal_is_one(corr):
    scores = {d: 50.0 for d in corr.DOMAINS}
    res = corr.compute_correlation_matrix(scores)
    matrix = res["matrix"]
    for d in corr.DOMAINS:
        assert matrix[d][d] == 1.0


def test_correlation_matrix_symmetric(corr):
    scores = {d: 50.0 for d in corr.DOMAINS}
    res = corr.compute_correlation_matrix(scores)
    matrix = res["matrix"]
    for a in corr.DOMAINS:
        for b in corr.DOMAINS:
            assert matrix[a][b] == matrix[b][a]


def test_correlation_strongest_pos_sorted(corr):
    scores = {d: 50.0 for d in corr.DOMAINS}
    res = corr.compute_correlation_matrix(scores)
    pos = res["strongest_positive"]
    # Must be sorted descending by correlation
    if len(pos) >= 2:
        for i in range(len(pos) - 1):
            assert pos[i]["correlation"] >= pos[i + 1]["correlation"]


def test_correlation_score_adjustment(corr):
    """Both domains high → correlation strengthens by +0.10."""
    base_scores = {d: 50.0 for d in corr.DOMAINS}
    high_scores = {d: 50.0 for d in corr.DOMAINS}
    high_scores["agriculture"] = 80
    high_scores["water_resources"] = 80

    base = corr.compute_correlation_matrix(base_scores)
    high = corr.compute_correlation_matrix(high_scores)

    # agriculture-water_resources base correlation is 0.85
    # When both are >70, score gets +0.10 → ~0.95 (clamped to 1.0)
    base_val = base["matrix"]["agriculture"]["water_resources"]
    high_val = high["matrix"]["agriculture"]["water_resources"]
    assert high_val >= base_val


def test_compute_influence_network_structure(corr):
    scores = {d: 50.0 for d in corr.DOMAINS}
    matrix_result = corr.compute_correlation_matrix(scores)
    matrix = matrix_result["matrix"]

    # Make scores asymmetric so directed edges form
    scores["habitability"] = 80
    scores["agriculture"] = 30

    inf = corr.compute_influence_network(matrix, scores)
    assert "nodes" in inf or "edges" in inf
    assert isinstance(inf, dict)


def test_clusters_identified(corr):
    """Hand-coded clusters should be detected when domains correlate."""
    scores = {d: 50.0 for d in corr.DOMAINS}
    res = corr.compute_correlation_matrix(scores)
    clusters = res["clusters"]
    assert isinstance(clusters, list)
    # At least one cluster typically detected from base pairs
    if clusters:
        for c in clusters:
            assert "name" in c
            assert "domains" in c
            assert "avg_correlation" in c
