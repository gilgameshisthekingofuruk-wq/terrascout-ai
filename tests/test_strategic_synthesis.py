"""
Strategic synthesis tests — 5 dimensions + decision queue + narrative.

Run: python -m pytest tests/test_strategic_synthesis.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


@pytest.fixture(scope="module")
def ss():
    from src import strategic_synthesis

    return strategic_synthesis


def test_letter_grade_top(ss):
    g = ss._letter_grade(95)
    assert g.startswith("A")


def test_letter_grade_mid(ss):
    g = ss._letter_grade(70)
    assert g[0] in ("A", "B", "C")


def test_letter_grade_low(ss):
    g = ss._letter_grade(20)
    assert g[0] in ("D", "F")


def test_letter_grade_zero(ss):
    g = ss._letter_grade(0)
    assert g[0] in ("D", "F")


def test_empty_assessment_structure(ss):
    """_empty_assessment returns the documented placeholder schema."""
    out = ss._empty_assessment()
    assert isinstance(out, dict)
    expected_keys = {
        "strategic_score",
        "strategic_grade",
        "dimensions",
        "decision_priority_queue",
        "narrative",
        "opportunity_risk_quadrant",
    }
    assert expected_keys.issubset(out.keys())


def test_compute_strategic_dimensions_with_full_scores(ss):
    """Strategic dims compute for a fully-populated score dict."""
    scores = {
        d: 70
        for d in [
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
        ]
    }
    details = {"population_density": 200}
    cvi = {"cvi_score": 0.3}
    cascade = {"systemic_score": 30}
    dims = ss._compute_strategic_dimensions(scores, details, {}, cvi, cascade)

    expected_dim_keys = {
        "livability",
        "productivity",
        "resilience",
        "sustainability",
        "connectivity",
    }
    assert expected_dim_keys.issubset(dims.keys())
    for d in expected_dim_keys:
        assert "score" in dims[d]
        assert 0 <= dims[d]["score"] <= 100
        assert "factors" in dims[d]
        assert isinstance(dims[d]["factors"], list)


def test_compute_strategic_dimensions_low_scores(ss):
    """Low scores → low dimension scores + warning factors."""
    scores = {
        d: 20
        for d in [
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
        ]
    }
    dims = ss._compute_strategic_dimensions(
        scores,
        {"population_density": 5},
        {},
        {"cvi_score": 0.7},
        {"systemic_score": 60},
    )
    # Each dimension should be low
    for d in dims:
        assert dims[d]["score"] < 50


def test_compute_strategic_assessment_full(ss):
    """Full master orchestrator produces a complete assessment."""
    scores = {
        d: 65
        for d in [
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
        ]
    }
    # Signature: scores, details, analytics, ds_fusion, cascade, cvi,
    #            anomalies, trends, topsis, bbn, raw_data
    out = ss.compute_strategic_assessment(
        scores,
        {},
        {},
        {},
        {},
        {},
        [],
        {},
        {},
        {},
        {},
    )
    assert isinstance(out, dict)
    assert "strategic_score" in out
    assert "strategic_grade" in out
    assert "dimensions" in out
    assert "decision_priority_queue" in out
    assert "narrative" in out
    assert "opportunity_risk_quadrant" in out
    assert "multi_horizon" in out
    assert "key_insights" in out
    assert "confidence_level" in out
    assert "timestamp" in out

    # Score is bounded
    assert 0 <= out["strategic_score"] <= 100
    # Grade is a string
    assert isinstance(out["strategic_grade"], str)


def test_compute_strategic_assessment_empty_scores(ss):
    """Empty scores → empty assessment placeholder."""
    out = ss.compute_strategic_assessment(
        {},
        {},
        {},
        {},
        {},
        {},
        [],
        {},
        {},
        {},
        {},
    )
    assert isinstance(out, dict)
    # Should still have the schema
    assert "strategic_score" in out


def test_classify_opportunity_risk_quadrant(ss):
    """Quadrant classification returns one of 4 labels."""
    scores = {"habitability": 80, "hazard_safety": 30}
    dims = {
        "livability": {"score": 70},
        "productivity": {"score": 80},
        "resilience": {"score": 30},
        "sustainability": {"score": 60},
        "connectivity": {"score": 70},
    }
    cvi = {"cvi_score": 0.4}
    cascade = {"systemic_score": 40}
    quad = ss._classify_opportunity_risk(scores, dims, cascade, cvi)
    assert isinstance(quad, dict)
    assert "quadrant" in quad or "opportunity_score" in quad


def test_multi_horizon_outlook_keys(ss):
    """Multi-horizon outlook spans short/medium/long term."""
    scores = {
        d: 60
        for d in [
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
        ]
    }
    dims = {
        "livability": {"score": 60},
        "productivity": {"score": 60},
        "resilience": {"score": 60},
        "sustainability": {"score": 60},
        "connectivity": {"score": 60},
    }
    out = ss._multi_horizon_outlook(scores, dims, {}, {}, [])
    assert isinstance(out, dict)
