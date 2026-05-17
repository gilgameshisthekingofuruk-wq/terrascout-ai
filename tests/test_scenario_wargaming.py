"""
Scenario wargaming tests.

Run: python -m pytest tests/test_scenario_wargaming.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


@pytest.fixture(scope="module")
def sw():
    from src import scenario_wargaming

    return scenario_wargaming


def test_module_exposes_domains(sw):
    assert len(sw.DOMAINS) == 10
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
    assert set(sw.DOMAINS) == expected


def test_influence_matrix_size(sw):
    """Asymmetric influence matrix has expected number of edges."""
    assert len(sw.INFLUENCE_MATRIX) >= 10
    for src, tgt, coeff in sw.INFLUENCE_MATRIX:
        assert src in sw.DOMAINS
        assert tgt in sw.DOMAINS
        assert -1.0 <= coeff <= 1.0


def test_clamp(sw):
    assert sw._clamp(50) == 50
    assert sw._clamp(-10) == 0
    assert sw._clamp(150) == 100


def test_normalise_scores_fills_missing(sw):
    raw = {"habitability": 80}
    norm = sw._normalise_scores(raw)
    assert all(d in norm for d in sw.DOMAINS)
    assert norm["habitability"] == 80
    assert norm["agriculture"] == 50  # default


def test_overall_average(sw):
    scores = {d: 70 for d in sw.DOMAINS}
    assert sw._overall(scores) == 70.0


def test_cascade_propagation(sw):
    """A delta on water_resources propagates to agriculture."""
    deltas = {d: 0.0 for d in sw.DOMAINS}
    deltas["water_resources"] = 10.0
    secondary = sw._cascade_once(deltas)
    # water_resources → agriculture has coeff 0.40
    assert secondary["agriculture"] == pytest.approx(4.0, abs=0.01)


def test_describe_cascade_contains_pct(sw):
    desc = sw._describe_cascade("water_resources", "agriculture", 0.40, 4.0)
    assert "Water Resources" in desc
    assert "Agriculture" in desc
    assert "40%" in desc


def test_run_scenario_wargame_minimal(sw):
    """A minimal scenario produces a valid timeline."""
    scores = {d: 50 for d in sw.DOMAINS}
    scenario = {
        "name": "test_scenario",
        "duration_years": 2,
        "events": [
            {"domain": "water_resources", "impact": -10, "timing": "immediate"},
        ],
    }
    result = sw.run_scenario_wargame(scores, scenario)

    assert result["scenario_name"] == "test_scenario"
    assert len(result["timeline"]) == 3  # year 0, 1, 2
    assert "final_scores" in result
    assert "delta_from_baseline" in result
    assert "overall_delta" in result
    assert "cascade_effects" in result


def test_wargame_immediate_event_applies_at_year_0(sw):
    scores = {d: 50 for d in sw.DOMAINS}
    scenario = {
        "name": "drop_water",
        "duration_years": 1,
        "events": [
            {"domain": "water_resources", "impact": -20, "timing": "immediate"},
        ],
    }
    result = sw.run_scenario_wargame(scores, scenario)
    # Year 0 should reflect the immediate -20
    year_0 = result["timeline"][0]
    assert year_0["scores"]["water_resources"] <= 30.5  # 50 - 20 + small noise


def test_wargame_scores_clamped_to_0_100(sw):
    scores = {d: 50 for d in sw.DOMAINS}
    scenario = {
        "name": "extreme",
        "duration_years": 1,
        "events": [
            {"domain": "water_resources", "impact": -200, "timing": "immediate"},
            {"domain": "agriculture", "impact": 200, "timing": "immediate"},
        ],
    }
    result = sw.run_scenario_wargame(scores, scenario)
    for d, v in result["final_scores"].items():
        assert 0 <= v <= 100


def test_get_predefined_scenarios_count(sw):
    scenarios = sw.get_predefined_scenarios()
    assert len(scenarios) == 10
    for s in scenarios:
        assert "name" in s
        assert "events" in s
        assert "duration_years" in s


def test_scenario_helpers_sc_and_ev(sw):
    """The _sc and _ev shorthand builders produce valid dicts."""
    s = sw._sc("test", "desc", [sw._ev("water_resources", -5)])
    assert s["name"] == "test"
    assert s["description"] == "desc"
    assert s["duration_years"] == 3
    assert len(s["events"]) == 1
    assert s["events"][0]["domain"] == "water_resources"
    assert s["events"][0]["impact"] == -5
    assert s["events"][0]["timing"] == "immediate"


def test_wargame_deterministic_with_seed(sw):
    """Same scenario twice → same result (random.seed(42) inside)."""
    scores = {d: 50 for d in sw.DOMAINS}
    scenario = {
        "name": "deterministic_test",
        "duration_years": 2,
        "events": [{"domain": "water_resources", "impact": -10, "timing": "immediate"}],
    }
    r1 = sw.run_scenario_wargame(scores, scenario)
    r2 = sw.run_scenario_wargame(scores, scenario)
    assert r1["final_scores"] == r2["final_scores"]
    assert r1["overall_delta"] == r2["overall_delta"]
