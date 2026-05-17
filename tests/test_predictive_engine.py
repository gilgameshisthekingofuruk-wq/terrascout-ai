"""
Predictive engine tests — pure-Python forecasting module.

Run: python -m pytest tests/test_predictive_engine.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


@pytest.fixture(scope="module")
def pe():
    from src import predictive_engine

    return predictive_engine


def test_module_exposes_constants(pe):
    assert hasattr(pe, "DOMAINS")
    assert len(pe.DOMAINS) == 10
    assert pe.VIABLE_THRESHOLD == 60
    assert pe.CRITICAL_THRESHOLD == 30


def test_clamp_bounds(pe):
    assert pe._clamp(50) == 50
    assert pe._clamp(-10) == 0
    assert pe._clamp(150) == 100
    assert pe._clamp(50, lo=20, hi=80) == 50
    assert pe._clamp(10, lo=20, hi=80) == 20
    assert pe._clamp(90, lo=20, hi=80) == 80


def test_trend_label_classification(pe):
    assert pe._trend_label(1.0) == "IMPROVING"
    assert pe._trend_label(0.6) == "IMPROVING"
    assert pe._trend_label(0.0) == "STABLE"
    assert pe._trend_label(-0.6) == "DECLINING"
    assert pe._trend_label(-3.0) == "CRITICAL_DECLINE"


def test_horizon_trend_label(pe):
    """delta=6 over 1 year → 6 pt/yr → IMPROVING."""
    assert pe._horizon_trend_label(6.0, 1.0) == "IMPROVING"
    # delta=-3 over 1 year → CRITICAL_DECLINE
    assert pe._horizon_trend_label(-3.0, 1.0) == "CRITICAL_DECLINE"
    # delta=0 → STABLE
    assert pe._horizon_trend_label(0.0, 1.0) == "STABLE"


def test_safe_mean(pe):
    assert pe._safe_mean([10.0, 20.0, 30.0]) == 20.0
    assert pe._safe_mean([]) == 0.0


def test_extract_analytics_trend(pe):
    """Trend extraction handles dict / scalar / missing."""
    fn = pe._extract_analytics_trend
    assert fn({"trends": {"agriculture": 1.5}}, "agriculture") == 1.5
    assert fn({"trends": {"agriculture": {"annual": 2.0}}}, "agriculture") == 2.0
    assert fn({"domain_trends": {"ecology": 0.8}}, "ecology") == 0.8
    assert fn({}, "agriculture") is None
    assert fn(None, "agriculture") is None


def test_exponential_smoothing_forecast_constant(pe):
    """Constant series → roughly constant forecast."""
    obs = [50.0, 50.0, 50.0, 50.0, 50.0]
    fc = pe.exponential_smoothing_forecast(obs, alpha=0.3, periods=4)
    assert len(fc) == 4
    for v in fc:
        assert abs(v - 50.0) < 1.0  # near-constant


def test_exponential_smoothing_forecast_increasing(pe):
    """Increasing series → forecast trends upward."""
    obs = [50.0, 55.0, 60.0, 65.0, 70.0]
    fc = pe.exponential_smoothing_forecast(obs, alpha=0.3, periods=3)
    assert len(fc) == 3
    # Forecast should still be trending upward
    assert fc[-1] > fc[0]


def test_exponential_smoothing_empty(pe):
    """Empty input → all zeros."""
    fc = pe.exponential_smoothing_forecast([], periods=4)
    assert fc == [0.0, 0.0, 0.0, 0.0]


def test_compound_effects_water_drops_agriculture(pe):
    """Water resources drop → agriculture is dragged down (lag-1)."""
    scores = {d: 50 for d in pe.DOMAINS}
    deltas = {d: 0.0 for d in pe.DOMAINS}
    deltas["water_resources"] = -10.0
    adj = pe.compute_compound_effects(scores, deltas)
    # Agriculture got an extra -5 (lag-1 factor 0.5 applied to water_delta)
    assert adj["agriculture"] < 0


def test_compound_effects_infra_boosts_economic(pe):
    """Infrastructure growth → economic_potential lifted."""
    scores = {d: 50 for d in pe.DOMAINS}
    deltas = {d: 0.0 for d in pe.DOMAINS}
    deltas["infrastructure"] = 10.0
    adj = pe.compute_compound_effects(scores, deltas)
    assert adj["economic_potential"] > 0


def test_compound_effects_hazard_collapse(pe):
    """hazard_safety < CRITICAL → all domains penalised."""
    scores = {d: 50 for d in pe.DOMAINS}
    scores["hazard_safety"] = 25  # below critical 30
    deltas = {d: 0.0 for d in pe.DOMAINS}
    adj = pe.compute_compound_effects(scores, deltas)
    # All domains except possibly itself receive -5
    penalised = sum(1 for d, v in adj.items() if v < 0)
    assert penalised >= 5


def test_compound_effects_ecology_critical(pe):
    """Ecology < 25 → water_resources receives -3 penalty."""
    scores = {d: 50 for d in pe.DOMAINS}
    scores["ecology"] = 20
    deltas = {d: 0.0 for d in pe.DOMAINS}
    adj = pe.compute_compound_effects(scores, deltas)
    assert adj["water_resources"] <= -3.0
