"""
Unified intelligence tests — 35+ math helpers used across the codebase.

Run: python -m pytest tests/test_unified_intelligence.py -v
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


@pytest.fixture(scope="module")
def ui():
    from src import unified_intelligence

    return unified_intelligence


# ---------------------------------------------------------------------------
# Sigmoid
# ---------------------------------------------------------------------------


def test_sigmoid_midpoint(ui):
    """Sigmoid at midpoint = 0.5."""
    assert abs(ui._sigmoid(50) - 0.5) < 0.01


def test_sigmoid_extremes(ui):
    """Sigmoid → 0 at very low, → 1 at very high."""
    assert ui._sigmoid(-1000) < 0.05
    assert ui._sigmoid(1000) > 0.95


# ---------------------------------------------------------------------------
# Z-score
# ---------------------------------------------------------------------------


def test_zscore_norm_at_mean(ui):
    """At mean → 50 (centred normalisation)."""
    out = ui._zscore_norm(50, mean=50, std=10)
    assert 45 <= out <= 55


def test_zscore_norm_above_mean(ui):
    """Above mean → > 50."""
    out = ui._zscore_norm(70, mean=50, std=10)
    assert out > 60


def test_zscore_norm_zero_std(ui):
    """Std=0 should not crash."""
    out = ui._zscore_norm(50, mean=50, std=0)
    assert isinstance(out, (int, float))


# ---------------------------------------------------------------------------
# Diversity indices
# ---------------------------------------------------------------------------


def test_shannon_diversity_single_species(ui):
    """All in one bucket → diversity = 0."""
    assert ui._shannon_diversity([100, 0, 0, 0]) == 0.0


def test_shannon_diversity_uniform(ui):
    """4 equal buckets → diversity ≈ ln(4) ≈ 1.386."""
    out = ui._shannon_diversity([25, 25, 25, 25])
    assert abs(out - math.log(4)) < 0.01


def test_pielous_evenness_uniform(ui):
    """Pielou's J is 1.0 for uniform distribution."""
    out = ui._pielous_evenness([25, 25, 25, 25])
    assert abs(out - 1.0) < 0.05


def test_pielous_evenness_concentrated(ui):
    """All concentrated → J close to 0."""
    out = ui._pielous_evenness([100, 0, 0, 0])
    assert out == 0.0 or out < 0.1


def test_simpson_diversity_uniform(ui):
    """Simpson is 0 for monoculture, ~0.75 for 4 equal categories."""
    assert ui._simpson_diversity([100, 0, 0, 0]) == 0.0
    out = ui._simpson_diversity([25, 25, 25, 25])
    assert 0.7 <= out <= 0.8


def test_berger_parker_dominance(ui):
    """Dominance = max_count / total."""
    assert ui._berger_parker_dominance([100, 0, 0]) == 1.0
    assert abs(ui._berger_parker_dominance([50, 25, 25]) - 0.5) < 0.01


# ---------------------------------------------------------------------------
# Bayesian + KL
# ---------------------------------------------------------------------------


def test_bayesian_risk_returns_probability(ui):
    """Bayesian posterior is always in [0, 1]."""
    out = ui._bayesian_risk(0.3, [])
    assert 0 <= out <= 1
    out2 = ui._bayesian_risk(0.3, [0.9, 0.9, 0.9])
    assert 0 <= out2 <= 1


def test_bayesian_risk_low_evidence_lowers(ui):
    """Likelihoods near 0 should reduce posterior."""
    out = ui._bayesian_risk(0.5, [0.1, 0.1])
    assert out < 0.5


def test_kl_divergence_identical_dict(ui):
    """KL(P|P) = 0 for dict input."""
    p = {"a": 0.25, "b": 0.25, "c": 0.25, "d": 0.25}
    assert abs(ui._kl_divergence(p, p)) < 1e-9


def test_kl_divergence_different_dict(ui):
    """KL > 0 for distinct distributions."""
    p = {"a": 0.5, "b": 0.3, "c": 0.2}
    q = {"a": 0.2, "b": 0.3, "c": 0.5}
    assert ui._kl_divergence(p, q) > 0


# ---------------------------------------------------------------------------
# Inequality / Concentration
# ---------------------------------------------------------------------------


def test_gini_perfect_equality(ui):
    """All equal → Gini = 0."""
    assert ui._gini_coefficient([100, 100, 100, 100]) == 0.0


def test_gini_max_inequality(ui):
    """One has all → Gini → ~0.75 (n=4)."""
    out = ui._gini_coefficient([100, 0, 0, 0])
    assert out > 0.5


def test_herfindahl_hirschman_monopoly(ui):
    """Single firm → full concentration (1.0 in normalized form)."""
    out = ui._herfindahl_hirschman_index([100])
    assert abs(out - 1.0) < 0.01


def test_herfindahl_hirschman_competitive(ui):
    """N equal firms = 1/N."""
    out = ui._herfindahl_hirschman_index([25, 25, 25, 25])
    assert abs(out - 0.25) < 0.01


# ---------------------------------------------------------------------------
# Spatial
# ---------------------------------------------------------------------------


def test_morans_i_proxy_zero_when_uniform(ui):
    """Center == neighbors → low autocorrelation."""
    out = ui._morans_i_proxy(50, [50, 50, 50, 50])
    # Should be near 0 (no excursion from neighbors)
    assert -0.1 < out < 0.5


def test_terrain_roughness(ui):
    """Flat terrain → low roughness."""
    out = ui._terrain_roughness_index([100, 100, 100, 100, 100])
    assert out == 0.0


def test_terrain_roughness_high(ui):
    out = ui._terrain_roughness_index([0, 100, 0, 100, 0])
    assert out > 0


def test_topographic_position_low(ui):
    """Center much lower than neighbors → negative TPI."""
    out = ui._topographic_position_index(0, [100, 100, 100, 100])
    assert out < 0


def test_topographic_position_high(ui):
    """Center much higher than neighbors → positive TPI."""
    out = ui._topographic_position_index(100, [0, 0, 0, 0])
    assert out > 0


# ---------------------------------------------------------------------------
# Decay weight
# ---------------------------------------------------------------------------


def test_exp_decay_weight_at_zero(ui):
    """Distance=0 → weight=1.0."""
    assert ui._exp_decay_weight(0) == 1.0


def test_exp_decay_weight_at_halflife(ui):
    """Distance=halflife → weight≈0.5."""
    out = ui._exp_decay_weight(50, halflife_km=50)
    assert abs(out - 0.5) < 0.05


def test_exp_decay_weight_decays(ui):
    """Higher distance → lower weight."""
    a = ui._exp_decay_weight(10)
    b = ui._exp_decay_weight(100)
    assert a > b


# ---------------------------------------------------------------------------
# Soil quality composite
# ---------------------------------------------------------------------------


def test_soil_quality_composite_returns_normalized(ui):
    """Soil quality composite returns a value in [0, 1] (geometric mean of normalised factors)."""
    out_good = ui._soil_quality_composite(soc=20, nitrogen=2, ph=6.5, cec=20, clay=25)
    out_bad = ui._soil_quality_composite(soc=2, nitrogen=0.1, ph=4, cec=2, clay=80)
    assert 0 <= out_good <= 1
    assert 0 <= out_bad <= 1
    # Good soil > bad soil
    assert out_good > out_bad


# ---------------------------------------------------------------------------
# Compute data confidence
# ---------------------------------------------------------------------------


def test_compute_data_confidence_empty(ui):
    """No data → low confidence."""
    out = ui.compute_data_confidence({})
    assert 0 <= out <= 1


def test_compute_data_confidence_full(ui):
    """Rich data → higher confidence."""
    full = {
        "weather": {"current": {"temperature_2m": 20}},
        "soil": {
            "properties": {
                "layers": [{"name": "clay", "depths": [{"values": {"mean": 250}}]}]
            }
        },
        "elevation": {"center_elevation": 500},
        "water": {"elements": [1, 2, 3]},
        "infra": {"elements": [1, 2, 3, 4]},
    }
    out_full = ui.compute_data_confidence(full)
    out_empty = ui.compute_data_confidence({})
    assert out_full > out_empty
