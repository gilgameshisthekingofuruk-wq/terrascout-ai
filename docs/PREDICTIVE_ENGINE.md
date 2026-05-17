# Predictive Engine — Forward-Looking Forecasts

**File**: `src/predictive_engine.py` (~600 lines)

## Purpose

Pure-Python forecasting module that projects 10-domain scores into the
future using:
1. Trend extrapolation
2. Holt's double exponential smoothing (level + trend)
3. Compound effects (cross-domain cascades)

No dependencies beyond the standard library — `math`, `random`, `logging`.

## Public API

```python
from src.predictive_engine import (
    DOMAINS,
    VIABLE_THRESHOLD,        # = 60
    CRITICAL_THRESHOLD,      # = 30
    exponential_smoothing_forecast,
    compute_compound_effects,
    compute_predictive_outlook,
    generate_early_warnings,
    compute_opportunity_windows,
    generate_prediction_narrative,
)
```

## Core algorithms

### Holt's double exponential smoothing

```python
def exponential_smoothing_forecast(values, alpha=0.3, periods=4):
    beta = 0.3
    level = values[0]
    trend = 0.0
    for obs in values[1:]:
        new_level = alpha * obs + (1 - alpha) * (level + trend)
        new_trend = beta * (new_level - level) + (1 - beta) * trend
        level, trend = new_level, new_trend
    return [level + trend * (i + 1) for i in range(periods)]
```

`α=0.3` (level smoothing) and `β=0.3` (trend smoothing) chosen as
moderate sensitivity — high enough to track real changes, low enough
to filter noise.

### Compound effects

`compute_compound_effects(scores, forecast_deltas)` applies four
cascading rules on top of the per-domain projections:

| Rule | Trigger | Effect |
|---|---|---|
| Water → Agriculture | water Δ < 0 | agriculture += water_Δ × 0.5 (lag-1) |
| Infrastructure → Economy | infra Δ > 0 | econ += infra_Δ × 0.35 (lag-2) |
| Hazard collapse | projected hazard < 30 | ALL domains -= 5 |
| Ecology critical | projected eco < 25 | water -= 3 |

Plus the generic `_CROSS_INFLUENCE` matrix for sub-threshold propagation.

## Trend labels

| Annual rate | Label |
|---|---|
| > +0.5 pt/yr | IMPROVING |
| -0.5 to +0.5 | STABLE |
| -2.0 to -0.5 | DECLINING |
| < -2.0 | CRITICAL_DECLINE |

## Time horizons

`compute_predictive_outlook` projects 4 horizons:

| Key | Label | Years out |
|---|---|---|
| `current` | Now | 0 |
| `short_term` | 3 mo | 0.25 |
| `medium_term` | 1 yr | 1.0 |
| `long_term` | 5 yr | 5.0 |

Each horizon gets:
- Per-domain projected score (clamped 0-100)
- Per-domain trend label
- Risk flag (True if any domain falls below CRITICAL_THRESHOLD)

## Tests

`tests/test_predictive_engine.py` covers (13 tests):
- Constant series → constant forecast
- Increasing series → upward forecast
- Empty input → zero forecast
- Compound water → agriculture cascade
- Compound infrastructure → economy lift
- Hazard collapse penalty for all domains
- Ecology critical → water penalty
- Trend label classification (4 zones)
- Horizon trend label
- Clamp bounds + safe mean + analytics extraction

Run: `pytest tests/test_predictive_engine.py -v` → 13/13 PASS.
