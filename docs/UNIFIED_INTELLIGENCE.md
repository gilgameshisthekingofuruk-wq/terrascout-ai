# Unified Intelligence Engine

**File**: `src/unified_intelligence.py` (≈2920 lines)

## Purpose

The master math library used across the codebase. Defines:
- 35+ pure-math helpers (sigmoid, entropy, gini, fractal, wavelet, etc.)
- `INTELLIGENCE_DOMAINS` — the canonical 10-domain registry with weights,
  colors, indicators
- `compute_domain_scores(raw_data)` — produces all 10 scores
- `compute_advanced_analytics(scores, details, raw_data)` — derived
  metrics for downstream engines
- `compute_data_confidence(data)` — 0-1 confidence proxy

Pure stdlib + math. No scipy / numpy.

## INTELLIGENCE_DOMAINS

The 10-domain registry that drives everything downstream:

```python
INTELLIGENCE_DOMAINS = {
    "habitability":         {"weight": 0.12, "color": "#3b82f6", ...},
    "agriculture":          {"weight": 0.10, "color": "#10b981", ...},
    "ecology":              {"weight": 0.10, "color": "#22c55e", ...},
    "hazard_safety":        {"weight": 0.12, "color": "#ef4444", ...},
    "water_resources":      {"weight": 0.10, "color": "#06b6d4", ...},
    "infrastructure":       {"weight": 0.10, "color": "#8b5cf6", ...},
    "climate_comfort":      {"weight": 0.08, "color": "#f59e0b", ...},
    "economic_potential":   {"weight": 0.10, "color": "#fbbf24", ...},
    "air_environment":      {"weight": 0.08, "color": "#84cc16", ...},
    "geological_stability": {"weight": 0.10, "color": "#6366f1", ...},
}
```

Total weights sum to 1.0. The weights reflect the relative importance for
the unified overall score.

## Math helpers

### Normalisation / scoring
- `_sigmoid(x, midpoint=50, steepness=0.1)` — soft 0/1 transition centred at midpoint
- `_zscore_norm(value, mean, std, scale=100)` — standard score → 0-100
- `_exp_decay_weight(distance_km, halflife_km=50)` — distance-based decay

### Diversity (ecology / land use)
- `_shannon_diversity(counts)` — natural-log entropy
- `_pielous_evenness(counts)` — Shannon / log(richness), [0, 1]
- `_simpson_diversity(counts)` — 1 - Σ p²
- `_berger_parker_dominance(counts)` — max share

### Inequality / concentration
- `_gini_coefficient(values)` — [0, 1] inequality
- `_herfindahl_hirschman_index(counts)` — Σ share², [0, 1]

### Probability / fusion
- `_bayesian_risk(prior, likelihoods)` — sequential Bayesian update
- `_kl_divergence(p_dist, q_dist)` — KL(P||Q) on dict distributions
- `_information_gain(feature_vals, target_vals, threshold)` — entropy reduction

### Spatial
- `_morans_i_proxy(center_val, neighbor_vals)` — local autocorrelation
- `_topographic_position_index(center, neighbors)` — TPI elevation context
- `_terrain_roughness_index(elevations)` — surface variability
- `_slope_variability(elevations, grid_spacing_m=500)` — gradient stdev
- `_local_spatial_autocorrelation(center, neighbors)` — LISA proxy

### Time series / signals
- `_seismic_gutenberg_richter(magnitudes)` — `b`-value estimation
- `_precipitation_seasonality_index(daily_precip)` — Walsh-Lawler index
- `_dft_naive(signal)` — slow DFT (uses internally)
- `_spectral_entropy(signal)` — spectral richness
- `_haar_wavelet_decomposition(signal)` — multi-resolution approx + detail
- `_fractal_box_dimension(values)` — Hurst-like complexity

### Domain-specific
- `_soil_quality_composite(soc, nitrogen, ph, cec, clay)` — weighted geometric mean
- `_carrying_capacity_estimate(details)` — habitability ceiling proxy
- `_logistic_growth_potential(...)` — sigmoid growth model

### Statistical / multivariate
- `_multivariate_anomaly_score(values, baselines)` — z² aggregate
- `_domain_covariance_matrix(scores)` — 10×10 cov from time-aligned series
- `_monte_carlo_score_confidence(...)` — bootstrap-style 5/95 CI
- `_ks_test_proxy(observed, expected)` — Kolmogorov-Smirnov
- `_renyi_entropy(distribution, alpha)` — generalised entropy
- `_tsallis_entropy(distribution, q)` — non-extensive entropy

## Public computation API

```python
from src.unified_intelligence import (
    INTELLIGENCE_DOMAINS,
    compute_domain_scores,
    compute_advanced_analytics,
    compute_data_confidence,
)

scores = compute_domain_scores(raw_data)        # → dict {domain: 0-100}
analytics = compute_advanced_analytics(scores, details, raw_data)
conf = compute_data_confidence(raw_data)        # → 0.0-1.0
```

## Score derivation pattern

For each of the 10 domains, `compute_domain_scores` runs ~5-15 sub-scoring
helpers, each producing a 0-100 sub-score. The final domain score is a
weighted average of sub-scores. Each sub-score handles its own input
robustness (missing data → 50 default, type mismatch → safe fallback).

## Tests

`tests/test_unified_intelligence.py` covers (28 tests):
- Sigmoid: midpoint=0.5, extremes
- Z-score: at mean, above mean, zero std
- Shannon / Pielou / Simpson / Berger-Parker (uniform vs concentrated)
- Bayesian risk: probability bounds, low evidence reduces
- KL divergence on dict input
- Gini: equality, max inequality
- HHI: monopoly = 1.0, competitive = 0.25
- Moran's I proxy
- Terrain roughness: flat = 0, rugged > 0
- Topographic position: low / high
- Exponential decay: at 0 → 1.0, at halflife → 0.5
- Soil quality composite: bounded, good > bad
- Data confidence: full > empty

Run: `pytest tests/test_unified_intelligence.py -v` → 28/28 PASS.
