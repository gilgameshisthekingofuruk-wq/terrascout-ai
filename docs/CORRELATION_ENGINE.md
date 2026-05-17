# Correlation Engine

**File**: `src/correlation_intelligence.py` (~600 lines)

## Purpose

Cross-domain correlation analysis discovering hidden dependencies,
contradiction patterns, and influence networks across the 10 intelligence
domains.

Pure-Python — no scipy / numpy. Built on a 45-pair theoretical baseline
matrix tuned by score patterns.

## Architecture

Three layered analyses:

```
1. Correlation Matrix      compute_correlation_matrix(scores, ...)
       ↓ matrix
2. Influence Network       compute_influence_network(matrix, scores)
       ↓ edges
3. Anomaly Detection       detect_anomalous_relationships(matrix, scores)
       ↓ anomalies
4. Insight Generation      generate_correlation_insights(...)
```

`compute_full_correlation_analysis` orchestrates all four.

## Theoretical baseline

`_BASE_PAIRS` is a hand-curated 45-edge ground-truth from the
ecology / economic / civil engineering literature:

```python
_BASE_PAIRS = [
    ("agriculture", "habitability", 0.65),       # food → people
    ("climate_comfort", "habitability", 0.80),   # climate → people
    ("agriculture", "water_resources", 0.85),    # crops need water
    ("ecology", "water_resources", 0.65),        # wetlands recharge aquifers
    ("ecology", "infrastructure", -0.20),        # roads hurt habitats
    ("hazard_safety", "infrastructure", -0.30),  # disasters destroy infra
    ("geological_stability", "hazard_safety", 0.75),
    ("agriculture", "ecology", 0.45),
    ...
]
```

Each tuple is `(domain_a, domain_b, theoretical_correlation)`. The
correlations are signed: +0.85 strong positive, -0.30 negative coupling.

## Score-based adjustment

`compute_correlation_matrix(scores)` starts from `_BASE_PAIRS` then
adjusts based on observed score patterns:

| Pattern | Adjustment |
|---|---|
| Both domains > 70 | +0.10 (strengthens existing positive correlation) |
| Both domains < 30 | +0.10 (negative co-deficiency strengthens link) |
| One > 70, other < 30 | −0.10 (divergent → weaker correlation) |
| Otherwise | unchanged |

Then clamps to [-1, 1].

## Influence network

For each pair with `|correlation| > 0.3`:
```python
strength = |correlation| × |score_diff| / 100.0
direction = higher_scored → lower_scored
```

Output:
```python
{
    "edges": [{"from": ..., "to": ..., "strength": ..., "correlation": ...}],
    "most_influential": str,
    "most_dependent": str,
    "hub_score": dict,      # per-domain centrality
}
```

## Cluster detection

`_CLUSTER_DEFS` predefines 4 logical clusters:
1. **Environmental Health** (ecology, water_resources, air_environment)
2. **Human Development** (habitability, infrastructure, economic_potential)
3. **Risk Factors** (hazard_safety, geological_stability)
4. **Agricultural Potential** (agriculture, water_resources, climate_comfort)

A cluster qualifies if at least one intra-cluster correlation > 0.5
AND average intra-cluster correlation > 0.40.

## Anomalous relationships

`detect_anomalous_relationships(matrix, scores)` flags pairs where:
- Theoretical correlation is positive but observed scores diverge widely
- Theoretical is negative but observed scores converge

These mark places where the local context contradicts global priors —
typically interesting findings worth investigating.

## Insight generation

`generate_correlation_insights(corr, infl, anomalies, scores)` produces
narrative bullets:
- Strongest cluster
- Most influential domain
- Most dependent domain
- Top 3 anomalous pairs with explanation
- Score-based interpretation

Deterministic templated strings — fast, free, predictable.

## API

```python
from src.correlation_intelligence import (
    DOMAINS,
    compute_correlation_matrix,
    compute_influence_network,
    detect_anomalous_relationships,
    generate_correlation_insights,
    compute_full_correlation_analysis,    # one-shot
)

scores = {d: 50 for d in DOMAINS}
result = compute_full_correlation_analysis(scores, details={}, raw_data={})
```

## Tests

`tests/test_correlation_intelligence.py` covers (12 tests):
- 10-domain constant
- Hand-curated _BASE_PAIRS size ≥ 30
- Safe score default fallback
- _key canonicalisation (sorted tuple)
- Clamp [-1, 1] bounds
- Label dictionary lookup
- 10×10 matrix shape
- Diagonal = 1.0
- Symmetric
- Strongest positive sorted descending
- Score-based adjustment (high+high → strengthens)
- Influence network structure
- Cluster detection

Run: `pytest tests/test_correlation_intelligence.py -v` → 13/13 PASS.

## Limitations

- This is a **statistical model**, not a causal inference engine.
  Correlations reflect prior beliefs + observed patterns, not proven
  causation.
- The 45-pair baseline is hand-curated from one domain expert's reading
  of ecology + economics literature. It's reasonable but not the only
  defensible answer.
- Score-adjustment thresholds (70 / 30) are nominal — they could be
  parameterised for more sensitivity studies.
