# Strategic Synthesis Engine

**File**: `src/strategic_synthesis.py` (~700 lines)

## Purpose

The "intelligence brain" of TerraScout — interpolates ALL subsystems
(11 fusion algorithms, 13+ data sources, 10 domain scores) into a single
strategic assessment with actionable recommendations.

This module does NOT just aggregate data — it INTERPRETS it.

## Output: 8-section assessment

```python
{
    "strategic_score": float,             # 0-100
    "strategic_grade": str,               # "A+"/"A"/"B+"/.../"F"
    "dimensions": {
        "livability":    {"score": ..., "factors": [...]},
        "productivity":  {"score": ..., "factors": [...]},
        "resilience":    {"score": ..., "factors": [...]},
        "sustainability": {"score": ..., "factors": [...]},
        "connectivity":  {"score": ..., "factors": [...]},
    },
    "decision_priority_queue": [...],     # ranked actions
    "narrative": [...],                    # multi-paragraph briefing
    "opportunity_risk_quadrant": dict,
    "multi_horizon": {"short_term", "medium_term", "long_term"},
    "key_insights": [...],                # top 5 interpolated insights
    "confidence_level": float,            # 0-1
    "timestamp": str,
}
```

## 5 Strategic Dimensions

### Livability — Can people live here comfortably?
```
0.35 × habitability + 0.25 × climate_comfort
+ 0.20 × air_environment + 0.20 × water_resources
```

### Productivity — Can this generate economic value?
```
0.30 × agriculture + 0.35 × economic_potential
+ 0.25 × infrastructure + 0.10 × water_resources
```

### Resilience — Can this withstand shocks?
```
0.30 × hazard_safety + 0.25 × geological_stability
+ 0.25 × (100 - systemic_cascade_risk)
+ 0.20 × (1 - cvi_score) × 100
```

### Sustainability — Can this be maintained long-term?
```
0.30 × ecology + 0.25 × water_resources + 0.20 × air_environment
+ 0.15 × agriculture + 0.10 × climate_comfort
```

### Connectivity — Infrastructure and access
```
0.60 × infrastructure + 0.25 × economic_potential
+ population-density bonus (log-scale, max +15)
```

## Composite Strategic Score

**Weighted geometric mean** (NOT arithmetic):

```python
strategic_score = ∏ (dim_score ^ dim_weight)

dim_weights = {
    livability: 0.25,
    productivity: 0.20,
    resilience: 0.25,
    sustainability: 0.15,
    connectivity: 0.15,
}
```

Geometric mean penalises weak dimensions harder than arithmetic.
A location with 90 livability but 10 resilience scores ~30, not ~50.
This matches strategic decision-making where the *weakest link*
dominates feasibility.

## Letter Grade Scale

| Score | Grade |
|---|---|
| ≥97 | A+ |
| ≥93 | A |
| ≥90 | A- |
| ≥87 | B+ |
| ≥83 | B |
| ≥80 | B- |
| ≥77 | C+ |
| ≥73 | C |
| ≥70 | C- |
| ≥67 | D+ |
| ≥60 | D |
| <60 | F |

## Decision Priority Queue

`_build_decision_priority_queue(...)` produces a ranked list of actions
based on:
1. Anomalies (multivariate or per-domain z-score outliers)
2. Cascading systemic risks
3. Critical Vulnerability Index (CVI) thresholds
4. TOPSIS top-ranked criteria
5. Bayesian Belief Network beliefs

Each action item:
```python
{
    "priority": "P0" | "P1" | "P2" | "P3",
    "domain": str,
    "action": str,
    "expected_impact": float,
    "evidence": str,
    "horizon": "short_term" | "medium_term" | "long_term",
}
```

## Narrative generation

`_generate_narrative(...)` produces a multi-paragraph intelligence-style
briefing:

```
§1 EXECUTIVE SUMMARY        — top finding + grade
§2 DIMENSION BREAKDOWN      — each of 5 dimensions
§3 ANOMALY ANALYSIS         — outliers + cascade risks
§4 STRATEGIC RECOMMENDATIONS — top actions from queue
§5 OUTLOOK                  — 5-year projection
```

Templated string composition — no LLM. Deterministic, fast, free.

## Opportunity-Risk Quadrant

`_classify_opportunity_risk(scores, dims, cascade, cvi)` maps the
location to a 2×2 BCG-style matrix:

```
                  Opportunity (high)
                       │
          DEVELOPER ←──┼──→ STAR
                       │
        Risk (low) ────┼──── Risk (high)
                       │
          AVOID    ←───┼───→ HIGH-RISK
                       │
                  Opportunity (low)
```

- **STAR** — high opportunity + low risk = primary investment
- **DEVELOPER** — high opportunity + high risk = bold play
- **HIGH-RISK** — low opportunity + high risk = avoid or hedge
- **AVOID** — low opportunity + low risk = uninteresting

## Multi-Horizon Outlook

`_multi_horizon_outlook(...)` projects each dimension's evolution at:
- `short_term` — 3 months
- `medium_term` — 1 year
- `long_term` — 5 years

Combines exponential smoothing (predictive_engine) with cascade
propagation (scenario_wargaming).

## Confidence calculation

```python
belief = ds_fusion.fused_belief or 0.5
data_conf = raw_data.confidence or 0.5
confidence = belief * 0.6 + data_conf * 0.4
```

Higher of (DS belief, data quality) → higher confidence.

## Tests

`tests/test_strategic_synthesis.py` covers (10 tests):
- Letter grade: top, mid, low, zero
- Empty assessment placeholder schema
- Strategic dimensions for full / low scores
- Master `compute_strategic_assessment` with full inputs
- Master with empty inputs
- Opportunity-risk quadrant classification
- Multi-horizon outlook keys

Run: `pytest tests/test_strategic_synthesis.py -v` → 10/10 PASS.
