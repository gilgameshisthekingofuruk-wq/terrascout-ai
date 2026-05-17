# Scenario Wargaming Engine

**File**: `src/scenario_wargaming.py` (~700 lines)

## Concept

Palantir-style "what-if" simulator over the 10 intelligence domains.
Each scenario specifies a name, duration in years, and a list of events
(domain × impact × timing). The engine simulates the result via:

1. Direct event impacts at year 0 (immediate) or year 1 (delayed)
2. Markov-like cascade propagation through the influence matrix
3. Random Gaussian noise (deterministic via `random.seed(42)`)
4. Year-by-year clamping to [0, 100]

## Influence matrix

Asymmetric directed edges (source, target, coefficient):

```python
INFLUENCE_MATRIX = [
    ("water_resources",      "agriculture",        0.40),
    ("agriculture",          "economic_potential", 0.30),
    ("infrastructure",       "economic_potential", 0.30),
    ("infrastructure",       "habitability",       0.20),
    ("hazard_safety",        "habitability",       0.30),
    ("hazard_safety",        "infrastructure",    -0.15),  # negative
    ("ecology",              "water_resources",    0.20),
    ("ecology",              "air_environment",    0.25),
    ("air_environment",      "habitability",       0.15),
    ("climate_comfort",      "agriculture",        0.20),
    ("geological_stability", "hazard_safety",      0.30),
    ("water_resources",      "ecology",            0.20),
    ("economic_potential",   "infrastructure",     0.15),
]
```

Asymmetry encodes real causal direction: a drought (water_resources ↓)
crashes agriculture, but failed crops don't dry up rivers.

## Marginal cascade

The critical correctness fix: cascade uses **year-over-year marginal**
deltas, not cumulative. If you cascade cumulative water_drop=−10 every
year:

```
year 0: water -10 → agriculture -4
year 1: water still -10 (cumulative) → agriculture -4 (overcounted!)
```

Using marginals:
```
year 0: water marginal -10 → agriculture -4
year 1: water marginal 0 → no propagation
```

This preserves the Markov property and matches real-world causal physics.

## API

```python
from src.scenario_wargaming import (
    DOMAINS,
    INFLUENCE_MATRIX,
    run_scenario_wargame,
    get_predefined_scenarios,
    generate_wargame_narrative,
)

scores = {d: 50 for d in DOMAINS}
scenario = {
    "name": "Drought + Heatwave",
    "duration_years": 3,
    "events": [
        {"domain": "water_resources", "impact": -25, "timing": "immediate"},
        {"domain": "climate_comfort", "impact": -15, "timing": "immediate"},
        {"domain": "agriculture",     "impact": -10, "timing": "delayed"},
    ],
}
result = run_scenario_wargame(scores, scenario)
print(result["final_overall"])
print(result["timeline"])
print(result["cascade_effects"])
```

## Result schema

```python
{
    "scenario_name": str,
    "timeline": [
        {"year": int, "scores": dict, "overall": float, "events": list[str]},
        ...
    ],
    "final_scores": dict,
    "final_overall": float,
    "delta_from_baseline": dict,        # per-domain delta
    "overall_delta": float,
    "worst_domain": str,
    "most_improved": str,
    "cascade_effects": list[str],       # human-readable propagation log
}
```

## Predefined scenarios

`get_predefined_scenarios()` returns 10 ready-to-run scenarios:
- Drought + Heatwave
- Earthquake (M7+)
- Major Flood
- Pandemic Wave
- Wildfire Season
- Industrial Boom
- Eco-Restoration Initiative
- Trade Embargo
- Climate Adaptation Plan
- Infrastructure Mega-Project

Each uses the `_sc(name, desc, events, duration=3)` and `_ev(domain, impact,
timing="immediate")` shorthands for compact definitions.

## Determinism

`random.seed(42)` at the start of each run guarantees that re-running the
same scenario produces identical results. This is critical for a what-if
tool — users compare scenarios side-by-side and need stable numbers.

## Performance

Single scenario, 3 years, 10 domains: ~5 ms.
20-scenario batch via `generate_wargame_narrative`: ~120 ms.

## Tests

`tests/test_scenario_wargaming.py` covers (13 tests):
- Domain constants
- Influence matrix size + valid coefficients
- Score normalisation (missing → default)
- Cascade propagation (water → agriculture at 0.40)
- Cascade description format
- Minimal scenario timeline (year 0 + 1 + 2)
- Immediate event applies at year 0
- Score clamping to [0, 100] under extreme inputs
- Predefined scenarios count and structure
- Helper builders (`_sc`, `_ev`)
- Deterministic with seed

Run: `pytest tests/test_scenario_wargaming.py -v` → 13/13 PASS.
