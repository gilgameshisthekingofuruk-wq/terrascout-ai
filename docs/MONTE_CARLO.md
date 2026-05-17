# Monte Carlo Risk Simulation

**File**: `src/monte_carlo_engine.py` (~700 lines)

## Purpose

Probabilistic risk analysis through Monte Carlo simulation. Given current
domain scores and a confidence factor, the engine samples N stochastic
realisations of the future state and produces a full probability
distribution + risk classification.

Pure-Python — only `math`, `random`, `logging` from stdlib.

## Algorithm

For each of N=10000 iterations:
1. For each of 10 domains:
   - Sample a value from a **triangular distribution** centred on the
     observed score
   - Triangle width depends inversely on confidence
2. Compute weighted-average overall score using `DOMAIN_WEIGHTS`
3. Record the result

After N iterations, compute:
- mean, std, percentiles (5, 25, 50, 75, 95)
- VaR (Value at Risk) = p5
- Probability of exceeding viable / hazard thresholds
- Per-domain distribution stats
- Histogram bins for plotting

## Triangular distribution

```python
def _triangular_sample(low, mode, high):
    u = random.random()
    fc = (mode - low) / (high - low)
    if u < fc:
        return low + math.sqrt(u * (high - low) * (mode - low))
    return high - math.sqrt((1 - u) * (high - low) * (high - mode))
```

Triangular is the most pessimistic non-trivial distribution when only
"best/most-likely/worst" are known. Standard in PERT/CPM project risk
analysis and ASTM E2506 risk-based corrective action.

## Risk classification

`_classify_risk(mean, std)` produces one of 6 labels:

| Mean | Std | Label |
|---|---|---|
| ≥70 | <10 | LOW RISK — High Confidence |
| ≥70 | ≥10 | MODERATE RISK — Volatile Upside |
| ≥50 | <15 | MODERATE RISK — Stable Performance |
| ≥50 | ≥15 | ELEVATED RISK — High Uncertainty |
| ≥30 | any | HIGH RISK — Marginal Viability |
| <30 | any | CRITICAL RISK — Significant Concerns |

This 6-zone matrix recognises that **uncertainty is itself a risk**:
high-mean + high-std locations are riskier than they appear from the
point estimate alone.

## Public API

```python
from src.monte_carlo_engine import (
    DOMAIN_WEIGHTS,
    DOMAIN_DISPLAY_NAMES,
    monte_carlo_risk_simulation,
    scenario_stress_test,
    sensitivity_analysis,
    convergence_check,
    generate_mc_summary,
)

scores = {"habitability": 75, "agriculture": 60, ...}
result = monte_carlo_risk_simulation(scores, confidence=0.7, n_iterations=10000)

# Access
overall = result["overall"]
print(overall["mean"], overall["p5"], overall["p95"])
print(overall["probability_above_60"])
print(result["risk_classification"])
print(result["domain_distributions"]["Habitability"])
```

## Result schema

```python
{
    "overall": {
        "mean": float, "std": float,
        "p5": float, "p25": float, "p50": float, "p75": float, "p95": float,
        "var_95": float,                  # = p5
        "probability_above_60": float,    # % iterations
        "probability_above_40": float,
        "probability_below_30": float,
    },
    "domain_distributions": {
        "Habitability": {"mean": float, "p5": ..., "p50": ..., "p95": ...},
        ...
    },
    "histogram_bins": [(score, count), ...],   # for plotting
    "n_iterations": int,
    "confidence_input": float,
    "risk_classification": str,
}
```

## Higher-order functions

### `scenario_stress_test(scores, confidence, scenarios)`

Re-runs the simulation with each scenario applied (each scenario specifies
a domain delta) and reports comparative metrics.

### `sensitivity_analysis(scores, confidence)`

Tornado chart data: how much does zeroing or maxing each domain shift
the overall score? Identifies which domains dominate the outcome.

### `convergence_check(scores, confidence)`

Demonstrates that the chosen N produces a stable mean — runs the
simulation at N/2, N, 2N and reports max delta. Used by the Auto Analyzer
to justify the iteration count.

### `generate_mc_summary(result)`

Returns a list of human-readable narrative strings:
```python
[
    "The expected overall site score is 70.2 (median 70.1) with a "
    "standard deviation of 1.9, yielding a LOW RISK — High Confidence "
    "classification.",
    "Under worst-case conditions (5th percentile), the score drops to "
    "67.0, while the best-case (95th percentile) reaches 73.2.",
    "There is a 99.0% probability that the site achieves a viable score.",
    "The domains contributing most uncertainty are Geological Stability "
    "and Water Resources (90% spreads of 20.9 and 20.7 points)."
]
```

## Tests

`tests/test_monte_carlo.py` covers (12 tests):
- DOMAIN_WEIGHTS sum to 1.0
- Triangular sample in range
- Triangular skew toward mode
- Percentile basic / empty / single
- Population std formula
- Risk classification 6 zones
- Weighted average + fallback
- Full simulation output structure
- High confidence → tighter distribution
- generate_mc_summary returns narrative list

Run: `pytest tests/test_monte_carlo.py -v` → 12/12 PASS.

## Performance

| N iterations | Time | Memory |
|---|---|---|
| 1,000 | 50 ms | 5 MB |
| 10,000 | 400 ms | 30 MB |
| 100,000 | 4 s | 300 MB |

The Auto Analyzer uses N=2000 by default (200 ms, sufficient stability).
