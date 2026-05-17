# Advanced Algorithms — Phase 3

**File**: `src/advanced_algorithms.py` (~700 lines)

Four additional analytical engines using only stdlib (`math`, `collections`):

1. **VIKOR** — multi-criteria compromise ranking
2. **Markov Chain** — state stability + steady-state analysis
3. **Entropy** — Shannon-based information content
4. **Pareto** — multi-objective dominance frontier

## VIKOR — Compromise Ranking

```python
vikor_compromise_ranking(scores: dict, weights: dict | None = None) -> dict
```

VIKOR ranks alternatives by their distance from an ideal solution **and**
from an anti-ideal solution, balancing group utility (S) and individual
regret (R).

### Algorithm

For each domain (treated as alternative AND criterion in this self-similar
mode):

1. Build perspective matrix: `raw`, `risk_adjusted`, `deviation`
2. Find ideal `f*` = max per criterion, anti-ideal `f-` = min
3. Compute weighted Manhattan-like distance:
   ```
   S_i = Σ w_c × (f*_c - f_ic) / (f*_c - f-_c)
   ```
4. Compute Chebyshev-like distance:
   ```
   R_i = max_c { w_c × (f*_c - f_ic) / (f*_c - f-_c) }
   ```
5. Compromise:
   ```
   Q_i = v × (S_i - S*) / (S- - S*) + (1-v) × (R_i - R*) / (R- - R*)
   ```
   with `v=0.5` (balanced strategy)

6. Rank by Q ascending — smallest Q wins

### Stability condition (Opricovic 1998)

Result is "stable" if `Q(rank2) - Q(rank1) ≥ 1/(n-1)`. Otherwise the
algorithm flags multi-winner ambiguity.

### Output

```python
{
    "rankings": [
        {"domain": "agriculture", "label": "Agriculture",
         "S": 0.32, "R": 0.18, "Q": 0.05, "rank": 1, "score": 78},
        ...
    ],
    "ideal_solution": {...},
    "anti_ideal": {...},
    "compromise_domain": "agriculture",
    "compromise_label": "Agriculture",
    "vikor_v": 0.5,
    "stability_condition": True,
}
```

## Markov Chain Stability

```python
markov_chain_stability(scores: dict) -> dict
```

Models the 10 domains as states in a finite Markov chain. States:
`CRITICAL` (<30), `WEAK` (<50), `MODERATE` (<70), `STRONG` (≥70).

The transition matrix is hand-coded based on domain regression-to-mean
priors:

```python
P[CRITICAL] = [0.40, 0.35, 0.20, 0.05]   # tends to improve
P[WEAK]     = [0.10, 0.45, 0.35, 0.10]
P[MODERATE] = [0.05, 0.20, 0.50, 0.25]
P[STRONG]   = [0.02, 0.08, 0.30, 0.60]   # tends to stay strong
```

`_steady_state(P)` runs `P^k` until convergence and returns the limiting
distribution.
`_mean_first_passage(P, target=STRONG)` reports expected steps to reach
the strongest state from each starting state.

## Entropy / Information Analysis

```python
entropy_information_analysis(scores: dict, details: dict | None) -> dict
```

Quantifies uncertainty across the 10 domains using:

1. **Shannon entropy** on bucketed score distribution
2. **Information gain** per domain (entropy reduction if domain were known)
3. **Effective number of distinct states** = 2^entropy

Higher entropy = more disordered / less predictable system.
Information gain identifies the most decisive domains for narrative summary.

## Pareto Frontier

```python
pareto_frontier_analysis(scores: dict, details: dict | None) -> dict
```

Identifies the Pareto-optimal subset across all (domain_i, domain_j) pairs.
Domain A dominates B if A ≥ B in all criteria AND A > B in at least one.

Output:
```python
{
    "pareto_optimal": ["agriculture", "habitability", ...],
    "dominated": ["air_environment", "ecology", ...],
    "frontier_size": 4,
    "domination_count": {"agriculture": 0, "ecology": 3, ...},
}
```

The pareto_optimal set are domains for which no other domain is strictly
better — they represent uniquely good trade-offs.

## Tests

`tests/test_advanced_algorithms.py` covers (8 tests):
- VIKOR rankings cover all 10 domains with rank 1..10 unique
- VIKOR ideal/anti-ideal/compromise/stability_condition fields present
- VIKOR handles invalid scores (empty dict)
- Transition matrix shape (4×4) with row sums = 1.0
- State counts sum to 10
- All <30 → all in CRITICAL state
- All ≥70 → all in STRONG state

Run: `pytest tests/test_advanced_algorithms.py -v` → 8/8 PASS.
