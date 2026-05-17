# Apex Algorithms — Phase 4

**File**: `src/apex_algorithms.py` (~1100 lines)

Four "apex tier" intelligence algorithms using only stdlib:

1. **Game Theory** — Nash equilibrium + Shapley values
2. **Cellular Automata** — neighbourhood-based propagation
3. **Genetic Algorithm** — evolutionary optimisation
4. **Wavelet Analysis** — multi-resolution decomposition

## Game Theory Analysis

```python
game_theory_analysis(scores: dict, details: dict) -> dict
```

Models the 10 domains as players in a cooperative game. Each player
chooses **invest** vs **neglect**. Payoffs depend on pairwise interactions:

| s_i | s_j | Payoff to player i |
|---|---|---|
| invest | invest | avg × 1.2 (synergy) |
| invest | neglect | s_i × 0.8 (investor bears cost) |
| neglect | invest | s_i × 1.1 (free-riding) |
| neglect | neglect | avg × 0.7 (mutual decline) |

### Nash equilibrium via iterated best-response

```python
strategies = [1] * n          # start all invest
for _ in range(max_iter):
    changed = False
    for i in range(n):
        if best_for_i_is_neglect:
            strategies[i] = 0
            changed = True
    if not changed: break
```

Output identifies "free riders" — domains that would defect from
investment in equilibrium.

### Shapley values via exact submask enumeration

For each player i, sum marginal contributions across all 2^9 = 512
coalitions of the other 9 players, weighted by `|S|! × (n-|S|-1)!`:

```python
total_marginal = Σ_S {|S|! × (n-|S|-1)! × [v(S∪{i}) - v(S)]}
```

This is **exact** (not sampled) — feasible because n=10 keeps the
problem at 10 × 512 = 5120 evaluations per call (~0.1-1 second).

## Cellular Automata

`cellular_automata_simulation(scores, details)` arranges the 10 domains
on a 2D grid, propagates state via von-Neumann neighbourhood (4 cardinal
neighbours), and runs ~50 iterations to stable pattern.

Used to detect emergent self-organisation (waves, stable clusters, chaos).

## Genetic Algorithm

`genetic_optimization(scores, ...)` evolves a population of resource
allocation vectors:
- Genome = 10-element float vector (one per domain), normalised to sum 1
- Fitness = weighted overall score after applying allocation as multiplier
- Operators: roulette selection, single-point crossover, Gaussian mutation
- Population: 50, generations: 30
- Returns best allocation + convergence trace

## Wavelet Analysis

`wavelet_decomposition(scores)` performs Haar wavelet transform on the
ordered score vector to detect:
- Approximation coefficients (low frequency = global trend)
- Detail coefficients (high frequency = local fluctuations)

Wavelet energy at each level identifies which scale dominates the signal.

## Helpers (private)

- `_safe_scores(d)` — fills missing domains with 0.0
- `_clamp(v, lo=0, hi=100)` — bounds enforcement
- `_normalize_allocation(genome)` — sums to 1.0 (used by GA)
- `_shannon_entropy(distribution)` — base-2 entropy with 0-handling

## Tests

`tests/test_apex_algorithms.py` covers (11 tests):
- 10 domains
- Score gap-fill on missing inputs
- Clamp [0, 100]
- Normalise sums to 1.0 (positive / zero / negative inputs)
- Shannon entropy: uniform → log2(N), concentrated → 0, empty → 0
- Game theory returns dict
- Game theory handles invalid input
- Factorial helper (indirect)

Run: `pytest tests/test_apex_algorithms.py -v` → 11/11 PASS.
