# Omniscient Engine — 5-Algorithm Fusion

**File**: `src/omniscient_engine.py` (≈1380 lines)

## Purpose

The master fusion engine combining 5 advanced algorithms into a single
unified assessment. Used by the Foundry pipeline (Stage 2) and the
Fusion Console page.

## The 5 fusion algorithms

### A. CP Tensor Decomposition (ALS)

`tensor_decomposition(scores, details, raw_data)` decomposes the
domain × source × time tensor into K latent factors via Alternating
Least Squares. Reveals:
- Dominant factor weights
- Top contributing domains per factor
- Reconstruction error (lower = better)

Pure-Python ALS implementation.

### B. Enhanced Dempster-Shafer (Yager + PCR6)

`enhanced_evidence_fusion(scores, algorithm_results)` fuses evidence
from multiple algorithm outputs using:
- **Yager rule** — conflict redistributed to the universal set
- **PCR6** (Proportional Conflict Redistribution rule 6) — redistribution
  proportional to evidence strength

Output is a belief mass distribution over 7 hypotheses
(VERY_LOW / LOW / ... / VERY_HIGH).

### C. Gaussian Copula Dependency Analysis

`copula_dependency_analysis(scores, details)` separates marginals from
joint dependencies:
1. Rank-transform each domain → uniform marginals
2. Fit Gaussian copula to ranks
3. Extract Spearman correlation matrix
4. Identify tail dependencies (extreme co-movements)

Reveals dependency patterns invisible to Pearson correlation.

### D. Yang-Singh Evidential Reasoning

`evidential_reasoning_synthesis(scores, all_algorithm_results)` implements
the Yang-Singh ER algorithm for multi-attribute decision making with
incomplete information. Produces:
- Synthesised utility distribution
- Confidence intervals
- Per-criterion contribution

### E. MCGDM (OWA + Bonferroni)

`mcgdm_synthesis(all_results)` — Multi-Criteria Group Decision Making
using:
- **OWA** (Ordered Weighted Averaging) operators with linguistic quantifiers
- **Bonferroni mean** for handling correlations between criteria
- **Hesitant fuzzy** values for expressing uncertainty

Produces a final ranked recommendation considering all algorithm outputs.

## Helper functions

### Linear algebra (pure Python)
- `_dot(a, b)` — vector dot product
- `_norm(v)` — Euclidean norm

### Ranking
- `_rank_data(values)` — average-rank ordering with tie handling
- `_spearman_corr(x, y)` — Spearman ρ via rank-transform + Pearson

### Output formatting
- `_grade(score)` — 0-100 → letter grade A+/A/A-/B+/.../F
- `_safe_float(val, default=0.0)` — robust numeric coercion

## Master orchestrator

```python
from src.omniscient_engine import compute_omniscient_assessment

result = compute_omniscient_assessment(hub_data, all_algorithm_results)
```

Returns a unified assessment dict with:
- `tensor` — CP-ALS output
- `evidence_fusion` — DS Yager+PCR6 belief masses
- `copula` — dependency matrix + tail behavior
- `evidential_reasoning` — Yang-Singh utility
- `mcgdm` — OWA+Bonferroni final ranking
- `synthesis` — narrative paragraphs combining all 5 outputs
- `confidence_interval` — propagated CI in quadrature
- `master_synthesis` — top-level recommendation

## Search across results

`search_and_visualize(keyword, scores, details, raw_data)` implements the
"keyword highlights matching tiles/results" feature from the prompt.txt
spec. Searches across all algorithm outputs and returns matching evidence
with provenance.

## Tests

`tests/test_omniscient_engine.py` covers (20 tests):
- Linear algebra: dot, norm, Pythagorean, zero
- Rank: basic, reverse, ties (average rank)
- Spearman: perfect positive (=1), perfect negative (=-1), independent
- Grade: top → A, mid → B/C, low → D/F
- Safe float: valid, string, garbage, None, custom default
- 5 fusion algorithms exposed and callable
- Master orchestrator + search_and_visualize present

Run: `pytest tests/test_omniscient_engine.py -v` → 20/20 PASS.
