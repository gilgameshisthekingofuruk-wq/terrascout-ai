# 18 — Computational Biology & Genomics Lab (Xi-2)

**Module:** `src/computational_biology_lab.py`

Eight algorithms across bioinformatics, evolutionary genomics, protein
folding, and gene regulatory dynamics.

## Algorithms (8)
1. K-mer spectrum + Shannon entropy.
2. Smith-Waterman local alignment.
3. HP-lattice protein folding (Dill model, MC annealing).
4. Codon usage + RSCU.
5. UPGMA phylogenetic tree.
6. Gene regulatory ODE network (repressilator).
7. NK fitness landscape + Wright-Fisher dynamics.
8. PAM/BLOSUM-like substitution matrix.

## Key formulas

$$H(i,j) = \max\{0,\ H(i-1,j-1) + s(a,b),\ H(i-1,j) + g,\ H(i,j-1) + g\}$$

$$E_{HP} = -\#\{\text{H-H non-bonded contacts}\}$$

$$\frac{dX_i}{dt} = \frac{\beta_i}{1 + (X_{\text{rep}}/K_i)^n} - \gamma_i X_i$$

$$d(C_i, C_j) = \frac{|C_i| d_i + |C_j| d_j}{|C_i| + |C_j|}, \qquad S(a,b) = \log_2 \frac{P(a,b)}{P(a) P(b)}$$

## Parameters
| Parameter | Default | Meaning                       |
|-----------|---------|-------------------------------|
| `k`       | 4       | k-mer length                  |
| `gap`     | -2      | Smith-Waterman gap penalty    |
| `L_HP`    | 20      | HP chain length               |
| `N,K`     | (10, 4) | NK fitness landscape          |

## Sample usage
```python
from src.computational_biology_lab import render_computational_biology_lab_tab
render_computational_biology_lab_tab()
```

**References:** SmithWaterman1981; ElowitzLeibler2000; Kauffman1989.
