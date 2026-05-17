# 16 — Soft-Matter & Polymer Physics Lab (Phi-3)

**Module:** `src/soft_matter_polymer_lab.py`

Eight algorithms across polymer statistical mechanics, membranes,
percolation, and stochastic surface growth.

## Algorithms (8)
1. Self-avoiding walk (Flory exponent).
2. Gaussian chain end-to-end distribution.
3. Worm-like chain (Kratky-Porod, persistence length).
4. Rouse normal modes.
5. Gel / network percolation (3D bond).
6. Edwards-Wilkinson surface growth.
7. KPZ nonlinear surface growth.
8. Helfrich lipid membrane bending energy.

## Key formulas

$$\langle R^2 \rangle (N) \sim N^{2\nu}, \qquad \nu_3 \approx 0.588$$

$$\langle R^2 \rangle = 2 l_p L \left(1 - \frac{l_p}{L} (1 - e^{-L/l_p})\right)$$

$$\partial_t h = \nu \nabla^2 h + \tfrac{\lambda}{2} (\nabla h)^2 + \eta \quad \text{(KPZ)}$$

$$E = \tfrac{\kappa}{2} \int (2 H)^2 dA + \sigma \int dA$$

## Parameters
| Parameter | Default | Meaning                          |
|-----------|---------|----------------------------------|
| `N`       | 200     | Chain segments                   |
| `l_p`     | 5       | Persistence length               |
| `kappa`   | 1       | Membrane bending modulus         |
| `p_c`     | ~0.2488 | 3D bond percolation threshold    |

## Sample usage
```python
from src.soft_matter_polymer_lab import render_soft_matter_polymer_lab_tab
render_soft_matter_polymer_lab_tab()
```

**References:** KratkyPorod1949; Helfrich1973; KPZ 1986.
