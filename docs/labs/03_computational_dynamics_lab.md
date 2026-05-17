# 03 — Computational Dynamics Laboratory (Delta-1)

**Module:** `src/computational_dynamics_lab.py`

High-performance numerical PDE + inverse-problem playground driven by
SRTM elevation. Eight 3-D Plotly visualisations, all pure NumPy.

## Algorithms (8)
1. Heat Equation — FTCS explicit scheme.
2. Wave Equation — leapfrog scheme.
3. Shallow-Water (Saint-Venant) — Lax-Friedrichs.
4. Filtered Back-Projection — Radon inverse via Fourier slice.
5. Reaction-Diffusion (Brusselator) — forward Euler.
6. Lagrangian Particle Tracker — RK4 on -grad(h).
7. Tikhonov-Regularised Inverse — Cholesky + L-curve.
8. CFL Dashboard + Spectral Decay — diagnostics.

## Key formulas

$$u^{n+1}_{i,j} = u^n_{i,j} + \tfrac{\alpha \Delta t}{h^2} \big[u^n_{i+1,j} + u^n_{i-1,j} + u^n_{i,j+1} + u^n_{i,j-1} - 4 u^n_{i,j}\big]$$

$$\partial_t U = D_U \nabla^2 U + a - (b+1)U + U^2 V, \qquad \partial_t V = D_V \nabla^2 V + b U - U^2 V$$

$$x^* = (A^\top A + \lambda I)^{-1} A^\top y$$

## Parameters
| Parameter   | Default | Meaning                                |
|-------------|---------|----------------------------------------|
| `r_CFL`     | 0.20    | Stability ratio for heat equation      |
| `(a,b,DU,DV)` | (1,3,2,22) | Brusselator above Hopf            |
| `lambda_T`  | L-curve | Tikhonov regulariser                   |
| `N_part`    | 200     | RK4 tracer particles                   |

## Sample usage
```python
from src.computational_dynamics_lab import render_computational_dynamics_lab_tab
render_computational_dynamics_lab_tab()
```

**References:** Crank-Nicolson 1947; Lax-Friedrichs 1954.
