# 07 — Topological Atmosphere & Climate Lab (Chi-1)

**Module:** `src/topological_climate_lab.py`

Six interlocking algorithms bridging fluid mechanics, chaos theory, and
computational topology.

## Algorithms (6)
1. Barotropic Navier-Stokes 2-D — vorticity-streamfunction FFT solver.
2. Lorenz-63 attractor — RK4 with Poincare section.
3. Finite-Time Lyapunov Exponent (FTLE) — Cauchy-Green tensor.
4. Atmospheric tomography — 4-layer ISA stacked voxels.
5. Persistent cohomology H_1 — Vietoris-Rips on FTLE samples.
6. Takens phase-space embedding — Whitney delay reconstruction.

## Key formulas

$$\partial_t \omega + (u \cdot \nabla)\omega = \nu \nabla^2 \omega, \qquad \nabla^2 \psi = -\omega$$

$$\dot x = \sigma(y - x), \quad \dot y = x(\rho - z) - y, \quad \dot z = xy - \beta z$$

$$\sigma(x_0, T) = \tfrac{1}{T} \log \sqrt{\lambda_{\max}(C)}, \quad C = (\partial \Phi_T/\partial x_0)^\top (\partial \Phi_T/\partial x_0)$$

$$y_t = (x_t, x_{t+\tau}, x_{t+2\tau}, \dots, x_{t+(m-1)\tau})$$

## Parameters
| Parameter        | Default | Meaning                     |
|------------------|---------|-----------------------------|
| `(sigma,rho,beta)` | (10, 28, 8/3) | Lorenz-63 canonical |
| `nu`             | 1e-3    | NS viscosity                |
| `T_FTLE`         | 1.0     | Lagrangian integration time |

## Sample usage
```python
from src.topological_climate_lab import render_topological_climate_lab_tab
render_topological_climate_lab_tab()
```

**References:** Lorenz1963; TakensEmbedding1981; Edelsbrunner-Harer 2010.
