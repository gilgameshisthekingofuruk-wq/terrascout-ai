# 01 — Stochastic Field Laboratory (Sigma-1)

**Module:** `src/stochastic_field_lab.py`

Research-grade probabilistic modelling of an SRTM elevation surface fused
with a co-located Open-Meteo weather field. Replaces the unstable Gauss-
Jordan path in `advanced_fusion_algorithms.py` with a Cholesky-stable GPR.

## Algorithms (6)
1. Gaussian Process Regression — anisotropic ARD-RBF kernel, Cholesky.
2. Archimedean Copulas — Clayton, Gumbel, Frank fit via Kendall tau.
3. Spectral Clustering — symmetric normalised Laplacian + k-means++.
4. Kalman Filter / RTS Smoother — constant-velocity model on transect.
5. Quantile Regression — pinball loss at tau in {0.05, 0.5, 0.95}.
6. Persistent Homology H_0 — union-find super-level filtration.

## Key formulas

$$\mu_* = k_*^\top (K + \sigma^2 I)^{-1} y, \qquad \sigma_*^2 = k(x_*,x_*) - k_*^\top (K + \sigma^2 I)^{-1} k_*$$

$$\lambda_L^{\text{Clayton}} = 2^{-1/\theta}, \quad \lambda_U^{\text{Gumbel}} = 2 - 2^{1/\theta}$$

$$L_{\mathrm{sym}} = I - D^{-1/2} W D^{-1/2}, \quad \rho_\tau(u) = u\,(\tau - \mathbf{1}\{u<0\})$$

## Parameters
| Parameter   | Default       | Meaning                              |
|-------------|---------------|--------------------------------------|
| `ell_x`     | tuned by MLE  | RBF lengthscale (longitude)          |
| `ell_y`     | tuned by MLE  | RBF lengthscale (latitude)           |
| `sigma_n`   | tuned by MLE  | Observation noise sigma              |
| `k`         | 4             | Spectral cluster count               |
| `tau`       | {0.05,0.5,0.95}| Quantile levels                     |

## Sample usage
```python
from src.stochastic_field_lab import render_stochastic_field_lab_tab
render_stochastic_field_lab_tab()
```

**References:** Rasmussen and Williams 2006; Daubechies1988; ChambollePock2011 (BIBLIOGRAPHY).
