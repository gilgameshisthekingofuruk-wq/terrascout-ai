# 14 — Fluid Turbulence & Spectral-Analysis Lab (Delta-2)

**Module:** `src/turbulence_spectral_lab.py`

Eight algorithms covering isotropic turbulence, vortex dynamics, LES,
and multifractal intermittency.

## Algorithms (8)
1. Kolmogorov K41 energy spectrum.
2. Taylor-Green vortex (3D ribbons).
3. Reynolds stress tensor + Lumley triangle.
4. Karman vortex street + Strouhal number.
5. Smagorinsky LES sub-grid model.
6. Vortex stretching omega . grad u.
7. Energy cascade / multi-scale budget.
8. Intermittency structure functions (K41 vs She-Leveque).

## Key formulas

$$E(k) = C_K\,\varepsilon^{2/3}\,k^{-5/3}$$

$$u = \sin x\,\cos y\,\cos z, \quad v = -\cos x\,\sin y\,\cos z, \quad w = 0$$

$$\nu_t = (C_s \Delta)^2 |S|, \qquad |S| = \sqrt{2 S_{ij} S_{ij}}$$

$$\zeta_p^{\text{She-Leveque}} = p/9 + 2\,(1 - (2/3)^{p/3})$$

## Parameters
| Parameter | Default | Meaning                          |
|-----------|---------|----------------------------------|
| `C_K`     | 1.5     | Kolmogorov constant              |
| `C_s`     | 0.17    | Smagorinsky coefficient          |
| `St`      | ~0.21   | Karman-vortex Strouhal           |

## Sample usage
```python
from src.turbulence_spectral_lab import render_turbulence_spectral_lab_tab
render_turbulence_spectral_lab_tab()
```

**References:** Kolmogorov1941; SheLeveque1994; Smagorinsky 1963.
