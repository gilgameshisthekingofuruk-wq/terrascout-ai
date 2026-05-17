# 13 — Crystallography & Condensed-Matter Lab (Pi-1)

**Module:** `src/crystallography_band_lab.py`

Eight algorithms across solid-state physics, X-ray crystallography,
electronic structure, and statistical mechanics.

## Algorithms (8)
1. Bravais lattices (3D) — SC, BCC, FCC, HCP.
2. X-ray diffraction (Bragg + structure factor).
3. Tight-binding band structure (1D).
4. Tight-binding 2D square lattice.
5. Brillouin zone polyhedron (Wigner-Seitz).
6. Fermi surface.
7. 2D Ising Monte Carlo (Onsager phase transition).
8. Phonon dispersion + density of states (Born-von Karman).

## Key formulas

$$n \lambda = 2 d \sin\theta, \qquad F_{hkl} = \sum_j f_j \exp\!\left[2\pi i (h x_j + k y_j + l z_j)\right]$$

$$E(k) = \varepsilon_0 - 2 t \cos(k a), \qquad E(k_x, k_y) = -2 t [\cos(k_x a) + \cos(k_y a)]$$

$$H = -J \sum_{\langle i,j\rangle} s_i s_j, \qquad T_c = \frac{2 J}{\log(1 + \sqrt 2)}$$

$$\omega(k) = 2 \sqrt{K/M}\,|\sin(k a / 2)|$$

## Parameters
| Parameter | Default | Meaning                          |
|-----------|---------|----------------------------------|
| `t`       | 1.0     | Hopping integral (tight-binding) |
| `J`       | 1.0     | Ising coupling                   |
| `N_grid`  | 32      | Spin lattice side                |

## Sample usage
```python
from src.crystallography_band_lab import render_crystallography_band_lab_tab
render_crystallography_band_lab_tab()
```

**References:** Onsager1944; Ashcroft-Mermin 1976.
