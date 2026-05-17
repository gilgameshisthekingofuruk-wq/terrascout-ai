# 08 — Cosmological & Relativistic Field Lab (Kappa-1)

**Module:** `src/cosmological_field_lab.py`

Seven research-grade algorithms spanning General Relativity, cosmology,
and large-scale structure formation.

## Algorithms (7)
1. FLRW scale factor — Friedmann equations RK4.
2. Schwarzschild metric + Riemann curvature — Kretschmann scalar.
3. Gravitational lensing deflection — point-mass.
4. CMB angular power spectrum — Sachs-Wolfe + acoustic peaks.
5. Press-Schechter halo mass function.
6. NFW dark matter halo profile.
7. Primordial power spectrum + BBKS transfer function.

## Key formulas

$$H^2 = H_0^2 \left[\Omega_r/a^4 + \Omega_m/a^3 + \Omega_k/a^2 + \Omega_\Lambda\right]$$

$$ds^2 = -(1 - r_s/r) c^2 dt^2 + (1 - r_s/r)^{-1} dr^2 + r^2(d\theta^2 + \sin^2\theta\,d\varphi^2)$$

$$\alpha(b) = \frac{4 G M}{c^2 b}, \qquad \frac{dn}{dM} = \frac{\bar\rho}{M} \left|\frac{d\nu}{dM}\right| f(\nu)$$

$$\rho(r)/\rho_{\text{crit}} = \frac{\delta_c}{(r/r_s)(1 + r/r_s)^2}$$

## Parameters
| Parameter | Default | Meaning                                    |
|-----------|---------|--------------------------------------------|
| `Omega_m` | 0.315   | Matter density parameter (LambdaCDM)       |
| `Omega_L` | 0.685   | Cosmological constant density              |
| `delta_c` | 1.686   | Linear collapse threshold                  |
| `c_NFW`   | 10      | NFW concentration                          |

## Sample usage
```python
from src.cosmological_field_lab import render_cosmological_field_lab_tab
render_cosmological_field_lab_tab()
```

**References:** Friedmann1922; Schwarzschild1916; PressSchechter1974; NavarroFrenkWhite1996; BBKS1986.
