# 09 — Plasma & Magnetohydrodynamic Field Lab (Phi-2)

**Module:** `src/plasma_mhd_field_lab.py`

Eight algorithms across kinetic theory, ideal/resistive MHD, space
plasma physics, and reconnection.

## Algorithms (8)
1. Earth dipole magnetosphere — McIlwain L-shells.
2. Solar wind Parker spiral.
3. Resistive MHD induction equation.
4. Sweet-Parker reconnection rate.
5. Vlasov-Poisson Landau damping — semi-Lagrangian Cheng-Knorr.
6. Alfven wave dispersion + magnetosonic modes.
7. Auroral oval (Feldstein).
8. Magnetopause Chapman-Ferraro standoff.

## Key formulas

$$B(r,\theta) = \frac{\mu_0 m}{4 \pi r^3} \sqrt{1 + 3 \cos^2\theta}$$

$$\partial_t B = \nabla \times (v \times B) + \eta \nabla^2 B, \qquad v_{in}/v_A = 1/\sqrt{S}$$

$$\partial_t f + v\,\partial_x f - (E/m) \partial_v f = 0, \qquad \partial_x E = \rho/\varepsilon_0$$

$$r_{mp}/R_E = \left(\frac{2 B_E^2}{\mu_0 \rho_{sw} v_{sw}^2}\right)^{1/6}$$

## Parameters
| Parameter | Default | Meaning                          |
|-----------|---------|----------------------------------|
| `v_sw`    | 400 km/s| Solar wind speed                 |
| `eta`     | 1e-4    | Magnetic resistivity             |
| `K_p`     | 3       | Geomagnetic activity index       |

## Sample usage
```python
from src.plasma_mhd_field_lab import render_plasma_mhd_field_lab_tab
render_plasma_mhd_field_lab_tab()
```

**References:** ParkerSpiral1958; SweetParker1957; Landau 1946.
