# 17 — Quantum Gravity & Black Hole Lab (Omega-2)

**Module:** `src/quantum_gravity_lab.py`

Eight algorithms across General Relativity, black-hole physics,
gravitational waves, and semiclassical gravity.

## Algorithms (8)
1. Schwarzschild geodesics (timelike + null orbits).
2. Kerr ergosphere (rotating black hole).
3. Gravitational lensing 3D ray trace.
4. Accretion disk + relativistic Doppler beaming.
5. Gravitational wave inspiral chirp (h_+, h_x).
6. Penrose diagram (compactified Schwarzschild).
7. Hawking radiation Planck-like spectrum.
8. ADM 3+1 decomposition.

## Key formulas

$$V(r) = (1 - r_s/r)(1 + L^2/r^2) \quad \text{(timelike)}$$

$$r_{\text{horizon}} = M + \sqrt{M^2 - a^2}, \qquad r_{\text{ergo}}(\theta) = M + \sqrt{M^2 - a^2 \cos^2\theta}$$

$$T_H = \frac{\hbar c^3}{8 \pi G M k_B}, \qquad \frac{dN}{d\nu\,dt} \propto \frac{1}{e^{h\nu / k_B T_H} - 1}$$

$$ds^2 = -\alpha^2 dt^2 + \gamma_{ij}(dx^i + \beta^i dt)(dx^j + \beta^j dt)$$

## Parameters
| Parameter | Default | Meaning                         |
|-----------|---------|---------------------------------|
| `M`       | 1.0     | Black hole mass (geometric units)|
| `a/M`     | 0.5     | Kerr spin parameter              |
| `r_ISCO`  | 3 r_s   | Inner stable circular orbit      |

## Sample usage
```python
from src.quantum_gravity_lab import render_quantum_gravity_lab_tab
render_quantum_gravity_lab_tab()
```

**References:** Schwarzschild1916; Kerr1963; Hawking1974.
