# 15 — Lie Group & Differential Geometry Lab (Gamma-1)

**Module:** `src/lie_group_geometry_lab.py`

Eight algorithms across Riemannian geometry, Lie groups, and curvature
theory.

## Algorithms (8)
1. Riemannian metric on 2-manifolds (sphere, torus).
2. Geodesic RK4 integration.
3. Parallel transport + holonomy.
4. Exponential map (cut locus on the sphere).
5. Killing vector fields (so(3), Cartan).
6. SO(3) Lie algebra + rotation group exponential.
7. Gauss / mean curvatures + umbilical points.
8. Gauss-Bonnet integral (Euler characteristic check).

## Key formulas

$$g_{\text{sphere}} = \mathrm{diag}(R^2,\,R^2 \sin^2\theta), \qquad g_{\text{torus}} = \mathrm{diag}((R + r\cos v)^2,\,r^2)$$

$$\frac{D V^k}{ds} + \Gamma^k_{ij} V^i \frac{dx^j}{ds} = 0$$

$$[J_x, J_y] = i J_z, \qquad \int_M K\,dA = 2\pi \chi(M)$$

## Parameters
| Parameter | Default | Meaning                          |
|-----------|---------|----------------------------------|
| `R`       | 1.0     | Sphere radius                    |
| `(R,r)`   | (2,1)   | Torus major / minor radii        |

## Sample usage
```python
from src.lie_group_geometry_lab import render_lie_group_geometry_lab_tab
render_lie_group_geometry_lab_tab()
```

**References:** Helgason 1978 (Lie groups & symmetric spaces).
