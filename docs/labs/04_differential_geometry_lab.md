# 04 — Differential Geometry & Riemannian Curvature Lab (Phi-1)

**Module:** `src/differential_geometry_lab.py`

Treats the SRTM elevation field as a Monge patch in R^3 and computes the
classical machinery of differential geometry from first principles.

## Algorithms (8)
1. Metric Tensor g_ij from the embedding.
2. Inverse Metric g^ij.
3. Christoffel Symbols of the second kind.
4. Riemann Curvature Tensor R^l_ijk.
5. Ricci Tensor R_ij + Scalar Curvature R.
6. Gaussian K and Mean H curvatures.
7. Geodesic RK4 integration.
8. Parallel Transport + holonomy.

## Key formulas

$$g_{11} = 1 + f_x^2,\ g_{12} = f_x f_y,\ g_{22} = 1 + f_y^2$$

$$\Gamma^k_{ij} = \tfrac{1}{2} g^{kl}(\partial_i g_{jl} + \partial_j g_{il} - \partial_l g_{ij})$$

$$R^l_{ijk} = \partial_i \Gamma^l_{jk} - \partial_j \Gamma^l_{ik} + \Gamma^l_{im}\Gamma^m_{jk} - \Gamma^l_{jm}\Gamma^m_{ik}$$

$$K = \frac{f_{xx} f_{yy} - f_{xy}^2}{(1 + f_x^2 + f_y^2)^2}, \qquad \frac{d^2 x^k}{dt^2} + \Gamma^k_{ij} \dot x^i \dot x^j = 0$$

## Parameters
| Parameter | Default | Meaning                          |
|-----------|---------|----------------------------------|
| `step`    | 1e-3    | RK4 geodesic step                |
| `loop_n`  | 24      | Vertices in parallel-transport loop |

## Sample usage
```python
from src.differential_geometry_lab import render_differential_geometry_lab_tab
render_differential_geometry_lab_tab()
```

**References:** do Carmo 1976; classical Riemannian geometry.
