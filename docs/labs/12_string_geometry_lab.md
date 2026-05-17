# 12 — String-Theory & Higher-Dimensional Geometry Lab (Sigma-2)

**Module:** `src/string_geometry_lab.py`

Eight algorithms across algebraic geometry, number theory, relativity,
and fractals.

## Algorithms (8)
1. Calabi-Yau quintic slice in CP^4.
2. 4-D hypercube (tesseract) rotation.
3. Riemann zeta on the critical strip.
4. Modular form j-invariant.
5. AdS / Poincare half-plane.
6. Lorentz boost spacetime + light cone.
7. Penrose P3 tiling (golden-ratio rhombs).
8. Mandelbrot + Julia escape time.

## Key formulas

$$z_1^5 + z_2^5 + z_3^5 + z_4^5 + z_5^5 = 0 \subset \mathbb{CP}^4$$

$$\zeta(s) = \sum_{n=1}^\infty n^{-s}, \qquad j(\tau) = E_4^3 / \Delta = q^{-1} + 744 + 196884 q + \cdots$$

$$ds^2 = \frac{dx^2 + dy^2}{y^2}, \qquad x' = \gamma(x - v t), \quad t' = \gamma(t - v x / c^2)$$

$$z_{n+1} = z_n^2 + c$$

## Parameters
| Parameter | Default | Meaning                              |
|-----------|---------|--------------------------------------|
| `depth`   | 3       | Penrose substitution depth           |
| `iters`   | 256     | Mandelbrot escape iterations         |
| `T_max`   | 50      | Number of zeta zeros marked          |

## Sample usage
```python
from src.string_geometry_lab import render_string_geometry_lab_tab
render_string_geometry_lab_tab()
```

**References:** Penrose1974; Mandelbrot1980.
