# 02 — Manifold Dynamics Laboratory (Mu-1)

**Module:** `src/manifold_dynamics_lab.py`

Six nonlinear lenses on an SRTM elevation field: diffusion-map embedding,
mean-reverting noise, Turing patterns, optimal transport, extreme-value
tails, and Helmholtz-Hodge field decomposition.

## Algorithms (6)
1. Diffusion Maps — alpha-normalised heat kernel, Coifman-Lafon 2006.
2. Ornstein-Uhlenbeck SDE — exact discrete update, MLE on AR(1).
3. Gray-Scott Reaction-Diffusion — Turing patterns on seeded grid.
4. Optimal Transport — Sinkhorn-Knopp entropic regularisation.
5. Extreme Value Theory — Generalised Pareto (peaks-over-threshold).
6. Helmholtz-Hodge Decomposition — DCT/DST spectral Poisson inversion.

## Key formulas

$$P_{ij} = \frac{k_\alpha(x_i,x_j)}{\sum_j k_\alpha(x_i,x_j)}, \quad k_\alpha(x,y) = \frac{\exp(-\|x-y\|^2/\varepsilon)}{(q(x) q(y))^\alpha}$$

$$dX_t = \theta(\mu - X_t)\,dt + \sigma\,dW_t$$

$$\partial_t U = D_u \nabla^2 U - U V^2 + F(1-U), \qquad \partial_t V = D_v \nabla^2 V + U V^2 - (F+k) V$$

$$F = \nabla \varphi + \nabla^\perp \psi + h, \quad G(x) = 1 - (1 + \xi x/\sigma)^{-1/\xi}$$

## Parameters
| Parameter | Default | Meaning                              |
|-----------|---------|--------------------------------------|
| `epsilon` | auto    | Diffusion-kernel bandwidth           |
| `theta`   | MLE     | OU mean-reversion rate               |
| `(F,k)`   | (0.04, 0.06) | Gray-Scott pattern regime       |
| `eps_OT`  | 1e-2    | Sinkhorn entropy regularisation      |
| `xi`      | L-moments | GPD shape parameter                |

## Sample usage
```python
from src.manifold_dynamics_lab import render_manifold_dynamics_lab_tab
render_manifold_dynamics_lab_tab()
```

**References:** CoifmanLafon2006; SinkhornKnopp1967; HostingGPD1990.
