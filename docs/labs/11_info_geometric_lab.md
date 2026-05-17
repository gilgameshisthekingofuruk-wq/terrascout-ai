# 11 — Information-Geometric & Tensor-Network Lab (Omega-1)

**Module:** `src/info_geometric_lab.py`

Eight algorithms across information geometry, optimal transport, tensor
decomposition, and hyperbolic embeddings.

## Algorithms (8)
1. Fisher information manifold.
2. Natural gradient descent.
3. Wasserstein-2 barycenters (Sinkhorn).
4. Tensor Train decomposition (TT-SVD).
5. Hyperbolic Poincare embedding.
6. Persistent cohomology H_1 (Vietoris-Rips).
7. Kullback-Leibler geometry + I-projection.
8. Sinkhorn divergence + entropic OT.

## Key formulas

$$I_{ij}(\theta) = \mathbb{E}_p\!\left[\partial_{\theta_i} \log p\,\partial_{\theta_j} \log p\right]$$

$$\theta_{t+1} = \theta_t - \eta\,I^{-1}(\theta_t)\,\nabla L(\theta_t)$$

$$T(i_1,\dots,i_d) = G_1[:,i_1,:]\,G_2[:,i_2,:]\cdots G_d[:,i_d,:]$$

$$d_H(u,v) = \operatorname{arcosh}\!\left(1 + \frac{2 \|u-v\|^2}{(1-\|u\|^2)(1-\|v\|^2)}\right)$$

## Parameters
| Parameter | Default | Meaning                          |
|-----------|---------|----------------------------------|
| `eps`     | 1e-2    | Sinkhorn entropy regularisation  |
| `r_TT`    | adaptive| Tensor Train bond dimension      |
| `depth`   | 5       | Tree depth for Poincare embedding|

## Sample usage
```python
from src.info_geometric_lab import render_info_geometric_lab_tab
render_info_geometric_lab_tab()
```

**References:** Amari 1998 (information geometry); SinkhornKnopp1967.
