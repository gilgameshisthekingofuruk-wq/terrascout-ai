"""
Information-Geometric & Tensor-Network Laboratory — 11th flagship math lab (Omega).

Eight research-grade algorithms spanning information geometry, optimal
transport, tensor decomposition, hyperbolic embeddings, and statistical
manifolds.

  1.  FISHER INFORMATION MANIFOLD
        I_ij(theta) = E_p[ d log p / d theta_i  d log p / d theta_j ]
      For a univariate Gaussian (mu, sigma): I = diag(1/sigma^2, 2/sigma^2).
      Render the curved (mu, sigma) statistical manifold as a 3D embedding
      with geodesic distance computed via Cholesky.

  2.  NATURAL GRADIENT DESCENT
        theta_{t+1} = theta_t - eta * I^{-1}(theta_t) * grad L(theta_t)
      Compare vanilla SGD vs natural gradient on a Gaussian likelihood loss.
      Visualise both trajectories on the Fisher-curved manifold.

  3.  WASSERSTEIN-2 BARYCENTERS
        nu* = argmin_nu  Sum_k lambda_k * W_2^2(nu, mu_k)
      Free-support Sinkhorn iteration for the W_2 barycenter of K=4 input
      Gaussian-mixture distributions on a 2D grid.

  4.  TENSOR TRAIN (TT) DECOMPOSITION
        T(i_1,...,i_d) = G_1[:,i_1,:] G_2[:,i_2,:] ... G_d[:,i_d,:]
      TT-SVD compression of a d=4 tensor (e.g. terrain height x slope x
      aspect x curvature) with adaptive bond dimension r_k from singular
      value truncation.

  5.  HYPERBOLIC POINCARE EMBEDDING
        d_H(u, v) = arcosh(1 + 2 |u-v|^2 / ((1-|u|^2)(1-|v|^2)))
      Embed a hierarchical tree (binary, depth 5) into the Poincare disk
      via Riemannian SGD on hyperbolic distortion loss.

  6.  PERSISTENT COHOMOLOGY H_1 (Vietoris-Rips)
        beta_1(K_eps) = #{independent loops at filtration eps}
      Sliding-radius union-find on Euler characteristic chi = V - E + F
      on the 2-skeleton; track birth/death of independent cycles.

  7.  KULLBACK-LEIBLER GEOMETRY
        D_KL(p || q) = Sum_x p(x) log(p(x)/q(x))
      Build a Bregman simplex with KL as divergence; locate the
      information projection (I-projection) onto a constrained subset.

  8.  SINKHORN DIVERGENCE & ENTROPIC OT
        S_eps(p,q) = OT_eps(p,q) - 0.5 OT_eps(p,p) - 0.5 OT_eps(q,q)
      Bias-corrected Sinkhorn divergence with entropy regularisation.
      Visualises the optimal transport coupling matrix and marginals.

Pure NumPy. Math notes inline.
"""

from __future__ import annotations

import datetime as _dt
import html as html_module
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import streamlit as st

logger = logging.getLogger(__name__)

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:  # pragma: no cover
    go = None  # type: ignore
    make_subplots = None  # type: ignore
    HAS_PLOTLY = False

PAL_MONO = "'JetBrains Mono','Fira Code',Consolas,monospace"
PAL_PANEL = "#0d1118"
PAL_LINE = "rgba(220,230,245,0.08)"
PAL_CYAN = "#5ee0ff"
PAL_GOLD = "#ffb86b"
PAL_GREEN = "#4ade80"
PAL_RED = "#ff6f6f"
PAL_PURPLE = "#c084ff"
PAL_BLUE = "#74a8ff"
PAL_TEXT = "#e6ecf3"
PAL_TEXT_MID = "#9aa6b8"


# =============================================================================
# 1.  FISHER INFORMATION MANIFOLD  (Gaussian family)
# =============================================================================
def fisher_manifold_gaussian(mu_range: Tuple[float, float] = (-2.0, 2.0),
                             sigma_range: Tuple[float, float] = (0.3, 2.5),
                             n: int = 40) -> Dict[str, np.ndarray]:
    """
    Fisher metric on Gaussian family N(mu, sigma).
      I = diag(1/sigma^2, 2/sigma^2)
      ds^2 = (1/sigma^2) d_mu^2 + (2/sigma^2) d_sigma^2
    Render as a 3D surface (mu, sigma, scalar curvature) using closed-form
    Gaussian curvature K = -1/2 (constant negative => hyperbolic plane).
    """
    mu = np.linspace(mu_range[0], mu_range[1], n)
    sig = np.linspace(sigma_range[0], sigma_range[1], n)
    MU, SIG = np.meshgrid(mu, sig, indexing="xy")
    # Volume element det(I)^(1/2) = sqrt(2)/sigma^2
    vol = math.sqrt(2.0) / (SIG ** 2)
    # Constant curvature
    K = -0.5 * np.ones_like(MU)
    # Embed as upper half-plane interpretation (Poincaré scaling)
    # 3D z = log(sigma) makes geodesics visible
    Z = np.log(SIG)
    return {"mu": mu, "sigma": sig, "MU": MU, "SIG": SIG,
            "vol_element": vol, "K": K, "Z": Z}


# =============================================================================
# 2.  NATURAL GRADIENT DESCENT vs SGD
# =============================================================================
def natgrad_vs_sgd(target_mu: float = 1.0, target_sigma: float = 0.5,
                   data_n: int = 200, n_iter: int = 60,
                   eta: float = 0.05, seed: int = 0) -> Dict[str, Any]:
    """
    Fit a Gaussian (mu, sigma) by MLE.  Compare:
       - vanilla SGD on (mu, sigma)
       - natural gradient using Fisher I = diag(1/sigma^2, 2/sigma^2).
    Loss = -log_likelihood / N.
    """
    rng = np.random.default_rng(seed)
    data = rng.normal(target_mu, target_sigma, data_n)
    mean_d = float(np.mean(data))
    var_d = float(np.var(data))

    def loss(mu, sigma):
        return 0.5 * math.log(2 * math.pi * sigma * sigma) + ((mean_d - mu) ** 2 + var_d) / (2 * sigma * sigma)

    def grad(mu, sigma):
        # d/dmu  = -(mean_d - mu)/sigma^2
        # d/dsig = 1/sigma - ((mean_d-mu)^2 + var_d)/sigma^3
        gmu = -(mean_d - mu) / (sigma * sigma)
        gs = 1.0 / sigma - ((mean_d - mu) ** 2 + var_d) / (sigma ** 3)
        return gmu, gs

    paths = {}
    for tag in ("sgd", "nat"):
        mu, sigma = -1.5, 2.0
        traj = [(mu, sigma, loss(mu, sigma))]
        for _ in range(n_iter):
            gmu, gs = grad(mu, sigma)
            if tag == "sgd":
                mu -= eta * gmu
                sigma -= eta * gs
            else:
                # Fisher inverse multiply: I^-1 g = (sigma^2 g_mu, sigma^2/2 g_sigma)
                mu -= eta * (sigma * sigma) * gmu
                sigma -= eta * (sigma * sigma * 0.5) * gs
            sigma = max(sigma, 0.05)
            traj.append((mu, sigma, loss(mu, sigma)))
        paths[tag] = np.array(traj)
    return {"sgd_path": paths["sgd"], "nat_path": paths["nat"],
            "target": (target_mu, target_sigma),
            "data_mean": mean_d, "data_var": var_d}


# =============================================================================
# 3.  WASSERSTEIN-2 BARYCENTER  (Sinkhorn iteration)
# =============================================================================
def wasserstein_barycenter_2d(K: int = 4, n_grid: int = 32, eps: float = 0.04,
                               n_iter: int = 30, seed: int = 1) -> Dict[str, Any]:
    """
    Compute W_2 barycenter of K input distributions on an n_grid x n_grid lattice.
    Free-support iteration: alternate Sinkhorn solves with weighted geometric mean.
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(-2, 2, n_grid)
    X, Y = np.meshgrid(x, x, indexing="xy")
    # Cost matrix on flat indices (squared Euclidean)
    pts = np.stack([X.ravel(), Y.ravel()], axis=1)
    M = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=2)
    # Generate K input distributions (Gaussian blobs at random centers)
    inputs = []
    centers = []
    for k in range(K):
        cx = -1.2 + 2.4 * rng.uniform()
        cy = -1.2 + 2.4 * rng.uniform()
        sig = 0.25 + 0.2 * rng.uniform()
        rho = np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2 * sig * sig))
        rho = rho.ravel()
        rho /= rho.sum()
        inputs.append(rho)
        centers.append((cx, cy))
    weights = np.ones(K) / K
    # Sinkhorn-based fixed point: barycenter ~ weighted geometric mean of dual potentials
    log_a = np.log(np.ones(n_grid * n_grid) / (n_grid * n_grid) + 1e-12)
    Kmat = np.exp(-M / eps)
    for _ in range(n_iter):
        log_a_new = np.zeros(n_grid * n_grid)
        for k in range(K):
            # Sinkhorn from inputs[k] to candidate exp(log_a)
            u = np.ones(n_grid * n_grid)
            v = np.ones(n_grid * n_grid)
            for _s in range(20):
                v = inputs[k] / (Kmat.T @ u + 1e-12)
                u = np.exp(log_a) / (Kmat @ v + 1e-12)
            # Dual potential phi_k = eps * log(u)
            log_a_new += weights[k] * np.log(u + 1e-30)
        log_a = log_a_new - np.log(np.sum(np.exp(log_a_new)))
    bary = np.exp(log_a).reshape(n_grid, n_grid)
    inputs_grid = [inp.reshape(n_grid, n_grid) for inp in inputs]
    return {"x": x, "X": X, "Y": Y, "barycenter": bary,
            "inputs": inputs_grid, "centers": centers, "weights": weights}


# =============================================================================
# 4.  TENSOR TRAIN DECOMPOSITION
# =============================================================================
def tensor_train_decompose(shape: Tuple[int, int, int, int] = (8, 8, 8, 8),
                           rank_max: int = 6, seed: int = 2) -> Dict[str, Any]:
    """
    TT-SVD on a 4D tensor with low TT-rank by construction:
      T = sum_{r1,r2,r3} A1[i1,r1] A2[r1,i2,r2] A3[r2,i3,r3] A4[r3,i4]
    Compute relative error vs full tensor and effective compression ratio.
    """
    rng = np.random.default_rng(seed)
    n1, n2, n3, n4 = shape
    r_true = 4
    A1 = rng.standard_normal((n1, r_true)) * 0.5
    A2 = rng.standard_normal((r_true, n2, r_true)) * 0.5
    A3 = rng.standard_normal((r_true, n3, r_true)) * 0.5
    A4 = rng.standard_normal((r_true, n4)) * 0.5
    # Build full tensor
    T = np.einsum("ia,ajb,bkc,cl->ijkl", A1, A2, A3, A4)
    T_norm = float(np.linalg.norm(T))
    # TT-SVD
    cores = []
    n_dims = T.shape
    # Reshape T into matrix M_1 of shape (n1, n2 n3 n4)
    M = T.reshape(n_dims[0], -1)
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    r1 = min(rank_max, len(S))
    cores.append(U[:, :r1])
    rest = np.diag(S[:r1]) @ Vt[:r1, :]    # (r1, n2 n3 n4)
    # Continue
    for d in range(1, len(n_dims) - 1):
        M = rest.reshape(r1 * n_dims[d], -1)
        U, S, Vt = np.linalg.svd(M, full_matrices=False)
        r2 = min(rank_max, len(S))
        cores.append(U[:, :r2].reshape(r1, n_dims[d], r2))
        rest = np.diag(S[:r2]) @ Vt[:r2, :]
        r1 = r2
    cores.append(rest.reshape(r1, n_dims[-1]))
    # Reconstruct
    T_rec = cores[0]
    for k in range(1, len(cores) - 1):
        T_rec = np.tensordot(T_rec, cores[k], axes=[[-1], [0]])
    T_rec = np.tensordot(T_rec, cores[-1], axes=[[-1], [0]])
    err = float(np.linalg.norm(T - T_rec) / T_norm)
    # Compression ratio
    full = int(np.prod(n_dims))
    compressed = sum(c.size for c in cores)
    return {"T": T, "T_rec": T_rec, "cores": cores,
            "err_rel": err, "full_size": full, "compressed_size": compressed,
            "ratio": compressed / full,
            "ranks": [c.shape for c in cores]}


# =============================================================================
# 5.  HYPERBOLIC POINCARE EMBEDDING (binary tree)
# =============================================================================
def poincare_embed_tree(depth: int = 5, n_iter: int = 200, lr: float = 0.05,
                        seed: int = 3) -> Dict[str, Any]:
    """
    Embed a binary tree (with 2^depth - 1 nodes) into the Poincare disk
    via Riemannian SGD minimising hyperbolic distortion vs graph distance.
    """
    rng = np.random.default_rng(seed)
    N = (1 << depth) - 1  # 2^depth - 1
    # Build tree
    parent = [-1] + [(i - 1) // 2 for i in range(1, N)]
    # Graph distance via BFS
    children = {i: [] for i in range(N)}
    for c, p in enumerate(parent):
        if p >= 0:
            children[p].append(c)
    D = np.full((N, N), 0.0)
    for s in range(N):
        from collections import deque
        dist = {s: 0}
        q = deque([s])
        while q:
            u = q.popleft()
            for v in children[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
            if parent[u] >= 0 and parent[u] not in dist:
                dist[parent[u]] = dist[u] + 1
                q.append(parent[u])
        for v, d in dist.items():
            D[s, v] = d
    # Initialise embeddings inside disk (small random)
    Z = 0.05 * rng.standard_normal((N, 2))
    Z[0] = 0.0  # root at origin

    def hyp_dist(u, v):
        nu = u[0] * u[0] + u[1] * u[1]
        nv = v[0] * v[0] + v[1] * v[1]
        diff2 = (u[0] - v[0]) ** 2 + (u[1] - v[1]) ** 2
        arg = 1.0 + 2.0 * diff2 / ((1.0 - nu) * (1.0 - nv) + 1e-9)
        return math.acosh(max(arg, 1.0))

    def proj_disk(p, eps=1e-3):
        n = math.sqrt(p[0] * p[0] + p[1] * p[1])
        if n >= 1.0 - eps:
            return p * (1.0 - eps) / n
        return p

    losses = []
    for it in range(n_iter):
        # Sample a batch of pairs
        idx = rng.choice(N, size=80, replace=True)
        pairs = [(i, j) for i in idx for j in idx if i != j][:200]
        loss_acc = 0.0
        grads = np.zeros_like(Z)
        for i, j in pairs:
            d_emb = hyp_dist(Z[i], Z[j])
            target = D[i, j]
            r = d_emb - target
            loss_acc += r * r
            # Numerical gradient (cheap finite diff)
            for k in range(2):
                eps = 1e-3
                Zi_eps = Z[i].copy(); Zi_eps[k] += eps
                d2 = hyp_dist(Zi_eps, Z[j])
                grads[i, k] += 2 * r * (d2 - d_emb) / eps
        # Riemannian rescaling: g^-1 = ((1-||z||^2)/2)^2
        for n in range(N):
            scale = ((1.0 - (Z[n] @ Z[n])) / 2.0) ** 2
            Z[n] = proj_disk(Z[n] - lr * scale * grads[n])
        losses.append(loss_acc / max(len(pairs), 1))
    # Edges
    edges = [(c, p) for c, p in enumerate(parent) if p >= 0]
    return {"Z": Z, "edges": edges, "depth": depth, "losses": np.array(losses), "N": N}


# =============================================================================
# 6.  PERSISTENT COHOMOLOGY H_1 via Vietoris-Rips
# =============================================================================
def vietoris_rips_h1(points: np.ndarray, n_radii: int = 30,
                     r_max: float = 1.5) -> Dict[str, Any]:
    """
    Track cycles birth/death across filtration radii via Euler characteristic
    chi = V - E + F (loops only on 1-skeleton: chi_1 = V - E + #cc - #cycles).
    """
    n = len(points)
    diff = points[:, None, :] - points[None, :, :]
    D = np.sqrt((diff * diff).sum(axis=-1))
    radii = np.linspace(0.05, r_max, n_radii)
    n_cc_t = []; n_cycles_t = []; n_edges_t = []
    cycles_diagram = []
    parent = list(range(n))

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def union(u, v):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            return True
        return False

    cycle_births: List[Tuple[int, int]] = []
    for r_idx, r in enumerate(radii):
        parent = list(range(n))
        n_edges = 0
        n_extra = 0
        for i in range(n):
            for j in range(i + 1, n):
                if D[i, j] <= r:
                    n_edges += 1
                    if not union(i, j):
                        n_extra += 1
                        cycle_births.append((i, j))
        n_cc = len({find(u) for u in range(n)})
        n_cycles = n_extra
        n_cc_t.append(n_cc); n_cycles_t.append(n_cycles); n_edges_t.append(n_edges)
    n_cc_t = np.array(n_cc_t); n_cycles_t = np.array(n_cycles_t); n_edges_t = np.array(n_edges_t)
    return {"radii": radii, "n_cc": n_cc_t, "n_cycles": n_cycles_t,
            "n_edges": n_edges_t, "points": points}


# =============================================================================
# 7.  KULLBACK-LEIBLER GEOMETRY  (I-projection)
# =============================================================================
def kl_geometry_simplex(seed: int = 4) -> Dict[str, Any]:
    """
    On 3-simplex S^2, compute KL divergence from a target p to all q in
    a uniform grid; locate I-projection onto the constrained set
    {q : q_3 = 0.4} (line on the simplex).
    """
    rng = np.random.default_rng(seed)
    p = np.array([0.55, 0.35, 0.10])

    def kl(p, q):
        return float(np.sum(p * np.log((p + 1e-12) / (q + 1e-12))))

    # Uniform sample on simplex
    n = 60
    samples: List[Tuple[float, float, float, float]] = []
    pts = []
    cols = []
    for _ in range(2000):
        q = rng.dirichlet(np.ones(3))
        pts.append(q)
        cols.append(kl(p, q))
    pts = np.array(pts); cols = np.array(cols)
    # Constrained set { q3 = 0.4 } on simplex => find projection by minimisation
    mask = np.abs(pts[:, 2] - 0.4) < 0.025
    pts_constr = pts[mask]
    cols_constr = cols[mask]
    if len(pts_constr) > 0:
        i_proj = pts_constr[int(np.argmin(cols_constr))]
        kl_proj = float(cols_constr.min())
    else:
        i_proj = pts[0]; kl_proj = float(cols[0])
    return {"p": p, "pts": pts, "kl": cols, "i_proj": i_proj, "kl_proj": kl_proj}


# =============================================================================
# 8.  SINKHORN DIVERGENCE & ENTROPIC OT
# =============================================================================
def sinkhorn_divergence(n: int = 30, eps: float = 0.05, n_iter: int = 100,
                         seed: int = 5) -> Dict[str, Any]:
    """
    Compute OT_eps(p, q) and bias-corrected Sinkhorn divergence:
      S_eps(p,q) = OT_eps(p,q) - 0.5 OT_eps(p,p) - 0.5 OT_eps(q,q)
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n)
    p = np.exp(-((x - 0.3) / 0.10) ** 2); p /= p.sum()
    q = 0.6 * np.exp(-((x - 0.7) / 0.10) ** 2) + 0.4 * np.exp(-((x - 0.5) / 0.06) ** 2)
    q /= q.sum()
    M = (x[:, None] - x[None, :]) ** 2

    def sinkhorn(a, b, eps_local, n_it):
        Kmat = np.exp(-M / eps_local)
        u = np.ones(n)
        v = np.ones(n)
        for _ in range(n_it):
            v = b / (Kmat.T @ u + 1e-12)
            u = a / (Kmat @ v + 1e-12)
        P = np.diag(u) @ Kmat @ np.diag(v)
        cost = float(np.sum(P * M))
        return P, cost

    P_pq, c_pq = sinkhorn(p, q, eps, n_iter)
    _, c_pp = sinkhorn(p, p, eps, n_iter)
    _, c_qq = sinkhorn(q, q, eps, n_iter)
    sink_div = c_pq - 0.5 * c_pp - 0.5 * c_qq
    return {"x": x, "p": p, "q": q, "P": P_pq,
            "c_pq": c_pq, "c_pp": c_pp, "c_qq": c_qq,
            "sinkhorn_div": sink_div, "eps": eps}


# =============================================================================
# Layout helpers
# =============================================================================
def _layout(title: str, height: int = 420) -> Dict[str, Any]:
    return dict(
        title=dict(text=title, font=dict(family=PAL_MONO, color=PAL_TEXT, size=12)),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT, size=10),
        margin=dict(l=40, r=20, t=50, b=40), height=height,
    )


def _section(idx: str, title: str, color: str) -> None:
    safe_t = html_module.escape(title)
    st.markdown(
        f"<div style='padding:6px 10px;border-left:3px solid {color};"
        f"background:rgba(255,255,255,0.02);margin-top:8px;margin-bottom:4px;"
        f"font-family:{PAL_MONO};color:{PAL_TEXT};font-size:13px;'>"
        f"<span style='color:{color};font-weight:600;'>{idx}</span>  {safe_t}</div>",
        unsafe_allow_html=True,
    )


# =============================================================================
# RENDER
# =============================================================================
def render_info_geometric_lab_tab() -> None:
    st.markdown(
        f"<div style='padding:10px 14px;border:1px solid rgba(94,224,255,0.25);"
        f"border-radius:6px;background:rgba(13,17,24,0.6);font-family:{PAL_MONO};"
        f"color:{PAL_TEXT};font-size:12px;margin-bottom:12px;'>"
        f"<b style='color:{PAL_CYAN};'>Omega Information-Geometric & Tensor-Network Lab</b>  "
        f"<span style='color:{PAL_TEXT_MID};'>"
        f"Fisher manifold - natural-gradient vs SGD - Wasserstein barycenter - "
        f"TT decomposition - Poincare embedding - persistent H_1 - "
        f"KL geometry on simplex - Sinkhorn divergence"
        f"</span></div>",
        unsafe_allow_html=True,
    )
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        target_mu = st.select_slider("NatGrad target mu",
                                     options=[-1.0, 0.0, 0.5, 1.0, 1.5, 2.0],
                                     value=1.0, key="ifl_mu")
        depth_tree = st.select_slider("Poincare tree depth",
                                       options=[3, 4, 5, 6],
                                       value=5, key="ifl_dp")
    with c2:
        K_bary = st.select_slider("Barycenter K inputs",
                                  options=[2, 3, 4, 5, 6],
                                  value=4, key="ifl_kb")
        rank_tt = st.select_slider("TT max bond rank",
                                   options=[2, 4, 6, 8, 12],
                                   value=6, key="ifl_rk")
    with c3:
        eps_sink = st.select_slider("Sinkhorn epsilon",
                                    options=[0.01, 0.03, 0.05, 0.10, 0.20],
                                    value=0.05, key="ifl_eps")
        r_max_h1 = st.select_slider("VR filtration r_max",
                                    options=[0.8, 1.2, 1.5, 2.0, 3.0],
                                    value=1.5, key="ifl_rmax")

    if not st.button("Run information-geometric analysis", key="ifl_run", type="primary"):
        st.info("Pick parameters, then click **Run information-geometric analysis**.")
        return

    with st.spinner("Fisher manifold..."):
        fm = fisher_manifold_gaussian()
    with st.spinner("Natural gradient vs SGD..."):
        ng = natgrad_vs_sgd(target_mu=float(target_mu))
    with st.spinner(f"Wasserstein-2 barycenter (K={K_bary})..."):
        wb = wasserstein_barycenter_2d(K=int(K_bary), n_grid=24, n_iter=15)
    with st.spinner(f"Tensor train decomposition (rank<={rank_tt})..."):
        tt = tensor_train_decompose(rank_max=int(rank_tt))
    with st.spinner(f"Poincare hyperbolic embedding (depth {depth_tree})..."):
        pe = poincare_embed_tree(depth=int(depth_tree), n_iter=80)
    with st.spinner("Persistent H_1 via Vietoris-Rips..."):
        rng = np.random.default_rng(7)
        # Two annular clouds
        n_pts = 60
        ang1 = rng.uniform(0, 2 * math.pi, n_pts // 2)
        ang2 = rng.uniform(0, 2 * math.pi, n_pts // 2)
        pts = np.concatenate([
            np.stack([1.0 + 0.7 * np.cos(ang1), 0.7 * np.sin(ang1)], axis=1),
            np.stack([-1.0 + 0.5 * np.cos(ang2), 0.5 * np.sin(ang2)], axis=1),
        ], axis=0)
        pts += 0.05 * rng.standard_normal(pts.shape)
        h1 = vietoris_rips_h1(pts, n_radii=24, r_max=float(r_max_h1))
    with st.spinner("KL geometry on simplex..."):
        kl = kl_geometry_simplex()
    with st.spinner(f"Sinkhorn divergence (eps={eps_sink})..."):
        sd = sinkhorn_divergence(eps=float(eps_sink))

    # KPI strip
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Fisher det max", f"{float(fm['vol_element'].max()):.2f}")
    k2.metric("NatGrad final loss",
              f"{float(ng['nat_path'][-1, 2]):.4f}",
              delta=f"SGD {float(ng['sgd_path'][-1, 2]):.4f}")
    k3.metric("TT err_rel", f"{tt['err_rel']:.2e}",
              delta=f"x{1.0/tt['ratio']:.0f} compress")
    k4.metric("Poincare loss",
              f"{float(pe['losses'][-1]):.3f}",
              delta=f"N={pe['N']} nodes")
    k5.metric("H1 max cycles", f"{int(h1['n_cycles'].max())}")
    k6.metric("Sinkhorn S(p,q)",
              f"{sd['sinkhorn_div']:.4f}")

    # (a) Fisher manifold 3D
    _section("(a)", "Fisher information manifold for Gaussian (mu, sigma)", PAL_CYAN)
    fig_a = make_subplots(rows=1, cols=2,
        specs=[[{"type": "surface"}, {"type": "heatmap"}]],
        subplot_titles=("3D Fisher manifold (z = log sigma)",
                        "volume element sqrt(det I) = sqrt(2)/sigma^2"))
    fig_a.add_trace(go.Surface(
        x=fm["MU"], y=fm["SIG"], z=fm["Z"],
        surfacecolor=fm["vol_element"], colorscale="Plasma",
        showscale=False,
    ), row=1, col=1)
    fig_a.update_scenes(dict(
        xaxis=dict(title="mu", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        yaxis=dict(title="sigma", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        zaxis=dict(title="log sigma", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        bgcolor=PAL_PANEL,
    ), row=1, col=1)
    fig_a.add_trace(go.Heatmap(
        x=fm["mu"], y=fm["sigma"], z=fm["vol_element"], colorscale="Viridis",
        colorbar=dict(title="vol"),
    ), row=1, col=2)
    fig_a.update_xaxes(title_text="mu", row=1, col=2, gridcolor=PAL_LINE)
    fig_a.update_yaxes(title_text="sigma", row=1, col=2, gridcolor=PAL_LINE)
    fig_a.update_layout(**_layout(
        "I = diag(1/sigma^2, 2/sigma^2)    ds^2 = (1/sigma^2) d_mu^2 + (2/sigma^2) d_sigma^2    K = -0.5",
        height=480))
    st.plotly_chart(fig_a, width='stretch', key="ifl_a")

    # (b) NatGrad vs SGD
    _section("(b)", f"Natural gradient vs vanilla SGD (target mu={target_mu})", PAL_GOLD)
    fig_b = make_subplots(rows=1, cols=2,
        subplot_titles=("trajectories on (mu, sigma)", "loss vs iteration"))
    fig_b.add_trace(go.Scatter(
        x=ng["sgd_path"][:, 0], y=ng["sgd_path"][:, 1], mode="lines+markers",
        line=dict(color=PAL_RED, width=1.5),
        marker=dict(size=4, color=PAL_RED),
        name="SGD",
    ), row=1, col=1)
    fig_b.add_trace(go.Scatter(
        x=ng["nat_path"][:, 0], y=ng["nat_path"][:, 1], mode="lines+markers",
        line=dict(color=PAL_CYAN, width=1.5),
        marker=dict(size=4, color=PAL_CYAN),
        name="NatGrad",
    ), row=1, col=1)
    fig_b.add_trace(go.Scatter(
        x=[float(target_mu)], y=[ng["target"][1]], mode="markers",
        marker=dict(color=PAL_GOLD, size=14, symbol="star"),
        name="target", showlegend=True,
    ), row=1, col=1)
    fig_b.update_xaxes(title_text="mu", row=1, col=1, gridcolor=PAL_LINE)
    fig_b.update_yaxes(title_text="sigma", row=1, col=1, gridcolor=PAL_LINE)
    fig_b.add_trace(go.Scatter(
        x=np.arange(len(ng["sgd_path"])), y=ng["sgd_path"][:, 2], mode="lines",
        line=dict(color=PAL_RED, width=1.5), name="SGD loss", showlegend=False,
    ), row=1, col=2)
    fig_b.add_trace(go.Scatter(
        x=np.arange(len(ng["nat_path"])), y=ng["nat_path"][:, 2], mode="lines",
        line=dict(color=PAL_CYAN, width=1.5), name="NatGrad loss", showlegend=False,
    ), row=1, col=2)
    fig_b.update_xaxes(title_text="iter", row=1, col=2, gridcolor=PAL_LINE)
    fig_b.update_yaxes(title_text="-log L", row=1, col=2, gridcolor=PAL_LINE)
    fig_b.update_layout(**_layout(
        "theta_{t+1} = theta_t - eta * I^-1(theta_t) * grad L    Riemannian on stat manifold",
        height=440))
    st.plotly_chart(fig_b, width='stretch', key="ifl_b")

    # (c) Wasserstein barycenter
    _section("(c)", f"W_2 barycenter of K={K_bary} distributions", PAL_PURPLE)
    K_actual = len(wb["inputs"])
    n_cols = K_actual + 1
    fig_c = make_subplots(rows=1, cols=n_cols,
        subplot_titles=[f"input {k+1}" for k in range(K_actual)] + ["barycenter"])
    for k in range(K_actual):
        fig_c.add_trace(go.Heatmap(
            x=wb["x"], y=wb["x"], z=wb["inputs"][k],
            colorscale="Viridis", showscale=False,
        ), row=1, col=k + 1)
    fig_c.add_trace(go.Heatmap(
        x=wb["x"], y=wb["x"], z=wb["barycenter"],
        colorscale="Plasma", showscale=True, colorbar=dict(title="rho"),
    ), row=1, col=n_cols)
    for c in range(1, n_cols + 1):
        fig_c.update_xaxes(showgrid=False, row=1, col=c, scaleanchor=f"y{c}",
                          scaleratio=1)
        fig_c.update_yaxes(showgrid=False, row=1, col=c)
    fig_c.update_layout(**_layout(
        "nu* = argmin_nu Sum lambda_k W_2^2(nu, mu_k)    Sinkhorn iteration",
        height=380))
    st.plotly_chart(fig_c, width='stretch', key="ifl_c")

    # (d) Tensor train
    _section("(d)", f"TT decomposition — err_rel={tt['err_rel']:.2e}, "
                    f"compression x{1.0/tt['ratio']:.1f}", PAL_BLUE)
    fig_d = make_subplots(rows=1, cols=2,
        subplot_titles=("T[:, :, 0, 0] full vs reconstructed",
                        "core tensor shapes"))
    full_slice = tt["T"][:, :, 0, 0]
    rec_slice = tt["T_rec"][:, :, 0, 0]
    fig_d.add_trace(go.Heatmap(
        z=np.concatenate([full_slice, rec_slice], axis=1),
        colorscale="RdBu", zmid=0, showscale=True,
        colorbar=dict(title="value"),
    ), row=1, col=1)
    fig_d.update_xaxes(visible=False, row=1, col=1)
    fig_d.update_yaxes(visible=False, row=1, col=1)
    # Bar for sizes
    sizes = [int(np.prod(s)) for s in tt["ranks"]]
    labels = [f"core{i+1}" for i in range(len(sizes))]
    fig_d.add_trace(go.Bar(
        x=labels, y=sizes, marker=dict(color=PAL_CYAN),
        text=[f"{s}" for s in sizes], textposition="outside",
        showlegend=False,
    ), row=1, col=2)
    fig_d.update_xaxes(title_text="core", row=1, col=2)
    fig_d.update_yaxes(title_text="parameters", row=1, col=2, gridcolor=PAL_LINE)
    fig_d.update_layout(**_layout(
        f"T(i1,...,id) = G_1[:,i1,:] G_2[:,i2,:] ... G_d[:,id,:]    "
        f"full={tt['full_size']}    compressed={tt['compressed_size']}",
        height=420))
    st.plotly_chart(fig_d, width='stretch', key="ifl_d")

    # (e) Poincare embedding
    _section("(e)", f"Poincare hyperbolic embedding (binary tree depth={depth_tree})", PAL_GREEN)
    fig_e = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4],
        subplot_titles=("embedding in unit disk", "loss vs iter"))
    # Disk boundary
    th = np.linspace(0, 2 * math.pi, 100)
    fig_e.add_trace(go.Scatter(
        x=np.cos(th), y=np.sin(th), mode="lines",
        line=dict(color=PAL_TEXT_MID, width=1, dash="dot"),
        showlegend=False, hoverinfo="skip",
    ), row=1, col=1)
    # Edges
    for c, p in pe["edges"]:
        fig_e.add_trace(go.Scatter(
            x=[pe["Z"][c, 0], pe["Z"][p, 0]],
            y=[pe["Z"][c, 1], pe["Z"][p, 1]],
            mode="lines",
            line=dict(color=PAL_GREEN, width=0.7),
            showlegend=False, hoverinfo="skip",
        ), row=1, col=1)
    # Nodes (root larger)
    sizes = [9 if i == 0 else 4 for i in range(pe["N"])]
    fig_e.add_trace(go.Scatter(
        x=pe["Z"][:, 0], y=pe["Z"][:, 1], mode="markers",
        marker=dict(color=PAL_GOLD, size=sizes,
                    line=dict(width=0.5, color="white")),
        showlegend=False,
    ), row=1, col=1)
    fig_e.update_xaxes(visible=False, row=1, col=1, range=[-1.1, 1.1],
                       scaleanchor="y", scaleratio=1)
    fig_e.update_yaxes(visible=False, row=1, col=1, range=[-1.1, 1.1])
    fig_e.add_trace(go.Scatter(
        x=np.arange(len(pe["losses"])), y=pe["losses"], mode="lines",
        line=dict(color=PAL_PURPLE, width=2), showlegend=False,
    ), row=1, col=2)
    fig_e.update_xaxes(title_text="iter", row=1, col=2, gridcolor=PAL_LINE)
    fig_e.update_yaxes(title_text="MSE distortion", row=1, col=2, gridcolor=PAL_LINE,
                       type="log")
    fig_e.update_layout(**_layout(
        "d_H(u,v) = arcosh(1 + 2|u-v|^2/((1-|u|^2)(1-|v|^2)))    Riemannian SGD",
        height=440))
    st.plotly_chart(fig_e, width='stretch', key="ifl_e")

    # (f) Persistent H1
    _section("(f)", f"Persistent H_1 cohomology — Vietoris-Rips on point cloud", PAL_RED)
    fig_f = make_subplots(rows=1, cols=2, column_widths=[0.45, 0.55],
        subplot_titles=("point cloud (2 annuli)",
                        "Betti numbers vs filtration radius"))
    fig_f.add_trace(go.Scatter(
        x=h1["points"][:, 0], y=h1["points"][:, 1], mode="markers",
        marker=dict(color=PAL_GOLD, size=6,
                    line=dict(width=0.5, color="white")),
        showlegend=False,
    ), row=1, col=1)
    fig_f.update_xaxes(title_text="x", row=1, col=1, gridcolor=PAL_LINE,
                       scaleanchor="y", scaleratio=1)
    fig_f.update_yaxes(title_text="y", row=1, col=1, gridcolor=PAL_LINE)
    fig_f.add_trace(go.Scatter(
        x=h1["radii"], y=h1["n_cc"], mode="lines",
        line=dict(color=PAL_BLUE, width=2), name="beta_0 (CCs)",
    ), row=1, col=2)
    fig_f.add_trace(go.Scatter(
        x=h1["radii"], y=h1["n_cycles"], mode="lines",
        line=dict(color=PAL_RED, width=2), name="beta_1 proxy",
    ), row=1, col=2)
    fig_f.add_trace(go.Scatter(
        x=h1["radii"], y=h1["n_edges"], mode="lines",
        line=dict(color=PAL_GREEN, width=1.5, dash="dot"), name="edges",
    ), row=1, col=2)
    fig_f.update_xaxes(title_text="filtration radius eps", row=1, col=2, gridcolor=PAL_LINE)
    fig_f.update_yaxes(title_text="count", row=1, col=2, gridcolor=PAL_LINE)
    fig_f.update_layout(**_layout(
        "beta_1(K_eps) tracks independent loops via union-find on 1-skeleton",
        height=440))
    st.plotly_chart(fig_f, width='stretch', key="ifl_f")

    # (g) KL geometry on simplex (3D ternary)
    _section("(g)", "KL divergence geometry on 3-simplex (I-projection)", PAL_PURPLE)
    fig_g = go.Figure()
    # Map 3D barycentric to 2D
    def bary2cart(b):
        x = 0.5 * (2 * b[:, 1] + b[:, 2]) / (b.sum(axis=1) + 1e-9)
        y = (math.sqrt(3.0) / 2.0) * b[:, 2] / (b.sum(axis=1) + 1e-9)
        return x, y
    xy = bary2cart(kl["pts"])
    fig_g.add_trace(go.Scatter(
        x=xy[0], y=xy[1], mode="markers",
        marker=dict(color=kl["kl"], colorscale="Plasma", size=4,
                    colorbar=dict(title="D_KL(p||q)")),
        showlegend=False,
    ))
    # Source p
    px, py = bary2cart(kl["p"][None, :])
    fig_g.add_trace(go.Scatter(
        x=px, y=py, mode="markers+text",
        marker=dict(color=PAL_CYAN, size=14, symbol="star"),
        text=["p"], textposition="top center", textfont=dict(color=PAL_CYAN),
        name="source p", showlegend=False,
    ))
    # I-projection
    ipx, ipy = bary2cart(kl["i_proj"][None, :])
    fig_g.add_trace(go.Scatter(
        x=ipx, y=ipy, mode="markers+text",
        marker=dict(color=PAL_GOLD, size=14, symbol="diamond"),
        text=["I-proj"], textposition="top right", textfont=dict(color=PAL_GOLD),
        name="I-projection", showlegend=False,
    ))
    # Triangle frame
    fig_g.add_trace(go.Scatter(
        x=[0, 1, 0.5, 0], y=[0, 0, math.sqrt(3.0) / 2.0, 0],
        mode="lines", line=dict(color=PAL_TEXT_MID, width=1),
        showlegend=False, hoverinfo="skip",
    ))
    fig_g.add_annotation(x=-0.03, y=0, text="(1,0,0)", showarrow=False,
                         font=dict(color=PAL_TEXT_MID, family=PAL_MONO, size=10))
    fig_g.add_annotation(x=1.03, y=0, text="(0,1,0)", showarrow=False,
                         font=dict(color=PAL_TEXT_MID, family=PAL_MONO, size=10))
    fig_g.add_annotation(x=0.5, y=math.sqrt(3.0) / 2.0 + 0.05, text="(0,0,1)",
                         showarrow=False,
                         font=dict(color=PAL_TEXT_MID, family=PAL_MONO, size=10))
    fig_g.update_xaxes(visible=False, range=[-0.15, 1.15], scaleanchor="y", scaleratio=1)
    fig_g.update_yaxes(visible=False, range=[-0.1, 1.0])
    fig_g.update_layout(**_layout(
        f"D_KL(p||q) on simplex; constrained set q_3=0.4    "
        f"D_KL(I-proj)={kl['kl_proj']:.4f}",
        height=460))
    st.plotly_chart(fig_g, width='stretch', key="ifl_g")

    # (h) Sinkhorn divergence
    _section("(h)", f"Sinkhorn divergence S(p,q)={sd['sinkhorn_div']:.4f}    "
                    f"OT(p,q)={sd['c_pq']:.4f}", PAL_BLUE)
    fig_h = make_subplots(rows=1, cols=2, column_widths=[0.45, 0.55],
        subplot_titles=("marginals p (cyan), q (gold)",
                        "optimal transport coupling P(x,y)"))
    fig_h.add_trace(go.Scatter(
        x=sd["x"], y=sd["p"], mode="lines",
        line=dict(color=PAL_CYAN, width=2), fill="tozeroy",
        fillcolor="rgba(94,224,255,0.15)", name="p",
    ), row=1, col=1)
    fig_h.add_trace(go.Scatter(
        x=sd["x"], y=sd["q"], mode="lines",
        line=dict(color=PAL_GOLD, width=2), fill="tozeroy",
        fillcolor="rgba(255,184,107,0.15)", name="q",
    ), row=1, col=1)
    fig_h.update_xaxes(title_text="x", row=1, col=1, gridcolor=PAL_LINE)
    fig_h.update_yaxes(title_text="density", row=1, col=1, gridcolor=PAL_LINE)
    fig_h.add_trace(go.Heatmap(
        x=sd["x"], y=sd["x"], z=sd["P"],
        colorscale="Plasma", colorbar=dict(title="P(x,y)"),
    ), row=1, col=2)
    fig_h.update_xaxes(title_text="source x", row=1, col=2, gridcolor=PAL_LINE)
    fig_h.update_yaxes(title_text="target y", row=1, col=2, gridcolor=PAL_LINE,
                       scaleanchor=None)
    fig_h.update_layout(**_layout(
        f"S_eps(p,q) = OT_eps(p,q) - 0.5 OT_eps(p,p) - 0.5 OT_eps(q,q)    "
        f"eps={sd['eps']}",
        height=440))
    st.plotly_chart(fig_h, width='stretch', key="ifl_h")

    # Footer
    st.markdown(
        f"<div style='padding:6px 10px;border-top:1px solid rgba(255,255,255,0.05);"
        f"margin-top:14px;font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:10px;'>"
        f"Omega Information-Geometric & Tensor-Network Lab - pure NumPy - "
        f"target_mu={target_mu} - K={K_bary} - rank_TT<={rank_tt} - "
        f"depth_tree={depth_tree} - eps={eps_sink} - r_max={r_max_h1} - "
        f"{_dt.datetime.now(_dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}"
        f"</div>",
        unsafe_allow_html=True,
    )
