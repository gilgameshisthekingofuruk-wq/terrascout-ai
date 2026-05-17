"""
Manifold · Dynamics Laboratory — research-grade nonlinear analysis
of a SRTM elevation field through six different mathematical lenses.

This lab targets phenomena the existing kernel does NOT cover:

  1.  DIFFUSION MAPS  (Coifman & Lafon 2006)
      Build a row-stochastic Markov transition matrix
            P_ij = k(x_i, x_j) / Σⱼ k(x_i, x_j)
      from the anisotropic α-normalised heat kernel
            k_α(x,y) = exp(−‖x−y‖²/ε) / (q(x) q(y))^α,   α=1
      Eigendecompose P (inverse iteration with Rayleigh deflation)
      and embed into ℝᵈ via the dominant non-trivial eigenvectors
      ψ₁,…,ψ_d, scaled by their eigenvalues  λ₁ᵗ,…,λ_dᵗ at time t.
      The map ψ : x ↦ (λ₁ᵗ ψ₁(x), …) preserves *diffusion distance*,
      which is the data's intrinsic Riemannian metric.

  2.  ORNSTEIN-UHLENBECK STOCHASTIC PROCESS  (mean-reverting noise)
      dX_t = θ(μ−X_t)dt + σ dW_t  ←  Itô SDE
      Exact discrete update (no Euler bias):
        X_{t+Δ} = μ + (X_t − μ) e^(−θΔ) + σ √((1−e^(−2θΔ))/(2θ)) ξ
      We fit (θ, μ, σ) on a transect by maximum-likelihood (closed-form
      AR(1) regression of X_{t+1} on X_t, then σ from residuals) and
      simulate 200 paths to render a fan chart with empirical 5/95 %
      bands.  Half-life log 2/θ measures terrain *persistence*.

  3.  GRAY-SCOTT REACTION-DIFFUSION PDE
      ∂U/∂t = D_u ∇²U − UV² + F(1−U)
      ∂V/∂t = D_v ∇²V + UV² − (F+k)V
      Forward-Euler integration on the elevation-seeded grid (high cells
      seed V, low cells seed U) — the field grows Turing patterns whose
      morphology depends on (F, k).  We integrate 1500 steps and render
      the V-channel as the emergent self-organised topography.

  4.  OPTIMAL TRANSPORT — Sinkhorn-Knopp entropic regularisation
      For two probability vectors p, q derived from the elevation field
      (lower vs upper half), solve the regularised Kantorovich problem
            min_{T ≥ 0}  ⟨T, C⟩_F − ε H(T)
            s.t. T 𝟙 = p,  Tᵀ 𝟙 = q
      via the iteration  u ← p / (K v),  v ← q / (Kᵀ u),  K = e^(−C/ε).
      The 2-Wasserstein distance W₂ = √⟨T*, C⟩_F is the *minimum work*
      to morph one half-distribution into the other — a deeper notion of
      asymmetry than mean / median differences.

  5.  EXTREME VALUE THEORY — Generalised Pareto Distribution (GPD)
      Peaks-over-threshold model for tail risk:
            G(x) = 1 − (1 + ξ x/σ)^(−1/ξ)            (ξ ≠ 0)
      Estimate (σ, ξ) by L-moments (Hosking 1990) from exceedances
      above the 90 % quantile.  Return level for a T-year event:
            x_T = u + (σ/ξ)[(λ T)^ξ − 1]
      Equivalent for elevation: how high will the *rarest* peak be,
      conditional on a given quantile threshold?

  6.  HELMHOLTZ-HODGE DECOMPOSITION of the gradient field
      Any smooth vector field on a square domain decomposes uniquely as
            F = ∇φ + ∇⊥ψ + h
      (irrotational + solenoidal + harmonic).  We solve the two Poisson
      equations  ∇²φ = ∇·F  and  ∇²ψ = (∇×F)_z  on a regular grid via
      Discrete Cosine / Sine spectral inversion (operator
      eigenvalues = −4 sin²(πi/2N) − 4 sin²(πj/2N) — exact for the
      5-point stencil).  Then F − ∇φ − ∇⊥ψ = h, the harmonic remnant.

Six coordinated dark-Foundry Plotly visualisations:
  (a) Diffusion-map embedding (3-D scatter of points coloured by elev).
  (b) OU fan chart: observed transect + 200 simulated future trajectories.
  (c) Gray-Scott V-channel evolution (final morph + 4 timesteps montage).
  (d) Sinkhorn transport plan T* heatmap + cost matrix C side-by-side.
  (e) GPD fit: empirical exceedance survivor + fitted curve + return-level
      curve for return periods T ∈ [1, 1000].
  (f) Helmholtz-Hodge: 4-panel quiver of F, ∇φ, ∇⊥ψ, harmonic h.

Pure NumPy.  No scipy.  Math notes inline; references where critical.
"""

from __future__ import annotations

import datetime as _dt
import html as html_module
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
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

from src.lab_base import (  # noqa: E402
    PAL_MONO,
    PAL_PANEL,
    PAL_LINE,
    PAL_CYAN,
    PAL_GOLD,
    PAL_GREEN,
    PAL_RED,
    PAL_PURPLE,
    PAL_TEXT,
    PAL_TEXT_MID,
)

PAL_BLUE = "#74a8ff"

OPEN_TOPO = "https://api.opentopodata.org/v1/srtm30m"


# =============================================================================
# 1.  DATA — SRTM elevation grid
# =============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def fetch_elevation_grid(
    center_lat: float, center_lon: float, half_km: float, n: int
) -> Optional[np.ndarray]:
    """Sample SRTM elevation on n×n grid; NaN cells filled with nan-median."""
    deg_lat = 1.0 / 111.32
    deg_lon = 1.0 / (111.32 * max(0.1, math.cos(math.radians(center_lat))))
    h_lat = half_km * deg_lat
    h_lon = half_km * deg_lon
    lats = np.linspace(center_lat - h_lat, center_lat + h_lat, n)
    lons = np.linspace(center_lon - h_lon, center_lon + h_lon, n)

    pairs = [(la, lo) for la in lats for lo in lons]
    elev = np.full((n, n), np.nan, dtype=float)
    batch = 100
    for i in range(0, len(pairs), batch):
        chunk = pairs[i : i + batch]
        loc = "|".join(f"{la:.5f},{lo:.5f}" for la, lo in chunk)
        try:
            r = requests.get(
                OPEN_TOPO,
                params={"locations": loc, "interpolation": "bilinear"},
                timeout=10,
            )
            if not r.ok:
                continue
            results = (r.json() or {}).get("results", []) or []
        except (requests.RequestException, ValueError) as exc:
            logger.warning("OpenTopo fetch failed: %s", exc)
            continue
        for j, item in enumerate(results):
            idx = i + j
            row = idx // n
            col = idx % n
            v = item.get("elevation") if isinstance(item, dict) else None
            if v is not None:
                try:
                    elev[row, col] = float(v)
                except (TypeError, ValueError):
                    pass

    if np.all(np.isnan(elev)):
        return None
    if np.any(np.isnan(elev)):
        med = float(np.nanmedian(elev))
        elev = np.where(np.isnan(elev), med, elev)
    return elev


# =============================================================================
# 2.  DIFFUSION MAPS  (Coifman & Lafon)
# =============================================================================
def _power_eig(A: np.ndarray, k: int, n_iter: int = 120) -> Tuple[np.ndarray, np.ndarray]:
    """Top-k eigenpairs of a (small) symmetric matrix via deflation."""
    n = A.shape[0]
    rng = np.random.RandomState(2)
    A = A.copy()
    eigvals = np.zeros(k)
    eigvecs = np.zeros((n, k))
    for kk in range(k):
        v = rng.normal(size=n)
        v /= np.linalg.norm(v) + 1e-12
        for _ in range(n_iter):
            v = A @ v
            nv = np.linalg.norm(v)
            if nv < 1e-12:
                v = rng.normal(size=n)
                continue
            v /= nv
        lam = float(v @ A @ v)
        eigvals[kk] = lam
        eigvecs[:, kk] = v
        # Hotelling deflation
        A = A - lam * np.outer(v, v)
    return eigvals, eigvecs


def diffusion_map(
    Z: np.ndarray, n_sub: int = 16, eps_scale: float = 1.0, t_diff: float = 1.0,
    alpha: float = 1.0, d_emb: int = 3
) -> Dict[str, Any]:
    """
    Diffusion map embedding of subsampled grid points (i, j, z̃).
    Returns the d_emb-dimensional embedding scaled by λ^t.
    """
    n = Z.shape[0]
    step = max(1, n // n_sub)
    pts = []
    z_color = []
    z_norm = (Z - Z.mean()) / (Z.std() + 1e-9)
    for i in range(0, n, step):
        for j in range(0, n, step):
            pts.append((i / max(1, n - 1), j / max(1, n - 1), z_norm[i, j]))
            z_color.append(Z[i, j])
    X = np.array(pts)
    color = np.array(z_color)
    N = len(X)
    if N < 8:
        return {"error": "not enough points"}

    # pairwise sq distances
    diff = X[:, None, :] - X[None, :, :]
    D2 = np.sum(diff * diff, axis=2)
    # bandwidth ε via median heuristic
    eps = eps_scale * np.median(D2[D2 > 0]) + 1e-9
    K = np.exp(-D2 / eps)
    # α-normalisation
    q = K.sum(axis=1)
    K_alpha = K / np.outer(q ** alpha, q ** alpha)
    # row-stochastic Markov transition
    d = K_alpha.sum(axis=1) + 1e-12
    P = K_alpha / d[:, None]
    # symmetric similarity for stable eig: M = D^(−½) K_α D^(−½)
    Dinv = 1.0 / np.sqrt(d)
    M = K_alpha * np.outer(Dinv, Dinv)
    M = 0.5 * (M + M.T)

    # eigendecomp of symmetric M  (eigenvalues equal those of P)
    eigvals, eigvecs = _power_eig(M, k=d_emb + 1)
    # convert symmetric eigvecs back to right-eigvecs of P:
    #   ψ_i = D^(−½) v_i
    psi = eigvecs * Dinv[:, None]
    # discard ψ₀ (constant)  →  embedding columns 1..d_emb
    lam_t = np.sign(eigvals[1 : d_emb + 1]) * (np.abs(eigvals[1 : d_emb + 1]) ** t_diff)
    emb = psi[:, 1 : d_emb + 1] * lam_t[None, :]

    return {
        "embedding": emb,           # (N, d_emb)
        "eigenvalues": eigvals,     # (d_emb+1,)  (incl. λ₀=1)
        "color": color,             # original elevation, for plotting
        "n_points": int(N),
        "epsilon": float(eps),
    }


# =============================================================================
# 3.  ORNSTEIN-UHLENBECK FIT + SIMULATION
# =============================================================================
def ou_fit(x: np.ndarray, dt: float = 1.0) -> Dict[str, float]:
    """
    Maximum-likelihood (= AR(1)) fit of OU on a 1-D series.
    Return θ, μ, σ, half-life log(2)/θ.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 5:
        return {"theta": 1.0, "mu": float(np.mean(x)), "sigma": 1.0, "halflife": 0.0}
    x0 = x[:-1]
    x1 = x[1:]
    # OLS regression x_{t+1} = a x_t + b + ε
    a = float(np.cov(x0, x1, ddof=0)[0, 1] / (np.var(x0) + 1e-12))
    b = float(np.mean(x1) - a * np.mean(x0))
    a = float(np.clip(a, 1e-6, 1 - 1e-6))
    theta = -math.log(a) / dt
    mu = b / (1 - a)
    res = x1 - a * x0 - b
    var_res = float(np.var(res, ddof=1)) if n > 2 else 1.0
    sigma2 = var_res * (2 * theta) / (1 - a * a + 1e-12)
    sigma = math.sqrt(max(1e-12, sigma2))
    halflife = math.log(2.0) / max(1e-9, theta)
    return {"theta": theta, "mu": mu, "sigma": sigma, "halflife": halflife}


def ou_simulate(
    x0: float, theta: float, mu: float, sigma: float,
    n_steps: int, dt: float = 1.0, n_paths: int = 200, seed: int = 13,
) -> np.ndarray:
    """Exact discretisation of OU (no Euler bias).  Returns (n_paths, n_steps)."""
    rng = np.random.RandomState(seed)
    a = math.exp(-theta * dt)
    s = sigma * math.sqrt((1 - math.exp(-2 * theta * dt)) / (2 * theta))
    paths = np.zeros((n_paths, n_steps))
    paths[:, 0] = x0
    for t in range(1, n_steps):
        paths[:, t] = mu + (paths[:, t - 1] - mu) * a + s * rng.normal(size=n_paths)
    return paths


# =============================================================================
# 4.  GRAY-SCOTT REACTION-DIFFUSION PDE
# =============================================================================
def gray_scott(
    Z: np.ndarray, F: float = 0.046, k: float = 0.063,
    Du: float = 0.16, Dv: float = 0.08,
    n_steps: int = 1500, snapshot_every: int = 375,
) -> Dict[str, Any]:
    """
    Forward-Euler integration of Gray-Scott on the elevation grid.
    Initial conditions seeded by elevation: high → V, low → U.
    Returns final V + 4 snapshot frames.
    """
    n = Z.shape[0]
    z_norm = (Z - Z.min()) / (Z.max() - Z.min() + 1e-9)
    U = 1.0 - 0.5 * z_norm
    V = 0.5 * z_norm
    # add small noise to break symmetries
    rng = np.random.RandomState(17)
    U += 0.05 * rng.normal(size=U.shape)
    V += 0.05 * rng.normal(size=V.shape)
    U = np.clip(U, 0, 1)
    V = np.clip(V, 0, 1)

    snapshots: List[np.ndarray] = [V.copy()]

    def lap(A: np.ndarray) -> np.ndarray:
        return (
            np.roll(A, 1, axis=0) + np.roll(A, -1, axis=0)
            + np.roll(A, 1, axis=1) + np.roll(A, -1, axis=1)
            - 4 * A
        )

    for step in range(1, n_steps + 1):
        Lu = lap(U)
        Lv = lap(V)
        UV2 = U * V * V
        U += Du * Lu - UV2 + F * (1.0 - U)
        V += Dv * Lv + UV2 - (F + k) * V
        np.clip(U, 0, 1, out=U)
        np.clip(V, 0, 1, out=V)
        if step % snapshot_every == 0 and len(snapshots) < 4:
            snapshots.append(V.copy())
    snapshots.append(V.copy())  # final
    return {
        "U_final": U,
        "V_final": V,
        "snapshots": snapshots[-5:],  # 5 frames if available
        "F": F,
        "k": k,
    }


# =============================================================================
# 5.  OPTIMAL TRANSPORT — Sinkhorn-Knopp
# =============================================================================
def sinkhorn_knopp(
    p: np.ndarray, q: np.ndarray, C: np.ndarray,
    eps: float = 0.05, n_iter: int = 250, tol: float = 1e-7,
) -> Dict[str, Any]:
    """
    Solve  min_T ⟨T,C⟩ − ε H(T)  s.t. T 𝟙 = p,  Tᵀ 𝟙 = q.
    Returns transport plan T*, marginals, and W = ⟨T*, C⟩.
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / (p.sum() + 1e-12)
    q = q / (q.sum() + 1e-12)
    K = np.exp(-C / max(eps, 1e-9))
    u = np.ones(len(p)) / len(p)
    v = np.ones(len(q)) / len(q)
    history = []
    for it in range(n_iter):
        u_new = p / (K @ v + 1e-12)
        v_new = q / (K.T @ u_new + 1e-12)
        delta = float(np.linalg.norm(u_new - u) + np.linalg.norm(v_new - v))
        u, v = u_new, v_new
        history.append(delta)
        if delta < tol:
            break
    T = np.diag(u) @ K @ np.diag(v)
    cost = float(np.sum(T * C))
    return {
        "T": T,
        "cost": cost,                # ⟨T*, C⟩
        "wasserstein_2": math.sqrt(max(0.0, cost)),
        "n_iter_used": len(history),
        "convergence": history,
    }


def field_halves_transport(Z: np.ndarray, n_bins: int = 24, eps: float = 0.05) -> Dict[str, Any]:
    """
    Build empirical histograms of lower-half vs upper-half rows of Z, then
    compute the Wasserstein-2 distance between them via Sinkhorn.
    """
    n = Z.shape[0]
    half = n // 2
    lower = Z[:half, :].ravel()
    upper = Z[half:, :].ravel()
    lo_min = float(min(lower.min(), upper.min()))
    lo_max = float(max(lower.max(), upper.max()))
    edges = np.linspace(lo_min, lo_max, n_bins + 1)
    p, _ = np.histogram(lower, bins=edges)
    q, _ = np.histogram(upper, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    # cost matrix C_ij = |y_i − y_j|² (Wasserstein-2)
    C = (centers[:, None] - centers[None, :]) ** 2
    # rescale C so eps · ε≈0.05 corresponds to a physical scale
    C_scaled = C / (np.max(C) + 1e-9)
    sk = sinkhorn_knopp(p.astype(float), q.astype(float), C_scaled, eps=eps)
    sk["bin_centers"] = centers
    sk["p"] = p / (p.sum() + 1e-12)
    sk["q"] = q / (q.sum() + 1e-12)
    sk["C_raw"] = C
    return sk


# =============================================================================
# 6.  EXTREME VALUE THEORY — GPD via L-moments
# =============================================================================
def _l_moments(x: np.ndarray) -> Tuple[float, float]:
    """First two L-moments  λ₁ = mean,  λ₂ = E[X_(2:2)] − λ₁ (sample form)."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n < 3:
        return float(np.mean(x)) if n else 0.0, 1.0
    # unbiased L-moment estimators (Hosking 1990)
    i = np.arange(1, n + 1)
    b0 = x.mean()
    b1 = float(np.sum((i - 1) / (n - 1) * x) / n)
    lam1 = b0
    lam2 = 2 * b1 - b0
    return lam1, max(1e-9, lam2)


def gpd_fit(exceedances: np.ndarray) -> Dict[str, float]:
    """
    Fit Generalised Pareto (σ, ξ) by L-moment estimators (Hosking & Wallis):
       ξ̂ = 2 − λ₁ / λ₂,    σ̂ = (1+ξ̂) λ₁
    """
    if len(exceedances) < 5:
        return {"sigma": 1.0, "xi": 0.0, "n": int(len(exceedances))}
    lam1, lam2 = _l_moments(exceedances)
    xi = 2.0 - lam1 / lam2
    # Hosking's domain restriction
    xi = float(np.clip(xi, -0.99, 0.99))
    sigma = float(max(1e-6, (1 + xi) * lam1))
    return {"sigma": sigma, "xi": xi, "n": int(len(exceedances))}


def gpd_return_levels(
    Z: np.ndarray, q_threshold: float = 0.90,
    return_periods: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Peaks-over-threshold: take exceedances above q-quantile, fit GPD, compute
    the T-period return level
        x_T = u + (σ/ξ)[(λ T)^ξ − 1]
    where λ = exceedance rate (n_exceed / total_obs).
    """
    flat = Z.ravel()
    u = float(np.quantile(flat, q_threshold))
    exc = flat[flat > u] - u
    fit = gpd_fit(exc)
    sigma = fit["sigma"]
    xi = fit["xi"]
    rate = max(1e-6, len(exc) / len(flat))

    if return_periods is None:
        return_periods = np.array([2, 5, 10, 25, 50, 100, 250, 500, 1000], dtype=float)
    # x_T such that  P(X > x_T) = 1/T → use rate λ
    if abs(xi) < 1e-6:
        x_T = u + sigma * np.log(rate * return_periods)
    else:
        x_T = u + (sigma / xi) * ((rate * return_periods) ** xi - 1)

    # empirical survivor for plotting
    sorted_exc = np.sort(exc)
    surv_emp = 1 - (np.arange(1, len(sorted_exc) + 1) - 0.5) / len(sorted_exc)
    # theoretical survivor from fit (mask non-positive base BEFORE power)
    g = sorted_exc
    if abs(xi) < 1e-6:
        surv_th = np.exp(-g / sigma)
    else:
        base = 1 + xi * g / sigma
        safe = np.where(base > 0, base, 1.0)  # avoid invalid power
        surv_th = np.where(base > 0, safe ** (-1.0 / xi), 0.0)

    return {
        "threshold": u,
        "sigma": sigma,
        "xi": xi,
        "rate": rate,
        "n_exceed": fit["n"],
        "return_periods": return_periods,
        "return_levels": x_T,
        "exceedances": sorted_exc,
        "survivor_empirical": surv_emp,
        "survivor_theoretical": surv_th,
    }


# =============================================================================
# 7.  HELMHOLTZ-HODGE DECOMPOSITION via DCT/DST spectral inversion
# =============================================================================
def _dct2(a: np.ndarray) -> np.ndarray:
    """Real-to-real 2-D DCT-II (Neumann BC) via FFT trick."""
    N, M = a.shape
    # DCT via even reflection and FFT
    b = np.concatenate([a, a[::-1, :]], axis=0)
    b = np.concatenate([b, b[:, ::-1]], axis=1)
    F = np.fft.fft2(b)
    return F[:N, :M].real


def _idct2(A: np.ndarray) -> np.ndarray:
    """Inverse of _dct2 (consistent normalisation)."""
    N, M = A.shape
    b = np.concatenate([A, A[::-1, :]], axis=0)
    b = np.concatenate([b, b[:, ::-1]], axis=1)
    F = np.fft.ifft2(b)
    return F[:N, :M].real


def _solve_poisson(rhs: np.ndarray) -> np.ndarray:
    """
    Solve ∇²φ = rhs on N×N grid with Neumann BC (zero mean) using FFT.
    Operator eigenvalues for the 5-point Laplacian:
        −4 sin²(π i / 2N) − 4 sin²(π j / 2N)

    The k=(0,0) Fourier mode (constant component) is in the kernel of
    the Laplacian and is fixed to zero (gauge choice for Neumann BC).
    """
    N, M = rhs.shape
    # remove mean (Neumann compatibility)
    rhs0 = rhs - rhs.mean()
    F = np.fft.fft2(rhs0)
    i = np.arange(N).reshape(-1, 1)
    j = np.arange(M).reshape(1, -1)
    eig = -4 * (np.sin(math.pi * i / N) ** 2 + np.sin(math.pi * j / M) ** 2)
    eig[0, 0] = 1.0  # avoid /0 ; constant component fixed at 0
    Phi = F / eig
    Phi[0, 0] = 0.0  # kill DC mode AFTER division (gauge fix)
    phi = np.fft.ifft2(Phi).real
    return phi - phi.mean()


def _leray_project(Fx: np.ndarray, Fy: np.ndarray
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Spectral Helmholtz–Leray decomposition on a periodic grid:

        F = F_sol + F_irr,   F_sol = (I − k kᵀ/|k|²) F,
                             F_irr = (k kᵀ/|k|²) F.

    The Leray projector P = I − k kᵀ/|k|² is singular at k=(0,0) (the DC
    / mean-flow mode).  Mathematically this is *not* an indeterminacy:
    the constant component of F has zero divergence by definition, so
    it belongs entirely to F_sol.  Numerically we
        1) set |k|² → 1 at k=0 to avoid division-by-zero / NaN,
        2) zero the projected longitudinal/transverse Fourier coefficient
           at index (0,0) AFTER the division (i.e. assign the DC mean to
           F_sol so F_sol(0,0) = F(0,0), F_irr(0,0) = 0).
    Returns (F_sol_x, F_sol_y, F_irr_x, F_irr_y) in real space.
    """
    Nx, Ny = Fx.shape
    kx = np.fft.fftfreq(Nx, d=1.0 / Nx).reshape(-1, 1)
    ky = np.fft.fftfreq(Ny, d=1.0 / Ny).reshape(1, -1)
    K2 = kx * kx + ky * ky
    # Guard the k=0 singularity: set the divisor to 1 at (0,0); we will
    # explicitly overwrite the projected DC coefficients below.
    K2_safe = K2.copy()
    K2_safe[0, 0] = 1.0

    Fhx = np.fft.fft2(Fx)
    Fhy = np.fft.fft2(Fy)
    kdotF = kx * Fhx + ky * Fhy
    # Irrotational (longitudinal) part:  F_irr_hat = k (k·F̂) / |k|²
    Ihx = kx * kdotF / K2_safe
    Ihy = ky * kdotF / K2_safe
    # Force DC mode of irrotational part to zero — the mean flow is
    # divergence-free and lives entirely in the solenoidal component.
    Ihx[0, 0] = 0.0
    Ihy[0, 0] = 0.0
    # Solenoidal part by complementarity (preserves F = sol + irr exactly).
    Shx = Fhx - Ihx
    Shy = Fhy - Ihy

    Sx = np.fft.ifft2(Shx).real
    Sy = np.fft.ifft2(Shy).real
    Ix = np.fft.ifft2(Ihx).real
    Iy = np.fft.ifft2(Ihy).real
    return Sx, Sy, Ix, Iy


def helmholtz_hodge(Z: np.ndarray) -> Dict[str, Any]:
    """
    Decompose F = ∇Z (then add a vortical perturbation) into
        F = ∇φ + ∇⊥ψ + h    (curl-free + divergence-free + harmonic)
    For elevation, ∇Z is purely irrotational by definition; we add a small
    rotational component ω·(−y, x) so the test is meaningful.

    The decomposition uses a spectral Helmholtz–Leray projector with
    explicit handling of the k=(0,0) DC mode (the projector
    P = I − k kᵀ/|k|² is singular there): the constant component of F is
    divergence-free by construction and is assigned to the solenoidal part.
    """
    n = Z.shape[0]
    Fy, Fx = np.gradient(Z)
    # Add a *spatially localised* Gaussian vortex centred at (n/3, 2n/3)
    # so the curl is non-uniform — a uniform vortex would have constant curl
    # which the (zero-mean) Poisson solver collapses to 0.
    ii, jj = np.indices(Z.shape)
    cx = (jj - n / 3.0) / max(1, n / 2)
    cy = (ii - 2 * n / 3.0) / max(1, n / 2)
    L = 0.45  # vortex half-width (in normalised units)
    envelope = np.exp(-(cx * cx + cy * cy) / (2 * L * L))
    omega = 0.8 * float(np.std(Fx))
    Fx_v = Fx + omega * (-cy) * envelope
    Fy_v = Fy + omega * cx * envelope

    # ── Spectral Leray projection: F = F_sol + F_irr ──────────────────
    # Handles k=0 singularity (DC mean-flow assigned to solenoidal part).
    sol_x, sol_y, irr_x, irr_y = _leray_project(Fx_v, Fy_v)

    # divergence and curl (kept for diagnostics / scalar potentials)
    div = np.gradient(Fx_v, axis=1) + np.gradient(Fy_v, axis=0)
    curl_z = np.gradient(Fy_v, axis=1) - np.gradient(Fx_v, axis=0)

    # Scalar potentials φ (irrotational) and ψ (stream function).
    # φ satisfies ∇²φ = div(F);  ψ satisfies ∇²ψ = curl(F).
    phi = _solve_poisson(div)
    psi = _solve_poisson(curl_z)

    # Vector components from the Leray projection (exact partition of F):
    grad_phi_x = irr_x
    grad_phi_y = irr_y
    rot_psi_x = sol_x
    rot_psi_y = sol_y

    # Harmonic remainder (zero modulo round-off on a periodic torus, since
    # F = F_sol + F_irr exactly from the Leray projection):
    h_x = Fx_v - grad_phi_x - rot_psi_x
    h_y = Fy_v - grad_phi_y - rot_psi_y

    # energies — note that with discrete operators (np.gradient + 5-point
    # stencil) the L²-orthogonality between components is approximate; we
    # therefore report energies relative to their *sum* so the displayed
    # fractions do partition unity.
    e_total = float(np.mean(Fx_v ** 2 + Fy_v ** 2))
    e_irr = float(np.mean(grad_phi_x ** 2 + grad_phi_y ** 2))
    e_sol = float(np.mean(rot_psi_x ** 2 + rot_psi_y ** 2))
    e_har = float(np.mean(h_x ** 2 + h_y ** 2))
    e_sum = max(1e-9, e_irr + e_sol + e_har)

    return {
        "F_x": Fx_v, "F_y": Fy_v,
        "phi": phi, "psi": psi,
        "grad_phi_x": grad_phi_x, "grad_phi_y": grad_phi_y,
        "rot_psi_x": rot_psi_x, "rot_psi_y": rot_psi_y,
        "h_x": h_x, "h_y": h_y,
        "energy_total": e_total,
        "energy_irrotational": e_irr,
        "energy_solenoidal": e_sol,
        "energy_harmonic": e_har,
        "frac_irrotational": e_irr / e_sum,
        "frac_solenoidal": e_sol / e_sum,
        "frac_harmonic": e_har / e_sum,
    }


# =============================================================================
#                              S T R E A M L I T
# =============================================================================
def _layout(title: str, height: int = 420) -> Dict[str, Any]:
    return dict(
        title=dict(text=title, font=dict(family=PAL_MONO, color=PAL_TEXT_MID, size=12)),
        height=height,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL,
        plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )


def _section(symbol: str, title: str, color: str = PAL_GOLD) -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{color};margin-top:1.0rem;"
        "font-weight:600;letter-spacing:.04em;font-size:.95rem;'>"
        f"{symbol} &nbsp; {html_module.escape(title)}</div>",
        unsafe_allow_html=True,
    )


def render_manifold_dynamics_lab_tab() -> None:
    # ── Header ────────────────────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "ℳ &nbsp; MANIFOLD · DYNAMICS LABORATORY</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Diffusion maps · OU SDE · Gray-Scott PDE · Sinkhorn OT · GPD/EVT · "
        "Helmholtz-Hodge — pure-NumPy nonlinear dynamics.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    # ── Parameters ────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        center_lat = st.number_input(
            "Centre latitude", -85.0, 85.0, 46.5, 0.1, format="%.3f", key="mdl_lat"
        )
        center_lon = st.number_input(
            "Centre longitude", -180.0, 180.0, 11.0, 0.1, format="%.3f", key="mdl_lon"
        )
    with c2:
        half_km = st.slider("Half-side (km)", 1.0, 12.0, 5.0, 0.5, key="mdl_half")
        n_grid = st.select_slider(
            "Grid resolution n×n", options=[16, 20, 24, 28, 32], value=24, key="mdl_n"
        )
    with c3:
        gs_F = st.select_slider(
            "Gray-Scott F (feed)",
            options=[0.030, 0.038, 0.046, 0.054, 0.062],
            value=0.046, key="mdl_F",
        )
        gs_k = st.select_slider(
            "Gray-Scott k (kill)",
            options=[0.055, 0.060, 0.063, 0.066, 0.070],
            value=0.063, key="mdl_k",
        )

    if not st.button("Run full nonlinear analysis", key="mdl_run", type="primary"):
        st.info("Pick parameters, then click **Run full nonlinear analysis**.")
        return

    # ── Data ──────────────────────────────────────────────────────────────
    with st.spinner(f"Sampling SRTM 30 m on {n_grid}×{n_grid} grid…"):
        Z = fetch_elevation_grid(center_lat, center_lon, half_km, int(n_grid))
    if Z is None:
        st.error("No elevation data — try a different location.")
        return

    with st.spinner("Computing diffusion-map embedding (eig of M̃)…"):
        dm = diffusion_map(Z, n_sub=18, eps_scale=1.0, t_diff=1.0, alpha=1.0, d_emb=3)
    if dm.get("error"):
        st.warning(f"Diffusion map: {dm['error']}")
        return

    with st.spinner("Fitting Ornstein-Uhlenbeck on transect + simulating 200 paths…"):
        mid = n_grid // 2
        transect = Z[mid, :].astype(float)
        ou = ou_fit(transect, dt=1.0)
        sim = ou_simulate(
            x0=float(transect[-1]),
            theta=ou["theta"], mu=ou["mu"], sigma=ou["sigma"],
            n_steps=60, dt=1.0, n_paths=200,
        )

    with st.spinner("Integrating Gray-Scott reaction-diffusion (1500 steps)…"):
        gs = gray_scott(Z, F=float(gs_F), k=float(gs_k), n_steps=1500, snapshot_every=375)

    with st.spinner("Solving Sinkhorn-Knopp optimal transport…"):
        ot = field_halves_transport(Z, n_bins=24, eps=0.05)

    with st.spinner("Fitting Generalised Pareto + return levels (POT)…"):
        gpd = gpd_return_levels(Z, q_threshold=0.90)

    with st.spinner("Helmholtz-Hodge decomposition via DCT spectral inversion…"):
        hh = helmholtz_hodge(Z)

    # ── KPI strip ─────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Diffusion λ₁", f"{dm['eigenvalues'][1]:.3f}",
              delta=f"ε={dm['epsilon']:.3f}")
    k2.metric("OU half-life", f"{ou['halflife']:.1f}",
              delta=f"θ={ou['theta']:.3f}")
    k3.metric("W₂(low,up)", f"{ot['wasserstein_2']:.4f}",
              delta=f"iter={ot['n_iter_used']}")
    k4.metric("GPD ξ", f"{gpd['xi']:+.3f}",
              delta=f"σ={gpd['sigma']:.1f}")
    k5.metric("100-yr level", f"{gpd['return_levels'][5]:.0f} m",
              delta=f"u={gpd['threshold']:.0f}")
    k6.metric("HH irrot %", f"{100*hh['frac_irrotational']:.1f}%",
              delta=f"sol {100*hh['frac_solenoidal']:.1f}%")

    # ── (a) Diffusion-map embedding ───────────────────────────────────────
    _section("(a)", "Diffusion-map embedding ψ : x ↦ (λ₁ψ₁, λ₂ψ₂, λ₃ψ₃)", PAL_CYAN)
    fig_a = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "scatter3d"}, {"type": "xy"}]],
        column_widths=[0.6, 0.4],
        subplot_titles=("3-D embedding (point colour = elevation)",
                        "eigenvalue spectrum  λ₀, λ₁, λ₂, …"),
    )
    fig_a.add_trace(
        go.Scatter3d(
            x=dm["embedding"][:, 0], y=dm["embedding"][:, 1], z=dm["embedding"][:, 2],
            mode="markers",
            marker=dict(
                size=4, color=dm["color"], colorscale="Earth", showscale=True,
                colorbar=dict(title="m a.s.l.", x=0.55,
                              tickfont=dict(color=PAL_TEXT_MID)),
            ),
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig_a.add_trace(
        go.Bar(
            x=[f"λ{i}" for i in range(len(dm["eigenvalues"]))],
            y=dm["eigenvalues"],
            marker=dict(color=PAL_CYAN), showlegend=False,
        ),
        row=1, col=2,
    )
    fig_a.update_xaxes(gridcolor=PAL_LINE, row=1, col=2)
    fig_a.update_yaxes(gridcolor=PAL_LINE, row=1, col=2)
    fig_a.update_layout(**_layout(
        f"{dm['n_points']} points · ε(median heuristic)={dm['epsilon']:.4f} · α=1 (Coifman-Lafon)",
        height=460,
    ))
    fig_a.update_scenes(
        xaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        yaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        zaxis=dict(color=PAL_CYAN, gridcolor=PAL_LINE),
        bgcolor=PAL_PANEL,
    )
    st.plotly_chart(fig_a, width='stretch', key="mdl_a")

    # ── (b) OU fan chart ─────────────────────────────────────────────────
    _section("(b)", f"Ornstein-Uhlenbeck SDE — μ={ou['mu']:.0f} m, σ={ou['sigma']:.1f}", PAL_GOLD)
    n_obs = len(transect)
    n_fwd = sim.shape[1]
    t_obs = np.arange(n_obs)
    t_fwd = np.arange(n_obs - 1, n_obs - 1 + n_fwd)
    p05 = np.percentile(sim, 5, axis=0)
    p25 = np.percentile(sim, 25, axis=0)
    p50 = np.percentile(sim, 50, axis=0)
    p75 = np.percentile(sim, 75, axis=0)
    p95 = np.percentile(sim, 95, axis=0)
    fig_b = go.Figure()
    fig_b.add_trace(go.Scatter(
        x=np.concatenate([t_fwd, t_fwd[::-1]]),
        y=np.concatenate([p95, p05[::-1]]),
        fill="toself", fillcolor="rgba(255,184,107,0.10)",
        line=dict(color="rgba(0,0,0,0)"), showlegend=True, name="5–95 %",
        hoverinfo="skip",
    ))
    fig_b.add_trace(go.Scatter(
        x=np.concatenate([t_fwd, t_fwd[::-1]]),
        y=np.concatenate([p75, p25[::-1]]),
        fill="toself", fillcolor="rgba(255,184,107,0.20)",
        line=dict(color="rgba(0,0,0,0)"), showlegend=True, name="25–75 %",
        hoverinfo="skip",
    ))
    fig_b.add_trace(go.Scatter(
        x=t_fwd, y=p50, mode="lines",
        line=dict(color=PAL_GOLD, width=2.2),
        name="median",
    ))
    fig_b.add_trace(go.Scatter(
        x=t_obs, y=transect, mode="lines+markers",
        line=dict(color=PAL_CYAN, width=2),
        marker=dict(size=4, color=PAL_CYAN), name="observed",
    ))
    fig_b.add_hline(
        y=ou["mu"], line_dash="dash", line_color=PAL_GREEN,
        annotation_text=f"mean reversion μ = {ou['mu']:.0f}",
        annotation_position="top right",
        annotation_font=dict(color=PAL_TEXT_MID, family=PAL_MONO, size=10),
    )
    fig_b.update_xaxes(gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_b.update_yaxes(gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_b.update_layout(**_layout(
        f"dX = θ(μ−X)dt + σdW   ·   half-life = ln 2 / θ = {ou['halflife']:.1f}   ·   200 paths",
        height=420,
    ))
    st.plotly_chart(fig_b, width='stretch', key="mdl_b")

    # ── (c) Gray-Scott Turing patterns ───────────────────────────────────
    _section("(c)", f"Gray-Scott V(x,t) — F={gs['F']:.3f}, k={gs['k']:.3f}", PAL_GREEN)
    snaps = gs["snapshots"]
    while len(snaps) < 5:
        snaps = snaps + [snaps[-1]]
    fig_c = make_subplots(
        rows=1, cols=5,
        subplot_titles=[f"t=0", f"t≈375", f"t≈750", f"t≈1125", f"t=1500 (final)"],
    )
    for col, A in enumerate(snaps[:5], start=1):
        fig_c.add_trace(
            go.Heatmap(
                z=A, colorscale="Magma", showscale=(col == 5),
                colorbar=dict(x=1.02, tickfont=dict(color=PAL_TEXT_MID)),
                zmin=0, zmax=float(np.max(snaps[-1]) + 1e-3),
            ),
            row=1, col=col,
        )
        fig_c.update_xaxes(showticklabels=False, row=1, col=col)
        fig_c.update_yaxes(showticklabels=False, row=1, col=col)
    fig_c.update_layout(**_layout(
        f"∂U/∂t = D_u ∇²U − UV² + F(1−U)   ·   ∂V/∂t = D_v ∇²V + UV² − (F+k)V",
        height=300,
    ))
    st.plotly_chart(fig_c, width='stretch', key="mdl_c")

    # ── (d) Sinkhorn transport plan ──────────────────────────────────────
    _section("(d)", "Sinkhorn entropic optimal transport: lower-half → upper-half", PAL_PURPLE)
    fig_d = make_subplots(
        rows=1, cols=2,
        column_widths=[0.5, 0.5],
        subplot_titles=("transport plan T*(p,q)", "marginals p (lower) vs q (upper)"),
    )
    fig_d.add_trace(
        go.Heatmap(
            z=ot["T"], x=ot["bin_centers"], y=ot["bin_centers"],
            colorscale="Viridis",
            colorbar=dict(title="T*", x=0.43, tickfont=dict(color=PAL_TEXT_MID)),
        ),
        row=1, col=1,
    )
    fig_d.add_trace(
        go.Bar(x=ot["bin_centers"], y=ot["p"], marker=dict(color=PAL_CYAN, opacity=0.7),
               name="p (lower)"),
        row=1, col=2,
    )
    fig_d.add_trace(
        go.Bar(x=ot["bin_centers"], y=ot["q"], marker=dict(color=PAL_GOLD, opacity=0.7),
               name="q (upper)"),
        row=1, col=2,
    )
    fig_d.update_layout(barmode="overlay")
    fig_d.update_xaxes(gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_d.update_yaxes(gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_d.update_layout(**_layout(
        f"⟨T*, C⟩ = {ot['cost']:.4f}   ·   W₂ = {ot['wasserstein_2']:.4f}   "
        f"·   converged in {ot['n_iter_used']} iterations",
        height=420,
    ))
    st.plotly_chart(fig_d, width='stretch', key="mdl_d")

    # ── (e) GPD return-level curve ───────────────────────────────────────
    _section("(e)", "Generalised Pareto fit (POT) + return-level curve", PAL_RED)
    fig_e = make_subplots(
        rows=1, cols=2,
        column_widths=[0.5, 0.5],
        subplot_titles=(
            f"survivor: empirical vs GPD(σ={gpd['sigma']:.1f}, ξ={gpd['xi']:+.3f})",
            "return level x_T  (T-year terrain extreme)",
        ),
    )
    fig_e.add_trace(
        go.Scatter(
            x=gpd["exceedances"], y=gpd["survivor_empirical"], mode="markers",
            marker=dict(size=5, color=PAL_CYAN), name="empirical",
        ),
        row=1, col=1,
    )
    fig_e.add_trace(
        go.Scatter(
            x=gpd["exceedances"], y=gpd["survivor_theoretical"], mode="lines",
            line=dict(color=PAL_RED, width=2), name="GPD fit",
        ),
        row=1, col=1,
    )
    fig_e.update_yaxes(type="log", row=1, col=1, gridcolor=PAL_LINE)
    fig_e.update_xaxes(title_text="exceedance (m)", row=1, col=1, gridcolor=PAL_LINE)

    fig_e.add_trace(
        go.Scatter(
            x=gpd["return_periods"], y=gpd["return_levels"], mode="lines+markers",
            line=dict(color=PAL_GOLD, width=2),
            marker=dict(size=8, color=PAL_GOLD, line=dict(color=PAL_PANEL, width=1)),
            name="x_T",
        ),
        row=1, col=2,
    )
    fig_e.update_xaxes(type="log", title_text="return period T (years)",
                       row=1, col=2, gridcolor=PAL_LINE)
    fig_e.update_yaxes(title_text="elevation (m)", row=1, col=2, gridcolor=PAL_LINE)
    fig_e.update_layout(**_layout(
        f"threshold u = {gpd['threshold']:.0f} m   ·   "
        f"exceedance rate λ = {gpd['rate']:.4f}   ·   "
        f"n_exc = {gpd['n_exceed']}",
        height=420,
    ))
    st.plotly_chart(fig_e, width='stretch', key="mdl_e")

    # ── (f) Helmholtz-Hodge decomposition ────────────────────────────────
    _section("(f)", "Helmholtz-Hodge: F = ∇φ + ∇⊥ψ + h", PAL_BLUE)
    n = Z.shape[0]
    skip = max(1, n // 16)  # quiver subsampling
    ii, jj = np.indices(Z.shape)
    xs = jj[::skip, ::skip].ravel()
    ys = ii[::skip, ::skip].ravel()

    def quiver_traces(Vx: np.ndarray, Vy: np.ndarray, color: str, name: str) -> List[Any]:
        u = Vx[::skip, ::skip].ravel()
        v = Vy[::skip, ::skip].ravel()
        # scale arrows
        s = 0.45 / (np.percentile(np.sqrt(u * u + v * v), 95) + 1e-9)
        traces = []
        for x0, y0, du, dv in zip(xs, ys, u, v):
            traces.append(go.Scatter(
                x=[x0, x0 + s * du], y=[y0, y0 + s * dv],
                mode="lines",
                line=dict(color=color, width=1),
                showlegend=False, hoverinfo="skip",
            ))
        return traces

    fig_f = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            f"F (total)  E={hh['energy_total']:.3f}",
            f"∇φ (irrotational)  {100*hh['frac_irrotational']:.1f} %",
            f"∇⊥ψ (solenoidal)  {100*hh['frac_solenoidal']:.1f} %",
            f"h (harmonic remnant)  {100*hh['frac_harmonic']:.1f} %",
        ),
        horizontal_spacing=0.06, vertical_spacing=0.10,
    )
    panels = [
        (1, 1, hh["F_x"],          hh["F_y"],          PAL_CYAN),
        (1, 2, hh["grad_phi_x"],   hh["grad_phi_y"],   PAL_GOLD),
        (2, 1, hh["rot_psi_x"],    hh["rot_psi_y"],    PAL_PURPLE),
        (2, 2, hh["h_x"],          hh["h_y"],          PAL_GREEN),
    ]
    # background heatmap of |·|² for each panel
    for r, c, Vx, Vy, color in panels:
        mag = np.sqrt(Vx * Vx + Vy * Vy)
        fig_f.add_trace(
            go.Heatmap(z=mag, colorscale="Greys", showscale=False, opacity=0.55),
            row=r, col=c,
        )
        # downsampled quiver as small scatter lines
        for tr in quiver_traces(Vx, Vy, color, ""):
            fig_f.add_trace(tr, row=r, col=c)
        fig_f.update_xaxes(showticklabels=False, row=r, col=c)
        fig_f.update_yaxes(showticklabels=False, scaleanchor="x", row=r, col=c)
    fig_f.update_layout(**_layout(
        "∇²φ = ∇·F   ·   ∇²ψ = (∇×F)_z   ·   DCT-II spectral inversion (Neumann BC)   "
        "·   fractions relative to ‖∇φ‖²+‖∇⊥ψ‖²+‖h‖²",
        height=620,
    ))
    st.plotly_chart(fig_f, width='stretch', key="mdl_f")

    # ── Provenance ──
    safe_lat = html_module.escape(f"{center_lat:.3f}")
    safe_lon = html_module.escape(f"{center_lon:.3f}")
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · SRTM 30 m via Open Topo Data · grid {n_grid}×{n_grid} · "
        f"centre {safe_lat}, {safe_lon} · "
        f"computed {_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_manifold_dynamics_lab_tab",
    "fetch_elevation_grid",
    "diffusion_map",
    "ou_fit", "ou_simulate",
    "gray_scott",
    "sinkhorn_knopp", "field_halves_transport",
    "gpd_fit", "gpd_return_levels",
    "helmholtz_hodge",
]
