"""
Geophysical Inverse & Operator Theory Laboratory — research-grade
inference + decomposition methods on a SRTM elevation surface.

Six interlocking algorithms, eight coordinated dark-Foundry visualisations:

  1.  METROPOLIS-HASTINGS MCMC for Bayesian elevation parameters
      Posterior  p(θ | data) ∝ p(data | θ) · p(θ)
      Random-walk proposal  θ' = θ + 𝓝(0, Σ_proposal)
      Acceptance  α = min(1, p(data|θ') p(θ') / [p(data|θ) p(θ)])
      We sample (μ, σ) of a Gaussian model fit to the elevation field.

  2.  HAMILTONIAN MONTE CARLO  (no-U-turn-style leapfrog)
      Augmented state (θ, p) with p ~ 𝓝(0, M).
      Hamiltonian H(θ,p) = U(θ) + ½ pᵀ M⁻¹ p
                = −log p(θ|data) + ½ pᵀ M⁻¹ p
      Leapfrog integration:
          p_{½} = p − ε/2 · ∇U(θ)
          θ' = θ + ε · M⁻¹ p_{½}
          p' = p_{½} − ε/2 · ∇U(θ')
      Better mixing than vanilla MH when posterior is correlated.

  3.  PROPER ORTHOGONAL DECOMPOSITION  (POD via SVD)
      Stack r overlapping patches as columns of X ∈ ℝ^(d × r).
      Compute SVD  X = U Σ Vᵀ.   The first k columns of U form the
      best rank-k basis (Eckart-Young theorem).
      We reconstruct the field with k ∈ {1, 4, 16} modes and report
      explained-variance ratios λ_i² / Σλ_j².

  4.  LASSO  ℓ₁-regularised regression via COORDINATE DESCENT
      min_β  ½‖y − Xβ‖² + λ ‖β‖₁
      Soft-threshold update:
          β_j ← S(rho_j / a_j, λ / a_j)
          S(z, γ) = sign(z) · max(0, |z| − γ)
      Apply to a polynomial regression of elevation against (x, y, x², y²,
      xy, x³, y³, …) → identify the dominant terms (sparse model).

  5.  DAUBECHIES-4 DISCRETE WAVELET TRANSFORM (2-D, multi-level)
      Scaling coeffs h = (1+√3, 3+√3, 3−√3, 1−√3)/(4√2)
      Wavelet coeffs g_k = (-1)^k h_{1-k}
      One-step 2-D DWT: rows then columns → (LL, LH, HL, HH) sub-bands.
      Multi-level by recursing on LL.  Inverse identical machinery in
      reverse.  Far better than Haar for smooth fields.

  6.  CONJUGATE GRADIENT solver for the discrete Laplacian
      Solve  (−∇²) φ = ρ  on Dirichlet boundary, where ρ is a synthetic
      "charge" density derived from the Gaussian-curvature sign.
      Iteration:
          α_k = rᵀr / (pᵀAp);  x ← x + αp;  r' ← r − αAp;
          β = r'ᵀr' / rᵀr;     p ← r' + βp
      Self-adjoint, positive-definite operator → CG converges in ≤ N steps.
      Preconditioned by the diagonal (Jacobi).

  7.  CHAMBOLLE-POCK TOTAL-VARIATION DENOISING (primal-dual)
      Minimise   ½‖x − y‖² + λ ‖∇x‖_2,1   (isotropic TV)
      Iterations:
          q^{n+1} = proj_||·||∞ ≤ λ ( q^n + σ ∇x̄^n )
          x^{n+1} = (x^n − τ div q^{n+1} + τ y) / (1 + τ)
          x̄^{n+1} = 2 x^{n+1} − x^n
      Edge-preserving denoising — a flagship convex-optimisation method.

  8.  DIAGNOSTICS PANEL
      Trace plot of the MCMC chains (μ, σ), ESS estimate, autocorrelation;
      POD singular-value scree (log scale); LASSO regularisation path;
      CG residual decay (log); TV functional value across iterations.

Pure NumPy.  Stable schemes everywhere.  Full math notes inline.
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

# ─── Foundry palette (identical to other labs) ──────────────────────────────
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

OPEN_TOPO = "https://api.opentopodata.org/v1/srtm30m"


# =============================================================================
# 1.  DATA  ─ SRTM elevation grid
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
# 2.  METROPOLIS-HASTINGS MCMC
# =============================================================================
def _log_lik_gaussian(theta: np.ndarray, data: np.ndarray) -> float:
    """log p(data | μ, log_sigma).  θ = (μ, log_σ) for unconstrained sampling."""
    mu, log_sigma = theta
    sigma = math.exp(log_sigma)
    n = len(data)
    return -0.5 * n * math.log(2 * math.pi * sigma * sigma) \
           - 0.5 * float(np.sum((data - mu) ** 2)) / (sigma * sigma)


def _log_prior(theta: np.ndarray) -> float:
    """Weakly informative priors: μ ~ N(0, 10⁴), log_σ ~ N(0, 4)."""
    mu, log_sigma = theta
    return -0.5 * (mu * mu) / 1e8 - 0.5 * (log_sigma * log_sigma) / 16.0


def _log_post(theta: np.ndarray, data: np.ndarray) -> float:
    return _log_lik_gaussian(theta, data) + _log_prior(theta)


def metropolis_hastings(
    data: np.ndarray, n_samples: int = 2000, burn_in: int = 400,
    proposal_std: Tuple[float, float] = (50.0, 0.05), seed: int = 7,
) -> Dict[str, Any]:
    """Random-walk Metropolis on (μ, log σ).  Returns chain + acceptance."""
    rng = np.random.RandomState(seed)
    theta = np.array([float(np.mean(data)), math.log(float(np.std(data) + 1e-9))])
    chain = np.zeros((n_samples, 2))
    n_accept = 0
    log_p = _log_post(theta, data)
    for t in range(n_samples):
        proposal = theta + rng.normal(scale=proposal_std)
        log_p_new = _log_post(proposal, data)
        log_alpha = log_p_new - log_p
        if math.log(max(1e-300, rng.uniform())) < log_alpha:
            theta = proposal
            log_p = log_p_new
            n_accept += 1
        chain[t] = theta
    post = chain[burn_in:]
    return {
        "chain": chain,
        "post": post,
        "acceptance": n_accept / n_samples,
        "mean_mu": float(np.mean(post[:, 0])),
        "mean_log_sigma": float(np.mean(post[:, 1])),
        "ci_mu_lo": float(np.percentile(post[:, 0], 2.5)),
        "ci_mu_hi": float(np.percentile(post[:, 0], 97.5)),
    }


def _autocorr(x: np.ndarray, max_lag: int = 50) -> np.ndarray:
    """Sample autocorrelation up to max_lag (normalised, zero-mean)."""
    x = np.asarray(x, dtype=float) - np.mean(x)
    var = np.var(x) + 1e-12
    n = len(x)
    out = np.zeros(max_lag + 1)
    for k in range(max_lag + 1):
        out[k] = float(np.mean(x[: n - k] * x[k:])) / var
    return out


def _ess(x: np.ndarray, max_lag: int = 50) -> float:
    """Effective sample size via initial-positive-sequence estimator."""
    rho = _autocorr(x, max_lag=max_lag)
    s = 1.0
    for k in range(1, max_lag + 1):
        if rho[k] < 0.05:
            break
        s += 2.0 * rho[k]
    return float(len(x) / max(1.0, s))


# =============================================================================
# 3.  HAMILTONIAN MONTE CARLO  (leapfrog, fixed step count)
# =============================================================================
def _grad_log_post(theta: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Closed-form gradient for the Gaussian model (faster than finite diff)."""
    mu, log_sigma = theta
    sigma = math.exp(log_sigma)
    diff = data - mu
    n = len(data)
    # ∂/∂μ log p = Σ(x−μ)/σ²
    g_mu = float(np.sum(diff)) / (sigma * sigma)
    # ∂/∂log_σ log p = −n + Σ(x−μ)²/σ²
    g_logsig = -n + float(np.sum(diff * diff)) / (sigma * sigma)
    # priors gradient
    g_mu += -mu / 1e8
    g_logsig += -log_sigma / 16.0
    return np.array([g_mu, g_logsig])


def hamiltonian_mc(
    data: np.ndarray, n_samples: int = 800, burn_in: int = 200,
    step_size: float = 0.04, n_leapfrog: int = 12, seed: int = 11,
) -> Dict[str, Any]:
    """Plain HMC.  Same posterior as MH — should match (μ̂, σ̂) but mix faster."""
    rng = np.random.RandomState(seed)
    theta = np.array([float(np.mean(data)), math.log(float(np.std(data) + 1e-9))])
    chain = np.zeros((n_samples, 2))
    n_accept = 0
    M_inv = np.array([1.0, 1.0])
    for t in range(n_samples):
        p0 = rng.normal(size=2)
        theta_new = theta.copy()
        p = p0.copy()
        # leapfrog
        p = p + 0.5 * step_size * _grad_log_post(theta_new, data)
        for _ in range(n_leapfrog - 1):
            theta_new = theta_new + step_size * (M_inv * p)
            p = p + step_size * _grad_log_post(theta_new, data)
        theta_new = theta_new + step_size * (M_inv * p)
        p = p + 0.5 * step_size * _grad_log_post(theta_new, data)
        # negate for symmetry (irrelevant since |·|² used)
        H_old = -_log_post(theta, data) + 0.5 * float(np.sum(p0 * p0))
        H_new = -_log_post(theta_new, data) + 0.5 * float(np.sum(p * p))
        if math.log(max(1e-300, rng.uniform())) < H_old - H_new:
            theta = theta_new
            n_accept += 1
        chain[t] = theta
    post = chain[burn_in:]
    return {
        "chain": chain,
        "post": post,
        "acceptance": n_accept / n_samples,
        "mean_mu": float(np.mean(post[:, 0])),
        "mean_log_sigma": float(np.mean(post[:, 1])),
    }


# =============================================================================
# 4.  POD via SVD  (Eckart-Young rank-k reconstruction)
# =============================================================================
def proper_orthogonal_decomp(
    Z: np.ndarray, patch_size: int = 6, n_patches: int = 80, seed: int = 3,
) -> Dict[str, Any]:
    """
    Sample N overlapping patches of size p×p, stack as columns of X ∈ ℝ^(p² × N),
    centre, compute SVD, return singular values + first k=4 spatial modes.
    """
    n = Z.shape[0]
    rng = np.random.RandomState(seed)
    p = patch_size
    if n - p < 2:
        return {"error": "grid too small for patches"}
    X = np.zeros((p * p, n_patches))
    for k in range(n_patches):
        i = rng.randint(0, n - p)
        j = rng.randint(0, n - p)
        patch = Z[i : i + p, j : j + p]
        X[:, k] = patch.ravel()
    mean_col = X.mean(axis=1, keepdims=True)
    Xc = X - mean_col
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    explained = (S * S) / (np.sum(S * S) + 1e-12)
    # rank-k reconstructions of the *first* patch
    recon = {}
    for k in (1, 4, 16):
        if k > len(S):
            continue
        Xk = U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :] + mean_col
        recon[k] = Xk[:, 0].reshape(p, p)
    # first 4 spatial modes (reshape U columns)
    modes = [U[:, k].reshape(p, p) for k in range(min(4, U.shape[1]))]
    return {
        "singular_values": S,
        "explained_variance": explained,
        "reconstructions": recon,
        "modes": modes,
        "first_patch": X[:, 0].reshape(p, p),
        "patch_size": p,
        "n_patches": n_patches,
    }


# =============================================================================
# 5.  LASSO  ℓ₁ via coordinate descent
# =============================================================================
def _soft_threshold(z: float, gamma: float) -> float:
    """S(z, γ) = sign(z) · max(0, |z| − γ)"""
    if z > gamma:
        return z - gamma
    if z < -gamma:
        return z + gamma
    return 0.0


def lasso_coord_descent(
    X: np.ndarray, y: np.ndarray, lam: float, n_iter: int = 200, tol: float = 1e-7,
) -> Tuple[np.ndarray, float]:
    """Coordinate-descent LASSO; returns β + final loss."""
    n, p = X.shape
    beta = np.zeros(p)
    a = (X * X).sum(axis=0) + 1e-12   # column squared norms
    r = y - X @ beta
    for it in range(n_iter):
        beta_old = beta.copy()
        for j in range(p):
            r = r + X[:, j] * beta[j]
            rho = float(X[:, j] @ r)
            beta[j] = _soft_threshold(rho / a[j], lam / a[j])
            r = r - X[:, j] * beta[j]
        if np.max(np.abs(beta - beta_old)) < tol:
            break
    loss = 0.5 * float(np.sum((y - X @ beta) ** 2)) + lam * float(np.sum(np.abs(beta)))
    return beta, loss


def lasso_polynomial_fit(Z: np.ndarray, lam_grid: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    Fit Z(x, y) ≈ Σ β_k φ_k(x, y)   with polynomial basis up to degree 3.
    Run a regularisation path over a log-spaced λ grid to identify the
    sparsest model that still explains the elevation.
    """
    n = Z.shape[0]
    g = np.linspace(-1.0, 1.0, n)
    XX, YY = np.meshgrid(g, g)
    # 10-feature polynomial basis
    feats = [
        ("1", np.ones_like(XX)),
        ("x", XX), ("y", YY),
        ("x²", XX * XX), ("y²", YY * YY), ("xy", XX * YY),
        ("x³", XX ** 3), ("y³", YY ** 3),
        ("x²y", XX * XX * YY), ("xy²", XX * YY * YY),
    ]
    feature_names = [f[0] for f in feats]
    X = np.column_stack([f[1].ravel() for f in feats])
    y = Z.ravel().copy()
    y_mean = float(y.mean())
    y -= y_mean
    # standardise columns (LASSO scale-sensitive)
    col_norm = np.linalg.norm(X, axis=0) + 1e-12
    Xn = X / col_norm

    if lam_grid is None:
        lam_grid = np.logspace(-1, 4, 18)
    path = []
    for lam in lam_grid:
        beta, loss = lasso_coord_descent(Xn, y, lam=float(lam), n_iter=300)
        nz = int(np.sum(np.abs(beta) > 1e-6))
        path.append({"lambda": float(lam), "beta": beta, "loss": loss, "nonzero": nz})
    # pick sparsest model with ≤ 5% mse increase from λ→0
    mse_min = path[0]["loss"]
    best = next((p for p in path if p["loss"] <= 1.05 * mse_min and p["nonzero"] <= 5), path[0])
    # rescale coefficients back to original feature scale
    beta_real = best["beta"] / col_norm
    return {
        "feature_names": feature_names,
        "beta": beta_real,
        "lambda_star": best["lambda"],
        "nonzero": best["nonzero"],
        "y_mean": y_mean,
        "path": path,
        "mse_min": mse_min,
    }


# =============================================================================
# 6.  DAUBECHIES-4 DISCRETE WAVELET TRANSFORM (2-D)
# =============================================================================
_DB4_H = np.array([
    (1.0 + math.sqrt(3.0)) / (4.0 * math.sqrt(2.0)),
    (3.0 + math.sqrt(3.0)) / (4.0 * math.sqrt(2.0)),
    (3.0 - math.sqrt(3.0)) / (4.0 * math.sqrt(2.0)),
    (1.0 - math.sqrt(3.0)) / (4.0 * math.sqrt(2.0)),
])
# wavelet filter:  g_k = (-1)^k h_{1-k}  →  (h3, -h2, h1, -h0)
_DB4_G = np.array([_DB4_H[3], -_DB4_H[2], _DB4_H[1], -_DB4_H[0]])


def _dwt_1d(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """One-step Daubechies-4 1-D DWT with periodic boundary."""
    n = len(x)
    if n % 2 != 0:
        x = np.concatenate([x, [x[-1]]])
        n += 1
    half = n // 2
    a = np.zeros(half)
    d = np.zeros(half)
    for i in range(half):
        for k in range(4):
            idx = (2 * i + k) % n
            a[i] += _DB4_H[k] * x[idx]
            d[i] += _DB4_G[k] * x[idx]
    return a, d


def _idwt_1d(a: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Inverse: reconstruct x of length 2·len(a) from approximation+detail."""
    half = len(a)
    n = 2 * half
    x = np.zeros(n)
    for i in range(half):
        for k in range(4):
            idx = (2 * i + k) % n
            # Inverse filters (transpose of forward)
            x[idx] += _DB4_H[k] * a[i] + _DB4_G[k] * d[i]
    return x


def dwt2_db4(Z: np.ndarray, levels: int = 2) -> Dict[str, Any]:
    """
    Multi-level 2-D DWT with Daubechies-4.  Returns LL/LH/HL/HH per level.
    Each step: rows then columns.
    """
    out: List[Dict[str, np.ndarray]] = []
    A = Z.copy()
    for lvl in range(levels):
        rows = A.shape[0]
        cols = A.shape[1]
        # rows
        L_row = np.zeros((rows, cols // 2))
        H_row = np.zeros((rows, cols // 2))
        for r in range(rows):
            a, d = _dwt_1d(A[r])
            L_row[r] = a[: cols // 2]
            H_row[r] = d[: cols // 2]
        # columns of L_row → (LL, LH);  columns of H_row → (HL, HH)
        LL = np.zeros((rows // 2, cols // 2))
        LH = np.zeros((rows // 2, cols // 2))
        HL = np.zeros((rows // 2, cols // 2))
        HH = np.zeros((rows // 2, cols // 2))
        for c in range(cols // 2):
            a1, d1 = _dwt_1d(L_row[:, c])
            LL[:, c] = a1[: rows // 2]
            LH[:, c] = d1[: rows // 2]
            a2, d2 = _dwt_1d(H_row[:, c])
            HL[:, c] = a2[: rows // 2]
            HH[:, c] = d2[: rows // 2]
        out.append({"LL": LL, "LH": LH, "HL": HL, "HH": HH})
        A = LL
    # final approximation
    out.append({"LL": A})
    return {"levels": out, "n_levels": levels}


# =============================================================================
# 7.  CONJUGATE GRADIENT solver  (−∇²) φ = ρ
# =============================================================================
def _laplacian_apply(phi: np.ndarray) -> np.ndarray:
    """Apply (−∇²) with Dirichlet BC (phi = 0 outside)."""
    out = np.zeros_like(phi)
    out[1:-1, 1:-1] = (
        4.0 * phi[1:-1, 1:-1]
        - phi[:-2, 1:-1] - phi[2:, 1:-1]
        - phi[1:-1, :-2] - phi[1:-1, 2:]
    )
    return out


def conjugate_gradient(
    rho: np.ndarray, max_iter: int = 200, tol: float = 1e-6,
) -> Dict[str, Any]:
    """
    Solve  (−∇²) φ = ρ  with zero-Dirichlet BC by CG (Jacobi-preconditioned).
    Returns φ + residual history.
    """
    phi = np.zeros_like(rho)
    # Dirichlet BC: zero out the source on the boundary so the system is
    # consistent with phi=0 at the edges (operator is interior-only).
    rho = rho.copy()
    rho[0, :] = 0.0; rho[-1, :] = 0.0
    rho[:, 0] = 0.0; rho[:, -1] = 0.0
    r = rho - _laplacian_apply(phi)
    # Jacobi preconditioner: diag(A) = 4 on interior cells, 0 on boundary.
    # We compute it explicitly (Laplacian of a constant is zero, so
    # _laplacian_apply(ones) cannot be used to discover the diagonal).
    M_inv = np.zeros_like(phi)
    M_inv[1:-1, 1:-1] = 0.25
    z = M_inv * r
    p = z.copy()
    rz_old = float(np.sum(r * z))
    history: List[float] = [float(np.sqrt(np.sum(r * r)))]
    for k in range(max_iter):
        Ap = _laplacian_apply(p)
        denom = float(np.sum(p * Ap)) + 1e-30
        alpha = rz_old / denom
        phi = phi + alpha * p
        r = r - alpha * Ap
        history.append(float(np.sqrt(np.sum(r * r))))
        if history[-1] < tol:
            break
        z = M_inv * r
        rz_new = float(np.sum(r * z))
        beta = rz_new / max(1e-30, rz_old)
        p = z + beta * p
        rz_old = rz_new
    return {
        "phi": phi,
        "rho": rho,
        "residuals": np.array(history),
        "n_iter": len(history) - 1,
        "converged": history[-1] < tol,
    }


# =============================================================================
# 8.  CHAMBOLLE-POCK TV DENOISING (primal-dual)
# =============================================================================
def _grad2(x: np.ndarray) -> np.ndarray:
    """Forward-difference 2-D gradient with Neumann BC.  Output shape (2,h,w)."""
    gx = np.zeros_like(x)
    gy = np.zeros_like(x)
    gx[:, :-1] = x[:, 1:] - x[:, :-1]
    gy[:-1, :] = x[1:, :] - x[:-1, :]
    return np.stack([gx, gy], axis=0)


def _div2(p: np.ndarray) -> np.ndarray:
    """Backward divergence (adjoint of −grad2)."""
    px = p[0]
    py = p[1]
    div_x = np.zeros_like(px)
    div_y = np.zeros_like(py)
    div_x[:, 0] = px[:, 0]
    div_x[:, 1:-1] = px[:, 1:-1] - px[:, :-2]
    div_x[:, -1] = -px[:, -2]
    div_y[0, :] = py[0, :]
    div_y[1:-1, :] = py[1:-1, :] - py[:-2, :]
    div_y[-1, :] = -py[-2, :]
    return div_x + div_y


def chambolle_pock_tv(
    y: np.ndarray, lam: float = 0.1, n_iter: int = 80, tau: float = 0.25,
    sigma: float = 0.25,
) -> Dict[str, Any]:
    """
    Solve  min_x  ½‖x − y‖² + λ‖∇x‖_{2,1}  by primal-dual.
    τσL² ≤ 1 with L = ‖∇‖ ≤ √8 → τ = σ = 1/√8 ≈ 0.354 is safe; we use 0.25.
    """
    x = y.copy()
    x_bar = x.copy()
    p = np.zeros((2,) + y.shape)
    energy: List[float] = []
    for it in range(n_iter):
        # dual update + projection on isotropic ball of radius λ
        p = p + sigma * _grad2(x_bar)
        norm = np.maximum(1.0, np.sqrt(p[0] ** 2 + p[1] ** 2) / lam)
        p[0] = p[0] / norm
        p[1] = p[1] / norm
        # primal update — note K* = −div, so the gradient-step is x + τ·div(p),
        # then proximal of ½‖·−y‖² gives (x + τ·div + τy)/(1+τ).
        x_new = (x + tau * _div2(p) + tau * y) / (1.0 + tau)
        x_bar = 2.0 * x_new - x
        x = x_new
        # energy functional
        gx = _grad2(x)
        tv = float(np.sum(np.sqrt(gx[0] ** 2 + gx[1] ** 2)))
        fid = 0.5 * float(np.sum((x - y) ** 2))
        energy.append(fid + lam * tv)
    return {
        "x_denoised": x,
        "y_noisy": y,
        "energy": np.array(energy),
        "lambda": lam,
        "n_iter": n_iter,
    }


# =============================================================================
#                              S T R E A M L I T
# =============================================================================
def _layout(title: str, height: int = 460) -> Dict[str, Any]:
    return dict(
        title=dict(text=title, font=dict(family=PAL_MONO, color=PAL_TEXT_MID, size=12)),
        height=height,
        margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL,
        plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )


def _scene() -> Dict[str, Any]:
    return dict(
        xaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE, showbackground=False),
        yaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE, showbackground=False),
        zaxis=dict(color=PAL_CYAN, gridcolor=PAL_LINE, showbackground=False),
        bgcolor=PAL_PANEL, aspectmode="data",
    )


def _section(symbol: str, title: str, color: str = PAL_GOLD) -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{color};margin-top:1.0rem;"
        "font-weight:600;letter-spacing:.04em;font-size:.95rem;'>"
        f"{symbol} &nbsp; {html_module.escape(title)}</div>",
        unsafe_allow_html=True,
    )


def render_geophysical_inverse_lab_tab() -> None:
    # ── Header ────────────────────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "∇⁻¹ &nbsp; GEOPHYSICAL INVERSE &amp; OPERATOR LAB</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Metropolis-Hastings · Hamiltonian MCMC · POD-SVD modal decomposition · "
        "LASSO ℓ₁ coordinate descent · Daubechies-4 DWT 2-D · Conjugate Gradient · "
        "Chambolle-Pock TV denoising — pure-NumPy operator playground.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    # ── Parameters ────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        center_lat = st.number_input(
            "Centre latitude", -85.0, 85.0, 46.5, 0.1, format="%.3f", key="gil_lat"
        )
        center_lon = st.number_input(
            "Centre longitude", -180.0, 180.0, 11.0, 0.1, format="%.3f", key="gil_lon"
        )
    with c2:
        half_km = st.slider("Half-side (km)", 1.0, 12.0, 5.0, 0.5, key="gil_half")
        n_grid = st.select_slider(
            "Grid resolution n×n",
            options=[16, 24, 32, 40, 48, 64], value=32, key="gil_n",
        )
    with c3:
        n_mcmc = st.select_slider(
            "MCMC samples", options=[500, 1000, 2000, 4000], value=2000, key="gil_nm",
        )
        tv_lambda = st.select_slider(
            "TV regularisation λ",
            options=[1.0, 2.0, 5.0, 10.0, 20.0, 50.0],
            value=5.0, key="gil_tvlam",
        )

    if not st.button("Run inverse-problem analysis", key="gil_run", type="primary"):
        st.info("Pick parameters, then click **Run inverse-problem analysis**.")
        return

    # ── Data ──────────────────────────────────────────────────────────────
    with st.spinner(f"Sampling SRTM 30 m on {n_grid}×{n_grid} grid…"):
        Z = fetch_elevation_grid(center_lat, center_lon, half_km, int(n_grid))
    if Z is None:
        st.error("No elevation data — try a different location.")
        return

    n = Z.shape[0]

    # 1.  Metropolis-Hastings
    with st.spinner(f"Metropolis-Hastings MCMC ({n_mcmc} samples)…"):
        mh = metropolis_hastings(
            Z.ravel(), n_samples=int(n_mcmc), burn_in=int(n_mcmc) // 5,
            proposal_std=(np.std(Z) * 0.05, 0.05),
        )
    # 2.  Hamiltonian MC
    with st.spinner("Hamiltonian Monte Carlo (leapfrog)…"):
        hmc = hamiltonian_mc(Z.ravel(), n_samples=600, burn_in=120)
    # 3.  POD-SVD
    with st.spinner("Proper Orthogonal Decomposition (SVD)…"):
        pod = proper_orthogonal_decomp(Z, patch_size=6, n_patches=120)
    if pod.get("error"):
        st.warning(f"POD: {pod['error']}")
        return
    # 4.  LASSO
    with st.spinner("LASSO coordinate-descent over λ-path…"):
        las = lasso_polynomial_fit(Z)
    # 5.  DWT-DB4
    with st.spinner("Daubechies-4 multi-level wavelet transform…"):
        # round n down to power-of-2 for clean DWT
        n_pow2 = 2 ** int(math.floor(math.log2(n)))
        Z_dwt = Z[:n_pow2, :n_pow2]
        dwt = dwt2_db4(Z_dwt, levels=2)
    # 6.  Conjugate Gradient
    with st.spinner("Conjugate Gradient: solving (−∇²) φ = ρ…"):
        # synthetic charge density from elevation Laplacian sign
        rho = -_laplacian_apply(np.pad((Z - Z.mean()) / (Z.std() + 1e-9), 0))
        cg = conjugate_gradient(rho, max_iter=400, tol=1e-7)
    # 7.  Chambolle-Pock TV
    with st.spinner("Chambolle-Pock TV denoising (primal-dual)…"):
        rng = np.random.RandomState(31)
        y_noisy = Z + rng.normal(0.0, max(2.0, np.std(Z) * 0.10), size=Z.shape)
        cp = chambolle_pock_tv(y_noisy, lam=float(tv_lambda), n_iter=80)

    # ── KPI strip ─────────────────────────────────────────────────────────
    ess_mu = _ess(mh["post"][:, 0])
    pod_top4 = float(np.sum(pod["explained_variance"][:4]))
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("MH μ ± 95% CI",
              f"{mh['mean_mu']:.0f}",
              delta=f"[{mh['ci_mu_lo']:.0f},{mh['ci_mu_hi']:.0f}]")
    k2.metric("HMC vs MH μ",
              f"{hmc['mean_mu']:.0f}",
              delta=f"Δ={hmc['mean_mu']-mh['mean_mu']:+.1f}")
    k3.metric("POD top-4 var", f"{100 * pod_top4:.1f}%",
              delta=f"k=4 modes")
    k4.metric("LASSO non-zero", f"{las['nonzero']}/10",
              delta=f"λ*={las['lambda_star']:.2g}")
    k5.metric("CG iters", f"{cg['n_iter']}",
              delta="converged" if cg["converged"] else "no-conv")
    k6.metric("TV PSNR", f"{20*math.log10(float(np.std(Z))/(np.std(cp['x_denoised']-Z)+1e-9)):.1f} dB",
              delta=f"λ={cp['lambda']}")

    # ── (a) MCMC trace + posterior + autocorrelation ─────────────────────
    _section("(a)", "Metropolis-Hastings — chain · posterior · autocorrelation", PAL_PURPLE)
    fig_a = make_subplots(
        rows=1, cols=3,
        column_widths=[0.4, 0.35, 0.25],
        subplot_titles=(
            f"trace μ_t  (acc. {100*mh['acceptance']:.1f}%)",
            "posterior p(μ|data) — histogram",
            f"autocorrelation ρ_k  ESS≈{ess_mu:.0f}",
        ),
    )
    fig_a.add_trace(go.Scatter(
        x=np.arange(len(mh["chain"])), y=mh["chain"][:, 0], mode="lines",
        line=dict(color=PAL_PURPLE, width=1), showlegend=False,
    ), row=1, col=1)
    fig_a.add_vline(x=len(mh["chain"]) - len(mh["post"]),
                    line_dash="dot", line_color=PAL_GOLD,
                    row=1, col=1)
    # posterior histogram + 95% band
    hist, edges = np.histogram(mh["post"][:, 0], bins=40)
    centres = 0.5 * (edges[:-1] + edges[1:])
    fig_a.add_trace(go.Bar(
        x=centres, y=hist, marker=dict(color=PAL_PURPLE, opacity=0.7),
        showlegend=False,
    ), row=1, col=2)
    # autocorrelation
    rho = _autocorr(mh["post"][:, 0], max_lag=40)
    fig_a.add_trace(go.Scatter(
        x=np.arange(len(rho)), y=rho, mode="lines+markers",
        marker=dict(size=4, color=PAL_GOLD),
        line=dict(color=PAL_GOLD, width=1.4),
        showlegend=False,
    ), row=1, col=3)
    fig_a.add_hline(y=0, line_dash="dot", line_color=PAL_LINE, row=1, col=3)
    fig_a.update_xaxes(gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_a.update_yaxes(gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_a.update_layout(**_layout(
        f"random-walk MH · proposal σ=({np.std(Z)*0.05:.1f}, 0.05)   "
        f"·   posterior mean μ̂ = {mh['mean_mu']:.0f}   ·   σ̂ = {math.exp(mh['mean_log_sigma']):.1f}",
        height=420,
    ))
    st.plotly_chart(fig_a, width='stretch', key="gil_a")

    # ── (b) HMC vs MH posterior overlay ──────────────────────────────────
    _section("(b)", "Hamiltonian MC — posterior comparison (μ, log σ)", PAL_BLUE)
    fig_b = go.Figure()
    fig_b.add_trace(go.Scatter(
        x=mh["post"][:, 0], y=mh["post"][:, 1], mode="markers",
        marker=dict(size=3, color=PAL_PURPLE, opacity=0.35),
        name="MH",
    ))
    fig_b.add_trace(go.Scatter(
        x=hmc["post"][:, 0], y=hmc["post"][:, 1], mode="markers",
        marker=dict(size=3, color=PAL_BLUE, opacity=0.45),
        name="HMC",
    ))
    fig_b.add_trace(go.Scatter(
        x=[mh["mean_mu"]], y=[mh["mean_log_sigma"]], mode="markers",
        marker=dict(size=14, color=PAL_PURPLE, symbol="x", line=dict(color=PAL_PANEL, width=1)),
        name="MH mean",
    ))
    fig_b.add_trace(go.Scatter(
        x=[hmc["mean_mu"]], y=[hmc["mean_log_sigma"]], mode="markers",
        marker=dict(size=14, color=PAL_BLUE, symbol="x", line=dict(color=PAL_PANEL, width=1)),
        name="HMC mean",
    ))
    fig_b.update_xaxes(title_text="μ", gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_b.update_yaxes(title_text="log σ", gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_b.update_layout(**_layout(
        f"MH acc. {100*mh['acceptance']:.1f}%   ·   HMC acc. {100*hmc['acceptance']:.1f}%   "
        f"·   ε = 0.04, n_leapfrog = 12",
        height=460,
    ))
    st.plotly_chart(fig_b, width='stretch', key="gil_b")

    # ── (c) POD modes + scree + reconstruction ───────────────────────────
    _section("(c)", "Proper Orthogonal Decomposition — modes · scree · rank-k recon", PAL_GOLD)
    n_modes = len(pod["modes"])
    fig_c = make_subplots(
        rows=2, cols=4,
        specs=[[{"type": "heatmap"}] * 4, [{"type": "xy", "colspan": 4}, None, None, None]],
        subplot_titles=(
            *[f"mode {i+1}  λ={pod['singular_values'][i]:.1f}" for i in range(n_modes)],
            "singular-value scree (log)",
        ),
        row_heights=[0.55, 0.45],
    )
    for i, m in enumerate(pod["modes"][:4]):
        fig_c.add_trace(go.Heatmap(
            z=m, colorscale="RdBu", zmid=0, showscale=(i == 3),
            colorbar=dict(x=1.02, tickfont=dict(color=PAL_TEXT_MID)),
        ), row=1, col=i + 1)
        fig_c.update_xaxes(showticklabels=False, row=1, col=i + 1)
        fig_c.update_yaxes(showticklabels=False, row=1, col=i + 1)
    sv = pod["singular_values"]
    fig_c.add_trace(go.Scatter(
        x=np.arange(1, len(sv) + 1), y=np.maximum(sv, 1e-9),
        mode="lines+markers",
        line=dict(color=PAL_GOLD, width=2),
        marker=dict(size=5, color=PAL_GOLD),
        showlegend=False,
    ), row=2, col=1)
    fig_c.update_yaxes(type="log", row=2, col=1, gridcolor=PAL_LINE,
                       title_text="σ_k")
    fig_c.update_xaxes(row=2, col=1, gridcolor=PAL_LINE, title_text="mode index k")
    fig_c.update_layout(**_layout(
        f"X = U Σ Vᵀ   ·   {pod['n_patches']} patches × {pod['patch_size']}²   "
        f"·   top-4 explained {100*float(np.sum(pod['explained_variance'][:4])):.1f}%",
        height=560,
    ))
    st.plotly_chart(fig_c, width='stretch', key="gil_c")

    # ── (d) LASSO regularisation path ───────────────────────────────────
    _section("(d)", "LASSO ℓ₁ — regularisation path + active set", PAL_RED)
    feat = las["feature_names"]
    path = las["path"]
    fig_d = make_subplots(
        rows=1, cols=2,
        column_widths=[0.55, 0.45],
        subplot_titles=("β_j(λ) — coefficient paths",
                        "active-set size vs λ"),
    )
    palette = [PAL_CYAN, PAL_GOLD, PAL_GREEN, PAL_RED, PAL_PURPLE, PAL_BLUE,
               "#ff66aa", "#aaff66", "#66aaff", "#ffaa66"]
    lam_arr = np.array([p["lambda"] for p in path])
    beta_mat = np.array([p["beta"] for p in path])  # (path, p)
    for j in range(beta_mat.shape[1]):
        fig_d.add_trace(go.Scatter(
            x=lam_arr, y=beta_mat[:, j], mode="lines",
            line=dict(color=palette[j % len(palette)], width=1.5),
            name=feat[j],
        ), row=1, col=1)
    fig_d.update_xaxes(type="log", row=1, col=1, gridcolor=PAL_LINE,
                       title_text="λ")
    fig_d.update_yaxes(row=1, col=1, gridcolor=PAL_LINE, title_text="β_j (standardised)")
    nz = [p["nonzero"] for p in path]
    fig_d.add_trace(go.Scatter(
        x=lam_arr, y=nz, mode="lines+markers",
        line=dict(color=PAL_GOLD, width=2),
        marker=dict(size=7, color=PAL_GOLD),
        showlegend=False,
    ), row=1, col=2)
    fig_d.add_vline(x=las["lambda_star"], line_dash="dash", line_color=PAL_RED,
                    row=1, col=2)
    fig_d.update_xaxes(type="log", row=1, col=2, gridcolor=PAL_LINE, title_text="λ")
    fig_d.update_yaxes(row=1, col=2, gridcolor=PAL_LINE, title_text="‖β‖₀")
    fig_d.update_layout(**_layout(
        f"λ* = {las['lambda_star']:.2g}   ·   sparsest-good model has {las['nonzero']} non-zero terms",
        height=440,
    ))
    st.plotly_chart(fig_d, width='stretch', key="gil_d")

    # ── (e) Daubechies-4 DWT 2-level ─────────────────────────────────────
    _section("(e)", "Daubechies-4 DWT — 2-level sub-band decomposition", PAL_CYAN)
    lvls = dwt["levels"]
    # Level-1 and Level-2 sub-bands
    L1 = lvls[0]
    L2 = lvls[1]
    fig_e = make_subplots(
        rows=2, cols=4,
        subplot_titles=(
            "L1 LL", "L1 LH", "L1 HL", "L1 HH",
            "L2 LL (final approx)", "L2 LH", "L2 HL", "L2 HH",
        ),
    )
    panels1 = [(L1.get("LL"), 1, 1), (L1.get("LH"), 1, 2),
               (L1.get("HL"), 1, 3), (L1.get("HH"), 1, 4)]
    panels2 = [(L2.get("LL"), 2, 1), (L2.get("LH"), 2, 2),
               (L2.get("HL"), 2, 3), (L2.get("HH"), 2, 4)]
    for A, r, c in panels1 + panels2:
        if A is None:
            continue
        fig_e.add_trace(go.Heatmap(
            z=A, colorscale="Greys" if r == 1 else "Earth", showscale=False,
        ), row=r, col=c)
        fig_e.update_xaxes(showticklabels=False, row=r, col=c)
        fig_e.update_yaxes(showticklabels=False, row=r, col=c)
    fig_e.update_layout(**_layout(
        f"DB-4 filter h = (1+√3, 3+√3, 3−√3, 1−√3)/(4√2)   "
        f"·   {dwt['n_levels']} levels   ·   periodic BC",
        height=520,
    ))
    st.plotly_chart(fig_e, width='stretch', key="gil_e")

    # ── (f) Conjugate Gradient — solution + residual decay ──────────────
    _section("(f)", "Conjugate Gradient — Poisson solve + residual decay", PAL_GREEN)
    fig_f = make_subplots(
        rows=1, cols=3,
        column_widths=[0.34, 0.34, 0.32],
        subplot_titles=("source ρ(x,y)", "solution φ(x,y)",
                        "residual ‖r‖₂ (log scale)"),
    )
    fig_f.add_trace(go.Heatmap(
        z=cg["rho"], colorscale="RdBu", zmid=0, showscale=False,
    ), row=1, col=1)
    fig_f.add_trace(go.Heatmap(
        z=cg["phi"], colorscale="Plasma",
        colorbar=dict(title="φ", x=0.65, tickfont=dict(color=PAL_TEXT_MID)),
    ), row=1, col=2)
    fig_f.add_trace(go.Scatter(
        x=np.arange(len(cg["residuals"])),
        y=np.maximum(cg["residuals"], 1e-12),
        mode="lines",
        line=dict(color=PAL_GREEN, width=2),
        showlegend=False,
    ), row=1, col=3)
    fig_f.update_yaxes(type="log", row=1, col=3, gridcolor=PAL_LINE,
                       title_text="‖r_k‖₂")
    fig_f.update_xaxes(row=1, col=3, gridcolor=PAL_LINE, title_text="iter k")
    fig_f.update_layout(**_layout(
        f"Jacobi-preconditioned CG  ·  ‖r‖ → {cg['residuals'][-1]:.2e} in {cg['n_iter']} iters",
        height=420,
    ))
    st.plotly_chart(fig_f, width='stretch', key="gil_f")

    # ── (g) Chambolle-Pock TV denoising ─────────────────────────────────
    _section("(g)", "Chambolle-Pock TV denoising — primal-dual convergence", PAL_RED)
    fig_g = make_subplots(
        rows=1, cols=3,
        column_widths=[0.33, 0.33, 0.34],
        subplot_titles=("noisy y = Z + ε", f"denoised x* (λ={cp['lambda']})",
                        "energy functional vs iteration"),
    )
    fig_g.add_trace(go.Heatmap(
        z=cp["y_noisy"], colorscale="Earth", showscale=False,
    ), row=1, col=1)
    fig_g.add_trace(go.Heatmap(
        z=cp["x_denoised"], colorscale="Earth",
        colorbar=dict(title="m", x=0.66, tickfont=dict(color=PAL_TEXT_MID)),
    ), row=1, col=2)
    fig_g.add_trace(go.Scatter(
        x=np.arange(len(cp["energy"])), y=cp["energy"], mode="lines",
        line=dict(color=PAL_RED, width=2), showlegend=False,
    ), row=1, col=3)
    fig_g.update_xaxes(row=1, col=3, gridcolor=PAL_LINE, title_text="iter")
    fig_g.update_yaxes(row=1, col=3, gridcolor=PAL_LINE,
                       title_text="½‖x−y‖² + λ‖∇x‖_{2,1}")
    fig_g.update_layout(**_layout(
        f"τ = σ = 0.25  (τσL² = {0.25*0.25*8:.2f} ≤ 1)   ·   {cp['n_iter']} iterations",
        height=420,
    ))
    st.plotly_chart(fig_g, width='stretch', key="gil_g")

    # ── (h) 3-D POD reconstruction surface (rank-16) ────────────────────
    _section("(h)", "3-D POD reconstructed patch (rank-1 vs rank-16)", PAL_PURPLE)
    fig_h = make_subplots(
        rows=1, cols=3,
        specs=[[{"type": "surface"}, {"type": "surface"}, {"type": "surface"}]],
        subplot_titles=("rank 1 (mean only)", "rank 4", "rank 16 (≈ exact)"),
    )
    pa = pod.get("reconstructions", {})
    for col, k in enumerate((1, 4, 16), start=1):
        if k in pa:
            fig_h.add_trace(go.Surface(
                z=pa[k], colorscale="Earth", showscale=False,
                contours=dict(z=dict(show=True, color=PAL_LINE, size=10)),
            ), row=1, col=col)
    fig_h.update_layout(scene=_scene(), scene2=_scene(), scene3=_scene(), **_layout(
        "rank-k truncated SVD reconstructions of one elevation patch — Eckart-Young optimal",
        height=460,
    ))
    st.plotly_chart(fig_h, width='stretch', key="gil_h")

    # ── Provenance ──────────────────────────────────────────────────────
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
    "render_geophysical_inverse_lab_tab",
    "fetch_elevation_grid",
    "metropolis_hastings",
    "hamiltonian_mc",
    "proper_orthogonal_decomp",
    "lasso_coord_descent",
    "lasso_polynomial_fit",
    "dwt2_db4",
    "conjugate_gradient",
    "chambolle_pock_tv",
]
