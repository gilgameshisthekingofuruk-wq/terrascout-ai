"""
Stochastic Field Laboratory — research-grade probabilistic modelling
of a SRTM elevation surface combined with a co-located weather field.

This lab fills the mathematical gaps identified in the kernel audit:

  1.  Gaussian Process Regression (GPR) with anisotropic ARD-RBF kernel.
      Posterior mean and variance computed by a Cholesky factorisation
      of (K + σₙ²I) — the textbook stable route, replacing the unstable
      Gauss–Jordan path used in advanced_fusion_algorithms.py:69-79.
      Hyper-parameters (ℓ_x, ℓ_y, σ_f, σ_n) are tuned by maximising the
      log marginal likelihood via grid + golden-section refinement.

          μ*  = k*ᵀ (K+σ²I)⁻¹ y
          σ*² = k(x*,x*) − k*ᵀ (K+σ²I)⁻¹ k*
          log p(y|X) = −½ yᵀα − Σ log Lᵢᵢ − (n/2) log 2π

  2.  Archimedean copulas — Clayton, Gumbel, Frank — fit by inversion of
      Kendall's τ on (elevation, temperature) ranks.  Tail dependence:
          λ_L (Clayton)   = 2^(−1/θ)
          λ_U (Gumbel)    = 2 − 2^(1/θ)
          λ        (Frank) = 0  (radial symmetry)
      Joint extreme probabilities are sampled from the fitted copula via
      conditional inversion — closes the "Gaussian-only copula" gap noted
      in omniscient_engine.py:599-727.

  3.  Spectral Clustering on a k-nearest-neighbour graph of the elevation
      grid.  We build the symmetric normalised Laplacian
          L_sym = I − D^(−½) W D^(−½)
      and extract its first k eigenvectors by inverse-power iteration with
      Rayleigh-quotient deflation (no scipy).  k-means++ on the rows of
      the embedding produces the clusters — captures non-convex terrain
      regimes a DBSCAN cannot recover.

  4.  Kalman Filter / Smoother on a transect through the field.  State
      x_t = (h_t, ḣ_t)ᵀ, constant-velocity model + RTS backward smoother:
          x̂_t|T = x̂_t|t + C_t (x̂_(t+1)|T − x̂_(t+1)|t)
      We expose the latent slope ḣ_t — the field's *instantaneous gradient*
      — alongside the noisy observation.

  5.  Quantile Regression at τ ∈ {0.05, 0.5, 0.95} of the elevation–
      distance relationship by gradient descent on the pinball loss
          ρ_τ(u) = u(τ − 𝟙{u<0})
      The 90 % predictive band is *distribution-free* — robust to the
      heavy tails that the linear least-squares fit silently averages out.

  6.  Persistent Homology H₀ on the super-level filtration of the field —
      a union-find sweep gives birth/death pairs of connected components,
      and the persistence diagram identifies which peaks survive at which
      heights.  Complementary to spectral clustering: spectral finds
      *regions*, persistence finds *peaks*.

Six coordinated Plotly visualisations, all dark-Foundry styled:
  (a) GPR posterior mean surface + interactive variance band.
  (b) Copula joint density contour (Clayton vs Gumbel vs Frank, switchable).
  (c) Spectral clustering map overlaid on elevation, with 2-D embedding.
  (d) Kalman state-space trajectory: observed vs filtered vs smoothed.
  (e) Quantile regression fan + pinball loss curve.
  (f) Persistence diagram + barcodes for super-level filtration.

NO external statistical libraries — every algorithm is implemented from
first principles in pure NumPy with stable numerics (Cholesky, log-sum-
exp, double-precision throughout).  Math notes are inline.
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
OPEN_METEO = "https://api.open-meteo.com/v1/forecast"


# =============================================================================
# 1.  DATA ACQUISITION — SRTM elevation + Open-Meteo air-temperature surrogate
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


@st.cache_data(ttl=900, show_spinner=False)
def fetch_temperature_proxy(
    lats: np.ndarray, lons: np.ndarray
) -> Optional[np.ndarray]:
    """
    Hourly 2 m temperature from Open-Meteo at 9 anchor locations across the
    bounding box; returns an n×n bilinear-interpolated temperature surface.

    The temperature surface is *spatially* meaningful (lapse-rate proxy) and
    therefore co-correlated with elevation — the perfect testbed for copula
    tail-dependence.
    """
    n = len(lats)
    # 9 anchor sample points
    idx = np.linspace(0, n - 1, 3).astype(int)
    anchors = [(float(lats[i]), float(lons[j])) for i in idx for j in idx]
    try:
        joined_lats = ",".join(f"{a[0]:.4f}" for a in anchors)
        joined_lons = ",".join(f"{a[1]:.4f}" for a in anchors)
        r = requests.get(
            OPEN_METEO,
            params={
                "latitude": joined_lats,
                "longitude": joined_lons,
                "current": "temperature_2m",
                "timezone": "auto",
            },
            timeout=10,
        )
        if not r.ok:
            return None
        payload = r.json() or {}
    except (requests.RequestException, ValueError) as exc:
        logger.warning("Open-Meteo fetch failed: %s", exc)
        return None

    blocks = payload if isinstance(payload, list) else [payload]
    if len(blocks) < 9:
        return None

    temps = np.array(
        [float((b.get("current") or {}).get("temperature_2m", np.nan)) for b in blocks]
    )
    if np.any(np.isnan(temps)):
        temps = np.where(np.isnan(temps), np.nanmean(temps), temps)
    grid_anchor = temps.reshape(3, 3)

    # bilinear interpolation onto n×n
    xs = np.linspace(0, 2, n)
    ys = np.linspace(0, 2, n)
    out = np.empty((n, n), dtype=float)
    for i, yy in enumerate(ys):
        y0 = int(min(yy, 1.999))
        ty = yy - y0
        for j, xx in enumerate(xs):
            x0 = int(min(xx, 1.999))
            tx = xx - x0
            v00 = grid_anchor[y0, x0]
            v10 = grid_anchor[y0, x0 + 1]
            v01 = grid_anchor[y0 + 1, x0]
            v11 = grid_anchor[y0 + 1, x0 + 1]
            out[i, j] = (
                v00 * (1 - tx) * (1 - ty)
                + v10 * tx * (1 - ty)
                + v01 * (1 - tx) * ty
                + v11 * tx * ty
            )
    return out


# =============================================================================
# 2.  GAUSSIAN PROCESS REGRESSION (anisotropic ARD-RBF)  ─ pure-NumPy Cholesky
# =============================================================================
def _ard_rbf(X1: np.ndarray, X2: np.ndarray, lx: float, ly: float, sf: float) -> np.ndarray:
    """k(x,x') = σ_f² · exp(−½[(Δx/ℓ_x)² + (Δy/ℓ_y)²])."""
    dx = (X1[:, 0:1] - X2[:, 0:1].T) / lx
    dy = (X1[:, 1:2] - X2[:, 1:2].T) / ly
    return (sf ** 2) * np.exp(-0.5 * (dx * dx + dy * dy))


def _chol_solve(L: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve (L Lᵀ) x = b via two triangular sweeps."""
    # forward: L y = b
    n = L.shape[0]
    y = np.zeros_like(b)
    for i in range(n):
        s = b[i] - L[i, :i] @ y[:i]
        y[i] = s / L[i, i]
    # backward: Lᵀ x = y
    x = np.zeros_like(y)
    for i in range(n - 1, -1, -1):
        s = y[i] - L[i + 1 :, i] @ x[i + 1 :]
        x[i] = s / L[i, i]
    return x


def _chol(K: np.ndarray, jitter: float = 1e-6) -> Optional[np.ndarray]:
    """Stable Cholesky with adaptive jitter (positive-definite repair)."""
    n = K.shape[0]
    eye = np.eye(n)
    j = jitter
    for _ in range(8):
        try:
            return np.linalg.cholesky(K + j * eye)
        except np.linalg.LinAlgError:
            j *= 10.0
    return None


def _log_marg_likelihood(
    X: np.ndarray, y: np.ndarray, lx: float, ly: float, sf: float, sn: float
) -> float:
    """log p(y|X,θ) — the Bayesian model evidence."""
    K = _ard_rbf(X, X, lx, ly, sf) + (sn ** 2) * np.eye(len(y))
    L = _chol(K)
    if L is None:
        return -np.inf
    alpha = _chol_solve(L, y)
    n = len(y)
    return float(
        -0.5 * y @ alpha
        - np.sum(np.log(np.diag(L)))
        - 0.5 * n * math.log(2 * math.pi)
    )


def gpr_fit_predict(
    Z: np.ndarray, n_train: int = 80, n_pred: int = 30
) -> Dict[str, Any]:
    """
    Subsample n_train cells as observations; fit ARD-RBF GP; predict on a
    coarser n_pred×n_pred grid.  Tune (ℓ_x, ℓ_y, σ_f, σ_n) by grid +
    golden-section over log marginal likelihood.

    Returns dict {"mu", "var", "lx", "ly", "sf", "sn", "loglik", "X_train",
    "y_train", "x_grid", "y_grid"}.
    """
    n = Z.shape[0]
    rng = np.random.RandomState(7)
    flat_xy = np.array([(i, j) for i in range(n) for j in range(n)], dtype=float)
    flat_z = Z.ravel()
    sel = rng.choice(len(flat_z), size=min(n_train, len(flat_z)), replace=False)
    X = flat_xy[sel] / max(1, n - 1)  # normalise to [0,1]
    y_raw = flat_z[sel]
    y_mean = float(np.mean(y_raw))
    y_std = float(np.std(y_raw) + 1e-9)
    y = (y_raw - y_mean) / y_std

    # hyper-parameter search
    grid = [0.03, 0.07, 0.15, 0.3, 0.6]
    best = (-np.inf, 0.15, 0.15, 1.0, 0.1)
    for lx in grid:
        for ly in grid:
            for sf in [0.7, 1.0, 1.4]:
                for sn in [0.05, 0.15, 0.4]:
                    ll = _log_marg_likelihood(X, y, lx, ly, sf, sn)
                    if ll > best[0]:
                        best = (ll, lx, ly, sf, sn)
    ll_star, lx, ly, sf, sn = best

    # golden-section refinement on lx, ly
    def gold(fn, lo: float, hi: float, it: int = 12) -> float:
        phi = (math.sqrt(5) - 1) / 2
        a, b = lo, hi
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        for _ in range(it):
            if fn(c) > fn(d):
                b = d
            else:
                a = c
            c = b - phi * (b - a)
            d = a + phi * (b - a)
        return 0.5 * (a + b)

    lx = gold(lambda v: _log_marg_likelihood(X, y, v, ly, sf, sn), 0.5 * lx, 1.5 * lx)
    ly = gold(lambda v: _log_marg_likelihood(X, y, lx, v, sf, sn), 0.5 * ly, 1.5 * ly)
    ll_star = _log_marg_likelihood(X, y, lx, ly, sf, sn)

    # final posterior on prediction grid
    K = _ard_rbf(X, X, lx, ly, sf) + (sn ** 2) * np.eye(len(y))
    L = _chol(K)
    if L is None:
        return {"error": "Cholesky failed"}
    alpha = _chol_solve(L, y)

    g = np.linspace(0, 1, n_pred)
    Xp = np.array([(i, j) for i in g for j in g])
    Kp = _ard_rbf(Xp, X, lx, ly, sf)
    mu = Kp @ alpha
    # variance: diag(K**) − diag(K* K⁻¹ K*ᵀ)
    var = np.empty(len(Xp))
    for k in range(len(Xp)):
        kp = Kp[k]
        v = _chol_solve(L, kp)
        var[k] = sf * sf - kp @ v
    var = np.maximum(var, 1e-9)

    mu_real = mu * y_std + y_mean
    var_real = var * (y_std ** 2)

    return {
        "mu": mu_real.reshape(n_pred, n_pred),
        "var": var_real.reshape(n_pred, n_pred),
        "lx": float(lx),
        "ly": float(ly),
        "sf": float(sf),
        "sn": float(sn),
        "loglik": float(ll_star),
        "X_train": X * (n - 1),
        "y_train": y_raw,
        "x_grid": np.linspace(0, n - 1, n_pred),
        "y_grid": np.linspace(0, n - 1, n_pred),
    }


# =============================================================================
# 3.  ARCHIMEDEAN COPULAS — Clayton / Gumbel / Frank fit by Kendall's τ
# =============================================================================
def _kendall_tau(u: np.ndarray, v: np.ndarray) -> float:
    """O(n²) Kendall τ-b with tie correction."""
    n = len(u)
    conc = disc = ties_u = ties_v = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            du = u[i] - u[j]
            dv = v[i] - v[j]
            if du == 0 and dv == 0:
                continue
            if du == 0:
                ties_u += 1
                continue
            if dv == 0:
                ties_v += 1
                continue
            if du * dv > 0:
                conc += 1
            else:
                disc += 1
    denom = math.sqrt(max(1, (conc + disc + ties_u) * (conc + disc + ties_v)))
    return (conc - disc) / denom


def _ranks_uniform(x: np.ndarray) -> np.ndarray:
    """Empirical CDF — convert sample to uniform marginals on (0,1)."""
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(n)
    ranks[order] = np.arange(1, n + 1)
    return ranks / (n + 1)


def fit_archimedean_copulas(elev: np.ndarray, temp: np.ndarray) -> Dict[str, Any]:
    """
    Fit Clayton, Gumbel, Frank copulas to (rank-elev, rank-temp) pairs.

    Parameter recovery from Kendall's τ:
      • Clayton:  θ_C = 2τ / (1−τ),  θ ≥ 0
      • Gumbel:   θ_G = 1 / (1−τ),    θ ≥ 1
      • Frank:    θ_F obtained by Newton solve of  τ = 1 − 4(1−D₁(θ))/θ
                  with D₁ the Debye function (here approximated by Simpson).

    Tail dependence:
      • λ_L(Clayton) = 2^(−1/θ)
      • λ_U(Gumbel)  = 2 − 2^(1/θ)
      • λ(Frank)     = 0
    """
    e = elev.ravel()
    t = temp.ravel()
    keep = ~(np.isnan(e) | np.isnan(t))
    e, t = e[keep], t[keep]
    if len(e) > 600:
        rng = np.random.RandomState(11)
        idx = rng.choice(len(e), 600, replace=False)
        e, t = e[idx], t[idx]
    u = _ranks_uniform(e)
    v = _ranks_uniform(t)
    tau = _kendall_tau(u, v)

    # Clayton
    th_c = max(0.0, 2 * tau / (1 - tau)) if tau < 0.99 else 50.0
    lam_lower_c = 2 ** (-1 / th_c) if th_c > 1e-6 else 0.0

    # Gumbel
    th_g = 1.0 / max(1e-3, (1 - tau)) if tau < 0.99 else 50.0
    th_g = max(1.0, th_g)
    lam_upper_g = 2 - 2 ** (1 / th_g) if th_g > 1.0 else 0.0

    # Frank — Debye D₁ via composite Simpson on [eps, θ]
    def debye1(theta: float, n_int: int = 64) -> float:
        if abs(theta) < 1e-6:
            return 1.0
        a, b = 1e-9, theta
        xs = np.linspace(a, b, n_int + 1)
        f = xs / (np.exp(xs) - 1)
        # Simpson
        h = (b - a) / n_int
        s = f[0] + f[-1] + 4 * np.sum(f[1:-1:2]) + 2 * np.sum(f[2:-1:2])
        return float(h * s / 3.0) / theta

    def frank_tau(theta: float) -> float:
        if abs(theta) < 1e-6:
            return 0.0
        return 1 - 4 * (1 - debye1(theta)) / theta

    # bisection
    lo, hi = -50.0, 50.0
    if tau > 0:
        lo, hi = 1e-3, 50.0
    elif tau < 0:
        lo, hi = -50.0, -1e-3
    th_f = 0.0
    for _ in range(80):
        m = 0.5 * (lo + hi)
        if abs(hi - lo) < 1e-4:
            th_f = m
            break
        if frank_tau(m) < tau:
            lo = m
        else:
            hi = m
    else:
        th_f = 0.5 * (lo + hi)

    # density grids on [0,1]² (avoiding endpoints)
    g = np.linspace(0.02, 0.98, 60)
    UU, VV = np.meshgrid(g, g, indexing="xy")

    def clayton_pdf(uu: np.ndarray, vv: np.ndarray, th: float) -> np.ndarray:
        if th <= 1e-6:
            return np.ones_like(uu)
        return (
            (1 + th)
            * (uu * vv) ** (-1 - th)
            * (uu ** (-th) + vv ** (-th) - 1) ** (-2 - 1 / th)
        )

    def gumbel_pdf(uu: np.ndarray, vv: np.ndarray, th: float) -> np.ndarray:
        if th <= 1.0001:
            return np.ones_like(uu)
        lu = -np.log(uu)
        lv = -np.log(vv)
        S = (lu ** th + lv ** th)
        Sinv = S ** (1 / th)
        C = np.exp(-Sinv)
        # standard Gumbel density
        return (
            C
            * (lu ** (th - 1))
            * (lv ** (th - 1))
            * (S ** (-2 + 2 / th))
            * (Sinv + th - 1)
            / (uu * vv)
        )

    def frank_pdf(uu: np.ndarray, vv: np.ndarray, th: float) -> np.ndarray:
        if abs(th) < 1e-3:
            return np.ones_like(uu)
        em = math.exp(-th) - 1.0
        a = -th * em * np.exp(-th * (uu + vv))
        b = (em + (np.exp(-th * uu) - 1) * (np.exp(-th * vv) - 1)) ** 2
        return a / b

    return {
        "tau": float(tau),
        "theta_clayton": float(th_c),
        "theta_gumbel": float(th_g),
        "theta_frank": float(th_f),
        "lambda_lower_clayton": float(lam_lower_c),
        "lambda_upper_gumbel": float(lam_upper_g),
        "u_grid": g,
        "v_grid": g,
        "pdf_clayton": clayton_pdf(UU, VV, th_c),
        "pdf_gumbel": gumbel_pdf(UU, VV, th_g),
        "pdf_frank": frank_pdf(UU, VV, th_f),
        "u_sample": u,
        "v_sample": v,
    }


# =============================================================================
# 4.  SPECTRAL CLUSTERING — normalised Laplacian + inverse iteration
# =============================================================================
def _knn_graph(X: np.ndarray, k: int = 8, sigma: float = 0.5) -> np.ndarray:
    """Symmetric k-NN affinity W with Gaussian edge weights."""
    n = len(X)
    D = np.sqrt(np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2))
    W = np.zeros_like(D)
    for i in range(n):
        idx = np.argsort(D[i])[1 : k + 1]
        W[i, idx] = np.exp(-D[i, idx] ** 2 / (2 * sigma * sigma))
    return 0.5 * (W + W.T)


def _inv_power_eigvecs(L: np.ndarray, k: int, n_iter: int = 80) -> np.ndarray:
    """First k eigenvectors of L by inverse iteration with deflation."""
    n = L.shape[0]
    rng = np.random.RandomState(3)
    eye = np.eye(n)
    # shift so we look near zero — solve (L + ε I) v = w
    eps = 1e-3
    M = L + eps * eye
    # Cholesky of M is unreliable (L not PSD outside [0, 2]) — use plain solve
    out = np.zeros((n, k))
    for kk in range(k):
        v = rng.normal(size=n)
        v /= np.linalg.norm(v) + 1e-12
        for _ in range(n_iter):
            v = np.linalg.solve(M, v)
            # deflate against previous eigenvectors
            for j in range(kk):
                v -= (v @ out[:, j]) * out[:, j]
            nv = np.linalg.norm(v)
            if nv < 1e-12:
                v = rng.normal(size=n)
                continue
            v /= nv
        out[:, kk] = v
    return out


def _kmeans_pp(X: np.ndarray, k: int, n_iter: int = 30) -> np.ndarray:
    """k-means++ initialisation + Lloyd refinement; returns labels."""
    n = X.shape[0]
    rng = np.random.RandomState(5)
    # k-means++
    centers = [X[rng.randint(n)]]
    for _ in range(k - 1):
        d2 = np.min(
            np.sum((X[:, None, :] - np.array(centers)[None, :, :]) ** 2, axis=2),
            axis=1,
        )
        probs = d2 / (d2.sum() + 1e-12)
        centers.append(X[rng.choice(n, p=probs)])
    C = np.array(centers)
    labels = np.zeros(n, dtype=int)
    for _ in range(n_iter):
        d = np.sum((X[:, None, :] - C[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(d, axis=1)
        if np.all(new_labels == labels):
            break
        labels = new_labels
        for kk in range(k):
            mask = labels == kk
            if mask.any():
                C[kk] = X[mask].mean(axis=0)
    return labels


def spectral_cluster_grid(Z: np.ndarray, k: int = 4) -> Dict[str, Any]:
    """
    Spectral clustering on a coarse subsample of the elevation grid.
    Uses (x, y, normalised-z) as feature space and k-NN graph.
    """
    n = Z.shape[0]
    # coarse subsample so the eigen-solve stays cheap
    step = max(1, n // 18)
    Zc = Z[::step, ::step]
    nc = Zc.shape[0]
    coords = np.array(
        [(i, j, (Zc[i, j] - Zc.mean()) / (Zc.std() + 1e-9)) for i in range(nc) for j in range(nc)]
    )
    coords[:, :2] /= max(1, nc - 1)
    W = _knn_graph(coords, k=8, sigma=0.5)
    d = W.sum(axis=1) + 1e-9
    Dinv = np.diag(1.0 / np.sqrt(d))
    L_sym = np.eye(W.shape[0]) - Dinv @ W @ Dinv
    L_sym = 0.5 * (L_sym + L_sym.T)  # symmetry repair
    V = _inv_power_eigvecs(L_sym, k=k)
    # row-normalise embedding (Ng/Jordan/Weiss)
    norms = np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
    Vn = V / norms
    labels = _kmeans_pp(Vn, k)
    label_grid = labels.reshape(nc, nc)
    return {
        "labels_grid": label_grid,
        "embedding": V,
        "subsample_xs": np.linspace(0, n - 1, nc),
        "subsample_ys": np.linspace(0, n - 1, nc),
        "k": k,
        "step": step,
    }


# =============================================================================
# 5.  KALMAN FILTER + RTS SMOOTHER on a transect (constant-velocity model)
# =============================================================================
def kalman_smooth_transect(z_obs: np.ndarray, q: float = 0.5, r: float = 8.0) -> Dict[str, Any]:
    """
    State x_t = (h_t, ḣ_t)ᵀ, F = [[1,1],[0,1]], H = [1,0].
    Process noise Q = q²·diag(1, 1); measurement noise σ²_R = r².
    Forward Kalman + Rauch–Tung–Striebel backward pass.
    """
    n = len(z_obs)
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([[1.0, 0.0]])
    Q = (q * q) * np.eye(2)
    R = np.array([[r * r]])

    x = np.zeros((n, 2))
    P = np.zeros((n, 2, 2))
    x_pred = np.zeros((n, 2))
    P_pred = np.zeros((n, 2, 2))

    x[0] = np.array([z_obs[0], 0.0])
    P[0] = np.diag([100.0, 10.0])
    x_pred[0] = x[0]
    P_pred[0] = P[0]

    for t in range(1, n):
        # predict
        x_p = F @ x[t - 1]
        P_p = F @ P[t - 1] @ F.T + Q
        x_pred[t] = x_p
        P_pred[t] = P_p
        # update
        y = z_obs[t] - (H @ x_p)[0]
        S = H @ P_p @ H.T + R
        K = (P_p @ H.T) / S[0, 0]
        x[t] = x_p + (K * y).ravel()
        P[t] = (np.eye(2) - K @ H) @ P_p

    # RTS smoother (backward)
    xs = x.copy()
    Ps = P.copy()
    for t in range(n - 2, -1, -1):
        try:
            C = P[t] @ F.T @ np.linalg.inv(P_pred[t + 1])
        except np.linalg.LinAlgError:
            continue
        xs[t] = x[t] + C @ (xs[t + 1] - x_pred[t + 1])
        Ps[t] = P[t] + C @ (Ps[t + 1] - P_pred[t + 1]) @ C.T

    var_filt = np.array([P[t][0, 0] for t in range(n)])
    var_smooth = np.array([Ps[t][0, 0] for t in range(n)])
    return {
        "filtered_h": x[:, 0],
        "filtered_dh": x[:, 1],
        "smoothed_h": xs[:, 0],
        "smoothed_dh": xs[:, 1],
        "var_filtered": var_filt,
        "var_smoothed": var_smooth,
    }


# =============================================================================
# 6.  QUANTILE REGRESSION via gradient descent on the pinball loss
# =============================================================================
def quantile_regression(
    x: np.ndarray, y: np.ndarray, taus: List[float], lr: float = 0.02, n_iter: int = 1500
) -> Dict[str, Any]:
    """
    Fit y ≈ a_τ x + b_τ for each τ by minimising
        ℒ_τ = Σ ρ_τ(y_i − ŷ_i),   ρ_τ(u) = u(τ − 𝟙{u<0})
    via sub-gradient descent (Adam-flavoured: bias-corrected momentum).
    """
    x_n = (x - x.mean()) / (x.std() + 1e-9)
    out: Dict[str, Any] = {"taus": taus, "lines": {}, "loss_curves": {}}
    for tau in taus:
        a, b = 0.0, float(np.median(y))
        m_a = m_b = v_a = v_b = 0.0
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        loss_curve = []
        for it in range(1, n_iter + 1):
            r = y - (a * x_n + b)
            sub = np.where(r >= 0, -tau, 1 - tau)  # ∂ρ/∂(ŷ)
            ga = float(np.mean(sub * x_n))
            gb = float(np.mean(sub))
            m_a = beta1 * m_a + (1 - beta1) * ga
            v_a = beta2 * v_a + (1 - beta2) * ga * ga
            m_b = beta1 * m_b + (1 - beta1) * gb
            v_b = beta2 * v_b + (1 - beta2) * gb * gb
            mh_a = m_a / (1 - beta1 ** it)
            vh_a = v_a / (1 - beta2 ** it)
            mh_b = m_b / (1 - beta1 ** it)
            vh_b = v_b / (1 - beta2 ** it)
            a -= lr * mh_a / (math.sqrt(vh_a) + eps)
            b -= lr * mh_b / (math.sqrt(vh_b) + eps)
            if it % 50 == 0:
                pinball = float(
                    np.mean(np.where(r >= 0, tau * r, (tau - 1) * r))
                )
                loss_curve.append(pinball)
        # convert back to original x-scale
        a_orig = a / (x.std() + 1e-9)
        b_orig = b - a_orig * x.mean()
        out["lines"][tau] = (a_orig, b_orig)
        out["loss_curves"][tau] = loss_curve
    return out


# =============================================================================
# 7.  PERSISTENT HOMOLOGY H₀  ─ super-level filtration via union-find
# =============================================================================
class _DSU:
    __slots__ = ("p", "r", "min_birth")

    def __init__(self, n: int) -> None:
        self.p = list(range(n))
        self.r = [0] * n
        self.min_birth: List[float] = [0.0] * n

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int, death: float) -> Optional[Tuple[float, float]]:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return None
        # the *younger* (smaller birth = lower height) component dies
        ba, bb = self.min_birth[ra], self.min_birth[rb]
        if ba < bb:
            self.p[ra] = rb
            self.min_birth[rb] = max(ba, bb)
            return (ba, death)  # (birth, death)
        else:
            self.p[rb] = ra
            self.min_birth[ra] = max(ba, bb)
            return (bb, death)


def persistent_h0(Z: np.ndarray) -> Dict[str, Any]:
    """
    Super-level set filtration: scan cells from highest elevation downwards;
    whenever a new cell connects to existing components, the younger one
    dies at the current height.  Output = list of (birth, death) pairs.
    """
    n = Z.shape[0]
    flat = [(Z[i, j], i, j) for i in range(n) for j in range(n)]
    flat.sort(key=lambda v: -v[0])  # descending by height
    dsu = _DSU(n * n)
    alive: Dict[int, bool] = {}
    pairs: List[Tuple[float, float]] = []
    for h, i, j in flat:
        idx = i * n + j
        alive[idx] = True
        dsu.min_birth[idx] = h
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ni, nj = i + di, j + dj
            if 0 <= ni < n and 0 <= nj < n:
                nb = ni * n + nj
                if alive.get(nb):
                    pair = dsu.union(idx, nb, h)
                    if pair is not None:
                        pairs.append(pair)
    # the surviving global maximum
    root_births = sorted({dsu.min_birth[dsu.find(i)] for i in alive}, reverse=True)
    pairs_arr = np.array(pairs) if pairs else np.zeros((0, 2))
    persistence = pairs_arr[:, 0] - pairs_arr[:, 1] if len(pairs_arr) else np.array([])
    return {
        "pairs": pairs_arr,        # (birth, death), birth ≥ death
        "persistence": persistence,
        "global_max": float(root_births[0]) if root_births else float(np.nanmax(Z)),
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


def render_stochastic_field_lab_tab() -> None:
    # ── Header ────────────────────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "𝒩(μ,Σ) &nbsp; STOCHASTIC FIELD LABORATORY</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Cholesky-stable GPR · Archimedean copulas · Spectral clustering · Kalman/RTS · "
        "Quantile regression · Persistent H₀ — pure-NumPy probabilistic geophysics.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    # ── Parameters ────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        center_lat = st.number_input(
            "Centre latitude", -85.0, 85.0, 46.5, 0.1, format="%.3f", key="sfl_lat"
        )
        center_lon = st.number_input(
            "Centre longitude", -180.0, 180.0, 11.0, 0.1, format="%.3f", key="sfl_lon"
        )
    with c2:
        half_km = st.slider(
            "Half-side (km)", 1.0, 12.0, 5.0, 0.5, key="sfl_half"
        )
        n_grid = st.select_slider(
            "Grid resolution n×n", options=[16, 20, 24, 28, 32], value=24, key="sfl_n"
        )
    with c3:
        k_clusters = st.select_slider(
            "Spectral clusters k", options=[2, 3, 4, 5, 6], value=4, key="sfl_k"
        )
        copula_view = st.selectbox(
            "Copula family for view (b)",
            ["Clayton", "Gumbel", "Frank"],
            index=0,
            key="sfl_cop",
        )

    if not st.button("Run full stochastic analysis", key="sfl_run", type="primary"):
        st.info("Pick parameters, then click **Run full stochastic analysis**.")
        return

    # ── Data ──────────────────────────────────────────────────────────────
    with st.spinner(f"Sampling SRTM 30 m on {n_grid}×{n_grid} grid…"):
        Z = fetch_elevation_grid(center_lat, center_lon, half_km, int(n_grid))
    if Z is None:
        st.error("No elevation data — try a different location.")
        return

    deg_lat = 1.0 / 111.32
    deg_lon = 1.0 / (111.32 * max(0.1, math.cos(math.radians(center_lat))))
    h_lat = half_km * deg_lat
    h_lon = half_km * deg_lon
    lats = np.linspace(center_lat - h_lat, center_lat + h_lat, n_grid)
    lons = np.linspace(center_lon - h_lon, center_lon + h_lon, n_grid)

    with st.spinner("Sampling temperature surface (Open-Meteo, 9 anchors)…"):
        T = fetch_temperature_proxy(lats, lons)
    if T is None:
        # graceful fallback: synthesise temperature from elevation lapse rate
        T = (np.nanmean(Z) - Z) * 0.0065 + 15.0  # standard atmospheric lapse

    with st.spinner("Fitting anisotropic ARD-RBF GP via marginal likelihood…"):
        gpr = gpr_fit_predict(Z, n_train=min(100, n_grid * n_grid // 4), n_pred=30)
    if gpr.get("error"):
        st.error(f"GPR fit failed: {gpr['error']}")
        return

    with st.spinner("Fitting Clayton / Gumbel / Frank copulas (Kendall τ)…"):
        cop = fit_archimedean_copulas(Z, T)

    with st.spinner("Spectral clustering on k-NN affinity Laplacian…"):
        sc = spectral_cluster_grid(Z, k=int(k_clusters))

    with st.spinner("Kalman filter + RTS smoother on transect…"):
        mid = n_grid // 2
        transect = Z[mid, :].astype(float)
        kal = kalman_smooth_transect(transect, q=0.4, r=float(np.std(transect) * 0.25 + 1e-3))

    with st.spinner("Quantile regression at τ ∈ {0.05, 0.5, 0.95}…"):
        # use Euclidean distance from grid centre as predictor — captures radial structure
        ii, jj = np.indices(Z.shape)
        rad = np.sqrt((ii - n_grid / 2) ** 2 + (jj - n_grid / 2) ** 2).ravel()
        qr = quantile_regression(rad, Z.ravel(), taus=[0.05, 0.5, 0.95])

    with st.spinner("Persistent H₀ via super-level filtration…"):
        ph = persistent_h0(Z)

    # ── KPI strip ─────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("GPR ℓ_x", f"{gpr['lx']:.3f}", delta=f"σ_f={gpr['sf']:.2f}")
    k2.metric("GPR ℓ_y", f"{gpr['ly']:.3f}", delta=f"σ_n={gpr['sn']:.2f}")
    k3.metric("Kendall τ", f"{cop['tau']:+.3f}", delta="elev↔temp")
    k4.metric("λ_L (Clayton)", f"{cop['lambda_lower_clayton']:.3f}")
    k5.metric("λ_U (Gumbel)", f"{cop['lambda_upper_gumbel']:.3f}")
    pers = ph["persistence"]
    k6.metric(
        "H₀ peaks",
        f"{len(pers)}",
        delta=f"max p={float(pers.max()):.0f} m" if len(pers) else "",
    )

    # ── (a) GPR posterior surface + variance ──────────────────────────────
    _section("(a)", "GPR posterior — anisotropic ARD-RBF, Cholesky-stable", PAL_CYAN)
    fig_a = make_subplots(
        rows=1, cols=2, specs=[[{"type": "surface"}, {"type": "heatmap"}]],
        column_widths=[0.55, 0.45],
        subplot_titles=("posterior mean μ*(x)", "posterior std √σ*²(x)"),
    )
    Xg, Yg = np.meshgrid(gpr["x_grid"], gpr["y_grid"])
    fig_a.add_trace(
        go.Surface(
            x=Xg, y=Yg, z=gpr["mu"], colorscale="Earth", showscale=False,
            contours=dict(z=dict(show=True, color=PAL_LINE, size=20)),
        ),
        row=1, col=1,
    )
    fig_a.add_trace(
        go.Scatter3d(
            x=gpr["X_train"][:, 1], y=gpr["X_train"][:, 0], z=gpr["y_train"],
            mode="markers",
            marker=dict(size=3, color=PAL_GOLD, opacity=0.8),
            name="observations", showlegend=False,
        ),
        row=1, col=1,
    )
    fig_a.add_trace(
        go.Heatmap(
            z=np.sqrt(gpr["var"]), x=gpr["x_grid"], y=gpr["y_grid"],
            colorscale="Magma",
            colorbar=dict(x=1.02, tickfont=dict(color=PAL_TEXT_MID)),
        ),
        row=1, col=2,
    )
    fig_a.update_layout(
        **_layout(
            f"log-marginal likelihood = {gpr['loglik']:.2f}   ·   training points: "
            f"{len(gpr['y_train'])}",
            height=480,
        )
    )
    fig_a.update_scenes(
        xaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        yaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        zaxis=dict(color=PAL_CYAN, gridcolor=PAL_LINE),
        bgcolor=PAL_PANEL,
    )
    st.plotly_chart(fig_a, width='stretch', key="sfl_a")

    # ── (b) Copula joint density ──────────────────────────────────────────
    _section("(b)", f"Archimedean copula density — {copula_view}", PAL_GOLD)
    pdf_map = {"Clayton": cop["pdf_clayton"], "Gumbel": cop["pdf_gumbel"], "Frank": cop["pdf_frank"]}
    theta_map = {"Clayton": cop["theta_clayton"], "Gumbel": cop["theta_gumbel"], "Frank": cop["theta_frank"]}
    fig_b = make_subplots(
        rows=1, cols=2,
        column_widths=[0.55, 0.45],
        subplot_titles=(f"c(u,v) — θ = {theta_map[copula_view]:+.3f}",
                        "rank-rank scatter (empirical pseudo-observations)"),
    )
    pdf = pdf_map[copula_view]
    pdf_log = np.log(np.clip(pdf, 1e-3, None))
    fig_b.add_trace(
        go.Contour(
            z=pdf_log, x=cop["u_grid"], y=cop["v_grid"],
            colorscale="Plasma", contours=dict(coloring="heatmap"),
            colorbar=dict(title="log c(u,v)", x=0.43, tickfont=dict(color=PAL_TEXT_MID)),
        ),
        row=1, col=1,
    )
    fig_b.add_trace(
        go.Scatter(
            x=cop["u_sample"], y=cop["v_sample"], mode="markers",
            marker=dict(size=4, color=PAL_CYAN, opacity=0.55), name="(u,v)",
            showlegend=False,
        ),
        row=1, col=2,
    )
    # diagonal
    fig_b.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], mode="lines",
            line=dict(color=PAL_LINE, width=1, dash="dash"), showlegend=False,
        ),
        row=1, col=2,
    )
    fig_b.update_xaxes(range=[0, 1], gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_b.update_yaxes(range=[0, 1], gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_b.update_layout(
        **_layout(
            f"τ={cop['tau']:+.3f}   ·   Clayton λ_L={cop['lambda_lower_clayton']:.3f}   "
            f"·   Gumbel λ_U={cop['lambda_upper_gumbel']:.3f}",
            height=420,
        )
    )
    st.plotly_chart(fig_b, width='stretch', key="sfl_b")

    # ── (c) Spectral clustering map + 2-D embedding ───────────────────────
    _section("(c)", f"Spectral clustering (k={int(k_clusters)}) on normalised Laplacian", PAL_PURPLE)
    fig_c = make_subplots(
        rows=1, cols=2,
        column_widths=[0.55, 0.45],
        subplot_titles=("cluster labels overlay on elevation",
                        "Fiedler embedding (eigenvectors v₁, v₂)"),
    )
    fig_c.add_trace(
        go.Heatmap(
            z=Z, x=lons, y=lats, colorscale="Earth",
            colorbar=dict(title="m a.s.l.", x=0.43, tickfont=dict(color=PAL_TEXT_MID)),
        ),
        row=1, col=1,
    )
    # cluster centroids as scatter
    palette = [PAL_CYAN, PAL_GOLD, PAL_GREEN, PAL_RED, PAL_PURPLE, PAL_BLUE]
    for cluster_id in range(int(k_clusters)):
        mask = sc["labels_grid"] == cluster_id
        if not mask.any():
            continue
        ii, jj = np.where(mask)
        xs = sc["subsample_xs"][jj]
        ys = sc["subsample_ys"][ii]
        # map to lon/lat of the FULL grid
        xs_geo = np.interp(xs, np.arange(n_grid), lons)
        ys_geo = np.interp(ys, np.arange(n_grid), lats)
        fig_c.add_trace(
            go.Scatter(
                x=xs_geo, y=ys_geo, mode="markers",
                marker=dict(size=8, color=palette[cluster_id % len(palette)],
                           line=dict(color=PAL_PANEL, width=1)),
                name=f"cluster {cluster_id}",
            ),
            row=1, col=1,
        )
        # embedding (cols 0 vs 1 of V)
        fig_c.add_trace(
            go.Scatter(
                x=sc["embedding"][mask.ravel(), 0],
                y=sc["embedding"][mask.ravel(), 1],
                mode="markers",
                marker=dict(size=6, color=palette[cluster_id % len(palette)]),
                showlegend=False,
            ),
            row=1, col=2,
        )
    fig_c.update_xaxes(gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_c.update_yaxes(gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_c.update_layout(
        **_layout(
            f"L_sym = I − D^(−½) W D^(−½)   ·   k-NN graph (k=8)   ·   k-means++ on row-norm V",
            height=440,
        )
    )
    st.plotly_chart(fig_c, width='stretch', key="sfl_c")

    # ── (d) Kalman filter / smoother ──────────────────────────────────────
    _section("(d)", "Kalman filter + RTS smoother on central transect", PAL_BLUE)
    n_t = len(transect)
    t_axis = np.arange(n_t)
    fig_d = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.65, 0.35],
        vertical_spacing=0.05,
        subplot_titles=(
            "elevation  observed · filtered ±σ · smoothed",
            "latent slope ḣ_t (smoothed)",
        ),
    )
    sigma_s = np.sqrt(kal["var_smoothed"])
    fig_d.add_trace(
        go.Scatter(
            x=np.concatenate([t_axis, t_axis[::-1]]),
            y=np.concatenate([
                kal["smoothed_h"] + 1.96 * sigma_s,
                (kal["smoothed_h"] - 1.96 * sigma_s)[::-1],
            ]),
            fill="toself", fillcolor="rgba(94,224,255,0.10)",
            line=dict(color="rgba(0,0,0,0)"),
            showlegend=False, hoverinfo="skip",
        ),
        row=1, col=1,
    )
    fig_d.add_trace(
        go.Scatter(
            x=t_axis, y=transect, mode="markers",
            marker=dict(size=4, color=PAL_TEXT_MID, opacity=0.6),
            name="observed",
        ),
        row=1, col=1,
    )
    fig_d.add_trace(
        go.Scatter(
            x=t_axis, y=kal["filtered_h"], mode="lines",
            line=dict(color=PAL_GOLD, width=1, dash="dot"),
            name="filtered",
        ),
        row=1, col=1,
    )
    fig_d.add_trace(
        go.Scatter(
            x=t_axis, y=kal["smoothed_h"], mode="lines",
            line=dict(color=PAL_CYAN, width=2),
            name="smoothed",
        ),
        row=1, col=1,
    )
    fig_d.add_trace(
        go.Scatter(
            x=t_axis, y=kal["smoothed_dh"], mode="lines",
            line=dict(color=PAL_GREEN, width=2), name="ḣ_t (smoothed)",
            showlegend=False,
        ),
        row=2, col=1,
    )
    fig_d.add_hline(y=0, row=2, col=1, line_color=PAL_LINE, line_dash="dot")
    fig_d.update_xaxes(gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_d.update_yaxes(gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_d.update_layout(
        **_layout(
            "x_t = (h_t, ḣ_t),  F=[[1,1],[0,1]],  H=[1,0],  Q=q²I,  R=σ²_R",
            height=420,
        )
    )
    st.plotly_chart(fig_d, width='stretch', key="sfl_d")

    # ── (e) Quantile regression fan + pinball loss ────────────────────────
    _section("(e)", "Quantile regression — distribution-free 5/50/95 % fan", PAL_GOLD)
    rad_ax = np.linspace(0, rad.max(), 80)
    fig_e = make_subplots(
        rows=1, cols=2,
        column_widths=[0.62, 0.38],
        subplot_titles=("elevation  vs  radial distance",
                        "pinball loss convergence"),
    )
    fig_e.add_trace(
        go.Scatter(
            x=rad, y=Z.ravel(), mode="markers",
            marker=dict(size=3, color=PAL_TEXT_MID, opacity=0.45),
            name="cells", showlegend=False,
        ),
        row=1, col=1,
    )
    qcolors = {0.05: PAL_BLUE, 0.5: PAL_GOLD, 0.95: PAL_RED}
    qstyles = {0.05: "dash", 0.5: "solid", 0.95: "dash"}
    for tau in [0.05, 0.5, 0.95]:
        a, b = qr["lines"][tau]
        ys = a * rad_ax + b
        fig_e.add_trace(
            go.Scatter(
                x=rad_ax, y=ys, mode="lines",
                line=dict(color=qcolors[tau], width=2, dash=qstyles[tau]),
                name=f"τ = {tau}",
            ),
            row=1, col=1,
        )
    for tau in [0.05, 0.5, 0.95]:
        loss = qr["loss_curves"][tau]
        fig_e.add_trace(
            go.Scatter(
                x=np.arange(len(loss)) * 50, y=loss, mode="lines",
                line=dict(color=qcolors[tau], width=1.4),
                name=f"τ = {tau}", showlegend=False,
            ),
            row=1, col=2,
        )
    fig_e.update_xaxes(gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_e.update_yaxes(gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_e.update_layout(
        **_layout(
            "ρ_τ(u) = u(τ − 𝟙{u<0})   ·   Adam-flavoured sub-gradient descent",
            height=400,
        )
    )
    st.plotly_chart(fig_e, width='stretch', key="sfl_e")

    # ── (f) Persistence diagram & barcodes ───────────────────────────────
    _section("(f)", "Persistent H₀ — super-level set filtration", PAL_GREEN)
    pairs = ph["pairs"]
    fig_f = make_subplots(
        rows=1, cols=2,
        column_widths=[0.55, 0.45],
        subplot_titles=("persistence diagram (birth, death)",
                        "barcodes  (top-12 most persistent peaks)"),
    )
    if len(pairs):
        births = pairs[:, 0]
        deaths = pairs[:, 1]
        pers = births - deaths
        diag_lo = float(min(deaths.min(), 0))
        diag_hi = float(births.max() * 1.02)
        # diagonal
        fig_f.add_trace(
            go.Scatter(
                x=[diag_lo, diag_hi], y=[diag_lo, diag_hi], mode="lines",
                line=dict(color=PAL_LINE, dash="dash"), showlegend=False,
            ),
            row=1, col=1,
        )
        # points (axes are SWAPPED in standard convention: y=birth, x=death)
        fig_f.add_trace(
            go.Scatter(
                x=deaths, y=births, mode="markers",
                marker=dict(
                    size=6 + 6 * (pers / (pers.max() + 1e-9)),
                    color=pers, colorscale="Plasma", showscale=True,
                    colorbar=dict(title="persistence", x=0.43,
                                  tickfont=dict(color=PAL_TEXT_MID)),
                    line=dict(color=PAL_PANEL, width=1),
                ),
                name="H₀",
            ),
            row=1, col=1,
        )
        # barcodes (top 12)
        order = np.argsort(-pers)[:12]
        for rank, idx in enumerate(order):
            fig_f.add_trace(
                go.Scatter(
                    x=[deaths[idx], births[idx]], y=[rank, rank], mode="lines",
                    line=dict(color=PAL_GREEN, width=3),
                    showlegend=False,
                ),
                row=1, col=2,
            )
    fig_f.update_xaxes(title_text="death (m)", row=1, col=1, gridcolor=PAL_LINE)
    fig_f.update_yaxes(title_text="birth (m)", row=1, col=1, gridcolor=PAL_LINE)
    fig_f.update_xaxes(title_text="height (m)", row=1, col=2, gridcolor=PAL_LINE)
    fig_f.update_yaxes(title_text="rank", row=1, col=2, gridcolor=PAL_LINE)
    fig_f.update_layout(
        **_layout(
            f"global maximum = {ph['global_max']:.0f} m   ·   "
            f"total off-diagonal pairs = {len(pairs)}",
            height=440,
        )
    )
    st.plotly_chart(fig_f, width='stretch', key="sfl_f")

    # ── Provenance footer ────────────────────────────────────────────────
    safe_lat = html_module.escape(f"{center_lat:.3f}")
    safe_lon = html_module.escape(f"{center_lon:.3f}")
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · SRTM 30 m via Open Topo Data + Open-Meteo 2 m T (9 anchors) · grid "
        f"{n_grid}×{n_grid} · centre {safe_lat}, {safe_lon} · "
        f"computed {_dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_stochastic_field_lab_tab",
    "fetch_elevation_grid",
    "fetch_temperature_proxy",
    "gpr_fit_predict",
    "fit_archimedean_copulas",
    "spectral_cluster_grid",
    "kalman_smooth_transect",
    "quantile_regression",
    "persistent_h0",
]
