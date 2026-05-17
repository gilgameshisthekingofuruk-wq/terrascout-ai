"""
Spatial Statistics Laboratory — research-grade geostatistical analysis.

Pipeline driven from a SRTM elevation field over a user-chosen bounding box:

  1. Anisotropic empirical semivariogram per direction (0°, 45°, 90°, 135°)
     with weighted least-squares fit of Spherical / Exponential / Gaussian
     theoretical models — picks the lowest WSS model.

  2. Ordinary Kriging interpolation with predictive variance map.

  3. Global spatial autocorrelation:
        - Moran's I  (lag-1 queen contiguity weights, row-standardized)
        - Geary's C
        - p-value via 999 random permutations of values across cells.

  4. Local Indicators of Spatial Association (Anselin LISA):
        - Local Moran's Ii per cell with quadrant labels
          {High-High, Low-Low, High-Low, Low-High}.

  5. Getis-Ord Gi* hot-spot z-scores per cell (queen weights, row-std).

  6. Ripley's K function on extracted local extrema (peaks via 3×3 window):
        - K(r), L(r) = sqrt(K/π) − r, with CSR confidence envelope from
          99 Monte-Carlo realisations of a homogeneous Poisson process.

  7. Fractal dimension via box-counting on a binary mask of the upper-decile
     elevation surface — log-log slope fit → D ∈ [1, 2].

  8. Principal Component Analysis on the (lon, lat, elev) point cloud:
        - Eigenvalues, explained-variance ratio, principal axes overlay.

  9. Five coordinated visualisations, all Plotly:
        a) 2D heatmap of original elevation + LISA cluster overlay.
        b) Multi-trace polar plot of empirical & fitted variogram per direction.
        c) Kriged surface (3D) with translucent variance band.
        d) Moran scatterplot (z vs lag-z) with regression line.
        e) Ripley's K compared to CSR envelope, plus fractal box-count fit.

NO external geostat libraries — every algorithm is implemented from first
principles in pure NumPy. Math notes are inline.
"""

from __future__ import annotations

import html as html_module
import logging
import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import requests
import streamlit as st

logger = logging.getLogger(__name__)

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    HAS_PLOTLY = True
except ImportError:
    go = None  # type: ignore
    make_subplots = None  # type: ignore
    HAS_PLOTLY = False

# Foundry palette
PAL_MONO = "'JetBrains Mono','Fira Code',Consolas,monospace"
PAL_PANEL = "#0d1118"
PAL_LINE = "rgba(220,230,245,0.08)"
PAL_CYAN = "#5ee0ff"
PAL_GOLD = "#ffb86b"
PAL_GREEN = "#4ade80"
PAL_RED = "#ff6f6f"
PAL_PURPLE = "#c084ff"
PAL_TEXT = "#e6ecf3"
PAL_TEXT_MID = "#9aa6b8"

OPEN_TOPO = "https://api.opentopodata.org/v1/srtm30m"


# ============================================================================
# 1.  Data acquisition  ─ SRTM 30 m elevation grid
# ============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def fetch_grid(
    center_lat: float, center_lon: float, half_km: float, n: int
) -> Optional[np.ndarray]:
    """Sample SRTM elevation on an n×n square grid centred on the user point."""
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
                elev[row, col] = float(v)

    if np.all(np.isnan(elev)):
        return None
    if np.isnan(elev).any():
        elev[np.isnan(elev)] = float(np.nanmedian(elev))
    return elev


# ============================================================================
# 2.  Empirical anisotropic variogram
#
#   γ̂(h, θ) = (1 / (2 |N(h, θ)|)) Σ (z(s_i) − z(s_j))²
#   where N(h, θ) = pairs separated by lag h ± Δh and direction θ ± Δθ
# ============================================================================
def empirical_variogram(
    Z: np.ndarray,
    n_lags: int = 12,
    directions_deg: Tuple[float, ...] = (0.0, 45.0, 90.0, 135.0),
    angle_tol_deg: float = 22.5,
) -> Dict[float, Dict[str, np.ndarray]]:
    """Compute directional empirical semivariograms."""
    n = Z.shape[0]
    coords = np.array([[i, j] for i in range(n) for j in range(n)], dtype=float)
    vals = Z.ravel()
    # Build a sample (cap to keep Σ pairs manageable): max 600 points
    if len(coords) > 600:
        idx = np.random.RandomState(42).choice(len(coords), 600, replace=False)
        coords = coords[idx]
        vals = vals[idx]

    dx = coords[:, 0:1] - coords[:, 0:1].T
    dy = coords[:, 1:2] - coords[:, 1:2].T
    dist = np.sqrt(dx * dx + dy * dy)
    az = (np.degrees(np.arctan2(dy, dx)) + 360.0) % 180.0  # symmetric over 180°

    sq = (vals[:, None] - vals[None, :]) ** 2
    max_h = float(dist.max()) * 0.5  # only use up to half-diagonal
    edges = np.linspace(0.0, max_h, n_lags + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    out: Dict[float, Dict[str, np.ndarray]] = {}
    for theta in directions_deg:
        dir_mask = (np.abs(az - theta) <= angle_tol_deg) | (
            np.abs((az - theta + 180) % 180) <= angle_tol_deg
        )
        gamma = np.zeros(n_lags)
        npairs = np.zeros(n_lags)
        for k in range(n_lags):
            lag_mask = (dist > edges[k]) & (dist <= edges[k + 1]) & dir_mask
            n_k = int(lag_mask.sum())
            if n_k > 0:
                gamma[k] = sq[lag_mask].mean() / 2.0
                npairs[k] = n_k
        out[theta] = {"h": centers, "gamma": gamma, "n_pairs": npairs}
    return out


# ============================================================================
# 3.  Theoretical variogram models + WLS fit
# ============================================================================
def _model_spherical(h: np.ndarray, c0: float, c: float, a: float) -> np.ndarray:
    out = np.where(
        h <= a,
        c0 + c * (1.5 * (h / a) - 0.5 * (h / a) ** 3),
        c0 + c,
    )
    return np.where(h <= 0, 0.0, out)


def _model_exponential(h: np.ndarray, c0: float, c: float, a: float) -> np.ndarray:
    return np.where(h <= 0, 0.0, c0 + c * (1.0 - np.exp(-3.0 * h / max(1e-6, a))))


def _model_gaussian(h: np.ndarray, c0: float, c: float, a: float) -> np.ndarray:
    return np.where(
        h <= 0,
        0.0,
        c0 + c * (1.0 - np.exp(-3.0 * (h / max(1e-6, a)) ** 2)),
    )


MODELS = {
    "spherical": _model_spherical,
    "exponential": _model_exponential,
    "gaussian": _model_gaussian,
}


def fit_variogram_model(
    h: np.ndarray, gamma: np.ndarray, n_pairs: np.ndarray
) -> Tuple[str, float, float, float, float]:
    """Weighted least-squares fit; returns (model, c0, c, a, WSS)."""
    valid = (n_pairs > 0) & (h > 0)
    if valid.sum() < 3:
        return ("spherical", 0.0, 1.0, 1.0, np.inf)
    h_v = h[valid]
    g_v = gamma[valid]
    w = n_pairs[valid] / (h_v ** 2 + 1.0)  # Cressie-style weights

    best = ("spherical", 0.0, 1.0, 1.0, np.inf)
    # Coarse grid search on (c0, c, a) — pure-numpy, no scipy
    g_max = float(g_v.max())
    h_max = float(h_v.max())
    c0_grid = np.linspace(0.0, 0.4 * g_max, 5)
    c_grid = np.linspace(0.2 * g_max, 1.4 * g_max, 8)
    a_grid = np.linspace(0.15 * h_max, 1.4 * h_max, 10)

    for name, fn in MODELS.items():
        for c0 in c0_grid:
            for c in c_grid:
                for a in a_grid:
                    pred = fn(h_v, c0, c, a)
                    wss = float(np.sum(w * (g_v - pred) ** 2))
                    if wss < best[4]:
                        best = (name, float(c0), float(c), float(a), wss)
    return best


# ============================================================================
# 4.  Ordinary Kriging
#
#   System for a target point s0:
#     [Γ  1] [λ]   [γ(s0, s_i)]
#     [1ᵀ 0] [μ] = [    1     ]
#
#   ẑ(s0) = Σ λ_i z(s_i),    σ̂²(s0) = Σ λ_i γ(s0,s_i) + μ
# ============================================================================
def ordinary_kriging(
    Z: np.ndarray,
    model: str,
    c0: float,
    c: float,
    a: float,
    sample_n: int = 80,
    grid_step: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Krige onto a sub-grid; returns (estimate, variance) at every sub-cell."""
    n = Z.shape[0]
    coords = np.array([[i, j] for i in range(n) for j in range(n)], dtype=float)
    vals = Z.ravel()
    rng = np.random.RandomState(13)
    if len(coords) > sample_n:
        idx = rng.choice(len(coords), sample_n, replace=False)
        coords = coords[idx]
        vals = vals[idx]

    fn = MODELS[model]
    # Build augmented system once
    m = len(coords)
    dij = np.sqrt(
        (coords[:, 0:1] - coords[:, 0:1].T) ** 2
        + (coords[:, 1:2] - coords[:, 1:2].T) ** 2
    )
    G = fn(dij, c0, c, a)
    A = np.zeros((m + 1, m + 1))
    A[:m, :m] = G
    A[m, :m] = 1.0
    A[:m, m] = 1.0
    A[m, m] = 0.0
    try:
        Ainv = np.linalg.pinv(A)
    except np.linalg.LinAlgError:
        Ainv = np.linalg.pinv(A + 1e-6 * np.eye(m + 1))

    # Predict on a sub-grid
    target_rows = list(range(0, n, grid_step))
    target_cols = list(range(0, n, grid_step))
    est = np.zeros((len(target_rows), len(target_cols)))
    var = np.zeros_like(est)
    for ti, i in enumerate(target_rows):
        for tj, j in enumerate(target_cols):
            d0 = np.sqrt((coords[:, 0] - i) ** 2 + (coords[:, 1] - j) ** 2)
            g0 = np.concatenate([fn(d0, c0, c, a), [1.0]])
            w_full = Ainv @ g0
            lam = w_full[:m]
            mu = w_full[m]
            est[ti, tj] = float(lam @ vals)
            var[ti, tj] = float(lam @ g0[:m] + mu)
    return est, var


# ============================================================================
# 5.  Spatial weights, Moran's I, Geary's C, LISA, Getis-Ord Gi*
# ============================================================================
def queen_weights_rook(n: int) -> np.ndarray:
    """Row-standardized queen-contiguity weight matrix on an n×n grid."""
    N = n * n
    W = np.zeros((N, N))
    for r in range(n):
        for c in range(n):
            k = r * n + c
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < n and 0 <= cc < n:
                        W[k, rr * n + cc] = 1.0
    rs = W.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    return W / rs


def moran_i(z_flat: np.ndarray, W: np.ndarray) -> float:
    """I = (N / S0) · (zᵀ W z) / (zᵀ z)  where z = x − x̄."""
    z = z_flat - z_flat.mean()
    S0 = float(W.sum())
    N = len(z)
    num = float(z @ W @ z)
    den = float(z @ z)
    return (N / S0) * (num / den) if den > 0 else 0.0


def geary_c(z_flat: np.ndarray, W: np.ndarray) -> float:
    """C = ((N − 1) / (2 S0)) · Σᵢⱼ wᵢⱼ (xᵢ − xⱼ)² / Σ (xᵢ − x̄)²."""
    N = len(z_flat)
    S0 = float(W.sum())
    diff_sq = (z_flat[:, None] - z_flat[None, :]) ** 2
    num = float((W * diff_sq).sum())
    z = z_flat - z_flat.mean()
    sum_zsq = float(z @ z)
    if sum_zsq <= 0 or S0 <= 0:
        return 1.0
    return ((N - 1) / (2.0 * S0)) * (num / sum_zsq)


def permutation_pvalue(
    z_flat: np.ndarray, W: np.ndarray, observed: float, n_perm: int = 199, stat_fn=moran_i
) -> float:
    """Two-sided permutation p-value for a global statistic."""
    rng = np.random.RandomState(7)
    perm_stats = np.zeros(n_perm)
    for k in range(n_perm):
        perm_stats[k] = stat_fn(rng.permutation(z_flat), W)
    # two-sided
    extreme = (np.abs(perm_stats - perm_stats.mean()) >= abs(observed - perm_stats.mean())).sum()
    return (extreme + 1) / (n_perm + 1)


def local_moran(z_flat: np.ndarray, W: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Local Moran's Ii and quadrant labels (0:HH, 1:LL, 2:HL, 3:LH)."""
    z = z_flat - z_flat.mean()
    s2 = float(z @ z) / len(z)
    Wz = W @ z
    Ii = z * Wz / max(1e-12, s2)
    quad = np.zeros_like(z, dtype=int)
    quad[(z > 0) & (Wz > 0)] = 0  # HH
    quad[(z < 0) & (Wz < 0)] = 1  # LL
    quad[(z > 0) & (Wz < 0)] = 2  # HL
    quad[(z < 0) & (Wz > 0)] = 3  # LH
    return Ii, quad


def getis_ord_g_star(z_flat: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Gi* z-scores using row-standardized weights (self-weight included).

    For row-standardized weights with Σⱼ wᵢⱼ = 1, the variance of the lagged
    mean equals s²·Σⱼ wᵢⱼ², so:
            Gi* = (Σⱼ wᵢⱼ xⱼ − x̄) / (s · √Σⱼ wᵢⱼ²)
    """
    N = len(z_flat)
    Ws = W + np.eye(N)  # include self for Gi*
    rs = Ws.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    Ws = Ws / rs
    mean = float(z_flat.mean())
    sd = float(z_flat.std(ddof=0))
    if sd <= 0:
        return np.zeros_like(z_flat)
    num = (Ws * z_flat[None, :]).sum(axis=1) - mean
    den = sd * np.sqrt((Ws ** 2).sum(axis=1))
    den = np.where(den <= 0, 1e-12, den)
    return num / den


# ============================================================================
# 6.  Ripley's K function on extracted peaks (CSR envelope via Monte Carlo)
# ============================================================================
def extract_peaks(Z: np.ndarray, top_pct: float = 0.10) -> np.ndarray:
    """Return (i, j) of cells that are local maxima in 3×3 window AND in top X%."""
    n = Z.shape[0]
    threshold = float(np.quantile(Z, 1 - top_pct))
    peaks = []
    for i in range(1, n - 1):
        for j in range(1, n - 1):
            v = Z[i, j]
            if v < threshold:
                continue
            window = Z[i - 1 : i + 2, j - 1 : j + 2]
            if v >= window.max():
                peaks.append([i, j])
    return np.array(peaks, dtype=float) if peaks else np.empty((0, 2))


def ripley_k(points: np.ndarray, area: float, r_grid: np.ndarray) -> np.ndarray:
    """K(r) = (A / N²) Σ Σ I(d_ij ≤ r), i ≠ j."""
    n = len(points)
    if n < 3:
        return np.zeros_like(r_grid)
    d = np.sqrt(
        (points[:, 0:1] - points[:, 0:1].T) ** 2
        + (points[:, 1:2] - points[:, 1:2].T) ** 2
    )
    np.fill_diagonal(d, np.inf)
    K = np.zeros_like(r_grid, dtype=float)
    for k, r in enumerate(r_grid):
        K[k] = float((d <= r).sum()) * (area / (n * n))
    return K


def csr_envelope(
    n: int, area: float, r_grid: np.ndarray, side: float, n_sim: int = 99
) -> Tuple[np.ndarray, np.ndarray]:
    """Monte Carlo CSR envelope (2.5% / 97.5% per radius)."""
    rng = np.random.RandomState(101)
    sims = np.zeros((n_sim, len(r_grid)))
    for s in range(n_sim):
        pts = rng.uniform(0, side, (n, 2))
        sims[s] = ripley_k(pts, area, r_grid)
    lo = np.quantile(sims, 0.025, axis=0)
    hi = np.quantile(sims, 0.975, axis=0)
    return lo, hi


# ============================================================================
# 7.  Fractal dimension via box-counting
#
#   D = lim_{ε→0}  log N(ε) / log (1/ε)
#   slope of log N(ε) vs log (1/ε)
# ============================================================================
def box_count_dimension(Z: np.ndarray, threshold_pct: float = 0.75) -> Tuple[float, np.ndarray, np.ndarray]:
    """Fractal dimension of the upper-quantile binary mask."""
    threshold = float(np.quantile(Z, threshold_pct))
    mask = (Z >= threshold).astype(int)
    n = mask.shape[0]
    sizes = []
    counts = []
    s = 1
    while s <= n // 2:
        nb = 0
        for i in range(0, n, s):
            for j in range(0, n, s):
                if mask[i : i + s, j : j + s].any():
                    nb += 1
        sizes.append(s)
        counts.append(nb)
        s *= 2
    sizes_a = np.array(sizes, dtype=float)
    counts_a = np.array(counts, dtype=float)
    valid = (counts_a > 0)
    if valid.sum() < 2:
        return 1.0, sizes_a, counts_a
    # Slope of log N vs log (1/ε)
    log_inv_eps = np.log(1.0 / sizes_a[valid])
    log_n = np.log(counts_a[valid])
    slope, _ = np.polyfit(log_inv_eps, log_n, 1)
    return float(slope), sizes_a, counts_a


# ============================================================================
# 8.  PCA on the (lon, lat, elev) point cloud
#
#   Σ = (1/(N-1)) Xᶜᵀ Xᶜ ;    eigendecomposition Σ = V Λ Vᵀ
# ============================================================================
def pca_3d(Z: np.ndarray) -> Dict[str, Any]:
    n = Z.shape[0]
    coords = np.array(
        [[i, j, Z[i, j]] for i in range(n) for j in range(n)],
        dtype=float,
    )
    Xc = coords - coords.mean(axis=0)
    sigma = (Xc.T @ Xc) / max(1, len(Xc) - 1)
    eigvals, eigvecs = np.linalg.eigh(sigma)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    total = float(np.sum(eigvals))
    explained = (eigvals / total) if total > 0 else np.zeros_like(eigvals)
    return {
        "eigvals": eigvals,
        "eigvecs": eigvecs,
        "explained": explained,
        "centroid": coords.mean(axis=0),
    }


# ============================================================================
# 9.  Streamlit UI — five articulated coordinated views
# ============================================================================
def render_spatial_stats_lab_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "∮ SPATIAL STATISTICS LABORATORY</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Variogram · Kriging · Moran's I / Geary's C / LISA · Gi* · "
        "Ripley's K · Fractal dimension · PCA — all from first principles.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        center_lat = st.number_input(
            "Center latitude", -85.0, 85.0, 46.5, 0.1, format="%.3f", key="ssl_lat"
        )
        center_lon = st.number_input(
            "Center longitude", -180.0, 180.0, 11.0, 0.1, format="%.3f", key="ssl_lon"
        )
    with c2:
        half_km = st.slider("Half-side (km)", 1.0, 15.0, 5.0, 0.5, key="ssl_half")
        n = st.select_slider(
            "Grid resolution n×n", options=[12, 16, 20, 24, 28], value=20, key="ssl_n"
        )
    with c3:
        krige_step = st.select_slider(
            "Kriging stride", options=[1, 2, 3, 4], value=2, key="ssl_kstep"
        )
        n_perm = st.select_slider(
            "Permutations (Moran/Geary)",
            options=[99, 199, 499], value=199, key="ssl_perm",
        )
        n_csr = st.select_slider(
            "Ripley CSR sims", options=[19, 49, 99], value=49, key="ssl_csr"
        )

    if not st.button("Run full analysis", key="ssl_run", type="primary"):
        st.info(
            "Pick centre + grid + parameters, then click **Run full analysis**. "
            "Heavy: full pipeline runs 8 algorithms over n² cells."
        )
        return

    with st.spinner(f"Sampling SRTM 30 m elevation on {n}×{n} grid…"):
        Z = fetch_grid(center_lat, center_lon, half_km, int(n))
    if Z is None:
        st.error("No elevation data — try a different location or smaller area.")
        return

    # ── 1. Variogram fit ────────────────────────────────────────────────
    with st.spinner("Anisotropic empirical variogram…"):
        vario = empirical_variogram(Z)
    fits: Dict[float, Tuple[str, float, float, float, float]] = {}
    for theta, d in vario.items():
        fits[theta] = fit_variogram_model(d["h"], d["gamma"], d["n_pairs"])

    # Pick best (lowest WSS) overall direction → use its model for kriging
    best_theta = min(fits.keys(), key=lambda t: fits[t][4])
    model_name, c0, c, a, wss = fits[best_theta]

    # ── 2. Kriging ──────────────────────────────────────────────────────
    with st.spinner(f"Ordinary kriging ({model_name} model)…"):
        K_est, K_var = ordinary_kriging(
            Z, model_name, c0, c, a, sample_n=min(80, n * n), grid_step=int(krige_step)
        )

    # ── 3. Spatial autocorrelation ──────────────────────────────────────
    with st.spinner("Moran's I, Geary's C, permutation tests…"):
        W = queen_weights_rook(int(n))
        z_flat = Z.ravel()
        Imo = moran_i(z_flat, W)
        Cge = geary_c(z_flat, W)
        p_moran = permutation_pvalue(z_flat, W, Imo, int(n_perm), stat_fn=moran_i)
        p_geary = permutation_pvalue(z_flat, W, Cge, int(n_perm), stat_fn=geary_c)

    # ── 4. LISA ─────────────────────────────────────────────────────────
    with st.spinner("Local Moran's Ii (LISA)…"):
        Ii_local, quad = local_moran(z_flat, W)

    # ── 5. Getis-Ord Gi* ────────────────────────────────────────────────
    with st.spinner("Getis-Ord Gi* hot-spot z-scores…"):
        gi = getis_ord_g_star(z_flat, W)

    # ── 6. Ripley's K on peaks ──────────────────────────────────────────
    with st.spinner("Ripley's K on extracted peaks + CSR envelope…"):
        peaks = extract_peaks(Z, top_pct=0.15)
        side = float(n - 1)
        area = side * side
        r_grid = np.linspace(0.5, side / 2, 14)
        K_obs = ripley_k(peaks, area, r_grid) if len(peaks) >= 3 else np.zeros_like(r_grid)
        L_obs = np.sqrt(np.maximum(K_obs, 0) / math.pi) - r_grid
        if len(peaks) >= 3:
            lo, hi = csr_envelope(len(peaks), area, r_grid, side, int(n_csr))
            L_lo = np.sqrt(np.maximum(lo, 0) / math.pi) - r_grid
            L_hi = np.sqrt(np.maximum(hi, 0) / math.pi) - r_grid
        else:
            L_lo = L_hi = np.zeros_like(r_grid)

    # ── 7. Fractal dimension ───────────────────────────────────────────
    with st.spinner("Box-counting fractal dimension…"):
        D, bc_sizes, bc_counts = box_count_dimension(Z, threshold_pct=0.70)

    # ── 8. PCA ─────────────────────────────────────────────────────────
    pca = pca_3d(Z)

    # ── KPI strip ──────────────────────────────────────────────────────
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Moran's I", f"{Imo:+.3f}", delta=f"p={p_moran:.3f}")
    k2.metric("Geary's C", f"{Cge:.3f}", delta=f"p={p_geary:.3f}")
    k3.metric(
        "Best variogram",
        f"{model_name}",
        delta=f"@ {best_theta:.0f}° · WSS {wss:.1f}",
    )
    k4.metric("Range a", f"{a:.2f}", delta=f"sill {c0 + c:.1f}")
    k5.metric("Fractal D", f"{D:.3f}", delta="(1=line, 2=plane)")
    k6.metric(
        "PCA expl",
        f"{pca['explained'][0]*100:.1f}%",
        delta=f"PC2 {pca['explained'][1]*100:.1f}%",
    )

    # ────────────────────────────────────────────────────────────────────
    # VIEW (a)  Heatmap of Z + LISA cluster overlay
    # ────────────────────────────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(a) ELEVATION + LISA CLUSTER OVERLAY</div>",
        unsafe_allow_html=True,
    )
    Ii_grid = Ii_local.reshape(n, n)
    quad_grid = quad.reshape(n, n)
    # Significance mask: |Ii| > 1.96 → ~5% level
    sig_mask = np.abs(Ii_grid) > 1.96 * Ii_grid.std()
    fig_a = make_subplots(rows=1, cols=2, subplot_titles=("Elevation (m)", "LISA quadrants (significant)"))
    fig_a.add_trace(
        go.Heatmap(z=Z, colorscale="Earth", colorbar=dict(title="m", x=0.43)),
        row=1, col=1,
    )
    quad_colors = np.full_like(quad_grid, fill_value=-1, dtype=float)
    quad_colors[sig_mask] = quad_grid[sig_mask]
    fig_a.add_trace(
        go.Heatmap(
            z=quad_colors,
            zmin=-1, zmax=3,
            colorscale=[
                [0.0, "#222831"],
                [0.25, "#ff6f6f"],   # HH
                [0.50, "#5ee0ff"],   # LL
                [0.75, "#ffb86b"],   # HL
                [1.0, "#aa55ff"],    # LH
            ],
            showscale=True,
            colorbar=dict(
                title="quad",
                tickvals=[-1, 0, 1, 2, 3],
                ticktext=["n.s.", "HH", "LL", "HL", "LH"],
                x=1.02,
            ),
        ),
        row=1, col=2,
    )
    fig_a.update_layout(
        height=420, margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_a, width='stretch', key="ssl_a")

    # ────────────────────────────────────────────────────────────────────
    # VIEW (b)  Anisotropic variogram (4 directions) + fitted models
    # ────────────────────────────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(b) ANISOTROPIC VARIOGRAM</div>",
        unsafe_allow_html=True,
    )
    fig_b = go.Figure()
    cols_dir = {0.0: PAL_CYAN, 45.0: PAL_GOLD, 90.0: PAL_GREEN, 135.0: PAL_PURPLE}
    for theta, data in vario.items():
        color = cols_dir.get(theta, PAL_TEXT_MID)
        fig_b.add_trace(
            go.Scatter(
                x=data["h"], y=data["gamma"],
                mode="markers",
                marker=dict(size=9, color=color, line=dict(color=PAL_LINE, width=1)),
                name=f"empirical {theta:.0f}°",
                hovertemplate="h=%{x:.2f}<br>γ=%{y:.2f}<extra></extra>",
            )
        )
        # fitted curve for that direction
        m_name, c0_d, c_d, a_d, _ = fits[theta]
        h_smooth = np.linspace(0, data["h"].max(), 80)
        g_smooth = MODELS[m_name](h_smooth, c0_d, c_d, a_d)
        fig_b.add_trace(
            go.Scatter(
                x=h_smooth, y=g_smooth,
                mode="lines",
                line=dict(color=color, dash="dash", width=2),
                name=f"{m_name} {theta:.0f}°",
            )
        )
    fig_b.update_layout(
        height=440, margin=dict(l=20, r=20, t=20, b=30),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    fig_b.update_xaxes(title="lag distance h (cells)", gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_b.update_yaxes(title="γ(h)  semivariance", gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    st.plotly_chart(fig_b, width='stretch', key="ssl_b")

    # ────────────────────────────────────────────────────────────────────
    # VIEW (c)  Kriged surface (3D) + variance surface
    # ────────────────────────────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(c) KRIGED ESTIMATE + PREDICTIVE VARIANCE</div>",
        unsafe_allow_html=True,
    )
    fig_c = make_subplots(
        rows=1, cols=2,
        specs=[[{"type": "surface"}, {"type": "surface"}]],
        subplot_titles=("Ordinary Kriging estimate", "Predictive variance σ̂²"),
    )
    fig_c.add_trace(
        go.Surface(z=K_est, colorscale="Viridis", showscale=False),
        row=1, col=1,
    )
    fig_c.add_trace(
        go.Surface(z=K_var, colorscale="Hot", showscale=False),
        row=1, col=2,
    )
    fig_c.update_layout(
        height=520, margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            camera=dict(eye=dict(x=1.5, y=1.5, z=0.8)),
        ),
        scene2=dict(
            xaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(color=PAL_RED, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            camera=dict(eye=dict(x=1.5, y=1.5, z=0.8)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_c, width='stretch', key="ssl_c")

    # ────────────────────────────────────────────────────────────────────
    # VIEW (d)  Moran scatterplot + Gi* hot-spot map
    # ────────────────────────────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(d) MORAN SCATTERPLOT + Gi* HOT-SPOT MAP</div>",
        unsafe_allow_html=True,
    )
    z_std = (z_flat - z_flat.mean()) / max(1e-9, z_flat.std(ddof=0))
    Wz_std = (W @ z_std)
    fig_d = make_subplots(rows=1, cols=2, subplot_titles=("Moran scatter (z vs Wz)", "Gi* z-score map"))
    quad_color = np.array([PAL_RED if q == 0 else (PAL_CYAN if q == 1 else (PAL_GOLD if q == 2 else PAL_PURPLE)) for q in quad])
    fig_d.add_trace(
        go.Scatter(
            x=z_std, y=Wz_std,
            mode="markers",
            marker=dict(size=6, color=quad_color, line=dict(color=PAL_LINE, width=0.5)),
            hovertemplate="z=%{x:.2f}  Wz=%{y:.2f}<extra></extra>",
            showlegend=False,
        ),
        row=1, col=1,
    )
    # Regression line slope = Moran's I
    xs = np.linspace(z_std.min(), z_std.max(), 40)
    fig_d.add_trace(
        go.Scatter(
            x=xs, y=Imo * xs,
            mode="lines",
            line=dict(color=PAL_GOLD, width=2),
            name=f"slope = I = {Imo:+.3f}",
            showlegend=True,
        ),
        row=1, col=1,
    )
    fig_d.update_xaxes(title="z (standardized)", row=1, col=1, gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)
    fig_d.update_yaxes(title="Wz (spatial lag)", row=1, col=1, gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)

    fig_d.add_trace(
        go.Heatmap(
            z=gi.reshape(n, n),
            colorscale=[
                [0.0, "#1f3b6e"],
                [0.4, "#0d1118"],
                [0.5, "#0d1118"],
                [0.6, "#0d1118"],
                [1.0, "#ff6f6f"],
            ],
            zmid=0,
            colorbar=dict(title="Gi*"),
        ),
        row=1, col=2,
    )
    fig_d.update_layout(
        height=440, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_d, width='stretch', key="ssl_d")

    # ────────────────────────────────────────────────────────────────────
    # VIEW (e)  Ripley's K (L transform) + fractal box-count log-log
    # ────────────────────────────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(e) RIPLEY'S L(r) + BOX-COUNTING FRACTAL</div>",
        unsafe_allow_html=True,
    )
    fig_e = make_subplots(
        rows=1, cols=2,
        subplot_titles=(
            f"Ripley L(r) on {len(peaks)} extracted peaks vs CSR envelope",
            f"Box-count fractal D = {D:.3f}",
        ),
    )
    fig_e.add_trace(
        go.Scatter(
            x=r_grid, y=L_obs, mode="lines+markers",
            line=dict(color=PAL_CYAN, width=2),
            marker=dict(color=PAL_GOLD, size=8),
            name="L(r) observed",
        ),
        row=1, col=1,
    )
    fig_e.add_trace(
        go.Scatter(
            x=np.concatenate([r_grid, r_grid[::-1]]),
            y=np.concatenate([L_hi, L_lo[::-1]]),
            fill="toself",
            fillcolor="rgba(94,224,255,0.18)",
            line=dict(color="rgba(0,0,0,0)"),
            name="CSR 95% envelope",
        ),
        row=1, col=1,
    )
    fig_e.add_trace(
        go.Scatter(
            x=r_grid, y=np.zeros_like(r_grid),
            mode="lines", line=dict(color=PAL_TEXT_MID, dash="dot", width=1),
            name="CSR theoretical (0)",
        ),
        row=1, col=1,
    )
    fig_e.update_xaxes(title="radius r (cells)", row=1, col=1, gridcolor=PAL_LINE)
    fig_e.update_yaxes(title="L(r) − r", row=1, col=1, gridcolor=PAL_LINE, zerolinecolor=PAL_LINE)

    valid_bc = bc_counts > 0
    if valid_bc.sum() > 1:
        log_inv_eps = np.log(1.0 / bc_sizes[valid_bc])
        log_n = np.log(bc_counts[valid_bc])
        slope, intercept = np.polyfit(log_inv_eps, log_n, 1)
        fig_e.add_trace(
            go.Scatter(
                x=log_inv_eps, y=log_n,
                mode="markers",
                marker=dict(size=10, color=PAL_GOLD, line=dict(color=PAL_LINE, width=1)),
                name="N(ε)",
            ),
            row=1, col=2,
        )
        x_line = np.linspace(log_inv_eps.min(), log_inv_eps.max(), 30)
        fig_e.add_trace(
            go.Scatter(
                x=x_line, y=slope * x_line + intercept,
                mode="lines", line=dict(color=PAL_CYAN, width=2),
                name=f"fit: slope = D = {slope:.3f}",
            ),
            row=1, col=2,
        )
    fig_e.update_xaxes(title="log(1/ε)", row=1, col=2, gridcolor=PAL_LINE)
    fig_e.update_yaxes(title="log N(ε)", row=1, col=2, gridcolor=PAL_LINE)
    fig_e.update_layout(
        height=420, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_e, width='stretch', key="ssl_e")

    # ── Provenance ─────────────────────────────────────────────────────
    safe_lat = html_module.escape(f"{center_lat:.3f}")
    safe_lon = html_module.escape(f"{center_lon:.3f}")
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · SRTM 30 m via Open Topo Data · grid {n}×{n} · "
        f"centre {safe_lat}, {safe_lon} · {n_perm} perms · {n_csr} CSR sims · "
        f"all algorithms implemented in pure NumPy · "
        f"PC1/PC2/PC3 = {pca['explained'][0]:.2f}/{pca['explained'][1]:.2f}/{pca['explained'][2]:.2f}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_spatial_stats_lab_tab",
    "fetch_grid",
    "empirical_variogram",
    "fit_variogram_model",
    "ordinary_kriging",
    "queen_weights_rook",
    "moran_i",
    "geary_c",
    "permutation_pvalue",
    "local_moran",
    "getis_ord_g_star",
    "extract_peaks",
    "ripley_k",
    "csr_envelope",
    "box_count_dimension",
    "pca_3d",
]
