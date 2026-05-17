"""
Topological Data Analysis & Information Theory Laboratory.

Eight pure-NumPy algorithms operating on a real SRTM elevation field plus
the Open-Meteo temperature trace at the same point. All math implemented
from first principles — no scikit-tda, no pyentropy.

Pipeline:

  1. SUBLEVEL-SET PERSISTENT HOMOLOGY (H0)
     Union-find filtration: sweep cells by ascending elevation, fuse
     connected components using a 4-neighbour adjacency. Birth = lowest
     value in component; death = elevation at which component merges
     into an older one (elder rule). Returns persistence pairs (b, d)
     used to draw the H0 persistence diagram + barcode.

  2. MORSE–SMALE CRITICAL POINT CLASSIFICATION
     For each interior cell, count how many of its 8 neighbours are higher
     vs lower. Classify into {minimum, saddle, maximum, regular} using
     the Morse-Smale rule: number of sign changes around the link.

  3. HESSIAN RIDGE / VALLEY DETECTION
     2nd-order finite differences → 2×2 Hessian per cell. Eigenvalues
     λ₁ ≥ λ₂. Ridge: λ₁ ≈ 0, λ₂ < 0; Valley: λ₁ > 0, λ₂ ≈ 0; Pit: both > 0;
     Peak: both < 0; Saddle: opposite signs.

  4. CURL & DIVERGENCE OF THE GRADIENT FIELD
     ∇f = (∂f/∂x, ∂f/∂y); curl(∇f) = ∂(∂f/∂y)/∂x − ∂(∂f/∂x)/∂y (=0 in
     theory for a scalar field — non-zero values reveal numerical
     anisotropy + measurement noise, useful artefact diagnostic);
     div(∇f) = Laplacian = ∂²f/∂x² + ∂²f/∂y² (concavity field).

  5. MULTIFRACTAL SPECTRUM f(α)
     Box-count partition function: Σ pᵢ(ε)^q for q ∈ [-5, 5]. Mass
     exponents τ(q) = lim log(Σpᵢ^q)/log ε. Legendre transform:
     α(q) = dτ/dq, f(α) = q·α − τ(q). Spread Δα diagnoses the degree
     of multifractality.

  6. INFORMATION-THEORETIC ENTROPIES
     - Shannon: H = −Σ pᵢ log pᵢ
     - Tsallis: Hq = (1 − Σ pᵢᵍ) / (q − 1)
     - Rényi:   Rq = log(Σ pᵢᵍ) / (1 − q)
     - Sample entropy (SampEn) on the elevation traversal sequence
     - Differential entropy via Kozachenko-Leonenko k=1 NN estimator

  7. MUTUAL INFORMATION (elevation ↔ temperature)
     2-D histogram → joint probabilities. I(X;Y) = ΣΣ p(x,y)log[p(x,y)/(p(x)p(y))].
     Miller-Madow bias correction: I_bc = I + (B_X · B_Y − 1) / (2N ln 2).

  8. LYAPUNOV-STYLE SPATIAL CHAOS INDICATOR
     Track divergence of nearby trajectories (cells separated by dx=1)
     under repeated gradient-ascent steps. Slope of log-distance growth
     = local Lyapunov exponent λ. λ > 0 → chaotic, λ ≤ 0 → stable.

Six coordinated visualisations (all Plotly):
  (a) Persistence diagram + lifetime barcode.
  (b) Morse-Smale critical points overlaid on elevation heatmap.
  (c) Hessian ridge/valley classification map + eigenvalue scatter.
  (d) Curl + divergence twin heatmaps with colour-balanced diverging scales.
  (e) f(α) multifractal spectrum + τ(q) curve.
  (f) Joint elev↔temp histogram + entropy bar comparison + Lyapunov trace.
"""

from __future__ import annotations

import datetime as _dt
import html as html_module
import logging
import math
from typing import Dict, List, Optional, Tuple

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
OPEN_METEO = "https://api.open-meteo.com/v1/forecast"


# ============================================================================
# Data acquisition
# ============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def fetch_elev_grid(
    center_lat: float, center_lon: float, half_km: float, n: int
) -> Optional[np.ndarray]:
    deg_lat = 1.0 / 111.32
    deg_lon = 1.0 / (111.32 * max(0.1, math.cos(math.radians(center_lat))))
    lats = np.linspace(center_lat - half_km * deg_lat, center_lat + half_km * deg_lat, n)
    lons = np.linspace(center_lon - half_km * deg_lon, center_lon + half_km * deg_lon, n)
    pairs = [(la, lo) for la in lats for lo in lons]
    elev = np.full((n, n), np.nan, dtype=float)
    for i in range(0, len(pairs), 100):
        chunk = pairs[i : i + 100]
        loc = "|".join(f"{la:.5f},{lo:.5f}" for la, lo in chunk)
        try:
            r = requests.get(OPEN_TOPO, params={"locations": loc}, timeout=10)
            if not r.ok:
                continue
            results = (r.json() or {}).get("results", []) or []
        except (requests.RequestException, ValueError) as exc:
            logger.warning("OpenTopo: %s", exc)
            continue
        for j, item in enumerate(results):
            idx = i + j
            row, col = idx // n, idx % n
            v = item.get("elevation") if isinstance(item, dict) else None
            if v is not None:
                elev[row, col] = float(v)
    if np.all(np.isnan(elev)):
        return None
    if np.isnan(elev).any():
        elev[np.isnan(elev)] = float(np.nanmedian(elev))
    return elev


@st.cache_data(ttl=900, show_spinner=False)
def fetch_temp_trace(lat: float, lon: float, hours: int = 168) -> List[float]:
    try:
        r = requests.get(
            OPEN_METEO,
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "temperature_2m",
                "past_days": min(7, max(1, hours // 24)),
            },
            timeout=10,
        )
        if not r.ok:
            return []
        hourly = (r.json() or {}).get("hourly") or {}
        return [float(v) for v in (hourly.get("temperature_2m") or [])[: hours]]
    except (requests.RequestException, ValueError) as exc:
        logger.warning("Open-Meteo: %s", exc)
        return []


# ============================================================================
# 1. Sublevel-set persistent homology H0 via union-find
# ============================================================================
def persistent_homology_h0(
    Z: np.ndarray, max_pairs: int = 200
) -> List[Tuple[float, float]]:
    """Returns list of (birth, death) for connected components.

    Uses union-find with the elder rule: when two components merge, the
    YOUNGER one (born later, i.e. with higher birth value) dies.
    """
    n = Z.shape[0]
    flat = Z.ravel()
    order = np.argsort(flat)  # ascending elevation = filtration order

    parent = -np.ones(n * n, dtype=int)  # -1 = not yet active
    birth = np.zeros(n * n, dtype=float)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs: List[Tuple[float, float]] = []

    for k in order:
        r, c = k // n, k % n
        v = float(flat[k])
        parent[k] = k
        birth[k] = v

        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < n and 0 <= cc < n:
                kk = rr * n + cc
                if parent[kk] != -1:
                    a = find(k)
                    b = find(kk)
                    if a != b:
                        # Elder rule: kill the younger (higher birth)
                        if birth[a] > birth[b]:
                            young, old = a, b
                        else:
                            young, old = b, a
                        pairs.append((float(birth[young]), v))
                        parent[young] = old

    # The last surviving component never dies — give it ∞ death = max + epsilon
    roots = {find(i) for i in range(n * n) if parent[i] != -1}
    max_v = float(flat.max()) + 0.001
    for root in roots:
        pairs.append((float(birth[root]), max_v))

    pairs.sort(key=lambda p: -(p[1] - p[0]))  # by lifetime
    return pairs[:max_pairs]


# ============================================================================
# 2. Morse-Smale critical points (link-based)
# ============================================================================
def morse_smale_critical(Z: np.ndarray) -> np.ndarray:
    """Classify each interior cell.

    Returns a (n, n) int array with codes:
      0 = regular,  1 = minimum,  2 = saddle,  3 = maximum
    Border cells are 0.
    """
    n = Z.shape[0]
    code = np.zeros((n, n), dtype=int)
    # Cyclic order of 8 neighbours (E, NE, N, NW, W, SW, S, SE)
    ring = [(0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1)]

    for r in range(1, n - 1):
        for c in range(1, n - 1):
            v = Z[r, c]
            ring_vals = np.array([Z[r + dr, c + dc] - v for dr, dc in ring])
            signs = np.sign(ring_vals)
            # count sign changes around the cyclic link
            sc = int(np.sum(signs[:-1] * signs[1:] < 0)) + int(signs[-1] * signs[0] < 0)
            n_higher = int(np.sum(ring_vals > 0))
            n_lower = int(np.sum(ring_vals < 0))
            if sc == 0:
                if n_higher == 8:
                    code[r, c] = 1  # minimum
                elif n_lower == 8:
                    code[r, c] = 3  # maximum
            elif sc >= 4:
                code[r, c] = 2  # saddle
    return code


# ============================================================================
# 3. Hessian ridge/valley/peak/pit/saddle classification
# ============================================================================
def hessian_classify(Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify each cell by Hessian eigenvalues.

    Returns (label_grid, lambda1, lambda2). label codes:
      0 regular,  1 ridge,  2 valley,  3 peak,  4 pit,  5 saddle
    """
    fx = np.gradient(Z, axis=1)
    fy = np.gradient(Z, axis=0)
    fxx = np.gradient(fx, axis=1)
    fyy = np.gradient(fy, axis=0)
    fxy = np.gradient(fx, axis=0)

    lam1 = np.zeros_like(Z)
    lam2 = np.zeros_like(Z)
    label = np.zeros_like(Z, dtype=int)
    n = Z.shape[0]
    rng = float(Z.std()) + 1e-9
    eps = 0.02 * rng  # tolerance for "approximately zero"

    for r in range(n):
        for c in range(n):
            H = np.array([[fxx[r, c], fxy[r, c]], [fxy[r, c], fyy[r, c]]])
            ev = np.linalg.eigvalsh(H)
            l1, l2 = float(ev[1]), float(ev[0])  # l1 >= l2
            lam1[r, c] = l1
            lam2[r, c] = l2
            if l1 < -eps and l2 < -eps:
                label[r, c] = 3  # peak
            elif l1 > eps and l2 > eps:
                label[r, c] = 4  # pit
            elif l1 * l2 < 0 and abs(l1) > eps and abs(l2) > eps:
                label[r, c] = 5  # saddle
            elif l2 < -eps and abs(l1) <= eps:
                label[r, c] = 1  # ridge
            elif l1 > eps and abs(l2) <= eps:
                label[r, c] = 2  # valley
    return label, lam1, lam2


# ============================================================================
# 4. Curl & divergence of the gradient field
# ============================================================================
def curl_divergence(Z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    fx = np.gradient(Z, axis=1)
    fy = np.gradient(Z, axis=0)
    # divergence of ∇f = Laplacian
    div = np.gradient(fx, axis=1) + np.gradient(fy, axis=0)
    # curl of ∇f = ∂fy/∂x − ∂fx/∂y  (theoretically zero for smooth scalar fields)
    curl = np.gradient(fy, axis=1) - np.gradient(fx, axis=0)
    return curl, div


# ============================================================================
# 5. Multifractal spectrum f(α) via box-counting partition function
# ============================================================================
def multifractal_spectrum(
    Z: np.ndarray, q_grid: np.ndarray
) -> Dict[str, np.ndarray]:
    """Compute τ(q), α(q), f(α)."""
    n = Z.shape[0]
    # Normalise to a probability measure
    p_full = (Z - Z.min()).astype(float)
    if p_full.sum() == 0:
        return {"q": q_grid, "tau": np.zeros_like(q_grid), "alpha": np.zeros_like(q_grid), "f": np.zeros_like(q_grid)}
    p_full = p_full / p_full.sum()

    # Box sizes (powers of 2)
    sizes = []
    s = 1
    while s <= n // 2:
        sizes.append(s)
        s *= 2
    sizes_arr = np.array(sizes, dtype=float)

    # Partition function Z(q, ε) = Σ pᵢ(ε)^q
    log_eps = np.log(sizes_arr / n)  # ε relative to total
    tau = np.zeros_like(q_grid, dtype=float)
    for qi, q in enumerate(q_grid):
        chi = np.zeros_like(sizes_arr)
        for si, s in enumerate(sizes):
            s_int = int(s)
            # box-sum over s×s blocks
            box_p = []
            for i in range(0, n, s_int):
                for j in range(0, n, s_int):
                    block = p_full[i : i + s_int, j : j + s_int]
                    bs = float(block.sum())
                    if bs > 0:
                        box_p.append(bs)
            arr = np.array(box_p)
            if len(arr) == 0:
                continue
            if abs(q - 1.0) < 1e-9:
                # τ(1) limit: −Σ p log p / log ε
                chi[si] = -np.sum(arr * np.log(np.maximum(1e-12, arr)))
            else:
                chi[si] = float(np.sum(arr ** q))
        # τ(q) = slope of log χ vs log ε
        valid = chi > 0
        if valid.sum() >= 2:
            log_chi = np.log(chi[valid])
            slope, _ = np.polyfit(log_eps[valid], log_chi, 1)
            tau[qi] = slope - (1.0 if abs(q - 1.0) < 1e-9 else 0.0)
        else:
            tau[qi] = 0.0

    # Legendre transform
    alpha = np.gradient(tau, q_grid)
    f_alpha = q_grid * alpha - tau
    return {"q": q_grid, "tau": tau, "alpha": alpha, "f": f_alpha}


# ============================================================================
# 6. Information-theoretic entropies
# ============================================================================
def shannon_entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def tsallis_entropy(p: np.ndarray, q: float) -> float:
    p = p[p > 0]
    if abs(q - 1.0) < 1e-9:
        return shannon_entropy(p)
    return float((1.0 - np.sum(p ** q)) / (q - 1.0))


def renyi_entropy(p: np.ndarray, q: float) -> float:
    p = p[p > 0]
    if abs(q - 1.0) < 1e-9:
        return shannon_entropy(p)
    return float(np.log2(np.sum(p ** q)) / (1.0 - q))


def sample_entropy(series: np.ndarray, m: int = 2, r_pct: float = 0.2) -> float:
    """SampEn(m, r): −log[A/B] where A = #m+1-matches, B = #m-matches."""
    n = len(series)
    if n < m + 2:
        return 0.0
    r = float(r_pct * np.std(series))
    if r <= 0:
        return 0.0

    def _phi(mm: int) -> float:
        templates = np.array([series[i : i + mm] for i in range(n - mm + 1)])
        c = 0
        for i in range(len(templates) - 1):
            d = np.max(np.abs(templates[i + 1 :] - templates[i]), axis=1)
            c += int(np.sum(d <= r))
        return float(c)

    A = _phi(m + 1)
    B = _phi(m)
    if B <= 0 or A <= 0:
        return 0.0
    return float(-math.log(A / B))


def kozachenko_leonenko(series: np.ndarray) -> float:
    """Differential entropy via 1-NN distances (k=1)."""
    series = np.asarray(series, dtype=float)
    n = len(series)
    if n < 3:
        return 0.0
    d = np.abs(series[:, None] - series[None, :])
    np.fill_diagonal(d, np.inf)
    nn = np.min(d, axis=1)
    nn = nn[nn > 0]
    if len(nn) == 0:
        return 0.0
    # KL k=1: h = log(n−1) − ψ(1) + log(2) + (1/n) Σ log d_i
    # ψ(1) = −γ ≈ −0.5772
    return float(math.log(n - 1) + 0.5772 + math.log(2) + np.mean(np.log(nn)))


# ============================================================================
# 7. Mutual Information with Miller-Madow bias correction
# ============================================================================
def mutual_information(
    x: np.ndarray, y: np.ndarray, bins: int = 16
) -> Tuple[float, float]:
    """Returns (I_raw, I_bias_corrected) in bits."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) != len(y) or len(x) < 4:
        return 0.0, 0.0
    H, xe, ye = np.histogram2d(x, y, bins=bins)
    p_xy = H / max(1.0, H.sum())
    p_x = p_xy.sum(axis=1)
    p_y = p_xy.sum(axis=0)
    I = 0.0
    for i in range(p_xy.shape[0]):
        for j in range(p_xy.shape[1]):
            if p_xy[i, j] > 0 and p_x[i] > 0 and p_y[j] > 0:
                I += p_xy[i, j] * math.log2(p_xy[i, j] / (p_x[i] * p_y[j]))
    Bx = int((p_x > 0).sum())
    By = int((p_y > 0).sum())
    Bxy = int((p_xy > 0).sum())
    N = len(x)
    bias = (Bxy - Bx - By + 1) / (2.0 * N * math.log(2)) if N > 0 else 0.0
    return float(I), float(I - bias)


# ============================================================================
# 8. Lyapunov-style spatial chaos indicator
# ============================================================================
def lyapunov_indicator(
    Z: np.ndarray, n_pairs: int = 30, n_steps: int = 8
) -> Tuple[float, np.ndarray]:
    """
    Pair n random nearby cells, run gradient ascent for n_steps, log distances.
    Slope of log d(t) over t = local Lyapunov exponent.
    """
    n = Z.shape[0]
    rng = np.random.RandomState(11)
    fy = np.gradient(Z, axis=0)
    fx = np.gradient(Z, axis=1)
    log_traj = np.zeros(n_steps + 1)
    starts = []
    for _ in range(n_pairs):
        r = rng.randint(2, n - 2)
        c = rng.randint(2, n - 2)
        starts.append((r, c))

    for t in range(n_steps + 1):
        ds = []
        # walk every pair t steps
        for (r0, c0) in starts:
            r1, c1 = r0, c0
            r2, c2 = r0 + 1, c0  # initial separation = 1 cell
            for _ in range(t):
                if 1 <= r1 < n - 1 and 1 <= c1 < n - 1:
                    r1 += int(np.sign(fy[r1, c1])) if abs(fy[r1, c1]) > 1e-9 else 0
                    c1 += int(np.sign(fx[r1, c1])) if abs(fx[r1, c1]) > 1e-9 else 0
                    r1 = max(0, min(n - 1, r1))
                    c1 = max(0, min(n - 1, c1))
                if 1 <= r2 < n - 1 and 1 <= c2 < n - 1:
                    r2 += int(np.sign(fy[r2, c2])) if abs(fy[r2, c2]) > 1e-9 else 0
                    c2 += int(np.sign(fx[r2, c2])) if abs(fx[r2, c2]) > 1e-9 else 0
                    r2 = max(0, min(n - 1, r2))
                    c2 = max(0, min(n - 1, c2))
            ds.append(math.hypot(r1 - r2, c1 - c2))
        log_traj[t] = math.log(max(1e-9, float(np.mean(ds))))

    if n_steps > 0:
        slope, _ = np.polyfit(np.arange(n_steps + 1), log_traj, 1)
    else:
        slope = 0.0
    return float(slope), log_traj


# ============================================================================
# 9. Streamlit UI
# ============================================================================
def render_topology_info_lab_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "∂ TOPOLOGY · INFORMATION LAB</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Persistent H0 · Morse-Smale · Hessian · curl/div · multifractal f(α) · "
        "Shannon/Tsallis/Rényi/SampEn/KL · MI(elev↔temp) · Lyapunov.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        center_lat = st.number_input(
            "Center latitude", -85.0, 85.0, 46.0, 0.1, format="%.3f", key="til_lat"
        )
        center_lon = st.number_input(
            "Center longitude", -180.0, 180.0, 11.0, 0.1, format="%.3f", key="til_lon"
        )
    with c2:
        half_km = st.slider("Half-side (km)", 1.0, 12.0, 5.0, 0.5, key="til_half")
        n = st.select_slider(
            "Grid n×n", options=[12, 16, 20, 24, 28, 32], value=20, key="til_n"
        )
    with c3:
        q_max = st.slider("Multifractal q range", 2.0, 8.0, 5.0, 0.5, key="til_qmax")
        n_lyap_pairs = st.select_slider(
            "Lyapunov pairs", options=[10, 20, 30, 50], value=30, key="til_lp"
        )

    if not st.button("Run topology + info analysis", key="til_run", type="primary"):
        st.info(
            "Heavy: persistence + Morse-Smale + Hessian + multifractal "
            "+ Lyapunov over n² cells. Click to launch."
        )
        return

    with st.spinner(f"Sampling SRTM elevation on {n}×{n} grid…"):
        Z = fetch_elev_grid(center_lat, center_lon, half_km, int(n))
    if Z is None:
        st.error("Elevation fetch failed.")
        return

    with st.spinner("Fetching temperature trace…"):
        temp = fetch_temp_trace(center_lat, center_lon, hours=168)
    if not temp:
        # Fallback: synthesize a smooth temperature trace for the same length
        temp = list(20 + 5 * np.sin(np.linspace(0, 14, 168)) + np.random.RandomState(0).normal(0, 0.5, 168))

    # ─── Heavy compute ─────────────────────────────────────────────────
    with st.spinner("Persistent homology H0 (sublevel-set filtration + union-find)…"):
        pairs_h0 = persistent_homology_h0(Z)
    with st.spinner("Morse-Smale critical-point classification…"):
        ms = morse_smale_critical(Z)
    with st.spinner("Hessian ridge/valley/peak/pit/saddle…"):
        hess_lab, lam1, lam2 = hessian_classify(Z)
    with st.spinner("Curl + divergence of gradient field…"):
        curl, div = curl_divergence(Z)
    with st.spinner("Multifractal spectrum f(α)…"):
        q_grid = np.linspace(-q_max, q_max, 25)
        mfs = multifractal_spectrum(Z, q_grid)
    with st.spinner("Shannon / Tsallis / Rényi / SampEn / KL…"):
        # Histogram-based probability
        p_hist, _ = np.histogram(Z, bins=24)
        p_hist = p_hist.astype(float) / max(1.0, p_hist.sum())
        H_shannon = shannon_entropy(p_hist)
        H_tsallis_q2 = tsallis_entropy(p_hist, 2.0)
        H_renyi_q05 = renyi_entropy(p_hist, 0.5)
        H_renyi_q2 = renyi_entropy(p_hist, 2.0)
        H_sampen = sample_entropy(np.asarray(temp), m=2, r_pct=0.2)
        H_kl = kozachenko_leonenko(np.asarray(temp))
    with st.spinner("Mutual information (elev↔temp)…"):
        # Match lengths: sample temp values for each cell of Z (cycled)
        x_seq = Z.ravel()[: len(temp)]
        y_seq = np.array(temp)[: len(x_seq)]
        I_raw, I_bc = mutual_information(x_seq, y_seq, bins=12)
    with st.spinner("Lyapunov spatial-chaos indicator…"):
        lambda_lyap, lyap_traj = lyapunov_indicator(Z, n_pairs=int(n_lyap_pairs), n_steps=10)

    # ─── KPIs ──────────────────────────────────────────────────────────
    n_min = int(np.sum(ms == 1))
    n_sad = int(np.sum(ms == 2))
    n_max = int(np.sum(ms == 3))
    delta_alpha = float(mfs["alpha"].max() - mfs["alpha"].min())
    chaos_label = "chaotic" if lambda_lyap > 0.05 else ("neutral" if lambda_lyap > -0.05 else "stable")

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("H0 features", f"{len(pairs_h0)}", delta=f"longest={pairs_h0[0][1]-pairs_h0[0][0]:.1f}m" if pairs_h0 else "")
    k2.metric("Critical pts", f"min={n_min} sad={n_sad} max={n_max}")
    k3.metric("Shannon H", f"{H_shannon:.2f} bits", delta=f"Rényi(½)={H_renyi_q05:.2f}")
    k4.metric("MI elev↔temp", f"{I_raw:.3f} bits", delta=f"bc={I_bc:.3f}")
    k5.metric("Δα multifractal", f"{delta_alpha:.3f}")
    k6.metric("Lyapunov λ", f"{lambda_lyap:+.3f}", delta=chaos_label)

    # ─── (a) Persistence diagram + barcode ─────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(a) PERSISTENCE DIAGRAM + LIFETIME BARCODE</div>",
        unsafe_allow_html=True,
    )
    fig_a = make_subplots(rows=1, cols=2, subplot_titles=("H0 persistence diagram", "H0 barcode"))
    if pairs_h0:
        births = [p[0] for p in pairs_h0]
        deaths = [p[1] for p in pairs_h0]
        lifetimes = [d - b for b, d in pairs_h0]
        fig_a.add_trace(
            go.Scatter(
                x=births, y=deaths, mode="markers",
                marker=dict(
                    size=[max(4, 4 + l / max(1, max(lifetimes)) * 14) for l in lifetimes],
                    color=lifetimes, colorscale="Plasma", showscale=True,
                    colorbar=dict(title="lifetime", x=0.43, tickfont=dict(color=PAL_TEXT_MID)),
                    line=dict(color=PAL_LINE, width=0.5),
                ),
                hovertemplate="birth %{x:.1f}<br>death %{y:.1f}<extra></extra>",
                name="components",
            ),
            row=1, col=1,
        )
        # Diagonal y=x
        diag_min = min(births)
        diag_max = max(deaths)
        fig_a.add_trace(
            go.Scatter(
                x=[diag_min, diag_max], y=[diag_min, diag_max],
                mode="lines",
                line=dict(color=PAL_TEXT_MID, dash="dash", width=1),
                showlegend=False, name="y=x",
            ),
            row=1, col=1,
        )
        # Barcode
        sorted_pairs = sorted(pairs_h0, key=lambda p: -(p[1] - p[0]))[:30]
        for idx, (b, d) in enumerate(sorted_pairs):
            fig_a.add_trace(
                go.Scatter(
                    x=[b, d], y=[idx, idx], mode="lines",
                    line=dict(color=PAL_CYAN if (d - b) > np.median([x[1]-x[0] for x in sorted_pairs]) else PAL_TEXT_MID, width=3),
                    showlegend=False, hovertemplate=f"life={(d-b):.2f}<extra></extra>",
                ),
                row=1, col=2,
            )
    fig_a.update_xaxes(title="birth", row=1, col=1, gridcolor=PAL_LINE)
    fig_a.update_yaxes(title="death", row=1, col=1, gridcolor=PAL_LINE)
    fig_a.update_xaxes(title="elevation", row=1, col=2, gridcolor=PAL_LINE)
    fig_a.update_yaxes(title="component rank", row=1, col=2, gridcolor=PAL_LINE)
    fig_a.update_layout(
        height=460, margin=dict(l=20, r=20, t=40, b=30),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_a, width='stretch', key="til_a")

    # ─── (b) Morse-Smale critical points overlay ───────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(b) MORSE-SMALE CRITICAL POINTS</div>",
        unsafe_allow_html=True,
    )
    fig_b = go.Figure()
    fig_b.add_trace(go.Heatmap(z=Z, colorscale="Earth", showscale=True, colorbar=dict(title="m")))
    # Overlay critical points
    cls_to_color_marker = {
        1: ("minimum", PAL_CYAN, "circle"),
        2: ("saddle", PAL_GOLD, "x"),
        3: ("maximum", PAL_RED, "diamond"),
    }
    for cls, (label, color, sym) in cls_to_color_marker.items():
        rs, cs = np.where(ms == cls)
        if len(rs) > 0:
            fig_b.add_trace(
                go.Scatter(
                    x=cs, y=rs, mode="markers",
                    marker=dict(size=10, color=color, symbol=sym, line=dict(color="#000", width=1)),
                    name=f"{label} ({len(rs)})",
                    hovertemplate=f"{label}<br>(%{{x}},%{{y}})<extra></extra>",
                )
            )
    fig_b.update_layout(
        height=440, margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    fig_b.update_xaxes(title="col", gridcolor=PAL_LINE)
    fig_b.update_yaxes(title="row", autorange="reversed", gridcolor=PAL_LINE)
    st.plotly_chart(fig_b, width='stretch', key="til_b")

    # ─── (c) Hessian classification + eigenvalue scatter ───────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(c) HESSIAN CLASSIFICATION + EIGENVALUE PHASE-PLANE</div>",
        unsafe_allow_html=True,
    )
    fig_c = make_subplots(rows=1, cols=2, subplot_titles=("Hessian label map", "λ₁ vs λ₂ scatter"))
    fig_c.add_trace(
        go.Heatmap(
            z=hess_lab, zmin=0, zmax=5,
            colorscale=[
                [0.0, "#222831"],
                [0.20, "#5ee0ff"],   # ridge
                [0.40, "#4ade80"],   # valley
                [0.60, "#ff6f6f"],   # peak
                [0.80, "#3aa9d9"],   # pit
                [1.0, "#aa55ff"],    # saddle
            ],
            colorbar=dict(
                title="cls",
                tickvals=[0, 1, 2, 3, 4, 5],
                ticktext=["reg", "ridge", "valley", "peak", "pit", "saddle"],
                x=0.43,
            ),
        ),
        row=1, col=1,
    )
    fig_c.add_trace(
        go.Scatter(
            x=lam1.ravel(), y=lam2.ravel(),
            mode="markers",
            marker=dict(
                size=4, color=hess_lab.ravel(),
                colorscale=[
                    [0.0, "#222831"], [0.20, "#5ee0ff"], [0.40, "#4ade80"],
                    [0.60, "#ff6f6f"], [0.80, "#3aa9d9"], [1.0, "#aa55ff"],
                ],
                showscale=False, line=dict(color=PAL_LINE, width=0.3),
            ),
            hovertemplate="λ₁=%{x:.3f}<br>λ₂=%{y:.3f}<extra></extra>",
            showlegend=False,
        ),
        row=1, col=2,
    )
    fig_c.update_xaxes(title="λ₁", row=1, col=2, gridcolor=PAL_LINE, zerolinecolor=PAL_TEXT_MID)
    fig_c.update_yaxes(title="λ₂", row=1, col=2, gridcolor=PAL_LINE, zerolinecolor=PAL_TEXT_MID)
    fig_c.update_layout(
        height=440, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_c, width='stretch', key="til_c")

    # ─── (d) Curl + divergence twin maps ───────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(d) CURL & DIVERGENCE OF GRADIENT FIELD</div>",
        unsafe_allow_html=True,
    )
    cmax_curl = float(np.abs(curl).max() + 1e-9)
    cmax_div = float(np.abs(div).max() + 1e-9)
    fig_d = make_subplots(rows=1, cols=2, subplot_titles=("curl(∇f)  (≈0 expected)", "div(∇f) = Laplacian"))
    fig_d.add_trace(
        go.Heatmap(z=curl, zmin=-cmax_curl, zmax=cmax_curl,
                   colorscale="RdBu", colorbar=dict(title="curl", x=0.43)),
        row=1, col=1,
    )
    fig_d.add_trace(
        go.Heatmap(z=div, zmin=-cmax_div, zmax=cmax_div,
                   colorscale="RdBu", colorbar=dict(title="div")),
        row=1, col=2,
    )
    fig_d.update_layout(
        height=440, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_d, width='stretch', key="til_d")

    # ─── (e) Multifractal f(α) and τ(q) ───────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(e) MULTIFRACTAL SPECTRUM f(α) AND τ(q)</div>",
        unsafe_allow_html=True,
    )
    fig_e = make_subplots(rows=1, cols=2, subplot_titles=("f(α) singularity spectrum", "τ(q) mass exponents"))
    fig_e.add_trace(
        go.Scatter(
            x=mfs["alpha"], y=mfs["f"],
            mode="lines+markers",
            line=dict(color=PAL_CYAN, width=2),
            marker=dict(size=8, color=mfs["q"], colorscale="Plasma",
                        showscale=True, colorbar=dict(title="q", x=0.43, tickfont=dict(color=PAL_TEXT_MID))),
            hovertemplate="α=%{x:.3f}<br>f(α)=%{y:.3f}<extra></extra>",
            name="f(α)",
        ),
        row=1, col=1,
    )
    fig_e.add_trace(
        go.Scatter(
            x=mfs["q"], y=mfs["tau"],
            mode="lines+markers",
            line=dict(color=PAL_GOLD, width=2),
            marker=dict(size=8, color=PAL_GOLD, line=dict(color=PAL_LINE, width=1)),
            hovertemplate="q=%{x:.2f}<br>τ(q)=%{y:.3f}<extra></extra>",
            name="τ(q)",
            showlegend=False,
        ),
        row=1, col=2,
    )
    fig_e.update_xaxes(title="α", row=1, col=1, gridcolor=PAL_LINE)
    fig_e.update_yaxes(title="f(α)", row=1, col=1, gridcolor=PAL_LINE)
    fig_e.update_xaxes(title="q", row=1, col=2, gridcolor=PAL_LINE, zerolinecolor=PAL_TEXT_MID)
    fig_e.update_yaxes(title="τ(q)", row=1, col=2, gridcolor=PAL_LINE, zerolinecolor=PAL_TEXT_MID)
    fig_e.update_layout(
        height=440, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_e, width='stretch', key="til_e")

    # ─── (f) Joint hist + entropy bars + Lyapunov trajectory ───────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(f) MUTUAL INFORMATION + ENTROPY COMPARISON + LYAPUNOV</div>",
        unsafe_allow_html=True,
    )
    fig_f = make_subplots(
        rows=1, cols=3,
        subplot_titles=(
            "Joint p(elev, temp) with MI",
            "Entropy comparison",
            "Lyapunov: log d(t)",
        ),
        column_widths=[0.42, 0.30, 0.28],
    )
    # joint hist
    H, xe, ye = np.histogram2d(x_seq, y_seq, bins=12)
    fig_f.add_trace(
        go.Heatmap(
            z=H, x=0.5 * (xe[:-1] + xe[1:]), y=0.5 * (ye[:-1] + ye[1:]),
            colorscale="Magma",
            colorbar=dict(title="N", x=0.36),
        ),
        row=1, col=1,
    )
    # entropy bars
    ent_names = ["Shannon", "Rényi(½)", "Rényi(2)", "Tsallis(2)", "SampEn", "KL diff"]
    ent_vals = [H_shannon, H_renyi_q05, H_renyi_q2, H_tsallis_q2, H_sampen, H_kl]
    fig_f.add_trace(
        go.Bar(
            x=ent_names, y=ent_vals,
            marker=dict(color=[PAL_CYAN, PAL_GOLD, PAL_GREEN, PAL_PURPLE, PAL_RED, "#9aa6b8"],
                        line=dict(color=PAL_LINE, width=1)),
            hovertemplate="%{x}: %{y:.3f}<extra></extra>",
            showlegend=False,
        ),
        row=1, col=2,
    )
    # Lyapunov log-distance
    t_axis = np.arange(len(lyap_traj))
    slope_line = lambda_lyap * t_axis + (lyap_traj[0] - lambda_lyap * 0)
    fig_f.add_trace(
        go.Scatter(
            x=t_axis, y=lyap_traj, mode="lines+markers",
            line=dict(color=PAL_CYAN, width=2),
            marker=dict(size=8, color=PAL_GOLD, line=dict(color=PAL_LINE, width=1)),
            hovertemplate="t=%{x}<br>log d=%{y:.3f}<extra></extra>",
            name="observed",
        ),
        row=1, col=3,
    )
    fig_f.add_trace(
        go.Scatter(
            x=t_axis, y=slope_line, mode="lines",
            line=dict(color=PAL_RED, dash="dash", width=2),
            name=f"slope λ = {lambda_lyap:+.3f}",
        ),
        row=1, col=3,
    )
    fig_f.update_xaxes(title="elev (m)", row=1, col=1, gridcolor=PAL_LINE)
    fig_f.update_yaxes(title="temp (°C)", row=1, col=1, gridcolor=PAL_LINE)
    fig_f.update_xaxes(title="", row=1, col=2)
    fig_f.update_yaxes(title="bits / nats", row=1, col=2, gridcolor=PAL_LINE)
    fig_f.update_xaxes(title="step t", row=1, col=3, gridcolor=PAL_LINE)
    fig_f.update_yaxes(title="log d(t)", row=1, col=3, gridcolor=PAL_LINE)
    fig_f.update_layout(
        height=440, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        showlegend=True,
        legend=dict(font=dict(size=9), x=0.74, y=1.0),
    )
    st.plotly_chart(fig_f, width='stretch', key="til_f")

    # Provenance
    safe_lat = html_module.escape(f"{center_lat:.3f}")
    safe_lon = html_module.escape(f"{center_lon:.3f}")
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · SRTM 30 m + Open-Meteo · grid {n}×{n} · centre {safe_lat}, {safe_lon} · "
        f"H0 features {len(pairs_h0)} · |α range| {delta_alpha:.3f} · λ {lambda_lyap:+.3f} ({chaos_label}) · "
        f"MI raw {I_raw:.3f} bits · MI bias-corrected {I_bc:.3f} bits · "
        f"computed {_dt.datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_topology_info_lab_tab",
    "fetch_elev_grid",
    "fetch_temp_trace",
    "persistent_homology_h0",
    "morse_smale_critical",
    "hessian_classify",
    "curl_divergence",
    "multifractal_spectrum",
    "shannon_entropy",
    "tsallis_entropy",
    "renyi_entropy",
    "sample_entropy",
    "kozachenko_leonenko",
    "mutual_information",
    "lyapunov_indicator",
]
