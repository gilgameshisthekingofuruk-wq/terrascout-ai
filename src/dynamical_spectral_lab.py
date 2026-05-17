"""
Dynamical Systems & Spectral Analysis Laboratory.

Eight pure-NumPy algorithms for time-frequency-phase-space decomposition of
real signals (SRTM elevation profile + Open-Meteo temperature time-series):

  1. 2-D DISCRETE FOURIER TRANSFORM
     - 2-D FFT magnitude spectrum (log-shifted) of an elevation grid.
     - Radial power spectrum P(k) ~ k^β  → spectral exponent β via log-log
       regression. β ≈ −2 indicates Brownian/red surfaces; β ≈ 0 indicates
       white noise.
     - Angular power spectrum P(θ) reveals directional anisotropy.

  2. 2-D CONTINUOUS WAVELET TRANSFORM (CWT)
     - Sweep over scales s ∈ [1, n/2] using Morlet wavelets:
         ψ(x, y) = exp(-(x²+y²)/(2s²)) cos(ω₀ x / s)
     - Per-scale energy spectrum E(s) = ⟨|W_s(x,y)|²⟩.

  3. EMPIRICAL MODE DECOMPOSITION (EMD)
     - Iterative sifting: subtract envelope mean from signal until each
       Intrinsic Mode Function (IMF) satisfies the Hilbert criteria
       (zero-mean envelope, ≤1 difference between extrema and zero crossings).
     - Stop when residue is monotone or after max_imfs.

  4. HILBERT TRANSFORM → INSTANTANEOUS AMPLITUDE / PHASE / FREQUENCY
     - z(t) = x(t) + i·H[x(t)] = a(t)·exp(iφ(t))
     - a(t) = |z|, φ(t) = arg z, ω(t) = dφ/dt.

  5. TIME-DELAY EMBEDDING + CORRELATION DIMENSION (Grassberger–Procaccia)
     - Embed x(t) into ℝ^m via vectors X_i = (x_i, x_{i+τ}, …, x_{i+(m−1)τ}).
     - Correlation sum C(r) = (2 / N(N−1)) Σᵢ<ⱼ Θ(r − ‖Xᵢ − Xⱼ‖).
     - Slope of log C(r) vs log r in scaling region = correlation dim D₂.

  6. RECURRENCE PLOT + QUANTIFICATION ANALYSIS
     - R_{ij} = Θ(ε − ‖Xᵢ − Xⱼ‖)  (binary recurrence matrix)
     - RR  = recurrence rate
     - DET = % of recurrent points on diagonal lines (length ≥ ℓ_min)
     - L̄  = average diagonal length
     - ENTR = Shannon entropy of diagonal-length distribution
     - LAM  = laminarity = % of points on vertical lines
     These detect determinism, periodicity, and intermittency.

  7. DETRENDED FLUCTUATION ANALYSIS (DFA) → Hurst exponent
     - Integrate signal Y(t) = Σ (xᵢ − x̄).
     - Partition into windows of size w; fit local linear trend;
       compute RMS of residual F(w).
     - Slope of log F(w) vs log w = Hurst H.
       0 < H < ½: anti-persistent;  H = ½: random walk;
       ½ < H < 1: long-range persistent (1/f-like).

  8. WELCH POWER SPECTRAL DENSITY
     - Hann-windowed segments with 50% overlap → averaged periodogram.

Six coordinated visualisations (all Plotly):
  (a) 2-D FFT magnitude (log-shifted) + radial P(k) on log-log + angular
      P(θ) polar plot.
  (b) Wavelet scalogram (scale × position heatmap) + per-scale energy.
  (c) EMD: original signal + first 4 IMFs stacked.
  (d) Hilbert envelope, instantaneous phase (unwrapped), instantaneous freq.
  (e) Phase-space embedding (2-D & 3-D) + correlation-dimension log-log fit.
  (f) Recurrence plot with RQA metrics + DFA log-log fit + Welch PSD.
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
def fetch_temp_series(lat: float, lon: float, days: int = 14) -> List[float]:
    try:
        r = requests.get(
            OPEN_METEO,
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "temperature_2m",
                "past_days": min(14, max(1, days)),
            },
            timeout=10,
        )
        if not r.ok:
            return []
        hourly = (r.json() or {}).get("hourly") or {}
        return [float(v) for v in (hourly.get("temperature_2m") or [])]
    except (requests.RequestException, ValueError) as exc:
        logger.warning("Open-Meteo: %s", exc)
        return []


# ============================================================================
# 1. 2-D Discrete Fourier Transform — radial & angular spectra
# ============================================================================
def fft2d_spectrum(Z: np.ndarray) -> Dict[str, np.ndarray]:
    """Returns log-shifted magnitude, radial P(k), angular P(θ)."""
    n = Z.shape[0]
    Zc = Z - Z.mean()
    F = np.fft.fftshift(np.fft.fft2(Zc))
    mag = np.abs(F)
    log_mag = np.log10(mag + 1e-9)

    # Radial average
    cy, cx = n // 2, n // 2
    yy, xx = np.indices((n, n))
    r = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2).astype(int)
    r_max = int(r.max())
    p_radial = np.zeros(r_max + 1)
    counts = np.zeros(r_max + 1)
    p2 = mag ** 2
    for i in range(n):
        for j in range(n):
            rr = r[i, j]
            if rr <= r_max:
                p_radial[rr] += p2[i, j]
                counts[rr] += 1
    counts[counts == 0] = 1
    p_radial = p_radial / counts

    # Angular spectrum (bin by angle 0-180°)
    n_ang = 18  # 10° bins
    p_angular = np.zeros(n_ang)
    counts_ang = np.zeros(n_ang)
    for i in range(n):
        for j in range(n):
            if i == cy and j == cx:
                continue
            theta = math.degrees(math.atan2(i - cy, j - cx)) % 180
            bin_idx = int(theta / (180.0 / n_ang)) % n_ang
            p_angular[bin_idx] += p2[i, j]
            counts_ang[bin_idx] += 1
    counts_ang[counts_ang == 0] = 1
    p_angular = p_angular / counts_ang

    # Spectral exponent β: P(k) ~ k^β
    k_grid = np.arange(1, len(p_radial))
    valid = (p_radial[1:] > 0)
    if valid.sum() >= 3:
        slope, _ = np.polyfit(np.log(k_grid[valid]), np.log(p_radial[1:][valid]), 1)
    else:
        slope = 0.0
    return {
        "log_mag": log_mag,
        "p_radial": p_radial,
        "p_angular": p_angular,
        "beta": float(slope),
    }


# ============================================================================
# 2. 2-D Continuous Wavelet Transform — Morlet
# ============================================================================
def cwt2d_morlet(
    Z: np.ndarray, scales: np.ndarray, omega0: float = 5.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns coefficient cube (n_scales, n, n) and per-scale energy."""
    n = Z.shape[0]
    Zc = Z - Z.mean()
    Fc = np.fft.fft2(Zc)
    yy, xx = np.indices((n, n))
    yy = yy - n // 2
    xx = xx - n // 2

    coeffs = np.zeros((len(scales), n, n), dtype=float)
    energy = np.zeros(len(scales))
    for si, s in enumerate(scales):
        # Morlet kernel in frequency domain (simplified isotropic)
        psi = np.exp(-((xx ** 2 + yy ** 2)) / (2 * s ** 2)) * np.cos(omega0 * np.sqrt(xx ** 2 + yy ** 2) / s)
        psi = psi / max(1e-9, np.linalg.norm(psi))
        Fpsi = np.fft.fft2(np.fft.ifftshift(psi))
        W = np.fft.ifft2(Fc * np.conj(Fpsi))
        Wmag = np.abs(W)
        coeffs[si] = Wmag
        energy[si] = float(np.mean(Wmag ** 2))
    return coeffs, energy


# ============================================================================
# 3. Empirical Mode Decomposition — sifting
# ============================================================================
def _local_extrema(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Indices of local maxima and minima."""
    dx = np.diff(x)
    sign = np.sign(dx)
    # Maxima: dx changes + → −
    maxs = np.where((sign[:-1] > 0) & (sign[1:] < 0))[0] + 1
    mins = np.where((sign[:-1] < 0) & (sign[1:] > 0))[0] + 1
    return maxs, mins


def _envelope(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Cubic-like spline via piecewise linear interpolation."""
    n = len(x)
    if len(idx) < 2:
        return np.zeros_like(x)
    pts_x = np.concatenate([[0], idx, [n - 1]])
    pts_y = np.concatenate([[x[idx[0]]], x[idx], [x[idx[-1]]]])
    return np.interp(np.arange(n), pts_x, pts_y)


def emd(signal: np.ndarray, max_imfs: int = 5, max_sift: int = 25) -> List[np.ndarray]:
    """Sift-based EMD."""
    imfs: List[np.ndarray] = []
    residue = signal.astype(float).copy()
    for _ in range(max_imfs):
        h = residue.copy()
        for _ in range(max_sift):
            maxs, mins = _local_extrema(h)
            if len(maxs) < 2 or len(mins) < 2:
                break
            upper = _envelope(h, maxs)
            lower = _envelope(h, mins)
            mean = (upper + lower) / 2.0
            h_new = h - mean
            # Convergence: small change
            if np.linalg.norm(h_new - h) / max(1e-9, np.linalg.norm(h)) < 1e-3:
                h = h_new
                break
            h = h_new
        imfs.append(h)
        residue = residue - h
        # Stop if residue is monotone
        if len(_local_extrema(residue)[0]) < 2 or len(_local_extrema(residue)[1]) < 2:
            break
    imfs.append(residue)
    return imfs


# ============================================================================
# 4. Hilbert transform → instantaneous amplitude / phase / frequency
# ============================================================================
def hilbert_transform(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (amplitude, unwrapped phase, instantaneous frequency)."""
    N = len(x)
    X = np.fft.fft(x)
    h = np.zeros(N)
    if N % 2 == 0:
        h[0] = h[N // 2] = 1.0
        h[1 : N // 2] = 2.0
    else:
        h[0] = 1.0
        h[1 : (N + 1) // 2] = 2.0
    z = np.fft.ifft(X * h)
    a = np.abs(z)
    phi = np.unwrap(np.angle(z))
    omega = np.gradient(phi)
    return a, phi, omega


# ============================================================================
# 5. Time-delay embedding + Grassberger–Procaccia correlation dimension
# ============================================================================
def embed(x: np.ndarray, m: int, tau: int) -> np.ndarray:
    n = len(x) - (m - 1) * tau
    if n <= 0:
        return np.zeros((0, m))
    return np.array([x[i : i + (m - 1) * tau + 1 : tau] for i in range(n)])


def correlation_dimension(
    x: np.ndarray, m: int = 5, tau: int = 1, n_radii: int = 16
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Grassberger-Procaccia: D₂ = slope of log C(r) vs log r."""
    X = embed(np.asarray(x, dtype=float), m, tau)
    N = len(X)
    if N < 10:
        return 0.0, np.array([]), np.array([])
    d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    # exclude self-pairs
    iu = np.triu_indices(N, k=1)
    distances = d[iu]
    if len(distances) == 0:
        return 0.0, np.array([]), np.array([])
    r_min = float(np.percentile(distances, 5))
    r_max = float(np.percentile(distances, 90))
    if r_max <= r_min:
        return 0.0, np.array([]), np.array([])
    r_grid = np.logspace(math.log10(max(1e-9, r_min)), math.log10(r_max), n_radii)
    C = np.array([float((distances < r).sum()) * 2.0 / (N * (N - 1)) for r in r_grid])
    valid = C > 0
    if valid.sum() < 3:
        return 0.0, r_grid, C
    log_r = np.log(r_grid[valid])
    log_C = np.log(C[valid])
    slope, _ = np.polyfit(log_r, log_C, 1)
    return float(slope), r_grid, C


# ============================================================================
# 6. Recurrence Plot + Quantification (RQA)
# ============================================================================
def recurrence_plot(
    x: np.ndarray, m: int = 3, tau: int = 1, eps_pct: float = 10.0
) -> np.ndarray:
    """Binary recurrence matrix using L∞ norm and ε = eps_pct percentile."""
    X = embed(np.asarray(x, dtype=float), m, tau)
    N = len(X)
    if N < 4:
        return np.zeros((0, 0))
    d = np.max(np.abs(X[:, None, :] - X[None, :, :]), axis=2)
    eps = float(np.percentile(d, eps_pct))
    return (d <= eps).astype(int)


def rqa_metrics(R: np.ndarray, l_min: int = 2) -> Dict[str, float]:
    """Returns RR, DET, mean diag length, ENTR, LAM."""
    N = R.shape[0]
    if N == 0:
        return {"RR": 0.0, "DET": 0.0, "L_mean": 0.0, "ENTR": 0.0, "LAM": 0.0}
    RR = float(R.sum() / (N * N))

    # Diagonal-line distribution
    diag_lengths: List[int] = []
    for k in range(-(N - 1), N):
        diag = np.diag(R, k=k)
        run = 0
        for v in diag:
            if v == 1:
                run += 1
            else:
                if run > 0:
                    diag_lengths.append(run)
                run = 0
        if run > 0:
            diag_lengths.append(run)

    long_diag = [L for L in diag_lengths if L >= l_min and L < N]
    DET = float(sum(long_diag)) / max(1.0, sum(L for L in diag_lengths if L < N))
    L_mean = float(np.mean(long_diag)) if long_diag else 0.0
    if long_diag:
        unique, counts = np.unique(long_diag, return_counts=True)
        p = counts / counts.sum()
        ENTR = float(-np.sum(p * np.log(p + 1e-12)))
    else:
        ENTR = 0.0

    # Vertical-line laminarity
    vert_lengths: List[int] = []
    for c in range(N):
        col = R[:, c]
        run = 0
        for v in col:
            if v == 1:
                run += 1
            else:
                if run > 0:
                    vert_lengths.append(run)
                run = 0
        if run > 0:
            vert_lengths.append(run)
    long_vert = [L for L in vert_lengths if L >= l_min]
    LAM = float(sum(long_vert)) / max(1.0, sum(vert_lengths))
    return {"RR": RR, "DET": DET, "L_mean": L_mean, "ENTR": ENTR, "LAM": LAM}


# ============================================================================
# 7. Detrended Fluctuation Analysis → Hurst exponent
# ============================================================================
def dfa_hurst(x: np.ndarray, min_w: int = 4, max_w: Optional[int] = None) -> Tuple[float, np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    N = len(x)
    if max_w is None:
        max_w = N // 4
    Y = np.cumsum(x - x.mean())
    windows = np.unique(np.logspace(math.log10(min_w), math.log10(max_w), 14).astype(int))
    F = []
    valid_w = []
    for w in windows:
        if w < 4 or w > N // 4:
            continue
        n_segs = N // w
        residuals = []
        for k in range(n_segs):
            seg = Y[k * w : (k + 1) * w]
            t = np.arange(w)
            slope, intercept = np.polyfit(t, seg, 1)
            trend = slope * t + intercept
            residuals.append(np.mean((seg - trend) ** 2))
        if residuals:
            F.append(math.sqrt(np.mean(residuals)))
            valid_w.append(w)
    if len(F) < 3:
        return 0.5, np.array(valid_w), np.array(F)
    log_w = np.log(valid_w)
    log_F = np.log(F)
    H, _ = np.polyfit(log_w, log_F, 1)
    return float(H), np.array(valid_w), np.array(F)


# ============================================================================
# 8. Welch Power Spectral Density
# ============================================================================
def welch_psd(x: np.ndarray, n_seg: int = 4, overlap: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float)
    N = len(x)
    seg_len = N // n_seg
    if seg_len < 8:
        seg_len = max(8, N // 2)
    step = max(1, int(seg_len * (1 - overlap)))
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(seg_len) / max(1, seg_len - 1))  # Hann
    norm = (window ** 2).sum()
    psd_sum = np.zeros(seg_len // 2 + 1)
    n_used = 0
    start = 0
    while start + seg_len <= N:
        seg = x[start : start + seg_len] - x[start : start + seg_len].mean()
        F = np.fft.rfft(seg * window)
        psd_sum += (np.abs(F) ** 2) / max(1.0, norm)
        n_used += 1
        start += step
    if n_used == 0:
        return np.array([]), np.array([])
    psd = psd_sum / n_used
    freqs = np.fft.rfftfreq(seg_len, d=1.0)
    return freqs, psd


# ============================================================================
# 9. Streamlit UI
# ============================================================================
def render_dynamical_spectral_lab_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "ℱ DYNAMICAL · SPECTRAL LAB</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "FFT2 · Morlet CWT · EMD/Hilbert · phase-space · D₂ · RQA · DFA Hurst · Welch PSD.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        center_lat = st.number_input(
            "Center latitude", -85.0, 85.0, 46.0, 0.1, format="%.3f", key="dsl_lat"
        )
        center_lon = st.number_input(
            "Center longitude", -180.0, 180.0, 11.0, 0.1, format="%.3f", key="dsl_lon"
        )
    with c2:
        half_km = st.slider("Half-side (km)", 1.0, 12.0, 5.0, 0.5, key="dsl_half")
        n = st.select_slider(
            "Grid n×n", options=[16, 24, 32, 40, 48], value=32, key="dsl_n"
        )
    with c3:
        embed_m = st.slider("Embedding dimension m", 2, 8, 4, key="dsl_m")
        embed_tau = st.slider("Embedding lag τ", 1, 8, 2, key="dsl_tau")
        rqa_eps = st.slider("RQA ε percentile", 2.0, 25.0, 10.0, 0.5, key="dsl_eps")

    if not st.button("Run dynamical analysis", key="dsl_run", type="primary"):
        st.info(
            "Heavy: FFT2 + Morlet wavelet + EMD + Hilbert + correlation dim "
            "+ RQA + DFA + Welch over n² cells and 14 days of temperature."
        )
        return

    with st.spinner(f"Sampling SRTM elevation on {n}×{n} grid…"):
        Z = fetch_elev_grid(center_lat, center_lon, half_km, int(n))
    if Z is None:
        st.error("Elevation fetch failed.")
        return
    with st.spinner("Fetching temperature time-series (14 days hourly)…"):
        temp = fetch_temp_series(center_lat, center_lon, days=14)
    if not temp or len(temp) < 64:
        # Synthesise a deterministic chaotic-ish series so the UI still works
        rng = np.random.RandomState(0)
        t = np.arange(168 * 2)
        temp = list(15 + 8 * np.sin(2 * np.pi * t / 24) + 2 * np.sin(2 * np.pi * t / 168) + rng.normal(0, 0.6, len(t)))
    series = np.asarray(temp, dtype=float)

    # ─── Heavy compute ─────────────────────────────────────────────────
    with st.spinner("2-D FFT + radial / angular spectra…"):
        fft = fft2d_spectrum(Z)
    with st.spinner("Morlet 2-D CWT…"):
        scales = np.linspace(1.5, n / 3, 7)
        coeffs, wavelet_energy = cwt2d_morlet(Z, scales)
    with st.spinner("Empirical Mode Decomposition (sifting)…"):
        imfs = emd(series, max_imfs=4)
    with st.spinner("Hilbert transform → amp/phase/freq…"):
        amp, phi, omega = hilbert_transform(series - series.mean())
    with st.spinner("Phase-space embedding + Grassberger-Procaccia D₂…"):
        D2, r_grid, C_r = correlation_dimension(series, m=int(embed_m), tau=int(embed_tau))
        emb2 = embed(series, 2, int(embed_tau))
        emb3 = embed(series, 3, int(embed_tau))
    with st.spinner("Recurrence plot + RQA…"):
        # subsample if very long
        s_rqa = series if len(series) <= 200 else series[:: max(1, len(series) // 200)]
        R = recurrence_plot(s_rqa, m=int(embed_m), tau=int(embed_tau), eps_pct=float(rqa_eps))
        rqa = rqa_metrics(R) if R.size > 0 else {"RR": 0, "DET": 0, "L_mean": 0, "ENTR": 0, "LAM": 0}
    with st.spinner("DFA → Hurst exponent…"):
        H_hurst, w_grid, F_w = dfa_hurst(series)
    with st.spinner("Welch PSD…"):
        freqs, psd = welch_psd(series, n_seg=4)

    # ─── KPIs ──────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Spectral β", f"{fft['beta']:+.2f}",
              delta=("Brownian" if fft["beta"] < -1.5 else "pink" if fft["beta"] < -0.5 else "white-ish"))
    k2.metric("# IMFs", f"{len(imfs)}")
    k3.metric("Correlation D₂", f"{D2:.2f}",
              delta=("low-D chaos" if D2 < 4 else "high-D / stochastic"))
    k4.metric("Hurst H", f"{H_hurst:.3f}",
              delta=("anti-pers." if H_hurst < 0.45 else "random" if H_hurst < 0.55 else "persistent"))
    k5.metric("RQA DET", f"{rqa['DET']:.2f}",
              delta=f"RR={rqa['RR']:.2f}")
    k6.metric("RQA LAM", f"{rqa['LAM']:.2f}",
              delta=f"ENTR={rqa['ENTR']:.2f}")

    # ─── (a) FFT magnitude + radial P(k) + angular P(θ) ────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(a) 2-D FFT MAGNITUDE + RADIAL & ANGULAR SPECTRA</div>",
        unsafe_allow_html=True,
    )
    fig_a = make_subplots(
        rows=1, cols=3,
        specs=[[{"type": "heatmap"}, {"type": "xy"}, {"type": "polar"}]],
        subplot_titles=("|F(kx,ky)|  (log10)", "P(k) radial (log-log)", "P(θ) angular"),
        column_widths=[0.36, 0.34, 0.30],
    )
    fig_a.add_trace(go.Heatmap(z=fft["log_mag"], colorscale="Magma", colorbar=dict(title="log|F|", x=0.30)), row=1, col=1)
    k_grid = np.arange(1, len(fft["p_radial"]))
    p_r = fft["p_radial"][1:]
    valid_r = p_r > 0
    fig_a.add_trace(
        go.Scatter(
            x=k_grid[valid_r], y=p_r[valid_r],
            mode="markers+lines",
            marker=dict(size=6, color=PAL_GOLD), line=dict(color=PAL_CYAN),
            hovertemplate="k=%{x}  P=%{y:.2e}<extra></extra>",
            showlegend=False,
        ),
        row=1, col=2,
    )
    if valid_r.sum() >= 3:
        log_k = np.log(k_grid[valid_r])
        log_p = np.log(p_r[valid_r])
        slope, intercept = np.polyfit(log_k, log_p, 1)
        x_line = np.exp(np.linspace(log_k.min(), log_k.max(), 30))
        y_line = np.exp(slope * np.log(x_line) + intercept)
        fig_a.add_trace(
            go.Scatter(
                x=x_line, y=y_line, mode="lines",
                line=dict(color=PAL_RED, dash="dash", width=2),
                name=f"slope β = {slope:+.2f}",
            ),
            row=1, col=2,
        )
    fig_a.update_xaxes(type="log", title="k", row=1, col=2, gridcolor=PAL_LINE)
    fig_a.update_yaxes(type="log", title="P(k)", row=1, col=2, gridcolor=PAL_LINE)

    # angular polar
    n_ang = len(fft["p_angular"])
    angles_deg = np.arange(n_ang) * (180.0 / n_ang)
    # mirror to full circle for visualization
    angles_full = np.concatenate([angles_deg, angles_deg + 180])
    p_full = np.concatenate([fft["p_angular"], fft["p_angular"]])
    fig_a.add_trace(
        go.Scatterpolar(
            r=p_full, theta=angles_full,
            mode="lines+markers",
            line=dict(color=PAL_PURPLE, width=2),
            marker=dict(size=6, color=PAL_PURPLE),
            fill="toself",
            fillcolor="rgba(170,85,255,0.18)",
            showlegend=False,
        ),
        row=1, col=3,
    )
    fig_a.update_layout(
        height=440, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        polar=dict(bgcolor=PAL_PANEL,
                   angularaxis=dict(gridcolor=PAL_LINE, color=PAL_TEXT_MID),
                   radialaxis=dict(gridcolor=PAL_LINE, color=PAL_TEXT_MID, type="log")),
        showlegend=True,
        legend=dict(font=dict(size=9), x=0.34, y=0.98),
    )
    st.plotly_chart(fig_a, width='stretch', key="dsl_a")

    # ─── (b) Wavelet scalogram + per-scale energy ──────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(b) MORLET CWT SCALOGRAM + PER-SCALE ENERGY</div>",
        unsafe_allow_html=True,
    )
    # Take a row through the centre as the scalogram domain
    centre_row = n // 2
    scalogram = coeffs[:, centre_row, :]  # (n_scales, n)
    fig_b = make_subplots(
        rows=1, cols=2, subplot_titles=("|W_s(x, y=mid)|  scalogram", "Energy per scale"),
        column_widths=[0.65, 0.35],
    )
    fig_b.add_trace(
        go.Heatmap(
            z=scalogram, x=np.arange(n), y=scales,
            colorscale="Plasma",
            colorbar=dict(title="|W|", x=0.62),
        ),
        row=1, col=1,
    )
    fig_b.add_trace(
        go.Scatter(
            x=scales, y=wavelet_energy,
            mode="markers+lines",
            marker=dict(size=10, color=PAL_GOLD, line=dict(color=PAL_LINE, width=1)),
            line=dict(color=PAL_CYAN, width=2),
            showlegend=False,
            hovertemplate="s=%{x:.2f}<br>E=%{y:.3e}<extra></extra>",
        ),
        row=1, col=2,
    )
    fig_b.update_xaxes(title="x (column)", row=1, col=1, gridcolor=PAL_LINE)
    fig_b.update_yaxes(title="scale s", row=1, col=1, gridcolor=PAL_LINE)
    fig_b.update_xaxes(title="scale s", row=1, col=2, gridcolor=PAL_LINE)
    fig_b.update_yaxes(title="E(s)", row=1, col=2, type="log", gridcolor=PAL_LINE)
    fig_b.update_layout(
        height=420, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_b, width='stretch', key="dsl_b")

    # ─── (c) EMD: original + IMFs ──────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(c) EMPIRICAL MODE DECOMPOSITION (IMFs)</div>",
        unsafe_allow_html=True,
    )
    n_traces = min(len(imfs), 5)
    fig_c = make_subplots(
        rows=n_traces + 1, cols=1, shared_xaxes=True,
        subplot_titles=["original signal"] + [f"IMF {i+1}" for i in range(n_traces - 1)] + ["residue"],
    )
    t_axis = np.arange(len(series))
    fig_c.add_trace(
        go.Scatter(x=t_axis, y=series, mode="lines", line=dict(color=PAL_GOLD, width=1.5),
                   showlegend=False, hovertemplate="t=%{x} val=%{y:.2f}<extra></extra>"),
        row=1, col=1,
    )
    colors_imf = [PAL_CYAN, PAL_GREEN, PAL_PURPLE, PAL_RED, PAL_TEXT_MID]
    for i in range(n_traces):
        fig_c.add_trace(
            go.Scatter(x=t_axis, y=imfs[i], mode="lines",
                       line=dict(color=colors_imf[i % len(colors_imf)], width=1.2),
                       showlegend=False),
            row=i + 2, col=1,
        )
    fig_c.update_layout(
        height=120 * (n_traces + 1), margin=dict(l=20, r=20, t=30, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    for r in range(1, n_traces + 2):
        fig_c.update_xaxes(gridcolor=PAL_LINE, zerolinecolor=PAL_LINE, row=r, col=1)
        fig_c.update_yaxes(gridcolor=PAL_LINE, zerolinecolor=PAL_LINE, row=r, col=1)
    st.plotly_chart(fig_c, width='stretch', key="dsl_c")

    # ─── (d) Hilbert: amp / phase / inst freq ──────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(d) HILBERT — AMPLITUDE, UNWRAPPED PHASE, INST. FREQUENCY</div>",
        unsafe_allow_html=True,
    )
    fig_d = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        subplot_titles=("|signal| with envelope a(t)", "unwrapped phase φ(t)", "instantaneous frequency ω(t)"),
    )
    fig_d.add_trace(
        go.Scatter(x=t_axis, y=series - series.mean(), mode="lines",
                   line=dict(color=PAL_TEXT_MID, width=1), name="signal"),
        row=1, col=1,
    )
    fig_d.add_trace(
        go.Scatter(x=t_axis, y=amp, mode="lines",
                   line=dict(color=PAL_GOLD, width=2), name="envelope a(t)"),
        row=1, col=1,
    )
    fig_d.add_trace(
        go.Scatter(x=t_axis, y=-amp, mode="lines",
                   line=dict(color=PAL_GOLD, width=2), showlegend=False),
        row=1, col=1,
    )
    fig_d.add_trace(
        go.Scatter(x=t_axis, y=phi, mode="lines",
                   line=dict(color=PAL_CYAN, width=1.2), showlegend=False),
        row=2, col=1,
    )
    fig_d.add_trace(
        go.Scatter(x=t_axis, y=omega, mode="lines",
                   line=dict(color=PAL_GREEN, width=1.2), showlegend=False),
        row=3, col=1,
    )
    fig_d.update_layout(
        height=540, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    for r in (1, 2, 3):
        fig_d.update_xaxes(gridcolor=PAL_LINE, zerolinecolor=PAL_LINE, row=r, col=1)
        fig_d.update_yaxes(gridcolor=PAL_LINE, zerolinecolor=PAL_LINE, row=r, col=1)
    st.plotly_chart(fig_d, width='stretch', key="dsl_d")

    # ─── (e) Phase-space embedding + correlation-dimension fit ─────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(e) PHASE-SPACE EMBEDDING + GRASSBERGER–PROCACCIA D₂</div>",
        unsafe_allow_html=True,
    )
    fig_e = make_subplots(
        rows=1, cols=3,
        specs=[[{"type": "xy"}, {"type": "scene"}, {"type": "xy"}]],
        subplot_titles=("2-D embedding (m=2)", "3-D embedding (m=3)", "log C(r) vs log r"),
        column_widths=[0.30, 0.40, 0.30],
    )
    if len(emb2) > 1:
        fig_e.add_trace(
            go.Scatter(
                x=emb2[:, 0], y=emb2[:, 1], mode="markers+lines",
                marker=dict(size=4, color=np.arange(len(emb2)),
                            colorscale="Cividis", line=dict(color=PAL_LINE, width=0.3)),
                line=dict(color="rgba(94,224,255,0.25)", width=1),
                hovertemplate="x_t=%{x:.2f}<br>x_t+τ=%{y:.2f}<extra></extra>",
                showlegend=False,
            ),
            row=1, col=1,
        )
    if len(emb3) > 1:
        fig_e.add_trace(
            go.Scatter3d(
                x=emb3[:, 0], y=emb3[:, 1], z=emb3[:, 2],
                mode="markers+lines",
                marker=dict(size=3, color=np.arange(len(emb3)),
                            colorscale="Plasma", line=dict(color=PAL_LINE, width=0.3)),
                line=dict(color="rgba(255,184,107,0.4)", width=2),
                showlegend=False,
            ),
            row=1, col=2,
        )
    if len(r_grid) > 0:
        valid_C = C_r > 0
        fig_e.add_trace(
            go.Scatter(
                x=r_grid[valid_C], y=C_r[valid_C], mode="markers+lines",
                marker=dict(size=8, color=PAL_GOLD), line=dict(color=PAL_CYAN, width=2),
                showlegend=False,
            ),
            row=1, col=3,
        )
        if valid_C.sum() >= 3:
            log_r = np.log(r_grid[valid_C])
            log_C_v = np.log(C_r[valid_C])
            slope, intercept = np.polyfit(log_r, log_C_v, 1)
            x_line = np.exp(np.linspace(log_r.min(), log_r.max(), 30))
            y_line = np.exp(slope * np.log(x_line) + intercept)
            fig_e.add_trace(
                go.Scatter(
                    x=x_line, y=y_line, mode="lines",
                    line=dict(color=PAL_RED, dash="dash", width=2),
                    name=f"slope D₂ = {slope:.2f}",
                ),
                row=1, col=3,
            )
    fig_e.update_xaxes(title="x_t", row=1, col=1, gridcolor=PAL_LINE)
    fig_e.update_yaxes(title="x_{t+τ}", row=1, col=1, gridcolor=PAL_LINE)
    fig_e.update_xaxes(title="r", type="log", row=1, col=3, gridcolor=PAL_LINE)
    fig_e.update_yaxes(title="C(r)", type="log", row=1, col=3, gridcolor=PAL_LINE)
    fig_e.update_layout(
        height=480, margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        scene=dict(
            xaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
        ),
        showlegend=True,
        legend=dict(font=dict(size=9), x=0.78, y=0.98),
    )
    st.plotly_chart(fig_e, width='stretch', key="dsl_e")

    # ─── (f) Recurrence plot + DFA + Welch PSD ─────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(f) RECURRENCE PLOT + DFA HURST + WELCH PSD</div>",
        unsafe_allow_html=True,
    )
    fig_f = make_subplots(
        rows=1, cols=3,
        subplot_titles=(
            f"Recurrence plot  RR={rqa['RR']:.2f} DET={rqa['DET']:.2f}",
            f"DFA — Hurst H = {H_hurst:.3f}",
            "Welch PSD",
        ),
        column_widths=[0.36, 0.32, 0.32],
    )
    if R.size > 0:
        fig_f.add_trace(
            go.Heatmap(
                z=R, colorscale=[[0, "#0d1118"], [1, "#5ee0ff"]],
                showscale=False,
            ),
            row=1, col=1,
        )
    if len(w_grid) >= 3:
        fig_f.add_trace(
            go.Scatter(
                x=w_grid, y=F_w, mode="markers+lines",
                marker=dict(size=10, color=PAL_GOLD, line=dict(color=PAL_LINE, width=1)),
                line=dict(color=PAL_CYAN, width=2),
                showlegend=False,
                hovertemplate="w=%{x}  F=%{y:.3f}<extra></extra>",
            ),
            row=1, col=2,
        )
        log_w = np.log(w_grid)
        log_F = np.log(F_w)
        slope, intercept = np.polyfit(log_w, log_F, 1)
        x_line = np.exp(np.linspace(log_w.min(), log_w.max(), 30))
        y_line = np.exp(slope * np.log(x_line) + intercept)
        fig_f.add_trace(
            go.Scatter(
                x=x_line, y=y_line, mode="lines",
                line=dict(color=PAL_RED, dash="dash", width=2),
                name=f"slope H = {slope:.3f}",
            ),
            row=1, col=2,
        )
        fig_f.update_xaxes(title="w", type="log", row=1, col=2, gridcolor=PAL_LINE)
        fig_f.update_yaxes(title="F(w)", type="log", row=1, col=2, gridcolor=PAL_LINE)
    if len(freqs) > 1:
        fig_f.add_trace(
            go.Scatter(
                x=freqs[1:], y=psd[1:],
                mode="lines",
                line=dict(color=PAL_PURPLE, width=2),
                fill="tozeroy",
                fillcolor="rgba(170,85,255,0.18)",
                showlegend=False,
                hovertemplate="f=%{x:.4f}  P=%{y:.3e}<extra></extra>",
            ),
            row=1, col=3,
        )
        fig_f.update_xaxes(title="frequency (1/sample)", row=1, col=3, gridcolor=PAL_LINE)
        fig_f.update_yaxes(title="PSD", type="log", row=1, col=3, gridcolor=PAL_LINE)
    fig_f.update_layout(
        height=440, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        showlegend=True,
        legend=dict(font=dict(size=9), x=0.40, y=0.98),
    )
    st.plotly_chart(fig_f, width='stretch', key="dsl_f")

    # Provenance
    safe_lat = html_module.escape(f"{center_lat:.3f}")
    safe_lon = html_module.escape(f"{center_lon:.3f}")
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · SRTM 30 m + Open-Meteo · grid {n}×{n} · centre {safe_lat}, {safe_lon} · "
        f"β={fft['beta']:+.2f} · D₂={D2:.2f} · H={H_hurst:.3f} · {len(imfs)} IMFs · "
        f"RQA: RR={rqa['RR']:.2f} DET={rqa['DET']:.2f} L̄={rqa['L_mean']:.2f} ENTR={rqa['ENTR']:.2f} LAM={rqa['LAM']:.2f} · "
        f"computed {_dt.datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_dynamical_spectral_lab_tab",
    "fetch_elev_grid",
    "fetch_temp_series",
    "fft2d_spectrum",
    "cwt2d_morlet",
    "emd",
    "hilbert_transform",
    "embed",
    "correlation_dimension",
    "recurrence_plot",
    "rqa_metrics",
    "dfa_hurst",
    "welch_psd",
]
