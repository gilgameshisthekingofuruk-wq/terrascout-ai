"""
Climate Phase Space — 3-D parametric trajectory through (T, RH, P) state space.

Pulls 30+ days of hourly weather (temperature, relative humidity, pressure)
from Open-Meteo for any location and renders the time-series as a 3-D
parametric curve through phase space, revealing limit cycles, bifurcations,
and attractor-like clustering.

Six articulated views (all Plotly):

  (a) 3-D parametric tube curve through (T, RH, P) coloured by time, with
      a shadow projection on each coordinate plane (T-RH, T-P, RH-P).
  (b) Per-axis time-series (T, RH, P) stacked, with daily mean overlays.
  (c) Hilbert-style amplitude/phase decomposition of the temperature
      diurnal cycle — instantaneous amplitude reveals heat/cold-wave
      envelopes.
  (d) Recurrence plot in 3-D phase space using L-infinity distance to
      detect periodicity / regime shifts.
  (e) PCA on (T, RH, P) → reveals dominant axis of variability + 2-D
      projection onto PC1-PC2 plane coloured by time.
  (f) Lyapunov-style separation of two nearby phase-space trajectories,
      revealing chaos-vs-stability of the local climate.

All maths in pure NumPy.
"""

from __future__ import annotations

import datetime as _dt
import html as html_module
import logging
import math
from typing import Dict, Optional, Tuple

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

OPEN_METEO = "https://api.open-meteo.com/v1/forecast"


# ============================================================================
# Data fetcher
# ============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def fetch_climate_trajectory(
    lat: float, lon: float, days: int = 30
) -> Optional[Dict[str, np.ndarray]]:
    """Pull (temperature, RH, pressure) hourly trace from Open-Meteo."""
    try:
        r = requests.get(
            OPEN_METEO,
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "temperature_2m,relative_humidity_2m,surface_pressure",
                "past_days": min(31, max(1, days)),
            },
            timeout=15,
        )
        if not r.ok:
            return None
        hourly = (r.json() or {}).get("hourly") or {}
    except (requests.RequestException, ValueError) as exc:
        logger.warning("Open-Meteo fetch failed: %s", exc)
        return None

    T = np.array(hourly.get("temperature_2m") or [], dtype=float)
    RH = np.array(hourly.get("relative_humidity_2m") or [], dtype=float)
    P = np.array(hourly.get("surface_pressure") or [], dtype=float)
    times = hourly.get("time") or []

    n = min(len(T), len(RH), len(P), len(times))
    if n < 24:
        return None
    return {"T": T[:n], "RH": RH[:n], "P": P[:n], "time_str": np.array(times[:n])}


# ============================================================================
# Hilbert envelope (FFT-based)
# ============================================================================
def hilbert_envelope(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (amplitude envelope, instantaneous phase) of a real signal."""
    N = len(x)
    if N < 4:
        return np.zeros(N), np.zeros(N)
    X = np.fft.fft(x - x.mean())
    h = np.zeros(N)
    if N % 2 == 0:
        h[0] = h[N // 2] = 1.0
        h[1 : N // 2] = 2.0
    else:
        h[0] = 1.0
        h[1 : (N + 1) // 2] = 2.0
    z = np.fft.ifft(X * h)
    amp = np.abs(z) + abs(x.mean()) * 0.0  # keep amp clean
    return amp, np.unwrap(np.angle(z))


# ============================================================================
# 3-D recurrence plot (binary L-inf within ε)
# ============================================================================
def recurrence_3d(P: np.ndarray, eps_pct: float = 8.0) -> np.ndarray:
    """L-inf recurrence on 3-D phase-space points P shape (N, 3)."""
    N = len(P)
    if N < 4:
        return np.zeros((0, 0))
    d = np.max(np.abs(P[:, None, :] - P[None, :, :]), axis=2)
    eps = float(np.percentile(d, eps_pct))
    return (d <= eps).astype(int)


# ============================================================================
# PCA on 3-D phase-space points
# ============================================================================
def pca(P: np.ndarray) -> Dict[str, np.ndarray]:
    """Principal-component decomposition of N×3 matrix."""
    Pc = P - P.mean(axis=0)
    cov = (Pc.T @ Pc) / max(1, len(Pc) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    explained = eigvals / max(1e-12, eigvals.sum())
    proj = Pc @ eigvecs
    return {"eigvals": eigvals, "eigvecs": eigvecs, "explained": explained, "proj": proj}


# ============================================================================
# Lyapunov-style trajectory divergence
# ============================================================================
def lyapunov_divergence(
    P: np.ndarray, n_pairs: int = 20, n_steps: int = 10
) -> Tuple[float, np.ndarray]:
    """
    Pick n_pairs nearest neighbours; track their phase-space distance
    over n_steps timesteps. Slope of log d(t) = local Lyapunov exponent λ.
    """
    N = len(P)
    if N < 30:
        return 0.0, np.zeros(n_steps + 1)
    rng = np.random.RandomState(7)
    log_d = np.zeros(n_steps + 1)
    counts = np.zeros(n_steps + 1)

    starts = rng.choice(N - n_steps - 5, size=min(n_pairs, N - n_steps - 5), replace=False)
    for s in starts:
        # Find nearest neighbour in phase space
        d0 = np.linalg.norm(P - P[s], axis=1)
        d0[s] = np.inf
        nn = int(np.argmin(d0))
        if nn + n_steps >= N:
            continue
        for t in range(n_steps + 1):
            if s + t >= N or nn + t >= N:
                break
            dist = np.linalg.norm(P[s + t] - P[nn + t])
            log_d[t] += math.log(max(1e-9, dist))
            counts[t] += 1

    valid = counts > 0
    log_d[valid] = log_d[valid] / counts[valid]
    if valid.sum() < 3:
        return 0.0, log_d
    slope, _ = np.polyfit(np.arange(n_steps + 1)[valid], log_d[valid], 1)
    return float(slope), log_d


# ============================================================================
# Streamlit UI
# ============================================================================
def render_climate_phase_space_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "♨ CLIMATE PHASE SPACE</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "3-D parametric trajectory through (T, RH, P) state space · "
        "Hilbert envelope · recurrence · PCA · Lyapunov divergence.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        center_lat = st.number_input(
            "Latitude", -85.0, 85.0, 41.9, 0.1, format="%.3f", key="cps_lat"
        )
        center_lon = st.number_input(
            "Longitude", -180.0, 180.0, 12.5, 0.1, format="%.3f", key="cps_lon"
        )
    with c2:
        days = st.slider("Past days", 7, 31, 30, key="cps_days")
        eps_pct = st.slider("Recurrence ε percentile", 2.0, 20.0, 8.0, 0.5, key="cps_eps")
    with c3:
        n_lyap_pairs = st.slider("Lyapunov pairs", 5, 50, 20, key="cps_lp")
        n_lyap_steps = st.slider("Lyapunov steps", 4, 24, 12, key="cps_ls")

    if not st.button("Trace phase space", key="cps_run", type="primary"):
        st.info("Pulls hourly T/RH/P from Open-Meteo and runs the 6-view pipeline.")
        return

    with st.spinner("Fetching hourly T / RH / P trace…"):
        traj = fetch_climate_trajectory(center_lat, center_lon, int(days))
    if traj is None:
        st.error("Could not fetch climate data — try a different location.")
        return

    T = traj["T"]; RH = traj["RH"]; Pp = traj["P"]
    Phase = np.column_stack([T, RH, Pp])

    # Phase-space stats
    mean_t = float(T.mean()); range_t = float(T.max() - T.min())
    mean_rh = float(RH.mean()); range_rh = float(RH.max() - RH.min())
    mean_p = float(Pp.mean()); range_p = float(Pp.max() - Pp.min())

    # Hilbert envelope of T
    amp, phi = hilbert_envelope(T)
    # PCA on phase space
    pca_res = pca(Phase)
    # Recurrence
    R = recurrence_3d(Phase, eps_pct)
    rr = float(R.sum() / max(1, R.size))
    # Lyapunov
    lam, log_traj = lyapunov_divergence(Phase, int(n_lyap_pairs), int(n_lyap_steps))

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Hours", f"{len(T):,}")
    k2.metric("T range", f"{range_t:.1f}°C", delta=f"μ {mean_t:.1f}")
    k3.metric("RH range", f"{range_rh:.0f}%", delta=f"μ {mean_rh:.0f}")
    k4.metric("P range", f"{range_p:.1f} hPa", delta=f"μ {mean_p:.0f}")
    k5.metric("PC1 var", f"{pca_res['explained'][0]*100:.1f}%",
              delta=f"PC2 {pca_res['explained'][1]*100:.1f}%")
    k6.metric("Lyapunov λ", f"{lam:+.3f}",
              delta=("chaotic" if lam > 0.05 else ("neutral" if lam > -0.05 else "stable")))

    # ─── (a) 3D phase-space curve with shadow projections ──────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(a) 3D PHASE-SPACE TRAJECTORY (T, RH, P)</div>",
        unsafe_allow_html=True,
    )
    t_idx = np.arange(len(T))
    fig_a = go.Figure()
    # Main 3D curve
    fig_a.add_trace(
        go.Scatter3d(
            x=T, y=RH, z=Pp, mode="lines+markers",
            line=dict(color=t_idx, colorscale="Plasma", width=4),
            marker=dict(
                size=3, color=t_idx, colorscale="Plasma",
                showscale=True, colorbar=dict(title="hour idx", tickfont=dict(color=PAL_TEXT_MID)),
                line=dict(color=PAL_LINE, width=0.3),
            ),
            hovertemplate="T=%{x:.1f}°C<br>RH=%{y:.0f}%<br>P=%{z:.1f}hPa<extra></extra>",
            name="trajectory",
        )
    )
    # Shadows (2-D projections at the back walls)
    z_floor = float(Pp.min()) - 0.5 * range_p if range_p > 0 else float(Pp.min()) - 1
    y_floor = float(RH.max()) + 0.05 * max(1, range_rh)
    x_floor = float(T.max()) + 0.05 * max(1, range_t)
    fig_a.add_trace(
        go.Scatter3d(
            x=T, y=RH, z=[z_floor] * len(T),
            mode="lines", line=dict(color="rgba(94,224,255,0.35)", width=2),
            name="T-RH shadow", hoverinfo="skip",
        )
    )
    fig_a.add_trace(
        go.Scatter3d(
            x=T, y=[y_floor] * len(T), z=Pp,
            mode="lines", line=dict(color="rgba(255,184,107,0.35)", width=2),
            name="T-P shadow", hoverinfo="skip",
        )
    )
    fig_a.add_trace(
        go.Scatter3d(
            x=[x_floor] * len(T), y=RH, z=Pp,
            mode="lines", line=dict(color="rgba(170,85,255,0.35)", width=2),
            name="RH-P shadow", hoverinfo="skip",
        )
    )
    fig_a.update_layout(
        height=640, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(title="T (°C)", color=PAL_CYAN, gridcolor=PAL_LINE),
            yaxis=dict(title="RH (%)", color=PAL_GOLD, gridcolor=PAL_LINE),
            zaxis=dict(title="P (hPa)", color=PAL_PURPLE, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            aspectratio=dict(x=1, y=1, z=0.85),
            camera=dict(eye=dict(x=1.6, y=1.6, z=0.9)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_a, width='stretch', key="cps_a")

    # ─── (b) Per-axis time series ──────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(b) PER-AXIS TIME SERIES</div>",
        unsafe_allow_html=True,
    )
    fig_b = make_subplots(rows=3, cols=1, shared_xaxes=True,
                           subplot_titles=("Temperature (°C)", "Relative humidity (%)", "Surface pressure (hPa)"))
    for r, (vals, color) in enumerate(zip([T, RH, Pp], [PAL_CYAN, PAL_GOLD, PAL_PURPLE]), start=1):
        fig_b.add_trace(
            go.Scatter(x=t_idx, y=vals, mode="lines", line=dict(color=color, width=1.5),
                       hovertemplate="h=%{x}<br>%{y:.2f}<extra></extra>", showlegend=False),
            row=r, col=1,
        )
        # Daily mean overlay (24-h rolling)
        if len(vals) >= 24:
            kernel = np.ones(24) / 24
            rolling = np.convolve(vals, kernel, mode="same")
            fig_b.add_trace(
                go.Scatter(x=t_idx, y=rolling, mode="lines",
                           line=dict(color=PAL_RED, width=2, dash="dash"),
                           name="24h mean", showlegend=(r == 1)),
                row=r, col=1,
            )
    fig_b.update_layout(
        height=460, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    for r in (1, 2, 3):
        fig_b.update_xaxes(gridcolor=PAL_LINE, row=r, col=1)
        fig_b.update_yaxes(gridcolor=PAL_LINE, row=r, col=1)
    st.plotly_chart(fig_b, width='stretch', key="cps_b")

    # ─── (c) Hilbert envelope of T ────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(c) TEMPERATURE HILBERT ENVELOPE</div>",
        unsafe_allow_html=True,
    )
    fig_c = go.Figure()
    fig_c.add_trace(go.Scatter(x=t_idx, y=T - T.mean(), mode="lines",
                                line=dict(color=PAL_TEXT_MID, width=1), name="T − μ"))
    fig_c.add_trace(go.Scatter(x=t_idx, y=amp, mode="lines",
                                line=dict(color=PAL_GOLD, width=2), name="envelope a(t)"))
    fig_c.add_trace(go.Scatter(x=t_idx, y=-amp, mode="lines",
                                line=dict(color=PAL_GOLD, width=2), showlegend=False))
    fig_c.update_layout(
        height=360, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    fig_c.update_xaxes(title="hour index", gridcolor=PAL_LINE)
    fig_c.update_yaxes(title="°C", gridcolor=PAL_LINE)
    st.plotly_chart(fig_c, width='stretch', key="cps_c")

    # ─── (d) Recurrence plot ──────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(d) PHASE-SPACE RECURRENCE (RR={rr:.3f})</div>",
        unsafe_allow_html=True,
    )
    fig_d = go.Figure(
        data=[go.Heatmap(z=R, colorscale=[[0, "#0d1118"], [1, "#5ee0ff"]], showscale=False)]
    )
    fig_d.update_layout(
        height=460, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    fig_d.update_xaxes(title="hour i", gridcolor=PAL_LINE)
    fig_d.update_yaxes(title="hour j", gridcolor=PAL_LINE)
    st.plotly_chart(fig_d, width='stretch', key="cps_d")

    # ─── (e) PCA projection ───────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(e) PCA — PC1 ({pca_res['explained'][0]*100:.1f}%) vs PC2 ({pca_res['explained'][1]*100:.1f}%)</div>",
        unsafe_allow_html=True,
    )
    proj = pca_res["proj"]
    fig_e = go.Figure()
    fig_e.add_trace(
        go.Scatter(
            x=proj[:, 0], y=proj[:, 1], mode="markers+lines",
            marker=dict(size=5, color=t_idx, colorscale="Plasma",
                        showscale=True, colorbar=dict(title="hour"),
                        line=dict(color=PAL_LINE, width=0.3)),
            line=dict(color="rgba(94,224,255,0.30)", width=1),
            hovertemplate="PC1=%{x:.2f}<br>PC2=%{y:.2f}<extra></extra>",
            showlegend=False,
        )
    )
    fig_e.update_layout(
        height=440, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    fig_e.update_xaxes(title="PC1", gridcolor=PAL_LINE, zerolinecolor=PAL_TEXT_MID)
    fig_e.update_yaxes(title="PC2", gridcolor=PAL_LINE, zerolinecolor=PAL_TEXT_MID)
    st.plotly_chart(fig_e, width='stretch', key="cps_e")

    # ─── (f) Lyapunov divergence ──────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(f) LYAPUNOV TRAJECTORY DIVERGENCE — λ = {lam:+.3f}</div>",
        unsafe_allow_html=True,
    )
    fig_f = go.Figure()
    fig_f.add_trace(
        go.Scatter(x=np.arange(len(log_traj)), y=log_traj,
                   mode="lines+markers",
                   line=dict(color=PAL_CYAN, width=2),
                   marker=dict(size=10, color=PAL_GOLD, line=dict(color=PAL_LINE, width=1)),
                   name="observed log d(t)"),
    )
    fit_x = np.arange(len(log_traj))
    fit_y = lam * fit_x + log_traj[0]
    fig_f.add_trace(
        go.Scatter(x=fit_x, y=fit_y, mode="lines",
                   line=dict(color=PAL_RED, dash="dash", width=2),
                   name=f"linear fit (slope λ = {lam:+.3f})"),
    )
    fig_f.update_layout(
        height=380, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    fig_f.update_xaxes(title="step t", gridcolor=PAL_LINE)
    fig_f.update_yaxes(title="log d(t)", gridcolor=PAL_LINE)
    st.plotly_chart(fig_f, width='stretch', key="cps_f")

    # Provenance
    safe_lat = html_module.escape(f"{center_lat:.3f}")
    safe_lon = html_module.escape(f"{center_lon:.3f}")
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · Open-Meteo hourly T / RH / P · centre {safe_lat}, {safe_lon} · "
        f"{len(T):,} hours · ε pct {eps_pct:.1f} · "
        f"PC1+PC2 = {(pca_res['explained'][0]+pca_res['explained'][1])*100:.1f}% · "
        f"Lyapunov λ = {lam:+.3f} · "
        f"computed {_dt.datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_climate_phase_space_tab",
    "fetch_climate_trajectory",
    "hilbert_envelope",
    "recurrence_3d",
    "pca",
    "lyapunov_divergence",
]
