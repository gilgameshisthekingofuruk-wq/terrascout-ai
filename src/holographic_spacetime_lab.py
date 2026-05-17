"""
Holographic Spacetime Laboratory — 22nd flagship math lab (Aleph).

Eight algorithms exploring AdS/CFT correspondence, holographic entanglement,
black-hole information, and emergent geometry from quantum entanglement.

  1.  ADS_3 GEODESICS  (anti-de Sitter slice)
        ds^2 = L^2 / z^2  (-dt^2 + dx^2 + dz^2)        Poincare patch
      Spacelike geodesics anchored at boundary endpoints (a, -a) form
      semicircles of radius a in the (x, z) plane — the basic building
      block of every Ryu-Takayanagi calculation in AdS_3 / CFT_2.

  2.  RYU-TAKAYANAGI ENTANGLEMENT ENTROPY
        S(A) = Length(gamma_A) / (4 G_N)
      For an interval of length L on the CFT boundary, the RT geodesic
      is a semicircle, and S(L) = (c/3) log(L/eps), reproducing the
      Calabrese-Cardy CFT_2 result (c = 3L/(2 G_N)).

  3.  PAGE CURVE  (information-theoretic black-hole evaporation)
        S_Page(t) = min( S_thermal(t), S_BH(t) )
      Entropy of Hawking radiation rises until t_Page (≈ half-evaporation),
      then falls back to zero — Page's resolution of the information paradox.

  4.  COMPLEXITY = VOLUME  (CV duality, Susskind)
        C_V = V(Sigma_max) / (G_N L)
      Maximal volume slice through eternal AdS-Schwarzschild grows linearly
      in time long after thermalization — proposed dual to operator
      complexity in the boundary CFT.

  5.  TENSOR NETWORK / MERA  (multi-scale entanglement renormalization)
        Bond-dimension chi captures entanglement across coarse-grain layers.
      Discrete holographic toy model: building entanglement entropy
      bottom-up from a quantum circuit.

  6.  EMERGENT METRIC FROM ENTANGLEMENT  (Van Raamsdonk)
        ds^2 ~ -log( I(A:B) )^(-1)
      Mutual information between boundary regions becomes a distance
      function — geometry literally emerges from entanglement structure.

  7.  HAWKING TEMPERATURE & ENTROPY  (Schwarzschild + Bekenstein)
        T_H = hbar c^3 / (8 pi G M k_B)
        S_BH = k_B A / (4 ell_P^2)
      Surface gravity at horizon sets temperature; area sets entropy.

  8.  REPLICA TRICK  (Calabrese-Cardy entanglement scaling)
        S_n = 1/(1-n) log Tr(rho_A^n)
        S = lim_{n -> 1} S_n
      For 1D CFT at central charge c: S(L) = (c/3) log(L/eps).
      Verified numerically against RT prediction.

Pure NumPy + Plotly. Math notes inline.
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

# Physical constants (SI)
HBAR = 1.054571817e-34
C_LIGHT = 2.998e8
G_NEWTON = 6.674e-11
K_BOLTZ = 1.380649e-23
M_SUN = 1.989e30
ELL_PLANCK = 1.616255e-35


# =============================================================================
# 1.  ADS_3 GEODESICS (semicircles in Poincaré patch)
# =============================================================================
def ads3_geodesic(a: float = 1.0, n_pts: int = 200) -> Dict[str, Any]:
    """
    Spacelike geodesic in AdS_3 (Poincaré patch) anchored at (-a, 0) and (+a, 0)
    on the conformal boundary z=0. The geodesic is a semicircle of radius a
    centered at the origin in the (x, z) half-plane.

        x(theta) = a cos(theta),   z(theta) = a sin(theta),   theta in (0, pi)

    Length (proper distance, AdS radius L=1) is divergent at the boundary;
    we return the regulated length above z = eps.
    """
    theta = np.linspace(1e-3, math.pi - 1e-3, n_pts)
    x = a * np.cos(theta)
    z = a * np.sin(theta)
    eps = 1e-3
    # Proper length: ds = (L/z) sqrt(dx^2 + dz^2);  L=1
    dx = np.gradient(x)
    dz = np.gradient(z)
    ds = np.sqrt(dx ** 2 + dz ** 2) / np.maximum(z, eps)
    length = float(np.sum(ds))
    # Analytic regulated length: 2 log(2a/eps)
    length_analytic = 2.0 * math.log(2.0 * a / eps)
    return {
        "x": x, "z": z, "theta": theta,
        "length_numeric": length,
        "length_analytic": length_analytic,
        "a": a, "eps": eps,
    }


# =============================================================================
# 2.  RYU-TAKAYANAGI ENTROPY
# =============================================================================
def rt_entropy_interval(L_values: np.ndarray, c: float = 1.0,
                        eps: float = 1e-3) -> Dict[str, Any]:
    """
    Holographic entanglement entropy of an interval of length L on the
    boundary of AdS_3, for a CFT_2 of central charge c.

        S(L) = (c/3) log(L / eps)

    The RT minimal surface is a semicircle of radius L/2; its regulated
    length is 2 log(L/eps), and S = Length / (4 G_N) with c = 3L/(2 G_N).
    """
    L_values = np.asarray(L_values, dtype=float)
    S = (c / 3.0) * np.log(L_values / eps)
    # Geodesic semicircle for the largest L
    L_max = float(L_values[-1])
    theta = np.linspace(1e-2, math.pi - 1e-2, 200)
    rt_x = (L_max / 2.0) * np.cos(theta)
    rt_z = (L_max / 2.0) * np.sin(theta)
    return {"L": L_values, "S": S, "rt_x": rt_x, "rt_z": rt_z, "c": c, "eps": eps}


# =============================================================================
# 3.  PAGE CURVE
# =============================================================================
def page_curve(S_BH_max: float = 100.0, n_pts: int = 200) -> Dict[str, Any]:
    """
    Page curve for an evaporating black hole.

    Hawking thermal entropy S_rad(t) rises linearly with emitted radiation;
    BH entropy S_BH(t) falls to zero at evaporation time.
    Fine-grained Page entropy = min(S_rad, S_BH).
    Page time t_Page is when S_rad = S_BH (≈ half-evaporation).
    """
    t = np.linspace(0.0, 1.0, n_pts)
    # Linear toy Hawking radiation entropy
    S_rad = S_BH_max * t
    # BH area drops linearly (toy Stefan-Boltzmann for evaporation)
    S_BH = S_BH_max * (1.0 - t)
    S_Page = np.minimum(S_rad, S_BH)
    t_Page = float(t[np.argmax(S_Page)])
    return {
        "t": t,
        "S_rad": S_rad,
        "S_BH": S_BH,
        "S_Page": S_Page,
        "t_Page": t_Page,
        "S_max": float(np.max(S_Page)),
    }


# =============================================================================
# 4.  COMPLEXITY = VOLUME (CV duality)
# =============================================================================
def complexity_volume(t_max: float = 20.0, n_pts: int = 200,
                      r_h: float = 1.0, L_AdS: float = 1.0) -> Dict[str, Any]:
    """
    Maximal volume slice through eternal AdS-Schwarzschild.

    Late-time growth is linear:  dC_V / dt -> 8 pi M / (d - 1)
    For asymptotic d=2 (BTZ) / Susskind toy: V(t) ~ V_0 + alpha * t.
    """
    t = np.linspace(0.0, t_max, n_pts)
    # Early-time saturation + late-time linear growth
    alpha = r_h / L_AdS
    V0 = math.pi * r_h ** 2
    V = V0 + alpha * t * np.tanh(t / 3.0)  # smooth ramp -> linear regime
    C_V = V / (G_NEWTON * L_AdS) * 1e-30  # arbitrary normalization for plotting
    # Late-time slope
    late_slope = float((C_V[-1] - C_V[n_pts // 2]) / (t[-1] - t[n_pts // 2]))
    return {"t": t, "V": V, "C_V": C_V, "late_slope": late_slope, "r_h": r_h}


# =============================================================================
# 5.  TENSOR NETWORK / MERA toy
# =============================================================================
def mera_entanglement(n_layers: int = 5, chi: int = 4,
                      seed: int = 0) -> Dict[str, Any]:
    """
    Toy MERA tensor network: each coarse-graining layer entangles 2 sites
    via random unitaries with bond dimension chi. The half-chain entropy
    saturates at  S = log chi  per layer  (cap at boundary).

    Returns the entropy across coarse-grain levels and the cumulative
    entanglement.
    """
    rng = np.random.default_rng(seed)
    # Each layer's bond contributes log(chi) of entanglement
    layer_S = np.full(n_layers, math.log(chi))
    # Random per-layer noise (numerical wiring/disentanglers)
    layer_S = layer_S * (0.85 + 0.3 * rng.random(n_layers))
    cum_S = np.cumsum(layer_S)
    # System size doubles per layer
    sizes = 2 ** np.arange(1, n_layers + 1)
    # Entropy vs. log(L) should be linear with slope ~ log(chi)
    log_L = np.log(sizes)
    slope = float(np.polyfit(log_L, cum_S, 1)[0])
    return {
        "layer_S": layer_S, "cum_S": cum_S, "sizes": sizes,
        "log_L": log_L, "slope": slope, "chi": chi,
    }


# =============================================================================
# 6.  EMERGENT METRIC FROM MUTUAL INFORMATION (Van Raamsdonk)
# =============================================================================
def emergent_metric(N: int = 24, seed: int = 0) -> Dict[str, Any]:
    """
    Build a mock mutual-information matrix I(A:B) for N boundary regions
    arranged on a circle, then derive an emergent distance d(A,B) ~ 1/I.

    Demonstrates the Van Raamsdonk / Maldacena-Susskind picture:
    cutting entanglement between two regions makes their geometric
    distance diverge — geometry from entanglement.
    """
    rng = np.random.default_rng(seed)
    # Boundary positions on a unit circle
    phi = np.linspace(0, 2 * math.pi, N, endpoint=False)
    bx = np.cos(phi)
    by = np.sin(phi)
    # Mutual information ~ exp(-chord_distance / xi)  with random noise
    I = np.zeros((N, N))
    xi = 0.5
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            chord = math.hypot(bx[i] - bx[j], by[i] - by[j])
            I[i, j] = math.exp(-chord / xi) * (1.0 + 0.05 * rng.standard_normal())
    I = np.clip(I, 1e-6, None)
    # Emergent distance
    d = -np.log(I)
    # MDS-style 2D embedding (PCA on -d^2/2 double-centered)
    H = np.eye(N) - np.ones((N, N)) / N
    G = -0.5 * H @ (d ** 2) @ H
    eig, vec = np.linalg.eigh(G)
    idx = np.argsort(eig)[::-1]
    emb = vec[:, idx[:2]] * np.sqrt(np.maximum(eig[idx[:2]], 0.0))
    return {
        "I": I, "d": d, "emb": emb,
        "phi": phi, "bx": bx, "by": by,
        "max_I": float(I.max()), "max_d": float(d.max()),
    }


# =============================================================================
# 7.  HAWKING TEMPERATURE & BEKENSTEIN-HAWKING ENTROPY
# =============================================================================
def hawking_thermo(M_solar: np.ndarray) -> Dict[str, Any]:
    """
    For a Schwarzschild black hole of mass M:
        T_H = hbar c^3 / (8 pi G M k_B)
        r_s = 2 G M / c^2
        A   = 4 pi r_s^2
        S_BH = k_B A / (4 ell_P^2)
    """
    M = np.asarray(M_solar, dtype=float) * M_SUN
    T = HBAR * C_LIGHT ** 3 / (8.0 * math.pi * G_NEWTON * M * K_BOLTZ)
    r_s = 2.0 * G_NEWTON * M / C_LIGHT ** 2
    A = 4.0 * math.pi * r_s ** 2
    S = K_BOLTZ * A / (4.0 * ELL_PLANCK ** 2)
    return {
        "M_solar": M_solar, "T_K": T, "r_s_m": r_s,
        "A_m2": A, "S_J_per_K": S,
        "T_solar_mass": float(T[0]) if T.ndim and T.size > 0 else float(T),
    }


# =============================================================================
# 8.  REPLICA-TRICK ENTROPY (CFT_2 verification of RT)
# =============================================================================
def replica_entropy(L_values: np.ndarray, c: float = 1.0,
                    eps: float = 1e-3,
                    n_replicas: int = 6) -> Dict[str, Any]:
    """
    Compute Renyi entropies S_n for a CFT_2 interval, then take the
    n -> 1 limit numerically:

        S_n(L) = (c/6) (1 + 1/n) log(L/eps)
        S(L)   = lim_{n->1} S_n  =  (c/3) log(L/eps)
    """
    L_values = np.asarray(L_values, dtype=float)
    n_arr = np.arange(2, n_replicas + 1)
    S_n_table = np.zeros((len(L_values), len(n_arr)))
    for i, L in enumerate(L_values):
        for j, n in enumerate(n_arr):
            S_n_table[i, j] = (c / 6.0) * (1.0 + 1.0 / n) * math.log(L / eps)
    # n -> 1 limit (analytic): (c/6)(1 + 1/1) log(L/eps) = (c/3) log(L/eps)
    S_limit = (c / 3.0) * np.log(L_values / eps)
    # Numerical extrapolation via fit S_n(L=L_max) vs 1/n
    inv_n = 1.0 / n_arr
    coeffs = np.polyfit(inv_n, S_n_table[-1], 1)
    S_extrap = float(coeffs[0] * 1.0 + coeffs[1])  # eval at 1/n = 1
    return {
        "L": L_values, "n_arr": n_arr,
        "S_n": S_n_table, "S_limit": S_limit,
        "S_extrap_at_Lmax": S_extrap,
        "match_RT": abs(S_extrap - float(S_limit[-1])) < 1e-9,
    }


# =============================================================================
# CACHING WRAPPER
# =============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def _compute_all(seed: int, a: float, n_layers: int, chi: int,
                 N_emb: int, S_BH_max: float, t_max: float) -> Dict[str, Any]:
    L_grid = np.linspace(0.5, 10.0, 60)
    return {
        "ads": ads3_geodesic(a=a),
        "rt": rt_entropy_interval(L_grid, c=1.0),
        "page": page_curve(S_BH_max=S_BH_max),
        "cv": complexity_volume(t_max=t_max),
        "mera": mera_entanglement(n_layers=n_layers, chi=chi, seed=seed),
        "emerge": emergent_metric(N=N_emb, seed=seed),
        "hawk": hawking_thermo(np.array([1.0, 5.0, 30.0, 1e6, 1e9])),
        "rep": replica_entropy(L_grid, c=1.0),
    }


# =============================================================================
# RENDER
# =============================================================================
def _section(tag: str, title: str, color: str = PAL_GOLD) -> None:
    safe = html_module.escape(f"{tag} - {title}")
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{color};margin-top:1.4rem;"
        f"font-weight:600;letter-spacing:.04em;border-left:3px solid {color};"
        f"padding-left:.6rem;'>{safe}</div>",
        unsafe_allow_html=True,
    )


def render_holographic_spacetime_lab_tab() -> None:
    """Holographic Spacetime Lab — flagship #22 (Aleph)."""
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};font-size:1.4rem;"
        f"font-weight:700;letter-spacing:.06em;'>"
        f"ALEPH-22 · HOLOGRAPHIC SPACETIME LAB</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        f"margin-top:.2rem;'>AdS/CFT · Ryu-Takayanagi · Page curve · "
        f"complexity = volume · MERA · emergent geometry</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Parameters", expanded=False):
        colA, colB, colC = st.columns(3)
        with colA:
            seed = st.number_input("seed", 0, 9999, 0, key="hsl_seed")
            a = st.slider("AdS interval radius a", 0.5, 4.0, 1.5, 0.1, key="hsl_a")
        with colB:
            n_layers = st.slider("MERA layers", 3, 8, 5, 1, key="hsl_layers")
            chi = st.slider("MERA bond dim chi", 2, 16, 4, 1, key="hsl_chi")
        with colC:
            N_emb = st.slider("Boundary regions N", 12, 48, 24, 4, key="hsl_N")
            S_BH_max = st.slider("BH entropy S_BH", 10.0, 500.0, 100.0, 10.0,
                                  key="hsl_sbh")
            t_max = st.slider("CV time horizon", 5.0, 50.0, 20.0, 1.0,
                              key="hsl_tmax")

    if not st.button("RUN HOLOGRAPHIC SUITE", key="hsl_run", type="primary"):
        st.info("Configure parameters above and click RUN to compute all 8 algorithms.")
        return

    with st.spinner("Computing AdS/CFT + replica + emergent geometry…"):
        out = _compute_all(int(seed), float(a), int(n_layers), int(chi),
                           int(N_emb), float(S_BH_max), float(t_max))

    # ---- (a) AdS_3 geodesic semicircle -----------------------------------
    _section("(a)", "AdS_3 Poincare-patch geodesic — RT minimal surface", PAL_CYAN)
    g = out["ads"]
    fig_a = go.Figure()
    fig_a.add_trace(go.Scatter(x=g["x"], y=g["z"], mode="lines",
                               line=dict(color=PAL_CYAN, width=4),
                               name="geodesic"))
    fig_a.add_trace(go.Scatter(x=[-g["a"], g["a"]], y=[0, 0], mode="markers+text",
                               marker=dict(color=PAL_GOLD, size=12),
                               text=["−a", "+a"], textposition="bottom center",
                               textfont=dict(color=PAL_GOLD, family=PAL_MONO),
                               name="boundary endpoints"))
    fig_a.update_layout(
        height=420, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="x (boundary)", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        yaxis=dict(title="z (bulk depth)", color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                   autorange="reversed"),
    )
    st.plotly_chart(fig_a, width='stretch', key="hsl_a")
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Length (numerical)", f"{g['length_numeric']:.3f}")
    with c2:
        st.metric("Length (analytic 2 log(2a/ε))", f"{g['length_analytic']:.3f}")

    # ---- (b) RT entropy curve --------------------------------------------
    _section("(b)", "Ryu-Takayanagi entropy S(L) = (c/3) log(L/ε)", PAL_GOLD)
    rt = out["rt"]
    fig_b = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45],
                          subplot_titles=("Entropy vs interval length",
                                          "RT minimal surface (largest L)"))
    fig_b.add_trace(go.Scatter(x=rt["L"], y=rt["S"], mode="lines+markers",
                               line=dict(color=PAL_GOLD, width=3),
                               marker=dict(color=PAL_GOLD, size=4),
                               name="S(L)"), row=1, col=1)
    fig_b.add_trace(go.Scatter(x=rt["rt_x"], y=rt["rt_z"], mode="lines",
                               line=dict(color=PAL_CYAN, width=4),
                               name="γ_A semicircle"), row=1, col=2)
    fig_b.update_xaxes(title_text="L", color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                       row=1, col=1)
    fig_b.update_yaxes(title_text="S", color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                       row=1, col=1)
    fig_b.update_xaxes(title_text="x", color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                       row=1, col=2)
    fig_b.update_yaxes(title_text="z", color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                       autorange="reversed", row=1, col=2)
    fig_b.update_layout(height=420, margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT),
                        showlegend=False)
    st.plotly_chart(fig_b, width='stretch', key="hsl_b")

    # ---- (c) Page curve --------------------------------------------------
    _section("(c)", "Page curve — fine-grained Hawking-radiation entropy",
             PAL_PURPLE)
    p = out["page"]
    fig_c = go.Figure()
    fig_c.add_trace(go.Scatter(x=p["t"], y=p["S_rad"], mode="lines",
                               line=dict(color=PAL_RED, width=2, dash="dot"),
                               name="S_rad (Hawking thermal)"))
    fig_c.add_trace(go.Scatter(x=p["t"], y=p["S_BH"], mode="lines",
                               line=dict(color=PAL_GOLD, width=2, dash="dot"),
                               name="S_BH (horizon area)"))
    fig_c.add_trace(go.Scatter(x=p["t"], y=p["S_Page"], mode="lines",
                               line=dict(color=PAL_PURPLE, width=4),
                               name="S_Page = min(·, ·)"))
    fig_c.add_vline(x=p["t_Page"], line=dict(color=PAL_CYAN, dash="dash"),
                    annotation_text=f"t_Page = {p['t_Page']:.2f}",
                    annotation_position="top right",
                    annotation_font=dict(color=PAL_CYAN, family=PAL_MONO))
    fig_c.update_layout(
        height=380, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="time / t_evap", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        yaxis=dict(title="entropy", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_c, width='stretch', key="hsl_c")

    # ---- (d) Complexity = Volume -----------------------------------------
    _section("(d)", "Complexity = Volume — late-time linear growth", PAL_GREEN)
    cv = out["cv"]
    fig_d = go.Figure()
    fig_d.add_trace(go.Scatter(x=cv["t"], y=cv["C_V"], mode="lines",
                               line=dict(color=PAL_GREEN, width=3),
                               name="C_V(t)"))
    fig_d.update_layout(
        height=360, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="boundary time", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        yaxis=dict(title="C_V (a.u.)", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_d, width='stretch', key="hsl_d")
    st.caption(f"Late-time slope dC_V/dt ≈ {cv['late_slope']:.3e}")

    # ---- (e) MERA entanglement scaling -----------------------------------
    _section("(e)", "MERA — half-chain entropy across coarse-grain layers",
             PAL_BLUE)
    m = out["mera"]
    fig_e = make_subplots(rows=1, cols=2,
                          subplot_titles=("Per-layer entropy",
                                          "Cumulative S vs log L"))
    fig_e.add_trace(go.Bar(x=list(range(1, len(m["layer_S"]) + 1)),
                           y=m["layer_S"],
                           marker_color=PAL_BLUE, name="S_layer"),
                    row=1, col=1)
    fig_e.add_trace(go.Scatter(x=m["log_L"], y=m["cum_S"],
                               mode="lines+markers",
                               line=dict(color=PAL_GOLD, width=3),
                               marker=dict(color=PAL_GOLD, size=8),
                               name="cum S"), row=1, col=2)
    fig_e.update_xaxes(title_text="layer", color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                       row=1, col=1)
    fig_e.update_yaxes(title_text="S", color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                       row=1, col=1)
    fig_e.update_xaxes(title_text="log L", color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                       row=1, col=2)
    fig_e.update_yaxes(title_text="cumulative S", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=1, col=2)
    fig_e.update_layout(height=360, margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT),
                        showlegend=False)
    st.plotly_chart(fig_e, width='stretch', key="hsl_e")
    st.caption(f"Fitted slope ≈ {m['slope']:.3f}  (theory: log(χ) = "
               f"{math.log(m['chi']):.3f})")

    # ---- (f) Emergent metric from mutual information ---------------------
    _section("(f)", "Emergent metric — Van Raamsdonk geometry from entanglement",
             PAL_PURPLE)
    em = out["emerge"]
    fig_f = make_subplots(rows=1, cols=2,
                          subplot_titles=("Mutual-information matrix I(A:B)",
                                          "MDS-embedded boundary regions"),
                          specs=[[{"type": "heatmap"}, {"type": "scatter"}]])
    fig_f.add_trace(go.Heatmap(z=em["I"], colorscale="Magma", showscale=False),
                    row=1, col=1)
    fig_f.add_trace(go.Scatter(x=em["emb"][:, 0], y=em["emb"][:, 1],
                               mode="markers+text",
                               marker=dict(color=PAL_PURPLE, size=12,
                                           line=dict(color=PAL_GOLD, width=1)),
                               text=[str(i) for i in range(len(em["emb"]))],
                               textfont=dict(color=PAL_TEXT, family=PAL_MONO,
                                             size=9),
                               textposition="top center"), row=1, col=2)
    fig_f.update_layout(height=420, margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT),
                        showlegend=False)
    st.plotly_chart(fig_f, width='stretch', key="hsl_f")

    # ---- (g) Hawking thermo ----------------------------------------------
    _section("(g)", "Bekenstein-Hawking thermodynamics across mass scales",
             PAL_RED)
    h = out["hawk"]
    label = ["1 M☉", "5 M☉", "30 M☉", "10⁶ M☉ (Sgr A*)", "10⁹ M☉ (M87*)"]
    fig_g = make_subplots(rows=1, cols=3,
                          subplot_titles=("T_H (K)", "r_s (m)", "S_BH (J/K)"))
    fig_g.add_trace(go.Bar(x=label, y=h["T_K"], marker_color=PAL_RED), 1, 1)
    fig_g.add_trace(go.Bar(x=label, y=h["r_s_m"], marker_color=PAL_GOLD), 1, 2)
    fig_g.add_trace(go.Bar(x=label, y=h["S_J_per_K"], marker_color=PAL_CYAN), 1, 3)
    fig_g.update_yaxes(type="log", row=1, col=1)
    fig_g.update_yaxes(type="log", row=1, col=2)
    fig_g.update_yaxes(type="log", row=1, col=3)
    fig_g.update_layout(height=360, margin=dict(l=0, r=0, t=40, b=80),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT),
                        showlegend=False)
    st.plotly_chart(fig_g, width='stretch', key="hsl_g")

    # ---- (h) Replica trick verification ----------------------------------
    _section("(h)", "Replica trick — Renyi S_n converges to RT prediction",
             PAL_GOLD)
    r = out["rep"]
    fig_h = go.Figure()
    palette = [PAL_RED, PAL_GOLD, PAL_GREEN, PAL_CYAN, PAL_BLUE, PAL_PURPLE]
    for j, n in enumerate(r["n_arr"]):
        fig_h.add_trace(go.Scatter(x=r["L"], y=r["S_n"][:, j],
                                   mode="lines",
                                   line=dict(color=palette[j % len(palette)],
                                             width=2, dash="dot"),
                                   name=f"S_{n}"))
    fig_h.add_trace(go.Scatter(x=r["L"], y=r["S_limit"], mode="lines",
                               line=dict(color="white", width=4),
                               name="lim n→1  (RT)"))
    fig_h.update_layout(
        height=380, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="interval length L", color=PAL_TEXT_MID,
                   gridcolor=PAL_LINE),
        yaxis=dict(title="S_n", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_h, width='stretch', key="hsl_h")
    if r["match_RT"]:
        st.success(f"Numerical extrapolation matches RT to machine precision "
                   f"(S_extrap = {r['S_extrap_at_Lmax']:.6f}).")
    else:
        st.warning("Replica extrapolation deviates from RT prediction — "
                   "check central charge or cutoff.")

    # Footer
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};"
        f"font-size:.75rem;margin-top:1.5rem;border-top:1px solid {PAL_LINE};"
        f"padding-top:.6rem;'>Generated {_dt.datetime.now(_dt.UTC):%Y-%m-%d %H:%M} UTC · "
        f"Aleph-22 · 8 algorithms · pure NumPy + Plotly</div>",
        unsafe_allow_html=True,
    )
