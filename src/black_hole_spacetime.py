"""
Black Hole Spacetime — Schwarzschild geometry visualizer.

Pure-NumPy general relativity around a non-rotating Schwarzschild black hole:

  ds² = -(1 - r_s/r) c²dt² + (1 - r_s/r)⁻¹ dr² + r²(dθ² + sin²θ dφ²)

with r_s = 2GM/c² (event horizon).

Six articulated views:
  (a) Flamm's paraboloid embedding diagram: z(r) = 2√(r_s(r - r_s)) for r > r_s.
      Renders the curvature of space at constant t and θ=π/2.
  (b) Geodesic integration of light rays (impact parameter sweep) using
      the orbit equation:  d²u/dφ² + u = 3 r_s u² / 2,  u = r_s/r.
      Captured rays plunge into the BH; deflected rays escape.
  (c) Photon ring + ISCO + ergosphere: characteristic radii
        r_ph = 1.5 r_s   (photon sphere)
        r_ISCO = 3 r_s   (innermost stable circular orbit)
      drawn as concentric circles + 3D rings.
  (d) Tidal force visualization: |a_tidal| = (2GM/r³)|Δr| along radial
      direction across a probe rod, plotted as r vs |a|.
  (e) Time dilation factor √(1 - r_s/r) vs r.
  (f) Effective potential V_eff(r) for massive test-particle orbits at
      different L/(mc·r_s) ratios — shows ISCO emerging as inflection.
"""

from __future__ import annotations

import datetime as _dt
import logging
import math
from typing import List, Tuple

import numpy as np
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


# ============================================================================
# Schwarzschild geometry
# ============================================================================
def flamm_paraboloid(r: np.ndarray, r_s: float) -> np.ndarray:
    """z(r) = 2√(r_s · (r - r_s)) for r ≥ r_s."""
    safe_r = np.maximum(r, r_s)
    return 2.0 * np.sqrt(r_s * (safe_r - r_s))


def time_dilation(r: np.ndarray, r_s: float) -> np.ndarray:
    """dτ/dt = √(1 - r_s/r) at radius r (for stationary observer)."""
    return np.sqrt(np.clip(1.0 - r_s / np.maximum(r, 1e-9), 0.0, 1.0))


def tidal_acceleration(r: np.ndarray, r_s: float, dr: float = 1.0) -> np.ndarray:
    """|a_tidal| = (2 G M / r³) · dr = (r_s · c² / r³) · dr (in geometrized units c=G=1)."""
    return r_s / np.maximum(r, 1e-9) ** 3 * dr


def effective_potential(r: np.ndarray, r_s: float, L: float) -> np.ndarray:
    """
    V_eff(r) for a massive test particle in Schwarzschild geometry:
        V_eff² = (1 - r_s/r) · (1 + L²/r²)
    Returns V_eff (positive root).
    """
    factor = (1.0 - r_s / np.maximum(r, 1e-9)) * (1.0 + L * L / np.maximum(r, 1e-9) ** 2)
    return np.sqrt(np.maximum(factor, 0.0))


# ============================================================================
# Photon orbit ODE: d²u/dφ² + u = (3/2) r_s u²
# ============================================================================
def integrate_photon_orbit(
    impact_parameter: float, r_s: float,
    n_steps: int = 800, phi_max: float = 6 * math.pi,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    Integrate the photon orbit equation in u = r_s / r, parametrized by φ.

    Initial condition: photon at infinity (u=0) with du/dφ = -1/b
    where b is the impact parameter (in units of r_s).

    Returns (r_array, phi_array, captured_flag).
    """
    dphi = phi_max / n_steps
    # Incoming photon from infinity: u → 0⁺, du/dφ = +1/b (so u increases as φ grows)
    u = 1e-6
    du = 1.0 / max(1e-9, impact_parameter)  # geometric units r_s = 1
    phi = 0.0
    rs = []
    phis = []
    captured = False
    for _ in range(n_steps):
        # RK4 on (u, du)
        def f(u_, du_):
            return du_, -u_ + 1.5 * u_ * u_

        k1u, k1d = f(u, du)
        k2u, k2d = f(u + 0.5 * dphi * k1u, du + 0.5 * dphi * k1d)
        k3u, k3d = f(u + 0.5 * dphi * k2u, du + 0.5 * dphi * k2d)
        k4u, k4d = f(u + dphi * k3u, du + dphi * k3d)
        u = u + dphi * (k1u + 2 * k2u + 2 * k3u + k4u) / 6
        du = du + dphi * (k1d + 2 * k2d + 2 * k3d + k4d) / 6
        phi += dphi
        if u >= 1.0 - 1e-3:  # crossed event horizon (r ≤ r_s)
            captured = True
            break
        if u <= 0:  # escaped to infinity
            break
        # r in units of r_s
        r = 1.0 / u
        rs.append(r)
        phis.append(phi)
    return np.array(rs), np.array(phis), captured


# ============================================================================
# Streamlit UI
# ============================================================================
def render_black_hole_spacetime_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "● BLACK HOLE SPACETIME</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Schwarzschild geometry · Flamm's paraboloid · photon geodesics · "
        "ISCO + photon ring · time dilation · tidal forces.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        M_solar = st.slider("Mass (M_solar)", 1.0, 1e9, 10.0, format="%.1f", key="bh_m",
                             help="Black hole mass in solar masses (log scale)")
        r_max = st.slider("Outer r (in r_s)", 5.0, 60.0, 20.0, 1.0, key="bh_rmax")
    with c2:
        n_rays = st.slider("# photon rays", 5, 30, 15, key="bh_rays")
        b_min = st.slider("Min impact param b/r_s", 1.5, 5.0, 2.0, 0.1, key="bh_bmin")
        b_max = st.slider("Max impact param b/r_s", 3.0, 10.0, 6.0, 0.5, key="bh_bmax")
    with c3:
        L_orbit = st.slider("Angular momentum L/(mc·r_s)", 1.0, 5.0, 2.0, 0.1, key="bh_L")
        n_grid = st.select_slider("3D grid", options=[40, 60, 80, 120], value=60, key="bh_grid")

    if not st.button("Compute spacetime", key="bh_run", type="primary"):
        st.info("Heavy: photon geodesic integration + Flamm embedding + effective potential.")
        return

    # In geometric units, r_s = 1. Physical scaling for display only.
    r_s = 1.0
    G = 6.674e-11; c = 2.998e8; M_sun = 1.989e30
    r_s_meters = 2 * G * M_solar * M_sun / c ** 2
    r_s_km = r_s_meters / 1000

    # ─── Compute geometry ─────────────────────────────────────────────
    r_grid = np.linspace(r_s * 1.001, r_max, int(n_grid))
    td = time_dilation(r_grid, r_s)
    tidal = tidal_acceleration(r_grid, r_s)

    # Photon orbits
    bs = np.linspace(b_min, b_max, int(n_rays))
    orbits: List[Tuple[np.ndarray, np.ndarray, bool, float]] = []
    n_captured = 0
    for b in bs:
        rs_arr, phi_arr, captured = integrate_photon_orbit(float(b), r_s)
        orbits.append((rs_arr, phi_arr, captured, float(b)))
        if captured:
            n_captured += 1

    # Critical impact parameter for capture: b_c = 3√3/2 · r_s ≈ 2.598
    b_critical = 3 * math.sqrt(3) / 2

    # KPIs
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("r_s (Schwarzschild)", f"{r_s_km:.2g} km", delta=f"M={M_solar} M☉")
    k2.metric("Photon sphere", "1.5 r_s")
    k3.metric("ISCO", "3.0 r_s")
    k4.metric("b_critical", f"{b_critical:.4f} r_s", delta="3√3/2")
    k5.metric("Captured rays", f"{n_captured}/{n_rays}")
    k6.metric("Hawking T (M)", f"~{6.17e-8 / M_solar:.2e} K")

    # ─── (a) Flamm's paraboloid 3D ─────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(a) FLAMM PARABOLOID — embedded curvature</div>",
        unsafe_allow_html=True,
    )
    n_phi = 60
    phi = np.linspace(0, 2 * math.pi, n_phi)
    R, PHI = np.meshgrid(r_grid, phi)
    Z = flamm_paraboloid(R, r_s)
    X = R * np.cos(PHI)
    Y = R * np.sin(PHI)
    # Color by time dilation factor
    surface_color = time_dilation(R, r_s)
    fig_a = go.Figure(data=[
        go.Surface(x=X, y=Y, z=-Z, surfacecolor=surface_color,
                   colorscale="Plasma", cmin=0, cmax=1,
                   showscale=True, colorbar=dict(title="dτ/dt"),
                   lighting=dict(ambient=0.5, diffuse=0.7, specular=0.2)),
    ])
    # Event-horizon ring
    th = np.linspace(0, 2 * math.pi, 60)
    fig_a.add_trace(go.Scatter3d(
        x=r_s * np.cos(th), y=r_s * np.sin(th), z=np.zeros_like(th),
        mode="lines", line=dict(color=PAL_RED, width=8),
        name="event horizon (r = r_s)",
    ))
    # Photon sphere
    rp = 1.5 * r_s
    z_ph = -flamm_paraboloid(np.array([rp]), r_s)[0]
    fig_a.add_trace(go.Scatter3d(
        x=rp * np.cos(th), y=rp * np.sin(th), z=z_ph * np.ones_like(th),
        mode="lines", line=dict(color=PAL_GOLD, width=4, dash="dash"),
        name="photon sphere (1.5 r_s)",
    ))
    # ISCO
    risco = 3.0 * r_s
    z_isco = -flamm_paraboloid(np.array([risco]), r_s)[0]
    fig_a.add_trace(go.Scatter3d(
        x=risco * np.cos(th), y=risco * np.sin(th), z=z_isco * np.ones_like(th),
        mode="lines", line=dict(color=PAL_CYAN, width=3, dash="dot"),
        name="ISCO (3 r_s)",
    ))
    fig_a.update_layout(
        height=620, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(title="x / r_s", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(title="y / r_s", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(title="z embedding", color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            aspectratio=dict(x=1, y=1, z=0.6),
            camera=dict(eye=dict(x=1.5, y=1.5, z=0.8)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_a, width='stretch', key="bh_a")

    # ─── (b) Photon geodesic orbits 2D + 3D ─────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(b) PHOTON GEODESICS (impact-parameter sweep)</div>",
        unsafe_allow_html=True,
    )
    fig_b = go.Figure()
    # Event horizon
    fig_b.add_shape(type="circle", x0=-r_s, x1=r_s, y0=-r_s, y1=r_s,
                     line=dict(color=PAL_RED, width=3),
                     fillcolor="rgba(255,111,111,0.5)")
    # Photon sphere
    fig_b.add_shape(type="circle", x0=-1.5*r_s, x1=1.5*r_s, y0=-1.5*r_s, y1=1.5*r_s,
                     line=dict(color=PAL_GOLD, dash="dash", width=2))
    # Each orbit
    for rs_arr, phi_arr, captured, b in orbits:
        if len(rs_arr) < 2:
            continue
        x = rs_arr * np.cos(phi_arr)
        y = rs_arr * np.sin(phi_arr)
        # Color by capture status
        color = PAL_RED if captured else PAL_CYAN
        fig_b.add_trace(go.Scatter(
            x=x, y=y, mode="lines",
            line=dict(color=color, width=1.8),
            name=f"b={b:.2f} {'captured' if captured else 'escaped'}",
            hovertemplate=f"b={b:.2f}<br>r=%{{customdata:.2f}}<extra></extra>",
            customdata=rs_arr,
        ))
    fig_b.update_layout(
        height=560, margin=dict(l=20, r=20, t=10, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(scaleanchor="y", scaleratio=1, title="x / r_s",
                    range=[-r_max*0.7, r_max*0.7], gridcolor=PAL_LINE),
        yaxis=dict(title="y / r_s", range=[-r_max*0.7, r_max*0.7], gridcolor=PAL_LINE),
        showlegend=True,
        legend=dict(font=dict(size=9), itemsizing="constant"),
    )
    st.plotly_chart(fig_b, width='stretch', key="bh_b")

    # ─── (c) Time dilation + tidal force ───────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(c) TIME DILATION & TIDAL FORCE</div>",
        unsafe_allow_html=True,
    )
    fig_c = make_subplots(rows=1, cols=2,
                           subplot_titles=("Time dilation √(1 - r_s/r)", "Tidal acceleration ∝ 1/r³"))
    fig_c.add_trace(go.Scatter(x=r_grid, y=td, mode="lines",
                                line=dict(color=PAL_CYAN, width=2),
                                fill="tozeroy", fillcolor="rgba(94,224,255,0.18)",
                                showlegend=False),
                     row=1, col=1)
    fig_c.add_shape(type="line", x0=r_s, x1=r_s, y0=0, y1=1.0,
                     line=dict(color=PAL_RED, dash="dash", width=2), row=1, col=1)
    fig_c.add_trace(go.Scatter(x=r_grid, y=tidal, mode="lines",
                                line=dict(color=PAL_GOLD, width=2),
                                showlegend=False),
                     row=1, col=2)
    fig_c.update_xaxes(title="r / r_s", row=1, col=1, gridcolor=PAL_LINE)
    fig_c.update_yaxes(title="dτ/dt", row=1, col=1, gridcolor=PAL_LINE)
    fig_c.update_xaxes(title="r / r_s", row=1, col=2, gridcolor=PAL_LINE, type="log")
    fig_c.update_yaxes(title="|a_tidal| · dr", row=1, col=2, gridcolor=PAL_LINE, type="log")
    fig_c.update_layout(
        height=420, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_c, width='stretch', key="bh_c")

    # ─── (d) Effective potential V_eff(r) ──────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(d) EFFECTIVE POTENTIAL — orbit barriers + ISCO</div>",
        unsafe_allow_html=True,
    )
    fig_d = go.Figure()
    L_values = [1.0, 1.5, 2.0, 2.5, 3.0, L_orbit]
    cols_L = [PAL_CYAN, PAL_GREEN, PAL_GOLD, PAL_PURPLE, PAL_RED, "#fff"]
    for L_v, col_L in zip(L_values, cols_L):
        V = effective_potential(r_grid, r_s, L_v)
        is_user = abs(L_v - L_orbit) < 1e-3
        fig_d.add_trace(go.Scatter(
            x=r_grid, y=V, mode="lines",
            line=dict(color=col_L, width=3 if is_user else 1.5,
                      dash=None if is_user else "dot"),
            name=f"L = {L_v}{'  (user)' if is_user else ''}",
        ))
    # Mark ISCO
    fig_d.add_shape(type="line", x0=3.0, x1=3.0, y0=0, y1=1.5,
                     line=dict(color=PAL_RED, dash="dash", width=2))
    fig_d.update_xaxes(title="r / r_s", gridcolor=PAL_LINE)
    fig_d.update_yaxes(title="V_eff", gridcolor=PAL_LINE)
    fig_d.update_layout(
        height=420, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_d, width='stretch', key="bh_d")

    # ─── (e) 3D photon-sphere ring ─────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(e) 3D RING SYSTEM — event horizon + photon sphere + ISCO</div>",
        unsafe_allow_html=True,
    )
    fig_e = go.Figure()
    # Event horizon sphere
    u = np.linspace(0, 2 * np.pi, 40)
    v = np.linspace(0, np.pi, 20)
    XS = r_s * np.outer(np.cos(u), np.sin(v))
    YS = r_s * np.outer(np.sin(u), np.sin(v))
    ZS = r_s * np.outer(np.ones_like(u), np.cos(v))
    fig_e.add_trace(go.Surface(
        x=XS, y=YS, z=ZS, colorscale=[[0, "#000"], [1, "#1a1a1a"]],
        showscale=False, opacity=0.95,
    ))
    # Rings
    for r_ring, label, col in [
        (1.5 * r_s, "photon sphere", PAL_GOLD),
        (3.0 * r_s, "ISCO", PAL_CYAN),
        (6.0 * r_s, "marginally bound", PAL_PURPLE),
    ]:
        for incl in [0, math.pi/4, math.pi/2]:
            ring_u = np.linspace(0, 2*np.pi, 60)
            x = r_ring * np.cos(ring_u)
            y = r_ring * np.sin(ring_u) * math.cos(incl)
            z = r_ring * np.sin(ring_u) * math.sin(incl)
            fig_e.add_trace(go.Scatter3d(
                x=x, y=y, z=z, mode="lines",
                line=dict(color=col, width=3),
                showlegend=(incl == 0), name=label if incl == 0 else None,
                hoverinfo="skip",
            ))
    fig_e.update_layout(
        height=580, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            aspectratio=dict(x=1, y=1, z=1),
            camera=dict(eye=dict(x=1.5, y=1.5, z=0.9)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_e, width='stretch', key="bh_e")

    # ─── (f) Capture cross-section vs b ────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(f) CAPTURE STATUS vs IMPACT PARAMETER</div>",
        unsafe_allow_html=True,
    )
    fig_f = go.Figure()
    bs_plot = [b for _, _, _, b in orbits]
    captured_flags = [1 if c else 0 for _, _, c, _ in orbits]
    fig_f.add_trace(go.Scatter(
        x=bs_plot, y=captured_flags, mode="markers+lines",
        marker=dict(size=10,
                    color=[PAL_RED if c else PAL_CYAN for c in captured_flags],
                    line=dict(color=PAL_LINE, width=1)),
        line=dict(color=PAL_GOLD, dash="dot", width=1),
        showlegend=False,
    ))
    fig_f.add_shape(type="line", x0=b_critical, x1=b_critical, y0=-0.1, y1=1.1,
                     line=dict(color=PAL_PURPLE, dash="dash", width=2))
    fig_f.add_annotation(x=b_critical, y=0.5, text=f"b_c = 3√3/2 ≈ {b_critical:.3f}",
                          showarrow=True, arrowcolor=PAL_PURPLE,
                          font=dict(color=PAL_PURPLE, family=PAL_MONO))
    fig_f.update_xaxes(title="impact parameter b / r_s", gridcolor=PAL_LINE)
    fig_f.update_yaxes(title="captured (1) / escaped (0)", gridcolor=PAL_LINE,
                        tickvals=[0, 1], ticktext=["escaped", "captured"])
    fig_f.update_layout(
        height=320, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_f, width='stretch', key="bh_f")

    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · pure-NumPy GR · Schwarzschild metric · M={M_solar} M☉ · "
        f"r_s={r_s_km:.3g} km · {n_rays} photon rays ({n_captured} captured) · "
        f"b_critical = 3√3/2 ≈ {b_critical:.4f} · "
        f"computed {_dt.datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_black_hole_spacetime_tab",
    "flamm_paraboloid",
    "time_dilation",
    "tidal_acceleration",
    "effective_potential",
    "integrate_photon_orbit",
]
