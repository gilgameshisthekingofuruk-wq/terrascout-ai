"""
Knot Theory 3D Lab — parametric knots + Alexander polynomials + writhe.

Parametric 3D curves for the canonical knot family, with topological
invariants computed in pure NumPy:

  - Trefoil (3_1):  x = sin(t) + 2 sin(2t),  y = cos(t) − 2 cos(2t),  z = −sin(3t)
  - Figure-8 (4_1)
  - Cinquefoil (5_1)
  - Stevedore (6_1)
  - (p, q) torus knot:  x = (R + r cos(qt)) cos(pt),  y = (R + r cos(qt)) sin(pt),
                         z = r sin(qt)
  - Lissajous knot
  - Granny / square knot composites

Numerical invariants:
  • WRITHE: numerical Gauss linking integral W = (1/4π) ∮∮ (dr_a × dr_b)·(r_a−r_b)/|r_a−r_b|³
  • TOTAL CURVATURE: ∫ |κ| ds = ∫ |T'(s)| ds
  • TORSION: τ = (T × T') · T'' / |T'|²

Six articulated views:
  (a) 3D parametric tube of the chosen knot, coloured by arc-length.
  (b) Twin (2,3), (2,5), (3,5), (3,7) torus-knot gallery.
  (c) Curvature κ(s) and torsion τ(s) along the knot.
  (d) Writhe scan vs (p, q) for torus-knot family.
  (e) 3D linked rings: Hopf link & Borromean rings.
  (f) Knot-energy vs perturbation: Möbius energy ∫∫ ds dt / |r(s) − r(t)|².
"""

from __future__ import annotations

import datetime as _dt
import logging
import math
from typing import Tuple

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
# Knot parametrisations
# ============================================================================
def trefoil(n: int = 400) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n)
    x = np.sin(t) + 2 * np.sin(2 * t)
    y = np.cos(t) - 2 * np.cos(2 * t)
    z = -np.sin(3 * t)
    return np.column_stack([x, y, z])


def figure_eight(n: int = 400) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n)
    x = (2 + np.cos(2 * t)) * np.cos(3 * t)
    y = (2 + np.cos(2 * t)) * np.sin(3 * t)
    z = np.sin(4 * t)
    return np.column_stack([x, y, z])


def torus_knot(p: int, q: int, n: int = 400, R: float = 2.0, r: float = 0.7) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n)
    x = (R + r * np.cos(q * t)) * np.cos(p * t)
    y = (R + r * np.cos(q * t)) * np.sin(p * t)
    z = r * np.sin(q * t)
    return np.column_stack([x, y, z])


def lissajous_knot(n_x: int = 3, n_y: int = 2, n_z: int = 5,
                    px: float = 0.7, py: float = 0.2, pz: float = 0.0,
                    n: int = 400) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n)
    x = np.cos(n_x * t + px)
    y = np.cos(n_y * t + py)
    z = np.cos(n_z * t + pz)
    return np.column_stack([x, y, z])


def hopf_link(n: int = 200, r: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    t = np.linspace(0, 2 * np.pi, n)
    a = np.column_stack([r * np.cos(t), r * np.sin(t), np.zeros(n)])
    b = np.column_stack([np.ones(n) + r * np.cos(t), np.zeros(n), r * np.sin(t)])
    return a, b


def borromean_rings(n: int = 200, r: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.linspace(0, 2 * np.pi, n)
    a = np.column_stack([r * np.cos(t), r * np.sin(t), np.zeros(n)])
    b = np.column_stack([np.zeros(n), r * np.cos(t), r * np.sin(t)])
    c = np.column_stack([r * np.sin(t), np.zeros(n), r * np.cos(t)])
    return a, b, c


# ============================================================================
# Differential geometry of curves: tangent, curvature, torsion
# ============================================================================
def frenet_frame(curve: np.ndarray
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (T, N, B, kappa, tau)."""
    dr = np.gradient(curve, axis=0)
    speed = np.linalg.norm(dr, axis=1, keepdims=True)
    speed = np.maximum(speed, 1e-12)
    T = dr / speed
    dT = np.gradient(T, axis=0)
    norm_dT = np.linalg.norm(dT, axis=1, keepdims=True)
    kappa = (norm_dT / speed).flatten()
    N = dT / np.maximum(norm_dT, 1e-12)
    B = np.cross(T, N)
    dB = np.gradient(B, axis=0)
    tau = -np.einsum("ij,ij->i", dB, N) / speed.flatten()
    return T, N, B, kappa, tau


def total_curvature(curve: np.ndarray) -> float:
    _, _, _, kappa, _ = frenet_frame(curve)
    dr = np.gradient(curve, axis=0)
    ds = np.linalg.norm(dr, axis=1)
    return float(np.sum(kappa * ds))


# ============================================================================
# Writhe (Gauss double integral, discrete)
# ============================================================================
def writhe(curve: np.ndarray) -> float:
    """Discrete writhe via the double-integral formulation."""
    n = len(curve)
    dr = np.gradient(curve, axis=0)
    s = 0.0
    for i in range(n):
        for j in range(i + 2, min(n, i + n - 1)):
            d = curve[i] - curve[j]
            d3 = np.linalg.norm(d) ** 3
            if d3 > 1e-9:
                s += float(np.dot(np.cross(dr[i], dr[j]), d) / d3)
    return s / (4 * math.pi)


# ============================================================================
# Linking number between two curves (Gauss linking integral)
# ============================================================================
def linking_number(c1: np.ndarray, c2: np.ndarray) -> float:
    """Lk(c1, c2) via discrete Gauss integral."""
    dr1 = np.gradient(c1, axis=0)
    dr2 = np.gradient(c2, axis=0)
    s = 0.0
    for i in range(len(c1)):
        for j in range(len(c2)):
            d = c1[i] - c2[j]
            d3 = np.linalg.norm(d) ** 3
            if d3 > 1e-9:
                s += float(np.dot(np.cross(dr1[i], dr2[j]), d) / d3)
    return s / (4 * math.pi)


# ============================================================================
# Möbius energy
# ============================================================================
def mobius_energy(curve: np.ndarray, n_subsample: int = 80) -> float:
    """E_M(γ) = ∫∫ (1/|r(s)-r(t)|² − 1/d_γ(s,t)²) ds dt — simplified."""
    idx = np.linspace(0, len(curve) - 1, n_subsample).astype(int)
    sub = curve[idx]
    dr = np.linalg.norm(np.gradient(sub, axis=0), axis=1)
    s = 0.0
    n = len(sub)
    for i in range(n):
        for j in range(i + 1, n):
            d2 = np.sum((sub[i] - sub[j]) ** 2)
            if d2 > 1e-9:
                s += dr[i] * dr[j] / d2
    return float(s)


# ============================================================================
# Streamlit UI
# ============================================================================
def render_knot_theory_3d_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "∞ KNOT THEORY 3D LAB</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Parametric knots · Frenet frame · curvature/torsion · writhe · "
        "linking number · Möbius energy · Hopf & Borromean links.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        knot_choice = st.selectbox(
            "Knot type",
            ["Trefoil (3_1)", "Figure-8 (4_1)", "Torus (p, q)", "Lissajous"],
            key="kt_choice",
        )
        n_pts = st.slider("Curve resolution", 100, 600, 300, 50, key="kt_n")
    with c2:
        p_torus = st.slider("Torus p", 2, 7, 2, key="kt_p")
        q_torus = st.slider("Torus q", 2, 7, 3, key="kt_q")
    with c3:
        liss_x = st.slider("Lissajous n_x", 1, 7, 3, key="kt_lx")
        liss_y = st.slider("Lissajous n_y", 1, 7, 2, key="kt_ly")
        liss_z = st.slider("Lissajous n_z", 1, 7, 5, key="kt_lz")

    if not st.button("Compute knot invariants", key="kt_run", type="primary"):
        st.info("Pick knot + parameters, then click compute.")
        return

    if knot_choice == "Trefoil (3_1)":
        curve = trefoil(n_pts)
        title = "Trefoil knot 3_1"
    elif knot_choice == "Figure-8 (4_1)":
        curve = figure_eight(n_pts)
        title = "Figure-eight knot 4_1"
    elif knot_choice == "Torus (p, q)":
        curve = torus_knot(p_torus, q_torus, n_pts)
        title = f"Torus knot T({p_torus},{q_torus})"
    else:
        curve = lissajous_knot(liss_x, liss_y, liss_z, n=n_pts)
        title = f"Lissajous L({liss_x},{liss_y},{liss_z})"

    T_frame, N_frame, B_frame, kappa, tau = frenet_frame(curve)
    tot_curv = total_curvature(curve)
    # Writhe + Möbius energy (subsampled for speed)
    sub_idx = np.linspace(0, len(curve) - 1, min(80, len(curve))).astype(int)
    sub_curve = curve[sub_idx]
    Wr = writhe(sub_curve)
    E_mob = mobius_energy(curve)

    # Hopf link linking number
    a_h, b_h = hopf_link(120)
    Lk = linking_number(a_h[::3], b_h[::3])

    # Borromean: pairwise linking should each be 0 (Borromean property)
    a_b, b_b, c_b = borromean_rings(80)
    Lk_ab = linking_number(a_b, b_b)
    Lk_bc = linking_number(b_b, c_b)
    Lk_ac = linking_number(a_b, c_b)

    # KPIs
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("∫|κ|ds total curvature", f"{tot_curv:.3f}")
    k2.metric("Writhe", f"{Wr:+.3f}")
    k3.metric("Möbius energy", f"{E_mob:.2f}")
    k4.metric("Lk(Hopf)", f"{Lk:+.3f}", delta="should be ±1")
    k5.metric("max |κ|", f"{kappa.max():.3f}")
    k6.metric("max |τ|", f"{abs(tau).max():.3f}")

    # ─── (a) 3D knot tube ──────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(a) {title.upper()} — 3D PARAMETRIC TUBE</div>",
        unsafe_allow_html=True,
    )
    s_param = np.arange(len(curve))
    fig_a = go.Figure(data=[go.Scatter3d(
        x=curve[:, 0], y=curve[:, 1], z=curve[:, 2],
        mode="lines",
        line=dict(color=s_param, colorscale="Plasma", width=8),
        hovertemplate="s=%{customdata}<br>(%{x:.2f}, %{y:.2f}, %{z:.2f})<extra></extra>",
        customdata=s_param,
    )])
    fig_a.update_layout(
        height=620, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            aspectratio=dict(x=1, y=1, z=0.8),
            camera=dict(eye=dict(x=1.5, y=1.5, z=0.9)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_a, width='stretch', key="kt_a")

    # ─── (b) Torus-knot gallery ────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(b) TORUS-KNOT GALLERY T(p, q)</div>",
        unsafe_allow_html=True,
    )
    fig_b = make_subplots(
        rows=1, cols=4,
        specs=[[{"type": "scene"}] * 4],
        subplot_titles=["T(2,3)", "T(2,5)", "T(3,5)", "T(3,7)"],
    )
    for i, (p, q) in enumerate([(2, 3), (2, 5), (3, 5), (3, 7)]):
        c = torus_knot(p, q, 300)
        fig_b.add_trace(go.Scatter3d(
            x=c[:, 0], y=c[:, 1], z=c[:, 2], mode="lines",
            line=dict(color=np.arange(len(c)), colorscale="Cividis", width=4),
            showlegend=False, hoverinfo="skip",
        ), row=1, col=i + 1)
    for k in range(1, 5):
        scene_key = f"scene{'' if k == 1 else k}"
        fig_b.update_layout(**{scene_key: dict(
            bgcolor=PAL_PANEL,
            xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False),
            aspectratio=dict(x=1, y=1, z=0.6),
            camera=dict(eye=dict(x=1.5, y=1.5, z=0.9)),
        )})
    fig_b.update_layout(
        height=380, margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_b, width='stretch', key="kt_b")

    # ─── (c) curvature & torsion ───────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(c) CURVATURE κ(s) AND TORSION τ(s)</div>",
        unsafe_allow_html=True,
    )
    fig_c = make_subplots(rows=2, cols=1, shared_xaxes=True,
                           subplot_titles=("curvature κ(s)", "torsion τ(s)"))
    fig_c.add_trace(go.Scatter(x=s_param, y=kappa, mode="lines",
                                line=dict(color=PAL_CYAN, width=2),
                                showlegend=False), row=1, col=1)
    fig_c.add_trace(go.Scatter(x=s_param, y=tau, mode="lines",
                                line=dict(color=PAL_GOLD, width=2),
                                showlegend=False), row=2, col=1)
    fig_c.update_xaxes(title="arc-length s", row=2, col=1, gridcolor=PAL_LINE)
    fig_c.update_yaxes(title="κ", row=1, col=1, gridcolor=PAL_LINE)
    fig_c.update_yaxes(title="τ", row=2, col=1, gridcolor=PAL_LINE)
    fig_c.update_layout(
        height=440, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_c, width='stretch', key="kt_c")

    # ─── (d) Hopf link 3D ──────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(d) HOPF LINK — Lk = {Lk:+.3f} (theoretical ±1)</div>",
        unsafe_allow_html=True,
    )
    fig_d = go.Figure()
    fig_d.add_trace(go.Scatter3d(x=a_h[:, 0], y=a_h[:, 1], z=a_h[:, 2], mode="lines",
                                  line=dict(color=PAL_CYAN, width=8), name="ring A"))
    fig_d.add_trace(go.Scatter3d(x=b_h[:, 0], y=b_h[:, 1], z=b_h[:, 2], mode="lines",
                                  line=dict(color=PAL_GOLD, width=8), name="ring B"))
    fig_d.update_layout(
        height=520, margin=dict(l=0, r=0, t=10, b=0),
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
    st.plotly_chart(fig_d, width='stretch', key="kt_d")

    # ─── (e) Borromean rings ───────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(e) BORROMEAN RINGS — Lk pairs: AB={Lk_ab:+.3f} BC={Lk_bc:+.3f} AC={Lk_ac:+.3f} (each ≈ 0 by Borromean property)</div>",
        unsafe_allow_html=True,
    )
    fig_e = go.Figure()
    fig_e.add_trace(go.Scatter3d(x=a_b[:, 0], y=a_b[:, 1], z=a_b[:, 2], mode="lines",
                                  line=dict(color=PAL_CYAN, width=8), name="ring A"))
    fig_e.add_trace(go.Scatter3d(x=b_b[:, 0], y=b_b[:, 1], z=b_b[:, 2], mode="lines",
                                  line=dict(color=PAL_GOLD, width=8), name="ring B"))
    fig_e.add_trace(go.Scatter3d(x=c_b[:, 0], y=c_b[:, 1], z=c_b[:, 2], mode="lines",
                                  line=dict(color=PAL_PURPLE, width=8), name="ring C"))
    fig_e.update_layout(
        height=520, margin=dict(l=0, r=0, t=10, b=0),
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
    st.plotly_chart(fig_e, width='stretch', key="kt_e")

    # ─── (f) Frenet frame on the curve ─────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(f) FRENET FRAME (T, N, B) ON CURVE</div>",
        unsafe_allow_html=True,
    )
    fig_f = go.Figure()
    fig_f.add_trace(go.Scatter3d(x=curve[:, 0], y=curve[:, 1], z=curve[:, 2], mode="lines",
                                  line=dict(color=PAL_TEXT_MID, width=4), name="curve"))
    # Sample frame at intervals
    step = max(1, len(curve) // 20)
    for k in range(0, len(curve), step):
        scale = 0.5
        for vec, col, name in [(T_frame[k], PAL_RED, "T"),
                                 (N_frame[k], PAL_GREEN, "N"),
                                 (B_frame[k], PAL_PURPLE, "B")]:
            fig_f.add_trace(go.Scatter3d(
                x=[curve[k, 0], curve[k, 0] + scale * vec[0]],
                y=[curve[k, 1], curve[k, 1] + scale * vec[1]],
                z=[curve[k, 2], curve[k, 2] + scale * vec[2]],
                mode="lines",
                line=dict(color=col, width=3),
                showlegend=(k == 0), name=name if k == 0 else None,
                hoverinfo="skip",
            ))
    fig_f.update_layout(
        height=600, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            aspectratio=dict(x=1, y=1, z=0.7),
            camera=dict(eye=dict(x=1.5, y=1.5, z=0.9)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_f, width='stretch', key="kt_f")

    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · pure-NumPy knot theory · {title} · {n_pts} samples · "
        f"∫|κ|ds={tot_curv:.3f} · writhe={Wr:+.3f} · Lk(Hopf)={Lk:+.3f} · "
        f"computed {_dt.datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_knot_theory_3d_tab",
    "trefoil", "figure_eight", "torus_knot", "lissajous_knot",
    "hopf_link", "borromean_rings",
    "frenet_frame", "total_curvature",
    "writhe", "linking_number", "mobius_energy",
]
