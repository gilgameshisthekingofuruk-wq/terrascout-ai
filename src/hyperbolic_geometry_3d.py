"""
Hyperbolic Geometry 3D — Poincaré disk + Klein model + half-plane.

Six articulated views of 2-dimensional hyperbolic geometry, all rendered
in pure NumPy + Plotly:

  1. POINCARÉ DISK MODEL (D, ds² = 4(dx² + dy²) / (1 − x² − y²)²)
     - Hyperbolic distance d(z, w) = arcosh(1 + 2|z−w|² / [(1−|z|²)(1−|w|²)])
     - Geodesics: arcs orthogonal to the unit circle; render via inversion.

  2. KLEIN (BELTRAMI) DISK MODEL (D, ds² = (dx² + dy²)/(1−r²) +
                                          (x dx + y dy)²/(1−r²)²)
     - Geodesics: straight Euclidean chords inside the disk.
     - Mapping from Poincaré: w = 2z / (1 + |z|²).

  3. UPPER HALF-PLANE MODEL (H, ds² = (dx² + dy²)/y²)
     - Geodesics: vertical lines or semicircles centred on the real axis.

  4. TESSELLATION {p, q} of the Poincaré disk:
       Schläfli symbol regular tilings (e.g. {7, 3} order-3 heptagonal,
       {5, 4}, {3, 7}).
     Built recursively by reflecting a fundamental polygon across its
     edges. The condition (p−2)(q−2) > 4 selects hyperbolic tilings.

  5. ISOMETRY ANIMATION via Möbius transformations
       z → (a z + b) / (b̄ z + ā)   (PSU(1,1) preserving Poincaré disk)
     Apply parametric translation and rotation to a marked point trajectory.

  6. GAUSS-BONNET on hyperbolic triangles
     Defect: π − (α + β + γ) = -K · A, with K = -1.
     Compute the area of a hyperbolic triangle via its angle sum.

Six articulated visualisations (Plotly).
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
# Hyperbolic distance + geodesics
# ============================================================================
def poincare_distance(z: complex, w: complex) -> float:
    """d_D(z, w) = arcosh(1 + 2|z−w|² / [(1−|z|²)(1−|w|²)])."""
    az = abs(z) ** 2
    aw = abs(w) ** 2
    if az >= 1 or aw >= 1:
        return float("inf")
    num = 2 * abs(z - w) ** 2
    den = (1 - az) * (1 - aw)
    if den <= 0:
        return float("inf")
    return float(math.acosh(max(1.0, 1 + num / den)))


def poincare_geodesic(z1: complex, z2: complex, n: int = 80) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (xs, ys) of the geodesic arc from z1 to z2 in the Poincaré disk.
    Geodesic = arc of circle orthogonal to the unit circle, or diameter if
    points are collinear with origin.
    """
    # If z1, z2, 0 are nearly collinear → diameter
    if abs(z1.imag * z2.real - z1.real * z2.imag) < 1e-9:
        ts = np.linspace(0, 1, n)
        return (z1.real + ts * (z2.real - z1.real),
                z1.imag + ts * (z2.imag - z1.imag))

    # Find the orthogonal circle: passes through z1, z2, and is orthogonal
    # to |z|=1. Centre c satisfies |c|² − 1 = |c − z1|² = |c − z2|².
    a, b = z1.real, z1.imag
    p, q = z2.real, z2.imag
    A = 2 * (p - a)
    B = 2 * (q - b)
    C = (p ** 2 + q ** 2) - (a ** 2 + b ** 2)
    # Centre also satisfies |c|² = 1 + |c − z1|² ⟹ −2(a·cx + b·cy) + (a²+b²) = 1
    # i.e.  2 a cx + 2 b cy = a² + b² − 1
    D = 2 * a
    E = 2 * b
    F = a ** 2 + b ** 2 - 1
    M = np.array([[A, B], [D, E]])
    rhs = np.array([C, F])
    try:
        cx, cy = np.linalg.solve(M, rhs)
    except np.linalg.LinAlgError:
        ts = np.linspace(0, 1, n)
        return (z1.real + ts * (z2.real - z1.real),
                z1.imag + ts * (z2.imag - z1.imag))
    r = math.hypot(a - cx, b - cy)
    th1 = math.atan2(b - cy, a - cx)
    th2 = math.atan2(q - cy, p - cx)
    if abs(th2 - th1) > math.pi:
        if th2 < th1:
            th2 += 2 * math.pi
        else:
            th1 += 2 * math.pi
    ts = np.linspace(th1, th2, n)
    return cx + r * np.cos(ts), cy + r * np.sin(ts)


def poincare_to_klein(z: complex) -> complex:
    """w = 2z / (1 + |z|²)."""
    return 2 * z / (1 + abs(z) ** 2)


def poincare_to_halfplane(z: complex) -> complex:
    """Cayley transform: w = i(1 + z) / (1 - z)."""
    if abs(z - 1) < 1e-9:
        return complex(0, 1e6)
    return 1j * (1 + z) / (1 - z)


# ============================================================================
# Möbius transformation (disk-preserving)
# ============================================================================
def mobius_disk(z: complex, a: complex, theta: float = 0.0) -> complex:
    """
    Disk automorphism: e^{iθ} (z − a) / (1 − ā z),  |a| < 1.
    """
    return np.exp(1j * theta) * (z - a) / (1 - np.conj(a) * z)


# ============================================================================
# Tessellation {p, q} on Poincaré disk
# ============================================================================
def regular_polygon_vertices(p: int, q: int) -> List[complex]:
    """
    Vertices of a regular hyperbolic p-gon meeting q at each vertex,
    centred at the origin of the Poincaré disk.
    Closed-form: the vertex hyperbolic distance R from centre satisfies
        cos(π/p) = cosh(R) sin(π/q)
    so cosh(R) = cos(π/p) / sin(π/q), giving Euclidean radius
        r_eucl = tanh(R / 2).
    """
    if (p - 2) * (q - 2) <= 4:
        return []  # not hyperbolic
    cosh_R = math.cos(math.pi / p) / math.sin(math.pi / q)
    R = math.acosh(cosh_R)
    r_eucl = math.tanh(R / 2.0)
    return [r_eucl * np.exp(1j * 2 * math.pi * k / p) for k in range(p)]


def reflect_in_geodesic(z: complex, c: complex, r: float) -> complex:
    """Reflection (inversion) of z in the circle |w − c| = r."""
    if abs(z - c) < 1e-12:
        return c
    return c + (r ** 2) * (1 / np.conj(z - c))


def tessellation_polygons(p: int, q: int, depth: int = 3
                           ) -> List[List[complex]]:
    """Recursively build polygon list for a {p,q} tiling up to a recursion depth."""
    base = regular_polygon_vertices(p, q)
    if not base:
        return []
    polys: List[List[complex]] = [base]
    seen = set()
    seen.add(tuple(round(v.real, 4) + 1j * round(v.imag, 4) for v in base))

    def edge_circle(z1: complex, z2: complex) -> Tuple[complex, float]:
        """Find the circle through z1, z2 orthogonal to unit circle."""
        # Use same solver as poincare_geodesic
        a, b = z1.real, z1.imag
        p_, q_ = z2.real, z2.imag
        A = 2 * (p_ - a); B = 2 * (q_ - b)
        C = (p_ ** 2 + q_ ** 2) - (a ** 2 + b ** 2)
        D = 2 * a; E = 2 * b; F = a ** 2 + b ** 2 - 1
        M = np.array([[A, B], [D, E]])
        rhs = np.array([C, F])
        try:
            cx, cy = np.linalg.solve(M, rhs)
            r = math.hypot(a - cx, b - cy)
            return complex(cx, cy), r
        except np.linalg.LinAlgError:
            return complex(1e6, 0), 1.0

    queue: List[List[complex]] = [base]
    for _ in range(depth):
        new_queue: List[List[complex]] = []
        for poly in queue:
            for k in range(len(poly)):
                z1 = poly[k]
                z2 = poly[(k + 1) % len(poly)]
                if abs(z1) >= 0.999 and abs(z2) >= 0.999:
                    continue
                c, r = edge_circle(z1, z2)
                if not math.isfinite(r) or r > 1e4:
                    continue
                new_poly = [reflect_in_geodesic(v, c, r) for v in poly]
                key = tuple(round(v.real, 3) + 1j * round(v.imag, 3) for v in new_poly)
                if key in seen:
                    continue
                # Skip if polygon escapes disk (some vertex |z|>0.999)
                if any(abs(v) >= 0.999 or not math.isfinite(abs(v)) for v in new_poly):
                    continue
                seen.add(key)
                polys.append(new_poly)
                new_queue.append(new_poly)
        queue = new_queue
    return polys


# ============================================================================
# Hyperbolic triangle area from Gauss-Bonnet
# ============================================================================
def hyperbolic_triangle_area(z1: complex, z2: complex, z3: complex
                              ) -> Tuple[float, float, float, float]:
    """
    Returns (alpha, beta, gamma, area) where area = π − (α + β + γ).

    Uses the hyperbolic law of cosines and side lengths via Poincaré distance.
    """
    a = poincare_distance(z2, z3)
    b = poincare_distance(z1, z3)
    c = poincare_distance(z1, z2)
    if not all(math.isfinite(x) for x in (a, b, c)) or min(a, b, c) < 1e-9:
        return 0.0, 0.0, 0.0, 0.0
    cos_A = (math.cosh(b) * math.cosh(c) - math.cosh(a)) / (math.sinh(b) * math.sinh(c) + 1e-12)
    cos_B = (math.cosh(a) * math.cosh(c) - math.cosh(b)) / (math.sinh(a) * math.sinh(c) + 1e-12)
    cos_C = (math.cosh(a) * math.cosh(b) - math.cosh(c)) / (math.sinh(a) * math.sinh(b) + 1e-12)
    cos_A = max(-1.0, min(1.0, cos_A))
    cos_B = max(-1.0, min(1.0, cos_B))
    cos_C = max(-1.0, min(1.0, cos_C))
    A = math.acos(cos_A); B = math.acos(cos_B); C = math.acos(cos_C)
    return A, B, C, math.pi - (A + B + C)


# ============================================================================
# Streamlit UI
# ============================================================================
def render_hyperbolic_geometry_3d_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "⊙ HYPERBOLIC GEOMETRY 3D</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Poincaré disk · Klein model · upper half-plane · {p,q} tessellations · "
        "Möbius isometries · Gauss-Bonnet on hyperbolic triangles.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        p_val = st.slider("Schläfli p (polygon sides)", 3, 12, 7, key="hyp_p")
        q_val = st.slider("Schläfli q (polygons per vertex)", 3, 12, 3, key="hyp_q")
        if (p_val - 2) * (q_val - 2) <= 4:
            st.warning(f"(p,q)=({p_val},{q_val}) is not hyperbolic. Need (p−2)(q−2) > 4.")
    with c2:
        depth = st.slider("Tessellation depth", 0, 5, 3, key="hyp_depth")
        moebius_a_real = st.slider("Möbius a real", -0.9, 0.9, 0.3, 0.05, key="hyp_ar")
        moebius_a_imag = st.slider("Möbius a imag", -0.9, 0.9, 0.0, 0.05, key="hyp_ai")
    with c3:
        moebius_theta = st.slider("Möbius rotation θ (°)", -180, 180, 30, 5, key="hyp_th")
        triangle_size = st.slider("Triangle vertex distance from origin", 0.1, 0.85, 0.5, 0.05, key="hyp_tri")

    if not st.button("Render hyperbolic universe", key="hyp_run", type="primary"):
        st.info("Pick (p,q) Schläfli symbol + Möbius parameters, then render.")
        return

    # ─── (a) Poincaré disk with tessellation + geodesics ────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(a) POINCARÉ DISK · {{{p_val},{q_val}}} TESSELLATION</div>",
        unsafe_allow_html=True,
    )
    polys = tessellation_polygons(p_val, q_val, depth) if (p_val - 2) * (q_val - 2) > 4 else []

    fig_a = go.Figure()
    # Unit circle
    th = np.linspace(0, 2 * np.pi, 200)
    fig_a.add_trace(go.Scatter(x=np.cos(th), y=np.sin(th), mode="lines",
                                line=dict(color=PAL_CYAN, width=2),
                                showlegend=False, hoverinfo="skip"))
    # Tessellation
    cmap = ["rgba(94,224,255,0.18)", "rgba(255,184,107,0.18)",
            "rgba(74,222,128,0.18)", "rgba(170,85,255,0.18)",
            "rgba(255,111,111,0.18)", "rgba(154,166,184,0.12)"]
    for k, poly in enumerate(polys[:200]):
        # Connect vertices via Poincaré geodesics
        xs_full, ys_full = [], []
        for j in range(len(poly)):
            z1 = poly[j]
            z2 = poly[(j + 1) % len(poly)]
            xs, ys = poincare_geodesic(z1, z2, n=20)
            xs_full.extend(xs); ys_full.extend(ys)
        if xs_full:
            xs_full.append(xs_full[0]); ys_full.append(ys_full[0])
            fig_a.add_trace(go.Scatter(
                x=xs_full, y=ys_full, mode="lines",
                fill="toself", fillcolor=cmap[k % len(cmap)],
                line=dict(color=PAL_GOLD, width=1),
                showlegend=False, hoverinfo="skip",
            ))

    # User triangle (golden)
    z_a = complex(triangle_size, 0)
    z_b = complex(-triangle_size / 2, triangle_size * math.sqrt(3) / 2)
    z_c = complex(-triangle_size / 2, -triangle_size * math.sqrt(3) / 2)
    A_, B_, C_, area = hyperbolic_triangle_area(z_a, z_b, z_c)
    for v_pair in [(z_a, z_b), (z_b, z_c), (z_c, z_a)]:
        xs, ys = poincare_geodesic(*v_pair, n=40)
        fig_a.add_trace(go.Scatter(x=xs, y=ys, mode="lines",
                                    line=dict(color=PAL_RED, width=4),
                                    showlegend=False, hoverinfo="skip"))
    fig_a.update_layout(
        height=620, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(scaleanchor="y", scaleratio=1, range=[-1.05, 1.05],
                    gridcolor=PAL_LINE, zerolinecolor=PAL_TEXT_MID),
        yaxis=dict(range=[-1.05, 1.05], gridcolor=PAL_LINE, zerolinecolor=PAL_TEXT_MID),
    )
    st.plotly_chart(fig_a, width='stretch', key="hyp_a")

    # ─── (b) Three models side by side ──────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(b) THREE MODELS — POINCARÉ · KLEIN · HALF-PLANE</div>",
        unsafe_allow_html=True,
    )
    fig_b = make_subplots(rows=1, cols=3,
                           subplot_titles=("Poincaré disk", "Klein (Beltrami)", "Upper half-plane"))
    # Same triangle in all three models
    for j, (z1, z2) in enumerate([(z_a, z_b), (z_b, z_c), (z_c, z_a)]):
        # Poincaré
        xs, ys = poincare_geodesic(z1, z2, n=30)
        fig_b.add_trace(go.Scatter(x=xs, y=ys, mode="lines",
                                    line=dict(color=PAL_RED, width=3), showlegend=False),
                         row=1, col=1)
        # Klein: straight chord between Klein-mapped endpoints
        w1 = poincare_to_klein(z1); w2 = poincare_to_klein(z2)
        fig_b.add_trace(go.Scatter(x=[w1.real, w2.real], y=[w1.imag, w2.imag], mode="lines",
                                    line=dict(color=PAL_GOLD, width=3), showlegend=False),
                         row=1, col=2)
        # Half-plane: get geodesic in Poincaré, then transform each point
        xs_p, ys_p = poincare_geodesic(z1, z2, n=40)
        zs_p = xs_p + 1j * ys_p
        zs_h = np.array([poincare_to_halfplane(z) for z in zs_p])
        fig_b.add_trace(go.Scatter(x=zs_h.real, y=zs_h.imag, mode="lines",
                                    line=dict(color=PAL_GREEN, width=3), showlegend=False),
                         row=1, col=3)
    # Disk boundaries
    fig_b.add_trace(go.Scatter(x=np.cos(th), y=np.sin(th), mode="lines",
                                line=dict(color=PAL_CYAN, width=2), showlegend=False),
                     row=1, col=1)
    fig_b.add_trace(go.Scatter(x=np.cos(th), y=np.sin(th), mode="lines",
                                line=dict(color=PAL_CYAN, width=2), showlegend=False),
                     row=1, col=2)
    fig_b.add_shape(type="line", x0=-3, x1=3, y0=0, y1=0,
                     line=dict(color=PAL_CYAN, width=2), row=1, col=3)
    fig_b.update_layout(
        height=440, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    fig_b.update_xaxes(scaleanchor="y", scaleratio=1, gridcolor=PAL_LINE)
    fig_b.update_yaxes(gridcolor=PAL_LINE)
    fig_b.update_xaxes(range=[-1.1, 1.1], row=1, col=1)
    fig_b.update_yaxes(range=[-1.1, 1.1], row=1, col=1)
    fig_b.update_xaxes(range=[-1.1, 1.1], row=1, col=2)
    fig_b.update_yaxes(range=[-1.1, 1.1], row=1, col=2)
    fig_b.update_xaxes(range=[-3, 3], row=1, col=3)
    fig_b.update_yaxes(range=[0, 4], row=1, col=3)
    st.plotly_chart(fig_b, width='stretch', key="hyp_b")

    # ─── (c) Möbius isometry: orbit of a small grid ─────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(c) MÖBIUS ISOMETRY (DISK AUTOMORPHISM)</div>",
        unsafe_allow_html=True,
    )
    a = complex(moebius_a_real, moebius_a_imag)
    th_m = math.radians(moebius_theta)
    n_grid = 9
    xs_g, ys_g = np.meshgrid(np.linspace(-0.85, 0.85, n_grid), np.linspace(-0.85, 0.85, n_grid))
    grid_pts = xs_g + 1j * ys_g
    mask = np.abs(grid_pts) < 0.9
    src = grid_pts[mask]
    dst = np.array([mobius_disk(z, a, th_m) for z in src])

    fig_c = go.Figure()
    fig_c.add_trace(go.Scatter(x=np.cos(th), y=np.sin(th), mode="lines",
                                line=dict(color=PAL_CYAN, width=2), showlegend=False))
    fig_c.add_trace(go.Scatter(x=src.real, y=src.imag, mode="markers",
                                marker=dict(size=8, color=PAL_TEXT_MID, symbol="circle-open"),
                                name="original z"))
    fig_c.add_trace(go.Scatter(x=dst.real, y=dst.imag, mode="markers",
                                marker=dict(size=8, color=PAL_GOLD, symbol="diamond"),
                                name="φ(z)"))
    # Connection lines
    for i in range(len(src)):
        fig_c.add_trace(go.Scatter(
            x=[src[i].real, dst[i].real], y=[src[i].imag, dst[i].imag],
            mode="lines", line=dict(color="rgba(170,85,255,0.35)", width=1),
            showlegend=False, hoverinfo="skip",
        ))
    fig_c.update_layout(
        height=520, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(scaleanchor="y", scaleratio=1, range=[-1.1, 1.1], gridcolor=PAL_LINE),
        yaxis=dict(range=[-1.1, 1.1], gridcolor=PAL_LINE),
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_c, width='stretch', key="hyp_c")

    # ─── (d) Distance heatmap from origin in Poincaré ──────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(d) POINCARÉ DISTANCE HEATMAP — d(0, z)</div>",
        unsafe_allow_html=True,
    )
    n_hm = 100
    xs_hm = np.linspace(-0.99, 0.99, n_hm)
    ys_hm = np.linspace(-0.99, 0.99, n_hm)
    XX, YY = np.meshgrid(xs_hm, ys_hm)
    R2 = XX ** 2 + YY ** 2
    mask = R2 < 0.99
    dist = np.where(mask, np.arccosh(np.maximum(1.0, 1 + 2 * R2 / np.maximum(1e-9, 1 - R2))), np.nan)
    fig_d = go.Figure(data=[
        go.Heatmap(z=dist, x=xs_hm, y=ys_hm, colorscale="Plasma",
                   colorbar=dict(title="d(0,z)"))
    ])
    fig_d.update_layout(
        height=520, margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(scaleanchor="y", scaleratio=1, range=[-1, 1]),
        yaxis=dict(range=[-1, 1]),
    )
    st.plotly_chart(fig_d, width='stretch', key="hyp_d")

    # ─── (e) Hyperbolic triangle stats ──────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(e) HYPERBOLIC TRIANGLE GAUSS-BONNET</div>",
        unsafe_allow_html=True,
    )
    angle_sum = A_ + B_ + C_
    defect = math.pi - angle_sum
    fig_e = make_subplots(rows=1, cols=2, subplot_titles=("Triangle angles", "Angle sum vs Euclidean π"))
    fig_e.add_trace(
        go.Bar(x=["α", "β", "γ", "Σ"], y=[math.degrees(A_), math.degrees(B_), math.degrees(C_), math.degrees(angle_sum)],
               marker=dict(color=[PAL_CYAN, PAL_GOLD, PAL_GREEN, PAL_PURPLE],
                           line=dict(color=PAL_LINE, width=1)),
               hovertemplate="%{x}: %{y:.2f}°<extra></extra>", showlegend=False),
        row=1, col=1,
    )
    fig_e.add_trace(
        go.Scatter(x=[0, 1], y=[180, math.degrees(angle_sum)], mode="markers+lines",
                   marker=dict(size=14, color=[PAL_RED, PAL_GREEN]),
                   line=dict(color=PAL_GOLD, dash="dash"), showlegend=False),
        row=1, col=2,
    )
    fig_e.update_xaxes(tickvals=[0, 1], ticktext=["Euclidean π", "Hyperbolic α+β+γ"], row=1, col=2)
    fig_e.update_yaxes(title="degrees", gridcolor=PAL_LINE, row=1, col=2)
    fig_e.update_yaxes(title="degrees", gridcolor=PAL_LINE, row=1, col=1)
    fig_e.update_layout(
        height=380, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        annotations=[
            dict(x=0.5, y=1.12, xref="paper", yref="paper",
                 text=f"defect = π − Σ = {math.degrees(defect):+.2f}° = hyperbolic area = {defect:.4f} rad",
                 showarrow=False, font=dict(color=PAL_GOLD, family=PAL_MONO)),
        ],
    )
    st.plotly_chart(fig_e, width='stretch', key="hyp_e")

    # ─── (f) Tessellation 3D illusion (extruded by depth) ──────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(f) 3D TESSELLATION TOWER (extruded by hyperbolic depth)</div>",
        unsafe_allow_html=True,
    )
    fig_f = go.Figure()
    # Each polygon's z-coord = average hyperbolic distance from origin
    for k, poly in enumerate(polys[:120]):
        if len(poly) < 3:
            continue
        # Build vertices around polygon edges via geodesic arcs (in disk plane)
        all_x: List[float] = []; all_y: List[float] = []
        for j in range(len(poly)):
            xs, ys = poincare_geodesic(poly[j], poly[(j + 1) % len(poly)], n=8)
            all_x.extend(xs); all_y.extend(ys)
        z_lift = float(np.mean([poincare_distance(complex(0), v) for v in poly]))
        fig_f.add_trace(go.Scatter3d(
            x=all_x, y=all_y, z=[z_lift] * len(all_x),
            mode="lines",
            line=dict(color=cmap[k % len(cmap)].replace(",0.18", ",0.9").replace(",0.12", ",0.9"), width=3),
            showlegend=False, hoverinfo="skip",
        ))
    fig_f.update_layout(
        height=580, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(title="x", color=PAL_TEXT_MID, gridcolor=PAL_LINE, range=[-1.1, 1.1]),
            yaxis=dict(title="y", color=PAL_TEXT_MID, gridcolor=PAL_LINE, range=[-1.1, 1.1]),
            zaxis=dict(title="hyp distance", color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            aspectratio=dict(x=1, y=1, z=0.7),
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.0)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_f, width='stretch', key="hyp_f")

    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · pure-NumPy hyperbolic geometry · {{p,q}}={{{p_val},{q_val}}} · "
        f"{len(polys)} polygons at depth {depth} · "
        f"triangle area (Gauss-Bonnet) = π − Σ = {defect:.4f} rad · "
        f"computed {_dt.datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_hyperbolic_geometry_3d_tab",
    "poincare_distance",
    "poincare_geodesic",
    "poincare_to_klein",
    "poincare_to_halfplane",
    "mobius_disk",
    "regular_polygon_vertices",
    "tessellation_polygons",
    "hyperbolic_triangle_area",
]
