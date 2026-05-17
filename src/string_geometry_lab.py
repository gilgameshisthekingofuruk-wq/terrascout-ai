"""
String-Theory & Higher-Dimensional Geometry Laboratory — 12th flagship math lab (Sigma).

Eight research-grade algorithms spanning algebraic geometry, number theory,
relativity, fractals, and higher-dimensional projection.

  1.  CALABI-YAU QUINTIC SLICE
        z_1^5 + z_2^5 + ... + z_5^5 = 0  in CP^4
      Render a 2-real-dim slice of the quintic Calabi-Yau threefold via
      complex 5th roots; project to 3D for visualisation.

  2.  4D HYPERCUBE (TESSERACT) ROTATION
      8 cubes / 16 vertices / 32 edges / 24 faces.
      Rotate in 4 independent planes (xy, xz, xw, yw) then project
      stereographically to 3D.

  3.  RIEMANN ZETA CRITICAL STRIP
        zeta(s) = sum 1/n^s, Re(s) ∈ [0,1]
      Render |zeta(s)| over the critical strip; mark first 12 known
      non-trivial zeros (all on Re(s) = 1/2 per Riemann hypothesis).

  4.  MODULAR FORM j-INVARIANT
        j(tau) = E_4^3 / Delta = 1/q + 744 + 196884 q + ...
      Plot |j(tau)| over the upper half-plane fundamental domain;
      tracks SL(2,Z) modular symmetry.

  5.  ADS / POINCARE HALF-PLANE
        ds^2 = (dx^2 + dy^2) / y^2  (AdS_2 boundary)
      Hyperbolic geodesics in the Poincare half-plane; horocycles +
      vertical lines (geodesics through infinity) + half-circles.

  6.  LORENTZ BOOST SPACETIME
        x' = gamma (x - v t),  t' = gamma (t - v x / c^2)
      Trace world-lines under Lorentz boost; show light cone + simultaneity
      hyperplane rotation.  Animate in (x, t) Minkowski diagram.

  7.  PENROSE P3 TILING (golden-ratio rhombs)
      Substitution rules on thin (36/144 deg) and fat (72/108 deg) rhombs;
      depth-3 inflation produces aperiodic 5-fold symmetric pattern.

  8.  MANDELBROT + JULIA ESCAPE TIME
        z_{n+1} = z_n^2 + c
      Mandelbrot set in c-plane + selectable Julia sets J(c) for fixed c.
      Smooth coloring via fractional iteration count.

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

PHI = (1.0 + math.sqrt(5.0)) / 2.0  # Golden ratio


# =============================================================================
# 1.  CALABI-YAU QUINTIC SLICE
# =============================================================================
def calabi_yau_slice(n_grid: int = 30, k1: int = 0, k2: int = 0) -> Dict[str, Any]:
    """
    Real 2D slice of the Fermat quintic z_1^5 + z_2^5 = 1 in C^2.
    Parametrise z_1 = u_1 exp(2 pi i k_1 / 5), z_2 = u_2 exp(2 pi i k_2 / 5).
    Render the surface in (Re z_1, Im z_1, Re z_2) with color = Im z_2.
    """
    a = np.linspace(0, np.pi / 2, n_grid)
    b = np.linspace(-np.pi / 2, np.pi / 2, n_grid)
    A, B = np.meshgrid(a, b, indexing="xy")
    # u_1^5 + u_2^5 = 1 has parametric form
    # z_1 = (cos a)^(2/5) exp(2 pi i k_1 / 5) e^(i b)
    # z_2 = (sin a)^(2/5) exp(2 pi i k_2 / 5) e^(-i b)
    r1 = np.power(np.cos(A) ** 2 + 1e-12, 0.2)
    r2 = np.power(np.sin(A) ** 2 + 1e-12, 0.2)
    phi1 = 2 * np.pi * k1 / 5.0 + B
    phi2 = 2 * np.pi * k2 / 5.0 - B
    Z1_re = r1 * np.cos(phi1)
    Z1_im = r1 * np.sin(phi1)
    Z2_re = r2 * np.cos(phi2)
    Z2_im = r2 * np.sin(phi2)
    return {"x": Z1_re, "y": Z1_im, "z": Z2_re, "color": Z2_im,
            "k1": k1, "k2": k2}


# =============================================================================
# 2.  TESSERACT (4D HYPERCUBE)
# =============================================================================
def tesseract_project(angle_xy: float = 0.3, angle_xz: float = 0.4,
                      angle_xw: float = 0.5, angle_yw: float = 0.2,
                      proj_dist: float = 4.0) -> Dict[str, Any]:
    """
    Generate the 16 vertices of the unit tesseract, rotate in 4 planes,
    then stereographically project from 4D->3D using projection distance.
    """
    # 16 vertices in {-1,+1}^4
    verts = np.array([[(i >> b) & 1 for b in range(4)] for i in range(16)],
                     dtype=float)
    verts = 2.0 * verts - 1.0  # scale to [-1, +1]

    def rot(plane, theta):
        R = np.eye(4)
        c, s = math.cos(theta), math.sin(theta)
        i, j = plane
        R[i, i] = c; R[j, j] = c; R[i, j] = -s; R[j, i] = s
        return R

    R = rot((0, 1), angle_xy) @ rot((0, 2), angle_xz) @ rot((0, 3), angle_xw) @ rot((1, 3), angle_yw)
    rotated = verts @ R.T
    # Stereographic-style project from 4D -> 3D
    w = rotated[:, 3]
    factor = 1.0 / (proj_dist - w)
    proj = rotated[:, :3] * factor[:, None]
    # Edges: connect vertices that differ in exactly 1 coordinate
    edges = []
    for i in range(16):
        for j in range(i + 1, 16):
            if int(np.sum(np.abs(verts[i] - verts[j]) > 0.5)) == 1:
                edges.append((i, j))
    return {"verts": proj, "edges": edges, "w": w}


# =============================================================================
# 3.  RIEMANN ZETA  (critical strip)
# =============================================================================
def riemann_zeta_grid(n_re: int = 25, n_im: int = 80,
                      im_max: float = 50.0, n_terms: int = 200) -> Dict[str, Any]:
    """
    Compute |zeta(s)| over s in [0,1] x [0, im_max].
    Direct Dirichlet sum sum 1/n^s with n_terms (slow convergence at Re < 1
    but adequate for visualisation; magnitude > 0 trends OK away from zeros).
    """
    sigma = np.linspace(0.05, 0.95, n_re)
    t = np.linspace(0.5, im_max, n_im)
    SIG, T = np.meshgrid(sigma, t, indexing="xy")
    n = np.arange(1, n_terms + 1, dtype=float)
    # zeta(s) = sum 1/n^s = sum n^{-sigma} (cos(t log n) - i sin(t log n))
    log_n = np.log(n)
    # Vectorised sum (broadcast)
    Z_real = np.zeros_like(SIG)
    Z_imag = np.zeros_like(SIG)
    for k in range(n_terms):
        nk = n[k]
        amp = nk ** (-SIG)
        phase = T * log_n[k]
        Z_real += amp * np.cos(phase)
        Z_imag += -amp * np.sin(phase)
    Z_abs = np.sqrt(Z_real ** 2 + Z_imag ** 2)
    # First 12 non-trivial Riemann zeros (im parts)
    known_zeros = np.array([14.135, 21.022, 25.011, 30.425, 32.935, 37.586,
                            40.919, 43.327, 48.005, 49.774, 52.970, 56.446])
    known_zeros = known_zeros[known_zeros <= im_max]
    return {"sigma": sigma, "t": t, "SIG": SIG, "T": T,
            "Z_abs": Z_abs, "Z_real": Z_real, "Z_imag": Z_imag,
            "known_zeros": known_zeros}


# =============================================================================
# 4.  MODULAR j-INVARIANT  (upper half-plane)
# =============================================================================
def j_invariant_grid(n_re: int = 60, n_im: int = 60,
                     re_range: Tuple[float, float] = (-1.0, 1.0),
                     im_range: Tuple[float, float] = (0.5, 2.0)) -> Dict[str, Any]:
    """
    Compute |j(tau)| over the upper half plane.
    Uses E_4^3 / Delta from the q-expansion truncated to ~20 terms.
    """
    re = np.linspace(re_range[0], re_range[1], n_re)
    im = np.linspace(im_range[0], im_range[1], n_im)
    Re, Im = np.meshgrid(re, im, indexing="xy")
    # q = e^{2 pi i tau}
    q = np.exp(2 * np.pi * 1j * (Re + 1j * Im))
    # Eisenstein E_4 = 1 + 240 sum_{n>=1} sigma_3(n) q^n
    n_max = 16

    def sigma_k(n, k):
        s = 0
        for d in range(1, n + 1):
            if n % d == 0:
                s += d ** k
        return s
    E4 = np.ones_like(q)
    for nn in range(1, n_max + 1):
        E4 = E4 + 240.0 * sigma_k(nn, 3) * q ** nn
    # Discriminant Delta = q prod(1 - q^n)^24, truncated
    Delta = q.copy()
    for nn in range(1, n_max + 1):
        Delta = Delta * (1.0 - q ** nn) ** 24
    # j = E_4^3 / Delta
    j = (E4 ** 3) / (Delta + 1e-30)
    return {"re": re, "im": im, "Re": Re, "Im": Im,
            "j_abs": np.log10(np.abs(j) + 1.0),
            "j_real": np.real(j), "j_imag": np.imag(j)}


# =============================================================================
# 5.  POINCARE HALF-PLANE GEODESICS
# =============================================================================
def poincare_half_plane_geodesics(n_geo: int = 8) -> Dict[str, Any]:
    """
    Geodesics in upper half-plane H^2 with metric ds^2 = (dx^2+dy^2)/y^2.
    They are: vertical lines (Re=const) OR semi-circles centered on the x-axis.
    """
    th = np.linspace(0.001, np.pi - 0.001, 200)
    arcs = []
    rng = np.random.default_rng(0)
    centers = rng.uniform(-3, 3, n_geo)
    radii = rng.uniform(0.5, 2.5, n_geo)
    for c, r in zip(centers, radii):
        x = c + r * np.cos(th)
        y = r * np.sin(th)
        arcs.append({"x": x, "y": y, "kind": "semi"})
    # Verticals
    verts = rng.uniform(-2.5, 2.5, 4)
    y_v = np.linspace(0.05, 4.0, 200)
    for v in verts:
        arcs.append({"x": np.full_like(y_v, v), "y": y_v, "kind": "vert"})
    # Horocycles: circles tangent to x-axis at single point
    horocycles = []
    for cx in [-1.5, 0.0, 1.5]:
        for h in [0.4, 0.8, 1.2]:
            ang = np.linspace(0, 2 * np.pi, 100)
            horocycles.append({
                "x": cx + h * np.cos(ang),
                "y": h + h * np.sin(ang),
            })
    return {"arcs": arcs, "horocycles": horocycles}


# =============================================================================
# 6.  LORENTZ BOOST SPACETIME
# =============================================================================
def lorentz_minkowski(beta: float = 0.5, n_worldlines: int = 6) -> Dict[str, Any]:
    """
    Compute boosted simultaneity hyperplanes + worldlines in Minkowski (x,t).
    beta = v/c, gamma = 1/sqrt(1-beta^2).
    """
    beta = max(min(beta, 0.95), -0.95)
    gamma = 1.0 / math.sqrt(1.0 - beta * beta)
    # Light cone
    x_cone = np.linspace(-5, 5, 100)
    t_cone_pos = np.abs(x_cone)
    t_cone_neg = -np.abs(x_cone)
    # Worldlines in observer frame (vertical for stationary)
    rng = np.random.default_rng(1)
    starts = rng.uniform(-3, 3, n_worldlines)
    velocities = rng.uniform(-0.4, 0.4, n_worldlines)
    t_axis = np.linspace(-4, 4, 50)
    worldlines = []
    for x0, v in zip(starts, velocities):
        worldlines.append({
            "x": x0 + v * t_axis,
            "t": t_axis,
        })
    # Boosted axes (S' frame seen in S)
    # t' axis: x = beta t  (velocity = beta along x)
    # x' axis: t = beta x  (line of simultaneity at t'=0)
    t_pr_axis = {"x": beta * t_axis, "t": t_axis}
    x_pr_axis = {"x": t_axis, "t": beta * t_axis}
    # Hyperbolic invariant curves (proper time = const)
    tau_invariant = []
    for tau in [1.0, 2.0, 3.0]:
        x_h = tau * np.sinh(np.linspace(-1.5, 1.5, 50))
        t_h = tau * np.cosh(np.linspace(-1.5, 1.5, 50))
        tau_invariant.append({"x": x_h, "t": t_h, "tau": tau})
    return {"x_cone": x_cone, "t_cone_pos": t_cone_pos, "t_cone_neg": t_cone_neg,
            "worldlines": worldlines, "t_pr_axis": t_pr_axis, "x_pr_axis": x_pr_axis,
            "tau_invariant": tau_invariant, "beta": beta, "gamma": gamma}


# =============================================================================
# 7.  PENROSE P3 RHOMB TILING
# =============================================================================
def penrose_p3(depth: int = 4) -> Dict[str, Any]:
    """
    Aperiodic 5-fold tiling via substitution.
    Two rhomb types (thin 36/144 + fat 72/108).
    Triangles encoded as (kind, A, B, C) where kind in {'B','b','T','t'} for
    Robinson triangles; we then merge into rhombs at the end.

    Implementation uses Lord/Wilson L-tile + S-tile substitution rules.
    """
    GR = PHI

    def subdivide(triangles):
        result = []
        for kind, A, B, C in triangles:
            if kind == "L":  # Large (acute) triangle
                P = A + (B - A) / GR
                result.append(("L", C, P, B))
                result.append(("S", P, C, A))
            else:  # 'S' Small (obtuse) triangle
                Q = B + (A - B) / GR
                R = B + (C - B) / GR
                result.append(("L", R, C, A))
                result.append(("S", Q, R, B))
                result.append(("L", R, Q, A))
        return result

    # Initial: 10 triangles around origin (circular wedge cake)
    triangles = []
    for i in range(10):
        a1 = 2 * math.pi * i / 10.0
        a2 = 2 * math.pi * (i + 1) / 10.0
        A = np.array([0.0, 0.0])
        B = np.array([math.cos(a1), math.sin(a1)])
        C = np.array([math.cos(a2), math.sin(a2)])
        # Mirror every other triangle
        if i % 2 == 0:
            triangles.append(("L", A, B, C))
        else:
            triangles.append(("L", A, C, B))
    for _ in range(depth):
        triangles = subdivide(triangles)
    # Build polygons (just use the triangles directly as colored fills)
    polys = []
    for kind, A, B, C in triangles:
        polys.append({"verts": np.array([A, B, C]),
                      "kind": kind})
    return {"polys": polys, "depth": depth, "n": len(polys)}


# =============================================================================
# 8.  MANDELBROT + JULIA  (smooth coloring)
# =============================================================================
def mandelbrot_julia(n: int = 360, max_iter: int = 80,
                     julia_c: complex = complex(-0.8, 0.156),
                     bbox_m: Tuple[float, float, float, float] = (-2.2, 1.0, -1.3, 1.3),
                     bbox_j: Tuple[float, float, float, float] = (-1.6, 1.6, -1.2, 1.2)
                     ) -> Dict[str, Any]:
    """
    Mandelbrot set in c-plane + Julia set J(c) in z-plane with smooth
    fractional iteration coloring.
    """
    def escape(grid_re, grid_im, c_grid_or_const, max_iter, mandel=True):
        if mandel:
            c = grid_re + 1j * grid_im
            z = np.zeros_like(c)
        else:
            z = grid_re + 1j * grid_im
            c = c_grid_or_const  # complex constant
        out = np.zeros(z.shape, dtype=float)
        active = np.ones(z.shape, dtype=bool)
        for it in range(max_iter):
            z_active = z[active]
            z_active = z_active * z_active + (c[active] if mandel else c)
            z[active] = z_active
            esc = np.abs(z_active) > 4.0
            idx = np.where(active)
            for i, e in zip(zip(*idx), esc):
                if e:
                    # smooth fractional escape count
                    nu = it + 1 - math.log(math.log(abs(z[i[0], i[1]]) + 1e-9)) / math.log(2)
                    out[i[0], i[1]] = nu
            # Update active mask
            full_esc = np.zeros_like(active)
            full_esc[idx[0][esc], idx[1][esc]] = True
            active &= ~full_esc
        # Points still active never escape -> assign max_iter
        out[active] = max_iter
        return out

    # Mandelbrot
    re_m = np.linspace(bbox_m[0], bbox_m[1], n)
    im_m = np.linspace(bbox_m[2], bbox_m[3], n)
    R_m, I_m = np.meshgrid(re_m, im_m, indexing="xy")
    M = escape(R_m, I_m, None, max_iter, mandel=True)
    # Julia
    re_j = np.linspace(bbox_j[0], bbox_j[1], n)
    im_j = np.linspace(bbox_j[2], bbox_j[3], n)
    R_j, I_j = np.meshgrid(re_j, im_j, indexing="xy")
    J = escape(R_j, I_j, julia_c, max_iter, mandel=False)
    return {"re_m": re_m, "im_m": im_m, "M": M,
            "re_j": re_j, "im_j": im_j, "J": J,
            "julia_c": julia_c, "max_iter": max_iter}


# =============================================================================
# Layout helpers
# =============================================================================
def _layout(title: str, height: int = 420) -> Dict[str, Any]:
    return dict(
        title=dict(text=title, font=dict(family=PAL_MONO, color=PAL_TEXT, size=12)),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT, size=10),
        margin=dict(l=40, r=20, t=50, b=40), height=height,
    )


def _section(idx: str, title: str, color: str) -> None:
    safe_t = html_module.escape(title)
    st.markdown(
        f"<div style='padding:6px 10px;border-left:3px solid {color};"
        f"background:rgba(255,255,255,0.02);margin-top:8px;margin-bottom:4px;"
        f"font-family:{PAL_MONO};color:{PAL_TEXT};font-size:13px;'>"
        f"<span style='color:{color};font-weight:600;'>{idx}</span>  {safe_t}</div>",
        unsafe_allow_html=True,
    )


# =============================================================================
# RENDER
# =============================================================================
def render_string_geometry_lab_tab() -> None:
    st.markdown(
        f"<div style='padding:10px 14px;border:1px solid rgba(94,224,255,0.25);"
        f"border-radius:6px;background:rgba(13,17,24,0.6);font-family:{PAL_MONO};"
        f"color:{PAL_TEXT};font-size:12px;margin-bottom:12px;'>"
        f"<b style='color:{PAL_CYAN};'>Sigma String-Theory & Higher-Dim Geometry Lab</b>  "
        f"<span style='color:{PAL_TEXT_MID};'>"
        f"Calabi-Yau quintic - tesseract 4D - Riemann zeta - "
        f"modular j(tau) - Poincare half-plane - Lorentz boost - "
        f"Penrose P3 tiling - Mandelbrot+Julia"
        f"</span></div>",
        unsafe_allow_html=True,
    )
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        cy_k = st.select_slider("CY phase index k",
                                options=[0, 1, 2, 3, 4],
                                value=2, key="sgl_cyk")
        boost_beta = st.select_slider("Lorentz beta = v/c",
                                       options=[0.0, 0.3, 0.5, 0.7, 0.85, 0.95],
                                       value=0.5, key="sgl_b")
    with c2:
        tess_angle = st.select_slider("Tesseract base angle",
                                      options=[0.0, 0.2, 0.4, 0.6, 0.8, 1.2],
                                      value=0.4, key="sgl_ta")
        penrose_depth = st.select_slider("Penrose depth",
                                         options=[2, 3, 4, 5],
                                         value=4, key="sgl_pd")
    with c3:
        julia_re = st.select_slider("Julia c (real)",
                                    options=[-1.0, -0.8, -0.5, -0.4, 0.0, 0.4],
                                    value=-0.8, key="sgl_jr")
        julia_im = st.select_slider("Julia c (imag)",
                                    options=[-0.4, -0.1, 0.0, 0.156, 0.27, 0.4],
                                    value=0.156, key="sgl_ji")

    if not st.button("Run higher-dim analysis", key="sgl_run", type="primary"):
        st.info("Pick parameters, then click **Run higher-dim analysis**.")
        return

    with st.spinner("Calabi-Yau quintic slice..."):
        cy = calabi_yau_slice(k1=int(cy_k), k2=(int(cy_k) + 1) % 5)
    with st.spinner("Tesseract 4D rotation..."):
        tess = tesseract_project(angle_xy=float(tess_angle),
                                  angle_xz=float(tess_angle) * 1.3,
                                  angle_xw=float(tess_angle) * 1.6,
                                  angle_yw=float(tess_angle) * 0.7)
    with st.spinner("Riemann zeta over critical strip..."):
        zeta = riemann_zeta_grid(n_re=20, n_im=60, im_max=50.0, n_terms=120)
    with st.spinner("Modular j-invariant..."):
        jmod = j_invariant_grid(n_re=40, n_im=40)
    with st.spinner("Poincare half-plane geodesics..."):
        poin = poincare_half_plane_geodesics()
    with st.spinner(f"Lorentz boost (beta={boost_beta})..."):
        lor = lorentz_minkowski(beta=float(boost_beta))
    with st.spinner(f"Penrose P3 (depth {penrose_depth})..."):
        pen = penrose_p3(depth=int(penrose_depth))
    with st.spinner("Mandelbrot + Julia escape time..."):
        mj = mandelbrot_julia(n=200, max_iter=60,
                              julia_c=complex(float(julia_re), float(julia_im)))

    # KPI strip
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("CY (k1,k2)", f"({cy['k1']},{cy['k2']})")
    k2.metric("Tesseract verts", f"{len(tess['verts'])}",
              delta=f"{len(tess['edges'])} edges")
    k3.metric("Zeta zeros shown", f"{len(zeta['known_zeros'])}",
              delta="all on Re=1/2")
    k4.metric("Lorentz gamma", f"{lor['gamma']:.3f}",
              delta=f"beta={lor['beta']:.2f}")
    k5.metric("Penrose tiles", f"{pen['n']}",
              delta=f"depth {pen['depth']}")
    k6.metric("Mandel mean iter", f"{float(mj['M'].mean()):.2f}")

    # (a) Calabi-Yau
    _section("(a)", f"Calabi-Yau quintic slice (k1={cy['k1']}, k2={cy['k2']})", PAL_PURPLE)
    fig_a = go.Figure(data=[go.Surface(
        x=cy["x"], y=cy["y"], z=cy["z"],
        surfacecolor=cy["color"], colorscale="Plasma",
        colorbar=dict(title="Im z2"),
    )])
    fig_a.update_layout(**_layout(
        "z_1^5 + z_2^5 = 1   slice of Fermat quintic in CP^4",
        height=520))
    fig_a.update_layout(scene=dict(
        xaxis=dict(title="Re z1", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        yaxis=dict(title="Im z1", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        zaxis=dict(title="Re z2", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        bgcolor=PAL_PANEL,
        camera=dict(eye=dict(x=1.5, y=1.5, z=1.0)),
    ))
    st.plotly_chart(fig_a, width='stretch', key="sgl_a")

    # (b) Tesseract
    _section("(b)", "Tesseract (4D hypercube) -> 3D stereographic projection", PAL_CYAN)
    fig_b = go.Figure()
    # Edges
    for i, j in tess["edges"]:
        fig_b.add_trace(go.Scatter3d(
            x=[tess["verts"][i, 0], tess["verts"][j, 0]],
            y=[tess["verts"][i, 1], tess["verts"][j, 1]],
            z=[tess["verts"][i, 2], tess["verts"][j, 2]],
            mode="lines", line=dict(color=PAL_CYAN, width=3),
            showlegend=False, hoverinfo="skip",
        ))
    # Vertices
    fig_b.add_trace(go.Scatter3d(
        x=tess["verts"][:, 0], y=tess["verts"][:, 1], z=tess["verts"][:, 2],
        mode="markers",
        marker=dict(color=tess["w"], size=8, colorscale="Plasma",
                    line=dict(width=0.5, color="white"),
                    colorbar=dict(title="w (4th dim)")),
        showlegend=False,
    ))
    fig_b.update_layout(**_layout(
        f"16 vertices, {len(tess['edges'])} edges, 24 faces, 8 cubes - "
        f"rotated in xy/xz/xw/yw",
        height=520))
    fig_b.update_layout(scene=dict(
        xaxis=dict(backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        yaxis=dict(backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        zaxis=dict(backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        bgcolor=PAL_PANEL,
        camera=dict(eye=dict(x=2.0, y=2.0, z=1.5)),
    ))
    st.plotly_chart(fig_b, width='stretch', key="sgl_b")

    # (c) Riemann zeta
    _section("(c)", "Riemann zeta function over critical strip", PAL_GOLD)
    fig_c = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4],
        specs=[[{"type": "heatmap"}, {"type": "scatter"}]],
        subplot_titles=("|zeta(s)| over critical strip [0,1] x [0, 50]",
                        "first 12 known zeros (all on Re=1/2)"))
    fig_c.add_trace(go.Heatmap(
        x=zeta["sigma"], y=zeta["t"], z=np.log10(zeta["Z_abs"] + 1e-3),
        colorscale="Viridis", colorbar=dict(title="log|zeta|"),
    ), row=1, col=1)
    # Known zeros
    fig_c.add_trace(go.Scatter(
        x=[0.5] * len(zeta["known_zeros"]), y=zeta["known_zeros"],
        mode="markers",
        marker=dict(color=PAL_RED, size=10, symbol="diamond",
                    line=dict(color="white", width=1)),
        showlegend=False,
    ), row=1, col=1)
    fig_c.add_vline(x=0.5, line_dash="dash", line_color=PAL_GOLD, row=1, col=1,
                    annotation_text="critical line",
                    annotation_font=dict(color=PAL_GOLD, family=PAL_MONO, size=10))
    fig_c.update_xaxes(title_text="Re(s) = sigma", row=1, col=1, gridcolor=PAL_LINE)
    fig_c.update_yaxes(title_text="Im(s) = t", row=1, col=1, gridcolor=PAL_LINE)
    # Right: |zeta(0.5 + i t)|
    sigma_idx = int(np.argmin(np.abs(zeta["sigma"] - 0.5)))
    fig_c.add_trace(go.Scatter(
        x=zeta["t"], y=zeta["Z_abs"][:, sigma_idx], mode="lines",
        line=dict(color=PAL_CYAN, width=2),
        name="|zeta(1/2 + i t)|", showlegend=False,
    ), row=1, col=2)
    for z0 in zeta["known_zeros"]:
        fig_c.add_vline(x=float(z0), line_dash="dot", line_color=PAL_RED,
                        line_width=0.6, opacity=0.6, row=1, col=2)
    fig_c.update_xaxes(title_text="t (Im(s))", row=1, col=2, gridcolor=PAL_LINE)
    fig_c.update_yaxes(title_text="|zeta(1/2 + i t)|", row=1, col=2, gridcolor=PAL_LINE)
    fig_c.update_layout(**_layout(
        "zeta(s) = sum 1/n^s    Riemann hypothesis: all non-trivial zeros have Re(s) = 1/2",
        height=460))
    st.plotly_chart(fig_c, width='stretch', key="sgl_c")

    # (d) j-invariant
    _section("(d)", "Modular j-invariant on upper half-plane", PAL_GREEN)
    fig_d = go.Figure(data=[go.Surface(
        x=jmod["Re"], y=jmod["Im"], z=jmod["j_abs"],
        colorscale="Turbo",
        colorbar=dict(title="log10|j|"),
    )])
    fig_d.update_layout(**_layout(
        "j(tau) = E_4^3 / Delta = 1/q + 744 + 196884 q + ...",
        height=480))
    fig_d.update_layout(scene=dict(
        xaxis=dict(title="Re(tau)", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        yaxis=dict(title="Im(tau)", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        zaxis=dict(title="log|j|", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        bgcolor=PAL_PANEL,
        camera=dict(eye=dict(x=1.5, y=-1.5, z=1.0)),
    ))
    st.plotly_chart(fig_d, width='stretch', key="sgl_d")

    # (e) Poincare half-plane
    _section("(e)", "Poincare half-plane H^2 with metric ds^2 = (dx^2+dy^2)/y^2", PAL_BLUE)
    fig_e = go.Figure()
    # x-axis (boundary at infinity)
    fig_e.add_trace(go.Scatter(
        x=[-5, 5], y=[0, 0], mode="lines",
        line=dict(color=PAL_TEXT_MID, width=1, dash="dot"),
        showlegend=False, hoverinfo="skip",
    ))
    for arc in poin["arcs"]:
        col = PAL_CYAN if arc["kind"] == "semi" else PAL_GOLD
        fig_e.add_trace(go.Scatter(
            x=arc["x"], y=arc["y"], mode="lines",
            line=dict(color=col, width=1.8),
            showlegend=False, hoverinfo="skip",
        ))
    for hc in poin["horocycles"]:
        fig_e.add_trace(go.Scatter(
            x=hc["x"], y=hc["y"], mode="lines",
            line=dict(color=PAL_PURPLE, width=1, dash="dash"),
            showlegend=False, hoverinfo="skip", opacity=0.5,
        ))
    fig_e.update_xaxes(title_text="x", gridcolor=PAL_LINE, range=[-5, 5])
    fig_e.update_yaxes(title_text="y > 0", gridcolor=PAL_LINE, range=[0, 4],
                      scaleanchor="x", scaleratio=1)
    fig_e.update_layout(**_layout(
        "Geodesics: vertical lines + semi-circles centered on x-axis. "
        "Horocycles (dashed): tangent to boundary.",
        height=440))
    st.plotly_chart(fig_e, width='stretch', key="sgl_e")

    # (f) Lorentz boost Minkowski
    _section("(f)", f"Lorentz boost in Minkowski diagram (gamma={lor['gamma']:.3f})", PAL_RED)
    fig_f = go.Figure()
    # Light cone
    fig_f.add_trace(go.Scatter(
        x=lor["x_cone"], y=lor["t_cone_pos"], mode="lines",
        line=dict(color=PAL_GOLD, width=2, dash="dash"), name="light cone",
    ))
    fig_f.add_trace(go.Scatter(
        x=lor["x_cone"], y=lor["t_cone_neg"], mode="lines",
        line=dict(color=PAL_GOLD, width=2, dash="dash"), showlegend=False,
    ))
    # Worldlines
    for i, w in enumerate(lor["worldlines"]):
        fig_f.add_trace(go.Scatter(
            x=w["x"], y=w["t"], mode="lines",
            line=dict(color=PAL_BLUE, width=1.2, dash="dot"),
            showlegend=False, hoverinfo="skip",
        ))
    # Boosted axes
    fig_f.add_trace(go.Scatter(
        x=lor["t_pr_axis"]["x"], y=lor["t_pr_axis"]["t"], mode="lines",
        line=dict(color=PAL_CYAN, width=2.5), name="t' axis",
    ))
    fig_f.add_trace(go.Scatter(
        x=lor["x_pr_axis"]["x"], y=lor["x_pr_axis"]["t"], mode="lines",
        line=dict(color=PAL_RED, width=2.5), name="x' axis (simultaneity)",
    ))
    # Hyperbolic invariants
    for inv in lor["tau_invariant"]:
        fig_f.add_trace(go.Scatter(
            x=inv["x"], y=inv["t"], mode="lines",
            line=dict(color=PAL_PURPLE, width=1.2),
            name=f"tau={inv['tau']}", showlegend=False, opacity=0.6,
        ))
    fig_f.update_xaxes(title_text="x", gridcolor=PAL_LINE, range=[-5, 5])
    fig_f.update_yaxes(title_text="t", gridcolor=PAL_LINE, range=[-4, 4],
                       scaleanchor="x", scaleratio=1)
    fig_f.update_layout(**_layout(
        f"x' = gamma(x - vt),  t' = gamma(t - vx/c^2),  beta={lor['beta']:.2f}",
        height=480))
    st.plotly_chart(fig_f, width='stretch', key="sgl_f")

    # (g) Penrose tiling
    _section("(g)", f"Penrose P3 aperiodic tiling (depth {pen['depth']}, {pen['n']} tiles)", PAL_PURPLE)
    fig_g = go.Figure()
    color_map = {"L": PAL_GOLD, "S": PAL_PURPLE}
    line_color = "rgba(255,255,255,0.18)"
    for poly in pen["polys"]:
        v = poly["verts"]
        fig_g.add_trace(go.Scatter(
            x=[v[0, 0], v[1, 0], v[2, 0], v[0, 0]],
            y=[v[0, 1], v[1, 1], v[2, 1], v[0, 1]],
            mode="lines", fill="toself",
            fillcolor=color_map.get(poly["kind"], PAL_BLUE),
            line=dict(color=line_color, width=0.4),
            opacity=0.85, showlegend=False, hoverinfo="skip",
        ))
    fig_g.update_xaxes(visible=False, range=[-1.1, 1.1],
                       scaleanchor="y", scaleratio=1)
    fig_g.update_yaxes(visible=False, range=[-1.1, 1.1])
    fig_g.update_layout(**_layout(
        f"Substitution rules on Robinson triangles - 5-fold symmetry - "
        f"phi = {PHI:.6f}",
        height=560))
    st.plotly_chart(fig_g, width='stretch', key="sgl_g")

    # (h) Mandelbrot + Julia
    _section("(h)", f"Mandelbrot + Julia (c = {julia_re} + {julia_im}i)", PAL_CYAN)
    fig_h = make_subplots(rows=1, cols=2,
        subplot_titles=("Mandelbrot set in c-plane",
                        f"Julia set J(c) for c={julia_re}+{julia_im}i"))
    fig_h.add_trace(go.Heatmap(
        x=mj["re_m"], y=mj["im_m"], z=mj["M"],
        colorscale="Plasma", showscale=False,
    ), row=1, col=1)
    fig_h.update_xaxes(title_text="Re(c)", row=1, col=1, gridcolor=PAL_LINE,
                       scaleanchor="y", scaleratio=1)
    fig_h.update_yaxes(title_text="Im(c)", row=1, col=1, gridcolor=PAL_LINE)
    fig_h.add_trace(go.Heatmap(
        x=mj["re_j"], y=mj["im_j"], z=mj["J"],
        colorscale="Inferno", colorbar=dict(title="iter"),
    ), row=1, col=2)
    fig_h.update_xaxes(title_text="Re(z)", row=1, col=2, gridcolor=PAL_LINE,
                       scaleanchor="y2", scaleratio=1)
    fig_h.update_yaxes(title_text="Im(z)", row=1, col=2, gridcolor=PAL_LINE)
    fig_h.update_layout(**_layout(
        f"z_(n+1) = z_n^2 + c   smooth-iteration coloring (max_iter={mj['max_iter']})",
        height=460))
    st.plotly_chart(fig_h, width='stretch', key="sgl_h")

    # Footer
    st.markdown(
        f"<div style='padding:6px 10px;border-top:1px solid rgba(255,255,255,0.05);"
        f"margin-top:14px;font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:10px;'>"
        f"Sigma String-Theory Lab - pure NumPy - "
        f"CY k={cy_k} - tess_angle={tess_angle} - beta={boost_beta} - "
        f"Penrose depth={penrose_depth} - Julia c={julia_re}+{julia_im}i - "
        f"{_dt.datetime.now(_dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}"
        f"</div>",
        unsafe_allow_html=True,
    )
