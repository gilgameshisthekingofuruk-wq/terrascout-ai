"""
Fractal Geometry & Iterated Function Systems Laboratory - 25th flagship math
lab (Phi-5).

Eight algorithms exploring fractals, self-similarity, IFS attractors, strange
attractors, and multifractal scaling.

  1.  MANDELBROT SET  (escape-time iteration)
        z_{n+1} = z_n^2 + c,  c in C
      Color by escape iteration; the boundary is fractal with Hausdorff
      dimension exactly 2 (Shishikura 1998).

  2.  JULIA SET FAMILY  (parameter sweep)
        z_{n+1} = z_n^2 + c   for fixed c, varying z_0
      Connected for c in M, totally disconnected outside.
      Renders 4 Julia sets at canonical parameter values.

  3.  ITERATED FUNCTION SYSTEM ATTRACTORS  (Barnsley fern, Sierpinski, dragon)
        x_{n+1} = w_i(x_n)  with probability p_i
      Random iteration converges to the unique compact attractor of
      the contraction set {w_i}.

  4.  L-SYSTEM RENDERING  (Lindenmayer turtle graphics)
        Axiom + production rules iterated for n generations
      Generate Koch snowflake, dragon curve, plant via turtle interpretation.

  5.  STRANGE ATTRACTORS IN 3D  (Lorenz, Roessler, Aizawa, Halvorsen)
        4 different ODE systems, each producing a fractal attractor in R^3
      Computed via RK4 + Plotly Scatter3d color-coded by speed.

  6.  BOX-COUNTING DIMENSION  (Minkowski-Bouligand)
        D_box = lim_{eps->0} log N(eps) / log(1/eps)
      Empirical estimation on the Sierpinski triangle and Koch curve;
      verify the theoretical values D_S = log 3/log 2,
      D_K = log 4/log 3.

  7.  MULTIFRACTAL SPECTRUM f(alpha)  (binomial cascade)
        p_left = p, p_right = 1 - p   recursive masure
      Compute generalized dimensions D_q and the Legendre transform
      f(alpha) for the binomial multinomial cascade.

  8.  COMPLEX NEWTON'S METHOD BASINS  (z^3 - 1)
        z_{n+1} = z_n - f(z_n) / f'(z_n)
      Color points by which root they converge to; basin boundaries are
      a Wada-type fractal with infinite chains of self-similar islands.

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


# =============================================================================
# 1.  MANDELBROT SET
# =============================================================================
def mandelbrot(width: int = 320, height: int = 240,
               x_center: float = -0.5, y_center: float = 0.0,
               zoom: float = 1.0, max_iter: int = 80) -> Dict[str, Any]:
    """Vectorized escape-time iteration. Returns iteration count grid."""
    aspect = width / height
    span_x = 3.0 / zoom
    span_y = span_x / aspect
    x = np.linspace(x_center - span_x / 2, x_center + span_x / 2, width)
    y = np.linspace(y_center - span_y / 2, y_center + span_y / 2, height)
    X, Y = np.meshgrid(x, y)
    C = X + 1j * Y
    Z = np.zeros_like(C)
    out = np.full(C.shape, max_iter, dtype=float)
    mask = np.full(C.shape, True)
    for k in range(max_iter):
        Z[mask] = Z[mask] * Z[mask] + C[mask]
        escaped = (np.abs(Z) > 2.0) & mask
        out[escaped] = k - np.log2(np.log(np.abs(Z[escaped]) + 1e-9))
        mask &= ~escaped
    out[mask] = max_iter
    return {"img": out, "x": x, "y": y, "max_iter": max_iter,
            "x_center": x_center, "y_center": y_center, "zoom": zoom}


# =============================================================================
# 2.  JULIA SET FAMILY
# =============================================================================
def julia_set(c: complex = -0.7 + 0.27015j, width: int = 320, height: int = 240,
              max_iter: int = 80, span: float = 3.0) -> Dict[str, Any]:
    """Escape-time Julia set for fixed c, varying z_0."""
    aspect = width / height
    sx = span
    sy = span / aspect
    x = np.linspace(-sx / 2, sx / 2, width)
    y = np.linspace(-sy / 2, sy / 2, height)
    X, Y = np.meshgrid(x, y)
    Z = X + 1j * Y
    out = np.full(Z.shape, max_iter, dtype=float)
    mask = np.full(Z.shape, True)
    for k in range(max_iter):
        Z[mask] = Z[mask] * Z[mask] + c
        escaped = (np.abs(Z) > 2.0) & mask
        out[escaped] = k - np.log2(np.log(np.abs(Z[escaped]) + 1e-9))
        mask &= ~escaped
    out[mask] = max_iter
    return {"img": out, "c": c, "x": x, "y": y, "max_iter": max_iter}


# =============================================================================
# 3.  IFS ATTRACTORS (Barnsley fern, Sierpinski triangle, Heighway dragon)
# =============================================================================
def _ifs_iterate(maps: List[np.ndarray], probs: List[float],
                 n_pts: int, seed: int = 0) -> np.ndarray:
    """maps: list of 3x3 affine matrices [[a,b,e],[c,d,f],[0,0,1]]."""
    rng = np.random.default_rng(seed)
    p = np.array([0.0, 0.0, 1.0])
    pts = np.zeros((n_pts, 2))
    cum = np.cumsum(probs)
    for i in range(n_pts):
        r = rng.random()
        idx = np.searchsorted(cum, r)
        p = maps[idx] @ p
        pts[i] = p[:2]
    return pts


def barnsley_fern(n_pts: int = 30000, seed: int = 0) -> Dict[str, Any]:
    """Classic Barnsley fern."""
    M = [
        np.array([[0.00,  0.00, 0.00], [0.00, 0.16, 0.00], [0, 0, 1]]),
        np.array([[0.85,  0.04, 0.00], [-0.04, 0.85, 1.60], [0, 0, 1]]),
        np.array([[0.20, -0.26, 0.00], [0.23, 0.22, 1.60], [0, 0, 1]]),
        np.array([[-0.15, 0.28, 0.00], [0.26, 0.24, 0.44], [0, 0, 1]]),
    ]
    p = [0.01, 0.85, 0.07, 0.07]
    pts = _ifs_iterate(M, p, n_pts, seed=seed)
    return {"pts": pts, "n_pts": n_pts}


def sierpinski_chaos(n_pts: int = 25000, seed: int = 0) -> Dict[str, Any]:
    """Chaos game: random midpoint to 3 vertices."""
    rng = np.random.default_rng(seed)
    V = np.array([[0, 0], [1, 0], [0.5, math.sqrt(3) / 2]])
    p = np.array([0.5, 0.3])
    pts = np.zeros((n_pts, 2))
    for i in range(n_pts):
        v = V[rng.integers(0, 3)]
        p = 0.5 * (p + v)
        pts[i] = p
    return {"pts": pts, "n_pts": n_pts, "vertices": V}


def heighway_dragon(n_pts: int = 20000, seed: int = 0) -> Dict[str, Any]:
    """Heighway dragon via 2-map IFS."""
    s = math.sqrt(0.5)
    M = [
        np.array([[s * math.cos(math.pi / 4), -s * math.sin(math.pi / 4), 0.0],
                  [s * math.sin(math.pi / 4),  s * math.cos(math.pi / 4), 0.0],
                  [0, 0, 1]]),
        np.array([[s * math.cos(3 * math.pi / 4), -s * math.sin(3 * math.pi / 4), 1.0],
                  [s * math.sin(3 * math.pi / 4),  s * math.cos(3 * math.pi / 4), 0.0],
                  [0, 0, 1]]),
    ]
    p = [0.5, 0.5]
    pts = _ifs_iterate(M, p, n_pts, seed=seed)
    return {"pts": pts, "n_pts": n_pts}


# =============================================================================
# 4.  L-SYSTEM RENDERING (Lindenmayer turtle)
# =============================================================================
def l_system(axiom: str, rules: Dict[str, str], n_iter: int,
             angle_deg: float, step: float = 1.0) -> Dict[str, Any]:
    """Iterate axiom by replacement, then turtle-interpret."""
    s = axiom
    for _ in range(n_iter):
        s = "".join(rules.get(ch, ch) for ch in s)
    angle = math.radians(angle_deg)
    x, y = 0.0, 0.0
    heading = math.pi / 2
    pts = [(x, y)]
    breaks: List[int] = []
    stack: List[Tuple[float, float, float]] = []
    for ch in s:
        if ch in "FG":
            x = x + step * math.cos(heading)
            y = y + step * math.sin(heading)
            pts.append((x, y))
        elif ch == "+":
            heading += angle
        elif ch == "-":
            heading -= angle
        elif ch == "[":
            stack.append((x, y, heading))
        elif ch == "]":
            x, y, heading = stack.pop()
            breaks.append(len(pts))
            pts.append((float("nan"), float("nan")))
            pts.append((x, y))
    arr = np.array(pts)
    return {"pts": arr, "axiom_iter": s[:60] + ("..." if len(s) > 60 else ""),
            "length": len(s), "n_iter": n_iter}


# =============================================================================
# 5.  STRANGE ATTRACTORS IN 3D
# =============================================================================
def _rk4(rhs, s0, dt, n):
    s = np.array(s0, dtype=float)
    out = np.zeros((n + 1, len(s)))
    out[0] = s
    for i in range(n):
        k1 = rhs(s)
        k2 = rhs(s + 0.5 * dt * k1)
        k3 = rhs(s + 0.5 * dt * k2)
        k4 = rhs(s + dt * k3)
        s = s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        out[i + 1] = s
    return out


def strange_attractors(n_steps: int = 5000) -> Dict[str, Any]:
    def lorenz(s):
        x, y, z = s
        return np.array([10 * (y - x), x * (28 - z) - y, x * y - 8 / 3 * z])

    def rossler(s):
        x, y, z = s
        return np.array([-y - z, x + 0.2 * y, 0.2 + z * (x - 5.7)])

    def aizawa(s):
        x, y, z = s
        a, b, c, d, e, f = 0.95, 0.7, 0.6, 3.5, 0.25, 0.1
        return np.array([(z - b) * x - d * y,
                         d * x + (z - b) * y,
                         c + a * z - z ** 3 / 3 - (x ** 2 + y ** 2)
                         * (1 + e * z) + f * z * x ** 3])

    def halvorsen(s):
        x, y, z = s
        a = 1.4
        return np.array([-a * x - 4 * y - 4 * z - y ** 2,
                         -a * y - 4 * z - 4 * x - z ** 2,
                         -a * z - 4 * x - 4 * y - x ** 2])

    L = _rk4(lorenz, [1.0, 1.0, 1.0], 0.01, n_steps)
    R = _rk4(rossler, [1.0, 1.0, 1.0], 0.05, n_steps)
    A = _rk4(aizawa, [0.1, 0.0, 0.0], 0.02, n_steps)
    H = _rk4(halvorsen, [-5.0, 0.0, 0.0], 0.005, n_steps)
    return {"lorenz": L, "rossler": R, "aizawa": A, "halvorsen": H}


# =============================================================================
# 6.  BOX-COUNTING DIMENSION
# =============================================================================
def box_counting(pts: np.ndarray, eps_levels: int = 8) -> Dict[str, Any]:
    """
    Estimate box-counting (Minkowski-Bouligand) dimension of a 2D point set.
    Returns log(1/eps), log N(eps), and slope.
    """
    pts = np.asarray(pts, dtype=float)
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    span = max(xmax - xmin, ymax - ymin)
    eps_arr = span / (2 ** np.arange(1, eps_levels + 1))
    N = []
    for eps in eps_arr:
        ix = np.floor((pts[:, 0] - xmin) / eps).astype(int)
        iy = np.floor((pts[:, 1] - ymin) / eps).astype(int)
        cells = set(zip(ix.tolist(), iy.tolist()))
        N.append(len(cells))
    log_eps_inv = np.log(1.0 / eps_arr)
    log_N = np.log(N)
    slope, intercept = np.polyfit(log_eps_inv, log_N, 1)
    return {
        "eps": eps_arr, "N": np.array(N),
        "log_eps_inv": log_eps_inv, "log_N": log_N,
        "dimension": float(slope),
    }


# =============================================================================
# 7.  MULTIFRACTAL SPECTRUM (binomial cascade)
# =============================================================================
def multifractal_spectrum(p_left: float = 0.7, n_levels: int = 12,
                          q_arr: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    Binomial multinomial cascade: each cell splits into two with masses
    p_left and 1-p_left. Compute generalized dimensions D_q and the
    Legendre transform alpha(q), f(alpha).

        tau(q) = -log_2(p^q + (1-p)^q)
        D_q   = tau(q) / (q - 1)            (q != 1)
        alpha(q) = -d tau / dq
        f(alpha) = q*alpha + tau(q)
    """
    if q_arr is None:
        q_arr = np.linspace(-3.0, 5.0, 200)
    p = p_left
    tau = -np.log2(p ** q_arr + (1 - p) ** q_arr)
    # alpha(q) via finite difference (Halsey et al. 1986: alpha = dtau/dq)
    alpha = np.gradient(tau, q_arr)
    f = q_arr * alpha - tau
    # Generalized dimensions D_q
    Dq = np.where(np.abs(q_arr - 1) < 1e-9, np.nan, tau / (q_arr - 1))
    # Information dimension D_1 (analytic limit)
    D1 = -p * math.log2(p) - (1 - p) * math.log2(1 - p)
    return {
        "q": q_arr, "tau": tau, "alpha": alpha, "f": f, "Dq": Dq,
        "D1": D1, "p_left": p, "n_levels": n_levels,
    }


# =============================================================================
# 8.  COMPLEX NEWTON'S METHOD BASINS  (z^3 - 1)
# =============================================================================
def newton_basins(width: int = 320, height: int = 240,
                  span: float = 3.0, max_iter: int = 40,
                  tol: float = 1e-6) -> Dict[str, Any]:
    """
    For f(z) = z^3 - 1, color each (x, y) by which root the orbit converges to.
    """
    aspect = width / height
    sx = span
    sy = span / aspect
    x = np.linspace(-sx / 2, sx / 2, width)
    y = np.linspace(-sy / 2, sy / 2, height)
    X, Y = np.meshgrid(x, y)
    Z = X + 1j * Y
    roots = np.array([1.0, np.exp(2j * np.pi / 3), np.exp(-2j * np.pi / 3)])
    out_root = np.full(Z.shape, -1, dtype=int)
    out_iter = np.zeros(Z.shape, dtype=float)
    for k in range(max_iter):
        with np.errstate(divide="ignore", invalid="ignore"):
            Zp = Z - (Z ** 3 - 1) / (3 * Z ** 2 + 1e-30)
        for r_idx, r in enumerate(roots):
            close = (np.abs(Zp - r) < tol) & (out_root == -1)
            out_root[close] = r_idx
            out_iter[close] = k
        Z = Zp
    out_root[out_root == -1] = 0
    return {"root_idx": out_root, "iter_count": out_iter,
            "x": x, "y": y, "roots": roots}


# =============================================================================
# CACHING
# =============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def _compute_all(seed: int, mb_zoom: float, julia_c_re: float,
                 julia_c_im: float, ifs_pts: int, l_iter: int,
                 attractor_steps: int, p_cascade: float,
                 newton_span: float) -> Dict[str, Any]:
    return {
        "mb": mandelbrot(width=400, height=300, zoom=mb_zoom, max_iter=120),
        "julias": [julia_set(c=c, width=300, height=300, max_iter=100)
                    for c in (
                        complex(julia_c_re, julia_c_im),
                        -0.4 + 0.6j,
                        0.285 + 0.01j,
                        -0.835 - 0.2321j,
                    )],
        "fern": barnsley_fern(n_pts=ifs_pts, seed=seed),
        "sierp": sierpinski_chaos(n_pts=int(ifs_pts * 0.7), seed=seed),
        "dragon": heighway_dragon(n_pts=int(ifs_pts * 0.5), seed=seed),
        "lsys_koch": l_system("F", {"F": "F+F--F+F"},
                              n_iter=min(l_iter, 4), angle_deg=60),
        "lsys_dragon": l_system("FX", {"X": "X+YF+", "Y": "-FX-Y"},
                                 n_iter=min(l_iter + 4, 11), angle_deg=90),
        "lsys_plant": l_system("X", {"X": "F+[[X]-X]-F[-FX]+X",
                                      "F": "FF"},
                                n_iter=min(l_iter, 4), angle_deg=25),
        "attractors": strange_attractors(n_steps=attractor_steps),
        "boxcount_sierp": None,    # filled below
        "multifrac": multifractal_spectrum(p_left=p_cascade),
        "newton": newton_basins(width=320, height=320, span=newton_span,
                                max_iter=40),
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


def render_fractal_geometry_lab_tab() -> None:
    """Fractal Geometry & IFS Lab - flagship #25 (Phi-5)."""
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};font-size:1.4rem;"
        f"font-weight:700;letter-spacing:.06em;'>"
        f"PHI-25 - FRACTAL GEOMETRY &amp; IFS LAB</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        f"margin-top:.2rem;'>Mandelbrot &middot; Julia &middot; IFS &middot; "
        f"L-systems &middot; strange attractors &middot; box-counting "
        f"&middot; multifractal &middot; Newton basins</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Parameters", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            seed = st.number_input("seed", 0, 9999, 0, key="fgl_seed")
            mb_zoom = st.slider("Mandelbrot zoom", 0.5, 50.0, 1.0, 0.5,
                                 key="fgl_mz")
        with c2:
            julia_re = st.slider("Julia c (real)", -1.5, 1.5, -0.7, 0.05,
                                  key="fgl_jr")
            julia_im = st.slider("Julia c (imag)", -1.0, 1.0, 0.27015, 0.01,
                                  key="fgl_ji")
        with c3:
            ifs_pts = st.slider("IFS points", 5000, 60000, 25000, 5000,
                                 key="fgl_ifs")
            l_iter = st.slider("L-system depth", 2, 7, 4, 1, key="fgl_li")
            attr_steps = st.slider("attractor steps", 2000, 12000, 5000, 500,
                                    key="fgl_atr")
            p_cascade = st.slider("multifractal p_left", 0.5, 0.95, 0.7, 0.05,
                                   key="fgl_mfp")
            newton_span = st.slider("Newton span", 1.0, 5.0, 3.0, 0.5,
                                     key="fgl_ns")

    if not st.button("RUN FRACTAL SUITE", key="fgl_run", type="primary"):
        st.info("Configure parameters and click RUN to compute all 8 algorithms.")
        return

    with st.spinner("Iterating Mandelbrot/Julia/IFS/L-systems/attractors..."):
        out = _compute_all(int(seed), float(mb_zoom), float(julia_re),
                           float(julia_im), int(ifs_pts), int(l_iter),
                           int(attr_steps), float(p_cascade), float(newton_span))
        # Box-count Sierpinski
        out["boxcount_sierp"] = box_counting(out["sierp"]["pts"], eps_levels=7)

    # ---- (a) Mandelbrot ---------------------------------------------------
    _section("(a)", "Mandelbrot escape-time fractal", PAL_GOLD)
    mb = out["mb"]
    fig_a = go.Figure(go.Heatmap(
        z=mb["img"], x=mb["x"], y=mb["y"],
        colorscale="Magma", colorbar=dict(title="iter"),
    ))
    fig_a.update_layout(
        height=460, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="Re(c)", color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                   scaleanchor="y", scaleratio=1.0),
        yaxis=dict(title="Im(c)", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_a, width='stretch', key="fgl_a")
    st.caption(f"Center ({mb['x_center']:+.4f}, {mb['y_center']:+.4f}i), "
               f"zoom {mb['zoom']:.1f}x, max_iter = {mb['max_iter']}. "
               f"Boundary dim = 2 (Shishikura).")

    # ---- (b) Julia set quadrant ------------------------------------------
    _section("(b)", "Julia set parameter sweep", PAL_PURPLE)
    fig_b = make_subplots(rows=2, cols=2,
                          subplot_titles=[f"c = {j['c']:+.3f}"
                                           for j in out["julias"]])
    for i, j in enumerate(out["julias"]):
        r, col = divmod(i, 2)
        fig_b.add_trace(go.Heatmap(z=j["img"], x=j["x"], y=j["y"],
                                    colorscale="Inferno", showscale=False),
                         row=r + 1, col=col + 1)
        fig_b.update_xaxes(scaleanchor=f"y{i+1}", scaleratio=1.0,
                           color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                           row=r + 1, col=col + 1)
        fig_b.update_yaxes(color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                           row=r + 1, col=col + 1)
    fig_b.update_layout(height=600, margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT),
                        showlegend=False)
    st.plotly_chart(fig_b, width='stretch', key="fgl_b")

    # ---- (c) IFS attractors ----------------------------------------------
    _section("(c)", "IFS attractors - chaos game", PAL_GREEN)
    fig_c = make_subplots(rows=1, cols=3,
                          subplot_titles=("Barnsley fern",
                                           "Sierpinski triangle",
                                           "Heighway dragon"))
    fern = out["fern"]["pts"]
    sierp = out["sierp"]["pts"]
    drag = out["dragon"]["pts"]
    fig_c.add_trace(go.Scattergl(x=fern[:, 0], y=fern[:, 1], mode="markers",
                                  marker=dict(color=PAL_GREEN, size=1.4),
                                  showlegend=False), row=1, col=1)
    fig_c.add_trace(go.Scattergl(x=sierp[:, 0], y=sierp[:, 1], mode="markers",
                                  marker=dict(color=PAL_GOLD, size=1.4),
                                  showlegend=False), row=1, col=2)
    fig_c.add_trace(go.Scattergl(x=drag[:, 0], y=drag[:, 1], mode="markers",
                                  marker=dict(color=PAL_PURPLE, size=1.4),
                                  showlegend=False), row=1, col=3)
    for col_i in (1, 2, 3):
        fig_c.update_xaxes(color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                           row=1, col=col_i)
        fig_c.update_yaxes(color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                           scaleanchor=f"x{col_i}", scaleratio=1.0,
                           row=1, col=col_i)
    fig_c.update_layout(height=440, margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT))
    st.plotly_chart(fig_c, width='stretch', key="fgl_c")

    # ---- (d) L-systems ----------------------------------------------------
    _section("(d)", "Lindenmayer systems - turtle graphics", PAL_CYAN)
    fig_d = make_subplots(rows=1, cols=3,
                          subplot_titles=("Koch snowflake",
                                           "Heighway dragon (turtle)",
                                           "Plant"))
    pal_lsys = [PAL_CYAN, PAL_BLUE, PAL_GREEN]
    for col_i, key in enumerate(["lsys_koch", "lsys_dragon", "lsys_plant"]):
        ls = out[key]
        fig_d.add_trace(go.Scatter(x=ls["pts"][:, 0], y=ls["pts"][:, 1],
                                    mode="lines",
                                    line=dict(color=pal_lsys[col_i], width=1),
                                    showlegend=False),
                         row=1, col=col_i + 1)
        fig_d.update_xaxes(color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                           row=1, col=col_i + 1)
        fig_d.update_yaxes(color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                           scaleanchor=f"x{col_i+1}", scaleratio=1.0,
                           row=1, col=col_i + 1)
    fig_d.update_layout(height=380, margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT))
    st.plotly_chart(fig_d, width='stretch', key="fgl_d")

    # ---- (e) Strange attractors in 3D ------------------------------------
    _section("(e)", "Strange attractors in R^3", PAL_RED)
    atr = out["attractors"]
    fig_e = make_subplots(rows=2, cols=2,
                          subplot_titles=("Lorenz-63", "Roessler",
                                           "Aizawa", "Halvorsen"),
                          specs=[[{"type": "scene"}, {"type": "scene"}],
                                  [{"type": "scene"}, {"type": "scene"}]])
    cmaps = ["Plasma", "Viridis", "Inferno", "Magma"]
    for k, name in enumerate(["lorenz", "rossler", "aizawa", "halvorsen"]):
        r, col = divmod(k, 2)
        traj = atr[name]
        speed = np.linalg.norm(np.diff(traj, axis=0), axis=1)
        speed = np.concatenate([[speed[0]], speed])
        fig_e.add_trace(go.Scatter3d(
            x=traj[:, 0], y=traj[:, 1], z=traj[:, 2],
            mode="lines",
            line=dict(color=speed, colorscale=cmaps[k], width=2),
            showlegend=False,
        ), row=r + 1, col=col + 1)
        fig_e.update_scenes(
            xaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            row=r + 1, col=col + 1,
        )
    fig_e.update_layout(height=720, margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT))
    st.plotly_chart(fig_e, width='stretch', key="fgl_e")

    # ---- (f) Box-counting dimension --------------------------------------
    _section("(f)", "Box-counting dimension on Sierpinski set", PAL_GOLD)
    bc = out["boxcount_sierp"]
    theory = math.log(3) / math.log(2)
    fig_f = go.Figure()
    fig_f.add_trace(go.Scatter(x=bc["log_eps_inv"], y=bc["log_N"],
                                mode="markers+lines",
                                marker=dict(color=PAL_GOLD, size=10),
                                line=dict(color=PAL_GOLD, width=2),
                                name="data"))
    fit_y = bc["dimension"] * bc["log_eps_inv"] + (
        bc["log_N"][-1] - bc["dimension"] * bc["log_eps_inv"][-1])
    fig_f.add_trace(go.Scatter(x=bc["log_eps_inv"], y=fit_y, mode="lines",
                                line=dict(color=PAL_RED, dash="dash", width=2),
                                name=f"slope = D = {bc['dimension']:.3f}"))
    fig_f.update_layout(
        height=380, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="log(1/eps)", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
        yaxis=dict(title="log N(eps)", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_f, width='stretch', key="fgl_f")
    st.caption(f"Numerical D = {bc['dimension']:.4f}  vs  theoretical "
               f"log(3)/log(2) = {theory:.4f}")

    # ---- (g) Multifractal spectrum ---------------------------------------
    _section("(g)", "Multifractal spectrum f(alpha) - binomial cascade",
             PAL_PURPLE)
    mf = out["multifrac"]
    fig_g = make_subplots(rows=1, cols=2,
                           subplot_titles=("Generalized dimensions D_q",
                                            "Singularity spectrum f(alpha)"))
    fig_g.add_trace(go.Scatter(x=mf["q"], y=mf["Dq"], mode="lines",
                                line=dict(color=PAL_PURPLE, width=3),
                                name="D_q"), row=1, col=1)
    fig_g.add_trace(go.Scatter(x=mf["alpha"], y=mf["f"], mode="lines",
                                line=dict(color=PAL_GOLD, width=3),
                                name="f(alpha)"), row=1, col=2)
    fig_g.update_xaxes(title_text="q", color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                       row=1, col=1)
    fig_g.update_yaxes(title_text="D_q", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=1, col=1)
    fig_g.update_xaxes(title_text="alpha", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=1, col=2)
    fig_g.update_yaxes(title_text="f(alpha)", color=PAL_TEXT_MID,
                       gridcolor=PAL_LINE, row=1, col=2)
    fig_g.update_layout(height=400, margin=dict(l=0, r=0, t=40, b=0),
                        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
                        font=dict(family=PAL_MONO, color=PAL_TEXT),
                        showlegend=False)
    st.plotly_chart(fig_g, width='stretch', key="fgl_g")
    st.caption(f"Cascade weights p = {mf['p_left']}, 1-p = "
               f"{1 - mf['p_left']:.2f}.  D_1 (information) = {mf['D1']:.4f}")

    # ---- (h) Newton basins -----------------------------------------------
    _section("(h)", "Complex Newton basins for z^3 - 1", PAL_RED)
    nb = out["newton"]
    # Combine root id + iter count into a single colored layer
    img = nb["root_idx"].astype(float) + nb["iter_count"] / 50.0
    fig_h = go.Figure(go.Heatmap(z=img, x=nb["x"], y=nb["y"],
                                  colorscale="Turbo", showscale=False))
    fig_h.update_layout(
        height=460, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(title="Re(z)", color=PAL_TEXT_MID, gridcolor=PAL_LINE,
                   scaleanchor="y", scaleratio=1.0),
        yaxis=dict(title="Im(z)", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_h, width='stretch', key="fgl_h")
    st.caption("Three roots of z^3 - 1 -> three colored basins. "
               "Boundaries are Wada continua (every boundary point touches all 3 basins).")

    # Footer
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};"
        f"font-size:.75rem;margin-top:1.5rem;border-top:1px solid {PAL_LINE};"
        f"padding-top:.6rem;'>Generated {_dt.datetime.now(_dt.UTC):%Y-%m-%d %H:%M} UTC "
        f"&middot; Phi-25 &middot; 8 algorithms &middot; pure NumPy + Plotly</div>",
        unsafe_allow_html=True,
    )
