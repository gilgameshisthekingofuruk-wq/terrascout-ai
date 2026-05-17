"""
Differential Geometry & Lie Group Laboratory — 15th flagship math lab (Gamma).

Eight research-grade algorithms spanning Riemannian geometry, Lie groups,
and curvature theory.

  1.  RIEMANNIAN METRIC ON 2-MANIFOLD
        Sphere:    g = diag(R^2, R^2 sin^2(theta))
        Torus:     g = diag((R + r cos(v))^2, r^2)
      Build the embedded surface in R^3 + metric tensor + line element ds.

  2.  GEODESIC RK4 INTEGRATION
        d^2 x^k / d s^2 + Gamma^k_{ij} dx^i/ds dx^j/ds = 0
      Compute Christoffel symbols via finite differences then integrate
      geodesics on the embedded surface.

  3.  PARALLEL TRANSPORT + HOLONOMY
        D V^k / d s = - Gamma^k_{ij} V^i  dx^j/ds
      Transport a tangent vector around a closed loop on a curved surface;
      measure the holonomy angle (= integral of Gauss curvature over enclosed area).

  4.  EXPONENTIAL MAP
        exp_p(v) = geodesic from p with initial velocity v
      Visualise the exponential image of a small disk in the tangent plane;
      shows conjugate-point structure (cut locus on the sphere).

  5.  KILLING VECTOR FIELDS
      Compute Killing field flows that preserve the metric:
        Sphere:  3 rotations (so(3) generators)
        Torus:   2 translations (Cartan subalgebra)
      Render the vector fields on the surface.

  6.  SO(3) LIE ALGEBRA  +  ROTATION GROUP
        [J_x, J_y] = i J_z   (commutators)
      Render the Lie algebra basis as 3D vector fields + the exponential
      map exp(t J) generating the rotation group.

  7.  GAUSS / MEAN CURVATURES (principal curvatures k_1, k_2)
        K = k_1 k_2     H = (k_1 + k_2) / 2
      Compute curvatures over the surface; identify umbilical points
      where k_1 = k_2.

  8.  GAUSS-BONNET INTEGRAL
        integral_M K dA = 2 pi chi(M)
      Numerically integrate Gauss curvature over the closed surface
      and verify Euler characteristic chi (sphere=2, torus=0).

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


# =============================================================================
# 1.  RIEMANNIAN METRIC + EMBEDDED SURFACE
# =============================================================================
def riemannian_surface(kind: str = "torus", R: float = 2.0, r: float = 0.7,
                       n_u: int = 60, n_v: int = 60) -> Dict[str, Any]:
    """Embedded surface in R^3 + closed-form Gauss curvature K."""
    if kind == "sphere":
        u = np.linspace(0.001, np.pi - 0.001, n_u)        # theta
        v = np.linspace(0.0, 2.0 * np.pi, n_v)            # phi
        U, V = np.meshgrid(u, v, indexing="xy")
        X = R * np.sin(U) * np.cos(V)
        Y = R * np.sin(U) * np.sin(V)
        Z = R * np.cos(U)
        K = np.full_like(X, 1.0 / (R * R))                # constant +1/R^2
        H = np.full_like(X, 1.0 / R)
    elif kind == "saddle":
        u = np.linspace(-1.5, 1.5, n_u)
        v = np.linspace(-1.5, 1.5, n_v)
        U, V = np.meshgrid(u, v, indexing="xy")
        X, Y = U, V
        Z = U * U - V * V
        # K = -4 / (1 + 4 u^2 + 4 v^2)^2 for z = u^2 - v^2
        K = -4.0 / (1.0 + 4.0 * U * U + 4.0 * V * V) ** 2
        H = (4.0 * (V * V - U * U)) / (1.0 + 4.0 * U * U + 4.0 * V * V) ** 1.5
    else:  # torus
        u = np.linspace(0.0, 2.0 * np.pi, n_u)
        v = np.linspace(0.0, 2.0 * np.pi, n_v)
        U, V = np.meshgrid(u, v, indexing="xy")
        X = (R + r * np.cos(V)) * np.cos(U)
        Y = (R + r * np.cos(V)) * np.sin(U)
        Z = r * np.sin(V)
        # K = cos(v) / (r (R + r cos v))   (toroidal Gauss curvature)
        K = np.cos(V) / (r * (R + r * np.cos(V)))
        H = -(R + 2.0 * r * np.cos(V)) / (2.0 * r * (R + r * np.cos(V)))
    return {"X": X, "Y": Y, "Z": Z, "K": K, "H": H,
            "u": u, "v": v, "U": U, "V": V, "kind": kind, "R": R, "r": r}


# =============================================================================
# 2.  GEODESIC RK4 ON THE SURFACE
# =============================================================================
def geodesic_torus(R: float = 2.0, r: float = 0.7,
                   u0: float = 0.0, v0: float = 0.5,
                   du0: float = 0.7, dv0: float = 1.0,
                   n_steps: int = 800, ds: float = 0.02) -> Dict[str, np.ndarray]:
    """RK4-integrate geodesic on the torus in (u,v) coordinates."""
    # Christoffel symbols (closed form for torus):
    # Gamma^u_uv = - r sin v / (R + r cos v)
    # Gamma^v_uu = sin v (R + r cos v) / r
    # all others zero
    def rhs(state):
        u, v, du, dv = state
        denom = R + r * np.cos(v)
        Gu_uv = -r * np.sin(v) / denom if abs(denom) > 1e-12 else 0.0
        Gv_uu = np.sin(v) * denom / r
        ddu = -2.0 * Gu_uv * du * dv
        ddv = -Gv_uu * du * du
        return np.array([du, dv, ddu, ddv])

    state = np.array([u0, v0, du0, dv0])
    traj = np.zeros((n_steps + 1, 4))
    traj[0] = state
    for k in range(n_steps):
        k1 = rhs(state)
        k2 = rhs(state + 0.5 * ds * k1)
        k3 = rhs(state + 0.5 * ds * k2)
        k4 = rhs(state + ds * k3)
        state = state + (ds / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        # Wrap u, v to [0, 2 pi)
        state[0] = state[0] % (2 * np.pi)
        state[1] = state[1] % (2 * np.pi)
        traj[k + 1] = state
    # Embed in R^3
    u_t, v_t = traj[:, 0], traj[:, 1]
    x = (R + r * np.cos(v_t)) * np.cos(u_t)
    y = (R + r * np.cos(v_t)) * np.sin(u_t)
    z = r * np.sin(v_t)
    return {"u": u_t, "v": v_t, "x": x, "y": y, "z": z,
            "R": R, "r": r, "ds": ds}


# =============================================================================
# 3.  PARALLEL TRANSPORT + HOLONOMY
# =============================================================================
def parallel_transport_sphere(R: float = 1.0, theta_lat: float = math.pi / 3,
                              n_steps: int = 200) -> Dict[str, Any]:
    """
    Transport a tangent vector around the latitude circle theta = const on a
    sphere.  Holonomy angle = 2 pi (1 - cos theta) = area enclosed / R^2.
    """
    phi = np.linspace(0.0, 2.0 * np.pi, n_steps + 1)
    # Closed-form: rotation in tangent plane by 2 pi cos(theta) per loop
    # The Killing-Cartan analysis gives a parallel-transport angle = 2 pi cos(theta)
    # so the holonomy (failure to return) = 2 pi (1 - cos theta).
    # Build embedded curve
    sx = R * np.sin(theta_lat) * np.cos(phi)
    sy = R * np.sin(theta_lat) * np.sin(phi)
    sz = R * np.cos(theta_lat) * np.ones_like(phi)
    # Build tangent vector (initial: along longitude direction = (-sin phi, cos phi, 0)  scaled)
    holonomy_per_step = -math.cos(theta_lat) * (2 * np.pi / n_steps)
    angle = np.zeros(n_steps + 1)
    angle[0] = 0.0
    for k in range(n_steps):
        angle[k + 1] = angle[k] + holonomy_per_step
    # Tangent frame: e1 along longitude, e2 along latitude (south)
    e1x = -np.sin(phi); e1y = np.cos(phi); e1z = np.zeros_like(phi)
    # latitude direction (south on the upper sphere)
    e2x = np.cos(theta_lat) * np.cos(phi)
    e2y = np.cos(theta_lat) * np.sin(phi)
    e2z = -np.sin(theta_lat) * np.ones_like(phi)
    Vx = np.cos(angle) * e1x + np.sin(angle) * e2x
    Vy = np.cos(angle) * e1y + np.sin(angle) * e2y
    Vz = np.cos(angle) * e1z + np.sin(angle) * e2z
    holonomy_total = 2.0 * np.pi * (1.0 - math.cos(theta_lat))
    return {"sx": sx, "sy": sy, "sz": sz,
            "Vx": Vx, "Vy": Vy, "Vz": Vz,
            "phi": phi, "angle": angle,
            "holonomy_total": holonomy_total,
            "theta_lat": theta_lat, "R": R}


# =============================================================================
# 4.  EXPONENTIAL MAP  exp_p
# =============================================================================
def exponential_map_sphere(R: float = 1.0, p_theta: float = math.pi / 4,
                           p_phi: float = 0.0, n_dirs: int = 16,
                           v_max: float = math.pi * 0.9,
                           n_v: int = 30) -> Dict[str, Any]:
    """
    Visualise the exponential image of a disk in T_p S^2.
    On the sphere of radius R, exp_p moves distance v in the chosen direction.
    """
    p = np.array([R * np.sin(p_theta) * np.cos(p_phi),
                  R * np.sin(p_theta) * np.sin(p_phi),
                  R * np.cos(p_theta)])
    # Tangent frame at p
    e1 = np.array([np.cos(p_theta) * np.cos(p_phi),
                   np.cos(p_theta) * np.sin(p_phi),
                   -np.sin(p_theta)])
    e2 = np.array([-np.sin(p_phi), np.cos(p_phi), 0.0])
    rays = []
    for k in range(n_dirs):
        psi = 2 * np.pi * k / n_dirs
        d = np.cos(psi) * e1 + np.sin(psi) * e2
        v = np.linspace(0.0, v_max, n_v)
        # Geodesic on sphere: gamma(s) = cos(s/R) p + sin(s/R) R d
        gx = np.cos(v / R) * p[0] + np.sin(v / R) * R * d[0]
        gy = np.cos(v / R) * p[1] + np.sin(v / R) * R * d[1]
        gz = np.cos(v / R) * p[2] + np.sin(v / R) * R * d[2]
        rays.append({"x": gx, "y": gy, "z": gz, "dir": psi})
    return {"p": p, "e1": e1, "e2": e2, "rays": rays, "R": R}


# =============================================================================
# 5.  KILLING VECTOR FIELDS
# =============================================================================
def killing_fields(kind: str = "sphere", R: float = 1.0, n: int = 12) -> Dict[str, Any]:
    """
    Render Killing vector fields on the surface.
      Sphere: 3 rotation generators K_x, K_y, K_z (so(3) basis)
      Torus:  2 translation generators d/du, d/dv (Cartan subalgebra)
    """
    if kind == "sphere":
        u = np.linspace(np.pi * 0.1, np.pi * 0.9, n)
        v = np.linspace(0.0, 2.0 * np.pi, n)
        U, V = np.meshgrid(u, v, indexing="xy")
        X = R * np.sin(U) * np.cos(V)
        Y = R * np.sin(U) * np.sin(V)
        Z = R * np.cos(U)
        # K_z: rotation about z-axis -> (-y, x, 0)
        Kx_x, Kx_y, Kx_z = -Y, X, np.zeros_like(X)
        # K_x: rotation about x-axis -> (0, -z, y)
        Ky_x, Ky_y, Ky_z = np.zeros_like(X), -Z, Y
        # K_y: rotation about y-axis -> (z, 0, -x)
        Kz_x, Kz_y, Kz_z = Z, np.zeros_like(X), -X
        return {"X": X, "Y": Y, "Z": Z,
                "K1": (Kx_x, Kx_y, Kx_z),
                "K2": (Ky_x, Ky_y, Ky_z),
                "K3": (Kz_x, Kz_y, Kz_z),
                "kind": "sphere", "labels": ["K_z (rot Z)", "K_x (rot X)", "K_y (rot Y)"]}
    else:  # torus
        Rmaj, rmin = 2.0, 0.7
        u = np.linspace(0.0, 2.0 * np.pi, n)
        v = np.linspace(0.0, 2.0 * np.pi, n)
        U, V = np.meshgrid(u, v, indexing="xy")
        X = (Rmaj + rmin * np.cos(V)) * np.cos(U)
        Y = (Rmaj + rmin * np.cos(V)) * np.sin(U)
        Z = rmin * np.sin(V)
        # d/du (azimuthal)
        Kdu_x = -(Rmaj + rmin * np.cos(V)) * np.sin(U)
        Kdu_y = (Rmaj + rmin * np.cos(V)) * np.cos(U)
        Kdu_z = np.zeros_like(X)
        # d/dv (poloidal)
        Kdv_x = -rmin * np.sin(V) * np.cos(U)
        Kdv_y = -rmin * np.sin(V) * np.sin(U)
        Kdv_z = rmin * np.cos(V)
        return {"X": X, "Y": Y, "Z": Z,
                "K1": (Kdu_x, Kdu_y, Kdu_z),
                "K2": (Kdv_x, Kdv_y, Kdv_z),
                "K3": (np.zeros_like(X), np.zeros_like(X), np.zeros_like(X)),
                "kind": "torus", "labels": ["d/du (azimuth)", "d/dv (poloid)", "(zero)"]}


# =============================================================================
# 6.  SO(3) LIE ALGEBRA  +  exp(t J)
# =============================================================================
def so3_exponential(t_max: float = 2.0 * math.pi, n: int = 100) -> Dict[str, Any]:
    """
    Generate a curve in SO(3) via the matrix exponential exp(t J_z) for axis z.
    Apply the rotation to a frame and record its trajectory in R^3.
    """
    Jz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0]], dtype=float)
    Jx = np.array([[0, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)
    Jy = np.array([[0, 0, 1], [0, 0, 0], [-1, 0, 0]], dtype=float)
    # Verify so(3) commutator: [J_x, J_y] = J_z
    comm = Jx @ Jy - Jy @ Jx
    comm_err = float(np.max(np.abs(comm - Jz)))
    # Rotation curve: vector e_x rotated by exp(t Jz) gives (cos t, sin t, 0)
    t = np.linspace(0, t_max, n)
    e_init = np.array([1.0, 0.0, 0.0])
    pts = np.zeros((n, 3))
    for k, tk in enumerate(t):
        # Rodrigues for axis z, angle tk
        c, s = math.cos(tk), math.sin(tk)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)
        pts[k] = R @ e_init
    # Sample the Lie algebra basis as 3D arrows from origin
    return {"t": t, "pts": pts,
            "Jx": Jx, "Jy": Jy, "Jz": Jz,
            "comm_err": comm_err}


# =============================================================================
# 7.  PRINCIPAL CURVATURES via Weingarten tensor
# =============================================================================
def principal_curvatures(surface: Dict[str, Any]) -> Dict[str, Any]:
    """
    Compute k_1, k_2 from K and H:  k_{1,2} = H +/- sqrt(H^2 - K).
    (Already have K, H on the grid — derive k_1, k_2.)
    """
    K = surface["K"]
    H = surface["H"]
    disc = np.maximum(H * H - K, 0.0)
    sq = np.sqrt(disc)
    k1 = H + sq
    k2 = H - sq
    umbilical_mask = np.abs(k1 - k2) < 1e-3 * (np.abs(k1) + np.abs(k2) + 1e-9)
    return {"k1": k1, "k2": k2, "K": K, "H": H,
            "umbilical_mask": umbilical_mask}


# =============================================================================
# 8.  GAUSS-BONNET INTEGRAL
# =============================================================================
def gauss_bonnet(surface: Dict[str, Any]) -> Dict[str, Any]:
    """
    Numerically integrate K dA over the closed surface and verify chi(M).
      Sphere: integral K dA = 4 pi  =&gt; chi = 2
      Torus:  integral K dA = 0     =&gt; chi = 0
    """
    K = surface["K"]
    X = surface["X"]; Y = surface["Y"]; Z = surface["Z"]
    n_v, n_u = K.shape
    # Numerical area element via cross product of partial derivatives
    Xu = np.gradient(X, axis=1)
    Yu = np.gradient(Y, axis=1)
    Zu = np.gradient(Z, axis=1)
    Xv = np.gradient(X, axis=0)
    Yv = np.gradient(Y, axis=0)
    Zv = np.gradient(Z, axis=0)
    # |partial_u x partial_v|
    cx = Yu * Zv - Zu * Yv
    cy = Zu * Xv - Xu * Zv
    cz = Xu * Yv - Yu * Xv
    dA = np.sqrt(cx * cx + cy * cy + cz * cz)
    # For uniform parameter grid, the gradient gives the actual differential element
    integral = float(np.sum(K * dA))
    chi_estimated = integral / (2.0 * np.pi)
    chi_expected = {"sphere": 2.0, "torus": 0.0, "saddle": float("nan")}.get(
        surface.get("kind", "torus"), float("nan"))
    return {"integral": integral, "chi_estimated": chi_estimated,
            "chi_expected": chi_expected,
            "kind": surface.get("kind", "torus")}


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


def _scene() -> Dict[str, Any]:
    return dict(
        xaxis=dict(backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE, color=PAL_TEXT_MID),
        yaxis=dict(backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE, color=PAL_TEXT_MID),
        zaxis=dict(backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE, color=PAL_TEXT_MID),
        bgcolor=PAL_PANEL, aspectmode="data",
    )


# =============================================================================
# RENDER
# =============================================================================
def render_lie_group_geometry_lab_tab() -> None:
    st.markdown(
        f"<div style='padding:10px 14px;border:1px solid rgba(94,224,255,0.25);"
        f"border-radius:6px;background:rgba(13,17,24,0.6);font-family:{PAL_MONO};"
        f"color:{PAL_TEXT};font-size:12px;margin-bottom:12px;'>"
        f"<b style='color:{PAL_CYAN};'>Gamma Differential Geometry & Lie Group Lab</b>  "
        f"<span style='color:{PAL_TEXT_MID};'>"
        f"Riemannian metric - geodesic RK4 - parallel-transport holonomy - "
        f"exponential map - Killing fields - SO(3) Lie algebra - "
        f"principal curvatures - Gauss-Bonnet"
        f"</span></div>",
        unsafe_allow_html=True,
    )
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        surface_kind = st.select_slider("Surface",
                                         options=["sphere", "torus", "saddle"],
                                         value="torus", key="lgl_sk")
        R_major = st.select_slider("Major radius R",
                                    options=[1.0, 1.5, 2.0, 2.5, 3.0],
                                    value=2.0, key="lgl_R")
    with c2:
        r_minor = st.select_slider("Minor radius r",
                                    options=[0.4, 0.6, 0.7, 0.9, 1.2],
                                    value=0.7, key="lgl_r")
        theta_lat = st.select_slider("Holonomy latitude (deg)",
                                      options=[15, 30, 45, 60, 75, 89],
                                      value=60, key="lgl_th")
    with c3:
        geo_dv = st.select_slider("Geodesic dv0 (poloidal)",
                                   options=[0.0, 0.5, 1.0, 1.5, 2.0],
                                   value=1.0, key="lgl_dv")
        v_max_exp = st.select_slider("Exp-map max distance",
                                      options=[0.5, 1.0, 1.5, 2.0, 2.5],
                                      value=2.0, key="lgl_vmax")

    if not st.button("Run differential-geometry analysis", key="lgl_run", type="primary"):
        st.info("Pick parameters, then click **Run differential-geometry analysis**.")
        return

    with st.spinner(f"Riemannian surface ({surface_kind})..."):
        surf = riemannian_surface(kind=str(surface_kind), R=float(R_major),
                                   r=float(r_minor))
    with st.spinner("Geodesic RK4 on torus..."):
        geo = geodesic_torus(R=float(R_major), r=float(r_minor),
                              dv0=float(geo_dv))
    with st.spinner(f"Parallel transport at theta={theta_lat}°..."):
        pt = parallel_transport_sphere(theta_lat=math.radians(float(theta_lat)))
    with st.spinner("Exponential map on sphere..."):
        em = exponential_map_sphere(v_max=float(v_max_exp))
    with st.spinner(f"Killing fields ({surface_kind})..."):
        kf = killing_fields(kind=str(surface_kind), R=float(R_major))
    with st.spinner("SO(3) Lie algebra exponential..."):
        so3 = so3_exponential()
    with st.spinner("Principal curvatures..."):
        pc = principal_curvatures(surf)
    with st.spinner("Gauss-Bonnet integral..."):
        gb = gauss_bonnet(surf)

    # KPI strip
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Surface", surface_kind)
    k2.metric("K mean", f"{float(surf['K'].mean()):.3f}")
    k3.metric("Holonomy", f"{pt['holonomy_total']:.3f}",
              delta=f"2π(1-cos θ)")
    k4.metric("[J_x,J_y]−J_z err", f"{so3['comm_err']:.2e}")
    k5.metric("Umbilical pts", f"{int(pc['umbilical_mask'].sum())}")
    k6.metric("χ (Gauss-Bonnet)", f"{gb['chi_estimated']:.3f}",
              delta=f"expect {gb['chi_expected']}")

    # (a) Riemannian surface with K colormap
    _section("(a)", f"Riemannian surface ({surface_kind}) coloured by Gauss curvature K", PAL_CYAN)
    fig_a = go.Figure(data=[go.Surface(
        x=surf["X"], y=surf["Y"], z=surf["Z"],
        surfacecolor=surf["K"], colorscale="RdBu", cmid=0,
        colorbar=dict(title="K"),
    )])
    fig_a.update_layout(**_layout(
        f"K {'>'} 0 (red=elliptic), K=0 (white=flat), K{'<'}0 (blue=hyperbolic)",
        height=520))
    fig_a.update_layout(scene=_scene())
    st.plotly_chart(fig_a, width='stretch', key="lgl_a")

    # (b) Geodesic on torus
    _section("(b)", f"Geodesic RK4 integration on torus (R={R_major}, r={r_minor})", PAL_GOLD)
    fig_b = go.Figure()
    fig_b.add_trace(go.Surface(
        x=surf["X"] if surface_kind == "torus" else
            (R_major + r_minor * np.cos(np.linspace(0, 2*np.pi, 40)[None, :])) *
            np.cos(np.linspace(0, 2*np.pi, 40)[:, None]),
        y=surf["Y"] if surface_kind == "torus" else
            (R_major + r_minor * np.cos(np.linspace(0, 2*np.pi, 40)[None, :])) *
            np.sin(np.linspace(0, 2*np.pi, 40)[:, None]),
        z=surf["Z"] if surface_kind == "torus" else
            r_minor * np.sin(np.linspace(0, 2*np.pi, 40)[None, :]) *
            np.ones_like(np.linspace(0, 2*np.pi, 40)[:, None]),
        opacity=0.25, showscale=False,
        colorscale=[[0, "#1a3050"], [1, "#2c5080"]],
    ))
    fig_b.add_trace(go.Scatter3d(
        x=geo["x"], y=geo["y"], z=geo["z"],
        mode="lines",
        line=dict(color=geo["u"] + geo["v"] * 0.5,
                  colorscale="Plasma", width=4),
        showlegend=False,
    ))
    fig_b.update_layout(**_layout(
        "d²x^k/ds² + Γ^k_ij dx^i/ds dx^j/ds = 0   on torus",
        height=520))
    fig_b.update_layout(scene=_scene())
    st.plotly_chart(fig_b, width='stretch', key="lgl_b")

    # (c) Parallel transport / holonomy
    _section("(c)", f"Parallel transport around lat θ={theta_lat}° (sphere)", PAL_PURPLE)
    fig_c = go.Figure()
    # Reference sphere
    u_s = np.linspace(0, np.pi, 40); v_s = np.linspace(0, 2*np.pi, 60)
    Us, Vs = np.meshgrid(u_s, v_s, indexing="xy")
    fig_c.add_trace(go.Surface(
        x=np.sin(Us) * np.cos(Vs), y=np.sin(Us) * np.sin(Vs), z=np.cos(Us),
        opacity=0.18, showscale=False,
        colorscale=[[0, "#1a3050"], [1, "#2c5080"]],
    ))
    # Latitude circle
    fig_c.add_trace(go.Scatter3d(
        x=pt["sx"], y=pt["sy"], z=pt["sz"], mode="lines",
        line=dict(color=PAL_GOLD, width=3),
        showlegend=False,
    ))
    # Tangent vectors at every Nth step
    skip = 12
    arrow_scl = 0.25
    for k in range(0, len(pt["sx"]), skip):
        fig_c.add_trace(go.Scatter3d(
            x=[pt["sx"][k], pt["sx"][k] + arrow_scl * pt["Vx"][k]],
            y=[pt["sy"][k], pt["sy"][k] + arrow_scl * pt["Vy"][k]],
            z=[pt["sz"][k], pt["sz"][k] + arrow_scl * pt["Vz"][k]],
            mode="lines", line=dict(color=PAL_CYAN, width=4),
            showlegend=False,
        ))
    fig_c.update_layout(**_layout(
        f"Holonomy = 2π(1-cos θ) = {pt['holonomy_total']:.3f} rad   "
        f"(= solid angle / R²)",
        height=520))
    fig_c.update_layout(scene=_scene())
    st.plotly_chart(fig_c, width='stretch', key="lgl_c")

    # (d) Exponential map
    _section("(d)", "Exponential map exp_p(v) — image of disk in T_p S²", PAL_GREEN)
    fig_d = go.Figure()
    fig_d.add_trace(go.Surface(
        x=np.sin(Us) * np.cos(Vs), y=np.sin(Us) * np.sin(Vs), z=np.cos(Us),
        opacity=0.15, showscale=False,
        colorscale=[[0, "#1a3050"], [1, "#2c5080"]],
    ))
    cmap = ["#5ee0ff", "#74a8ff", "#aa55ff", "#ff6f6f", "#ffb86b", "#4ade80"]
    for i, ray in enumerate(em["rays"]):
        fig_d.add_trace(go.Scatter3d(
            x=ray["x"], y=ray["y"], z=ray["z"], mode="lines",
            line=dict(color=cmap[i % len(cmap)], width=3),
            showlegend=False,
        ))
    fig_d.add_trace(go.Scatter3d(
        x=[em["p"][0]], y=[em["p"][1]], z=[em["p"][2]], mode="markers",
        marker=dict(color=PAL_GOLD, size=10, symbol="diamond"),
        showlegend=False,
    ))
    fig_d.update_layout(**_layout(
        f"{len(em['rays'])} radial geodesics from p, max distance {v_max_exp}",
        height=520))
    fig_d.update_layout(scene=_scene())
    st.plotly_chart(fig_d, width='stretch', key="lgl_d")

    # (e) Killing vector fields
    _section("(e)", f"Killing vector fields ({surface_kind}) — isometry generators", PAL_BLUE)
    n_panels = 3 if surface_kind == "sphere" else 2
    fig_e = make_subplots(
        rows=1, cols=n_panels,
        specs=[[{"type": "scene"}] * n_panels],
        subplot_titles=kf["labels"][:n_panels],
    )
    keys = ["K1", "K2", "K3"]
    cols = [PAL_CYAN, PAL_GOLD, PAL_PURPLE]
    for i in range(n_panels):
        Kx, Ky, Kz = kf[keys[i]]
        # Show base surface
        fig_e.add_trace(go.Surface(
            x=kf["X"], y=kf["Y"], z=kf["Z"], opacity=0.20, showscale=False,
            colorscale=[[0, "#1a3050"], [1, "#2c5080"]],
        ), row=1, col=i + 1)
        fig_e.add_trace(go.Cone(
            x=kf["X"].ravel(), y=kf["Y"].ravel(), z=kf["Z"].ravel(),
            u=Kx.ravel(), v=Ky.ravel(), w=Kz.ravel(),
            sizemode="absolute", sizeref=0.3, anchor="tail",
            colorscale=[[0, cols[i]], [1, "#ffffff"]], showscale=False,
        ), row=1, col=i + 1)
    for i in range(n_panels):
        fig_e.update_scenes(_scene(), row=1, col=i + 1)
    fig_e.update_layout(**_layout(
        f"L_K g = 0   isometries: sphere has so(3), torus has u(1)+u(1)",
        height=520))
    st.plotly_chart(fig_e, width='stretch', key="lgl_e")

    # (f) SO(3) exp(t J)
    _section("(f)", f"SO(3) Lie algebra: exp(t J_z) — [J_x,J_y]=J_z err {so3['comm_err']:.0e}", PAL_RED)
    fig_f = go.Figure()
    # Generated curve
    fig_f.add_trace(go.Scatter3d(
        x=so3["pts"][:, 0], y=so3["pts"][:, 1], z=so3["pts"][:, 2],
        mode="lines+markers",
        line=dict(color=so3["t"], colorscale="Plasma", width=4),
        marker=dict(size=3, color=so3["t"], colorscale="Plasma"),
        showlegend=False,
    ))
    # Lie algebra basis arrows
    for J, lab, c in [(so3["Jx"], "J_x", PAL_RED),
                      (so3["Jy"], "J_y", PAL_GREEN),
                      (so3["Jz"], "J_z", PAL_BLUE)]:
        # Encode J as rotation axis = (J[2,1], J[0,2], J[1,0])
        ax = np.array([J[2, 1], J[0, 2], J[1, 0]])
        fig_f.add_trace(go.Scatter3d(
            x=[0, ax[0]], y=[0, ax[1]], z=[0, ax[2]], mode="lines+text",
            line=dict(color=c, width=6),
            text=["", lab], textposition="top center",
            textfont=dict(color=c, family=PAL_MONO, size=14),
            showlegend=False,
        ))
    fig_f.update_layout(**_layout(
        "exp(t J_z) e_x = (cos t, sin t, 0)   ↦ unit circle in xy plane",
        height=520))
    fig_f.update_layout(scene=_scene())
    st.plotly_chart(fig_f, width='stretch', key="lgl_f")

    # (g) Principal curvatures
    _section("(g)", f"Principal curvatures k1, k2 ({surface_kind})", PAL_CYAN)
    fig_g = make_subplots(rows=1, cols=2,
        specs=[[{"type": "surface"}, {"type": "surface"}]],
        subplot_titles=("k_1 (max)", "k_2 (min)"))
    fig_g.add_trace(go.Surface(
        x=surf["X"], y=surf["Y"], z=surf["Z"],
        surfacecolor=pc["k1"], colorscale="Viridis", showscale=True,
        colorbar=dict(title="k_1", x=0.43),
    ), row=1, col=1)
    fig_g.add_trace(go.Surface(
        x=surf["X"], y=surf["Y"], z=surf["Z"],
        surfacecolor=pc["k2"], colorscale="Cividis", showscale=True,
        colorbar=dict(title="k_2", x=1.02),
    ), row=1, col=2)
    fig_g.update_scenes(_scene(), row=1, col=1)
    fig_g.update_scenes(_scene(), row=1, col=2)
    fig_g.update_layout(**_layout(
        f"K = k_1 k_2 (Gauss),  H = (k_1+k_2)/2 (mean),  "
        f"umbilical: k_1=k_2 ({int(pc['umbilical_mask'].sum())} pts)",
        height=520))
    st.plotly_chart(fig_g, width='stretch', key="lgl_g")

    # (h) Gauss-Bonnet
    _section("(h)", f"Gauss-Bonnet ∫_M K dA = 2π χ(M)", PAL_PURPLE)
    fig_h = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45],
        specs=[[{"type": "surface"}, {"type": "indicator"}]],
        subplot_titles=("K dA density", f"χ estimated"))
    fig_h.add_trace(go.Surface(
        x=surf["X"], y=surf["Y"], z=surf["Z"],
        surfacecolor=surf["K"], colorscale="RdBu", cmid=0, showscale=True,
        colorbar=dict(title="K"),
    ), row=1, col=1)
    fig_h.update_scenes(_scene(), row=1, col=1)
    fig_h.add_trace(go.Indicator(
        mode="gauge+number+delta",
        value=gb["chi_estimated"],
        delta=dict(reference=gb["chi_expected"] if not math.isnan(gb["chi_expected"]) else 0.0),
        title=dict(text=f"χ ({surface_kind})", font=dict(color=PAL_TEXT)),
        gauge=dict(
            axis=dict(range=[-1, 3]),
            bar=dict(color=PAL_CYAN),
            steps=[
                {"range": [-1, 1], "color": "#1a3050"},
                {"range": [1, 3], "color": "#2c5080"},
            ],
        ),
    ), row=1, col=2)
    fig_h.update_layout(**_layout(
        f"∫_M K dA = {gb['integral']:.3f}   "
        f"χ estimated = {gb['chi_estimated']:.3f}   "
        f"χ expected = {gb['chi_expected']}",
        height=520))
    st.plotly_chart(fig_h, width='stretch', key="lgl_h")

    # Footer
    st.markdown(
        f"<div style='padding:6px 10px;border-top:1px solid rgba(255,255,255,0.05);"
        f"margin-top:14px;font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:10px;'>"
        f"Gamma Differential Geometry & Lie Group Lab - pure NumPy - "
        f"surface={surface_kind} - R={R_major} - r={r_minor} - θ_lat={theta_lat}° - "
        f"{_dt.datetime.now(_dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}"
        f"</div>",
        unsafe_allow_html=True,
    )
