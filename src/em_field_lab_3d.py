"""
Electromagnetic Field Lab 3D — point charges + current loops, with
field lines, equipotentials, and Poynting vectors.

Six articulated views in pure NumPy + Plotly:

  1. ELECTRIC FIELD from N user-placed point charges:
        E(r) = (1/4πε₀) · Σ q_i (r − r_i) / |r − r_i|³
     Rendered as a 3-D vector cone field with magnitude colour.

  2. ELECTRIC POTENTIAL Φ(r) = (1/4πε₀) · Σ q_i / |r − r_i|
     Displayed as twin cross-section heatmaps (z=0 plane and y=0 plane)
     with isopotential contours.

  3. MAGNETIC FIELD from a circular current loop using the Biot-Savart law:
        B(r) = (μ₀ I / 4π) ∮ (dℓ × r̂) / r²
     Numerically integrated around the loop with N segments. Rendered as
     a 3-D streamline cone field.

  4. POYNTING VECTOR S = (1/μ₀) E × B, encoding the directional energy
     flux. Plotted as 3-D arrows on a coarse grid.

  5. ELECTRIC FIELD-LINE STREAMLINES via 4th-order Runge-Kutta integration
     of dr/ds = E / |E|, starting from a user-controlled seed sphere.

  6. ENERGY DENSITY u = ½ ε₀ |E|² + (1/2μ₀) |B|² over a 3-D grid.
     Displayed as a Volume + isosurface combo.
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

# Use natural units: 1/(4πε₀) = 1, μ₀/(4π) = 1
K_E = 1.0   # electric constant
K_B = 1.0   # magnetic constant


# ============================================================================
# Field computation
# ============================================================================
def electric_field(charges: np.ndarray, q: np.ndarray, r: np.ndarray
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """
    charges: (N, 3), q: (N,), r: (M, 3)  →  (E (M, 3), Phi (M,))
    """
    E = np.zeros_like(r)
    Phi = np.zeros(len(r))
    for i in range(len(charges)):
        d = r - charges[i]
        d2 = np.sum(d * d, axis=1) + 1e-9
        d_norm = d2 ** 1.5
        E += K_E * q[i] * d / d_norm[:, None]
        Phi += K_E * q[i] / np.sqrt(d2)
    return E, Phi


def biot_savart(loop_pts: np.ndarray, dl: np.ndarray, current: float, r: np.ndarray
                 ) -> np.ndarray:
    """
    Magnetic field from a discretized current loop.
    loop_pts: (L, 3) sample points along the loop
    dl: (L, 3) tangent vectors (loop_pts segment increments)
    r: (M, 3) field-evaluation points  →  B (M, 3)
    """
    B = np.zeros_like(r)
    for k in range(len(loop_pts)):
        d = r - loop_pts[k]
        d2 = np.sum(d * d, axis=1) + 1e-9
        d3 = d2 ** 1.5
        cross = np.cross(dl[k], d)
        B += K_B * current * cross / d3[:, None]
    return B


def poynting_vector(E: np.ndarray, B: np.ndarray) -> np.ndarray:
    """S = E × B (with μ₀ = 1)."""
    return np.cross(E, B)


def rk4_streamline(
    field_fn, r0: np.ndarray, ds: float, n_steps: int
) -> np.ndarray:
    """Integrate dr/ds = field_fn(r) / |field_fn(r)| from r0 for n_steps."""
    pts = [r0]
    r = r0.copy()
    for _ in range(n_steps):
        k1 = field_fn(r[None, :])[0]
        n1 = np.linalg.norm(k1)
        if n1 < 1e-9:
            break
        k1 = k1 / n1
        k2 = field_fn(r[None, :] + 0.5 * ds * k1)[0]
        n2 = np.linalg.norm(k2)
        if n2 > 1e-9: k2 = k2 / n2
        k3 = field_fn(r[None, :] + 0.5 * ds * k2)[0]
        n3 = np.linalg.norm(k3)
        if n3 > 1e-9: k3 = k3 / n3
        k4 = field_fn(r[None, :] + ds * k3)[0]
        n4 = np.linalg.norm(k4)
        if n4 > 1e-9: k4 = k4 / n4
        r = r + ds * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        if np.linalg.norm(r) > 10:
            break
        pts.append(r.copy())
    return np.array(pts)


def make_loop(
    radius: float, normal_axis: str = "z", center: Tuple[float, float, float] = (0, 0, 0),
    n_seg: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate (loop_pts, dl) for a circular loop."""
    theta = np.linspace(0, 2 * np.pi, n_seg, endpoint=False)
    if normal_axis == "z":
        x = radius * np.cos(theta); y = radius * np.sin(theta); z = np.zeros_like(theta)
    elif normal_axis == "y":
        x = radius * np.cos(theta); z = radius * np.sin(theta); y = np.zeros_like(theta)
    else:
        y = radius * np.cos(theta); z = radius * np.sin(theta); x = np.zeros_like(theta)
    pts = np.column_stack([x + center[0], y + center[1], z + center[2]])
    dl = np.zeros_like(pts)
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        dl[k] = pts[kn] - pts[k]
    return pts, dl


# ============================================================================
# Streamlit UI
# ============================================================================
def render_em_field_lab_3d_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "⚛ EM FIELD LAB 3D</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Point charges · current loops · Biot-Savart · Poynting vector · "
        "RK4 streamlines · 3D energy density.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        scenario = st.selectbox(
            "Scenario",
            ["Dipole (+ and −)", "Quadrupole (4 charges)", "Charge + current loop", "Two parallel loops (Helmholtz)"],
            key="em_scen",
        )
    with c2:
        grid_n = st.slider("Field grid n×n×n", 6, 12, 8, key="em_grid")
        cone_size = st.slider("Cone size", 0.05, 0.5, 0.18, 0.02, key="em_cone")
    with c3:
        n_streamlines = st.slider("Field-line seeds", 4, 24, 12, key="em_seeds")
        stream_steps = st.slider("Streamline steps", 30, 300, 120, 10, key="em_steps")

    if not st.button("Compute EM fields", key="em_run", type="primary"):
        st.info("Pick scenario + grid + streamlines, then run.")
        return

    # Setup scenario
    charges_pos = np.zeros((0, 3))
    charges_q = np.zeros(0)
    loops: List[Tuple[np.ndarray, np.ndarray, float]] = []  # (pts, dl, I)

    if scenario == "Dipole (+ and −)":
        charges_pos = np.array([[1.0, 0, 0], [-1.0, 0, 0]])
        charges_q = np.array([1.0, -1.0])
    elif scenario == "Quadrupole (4 charges)":
        charges_pos = np.array([[1, 1, 0], [-1, -1, 0], [1, -1, 0], [-1, 1, 0]])
        charges_q = np.array([1.0, 1.0, -1.0, -1.0])
    elif scenario == "Charge + current loop":
        charges_pos = np.array([[0.0, 0.0, 1.5]])
        charges_q = np.array([1.0])
        pts, dl = make_loop(1.0, "z", center=(0, 0, 0), n_seg=64)
        loops.append((pts, dl, 1.0))
    else:  # Helmholtz
        pts1, dl1 = make_loop(1.0, "z", center=(0, 0, 0.5), n_seg=64)
        pts2, dl2 = make_loop(1.0, "z", center=(0, 0, -0.5), n_seg=64)
        loops.extend([(pts1, dl1, 1.0), (pts2, dl2, 1.0)])

    # 3D grid
    extent = 2.0
    xs = ys = zs = np.linspace(-extent, extent, grid_n)
    XX, YY, ZZ = np.meshgrid(xs, ys, zs, indexing="ij")
    grid = np.column_stack([XX.flatten(), YY.flatten(), ZZ.flatten()])

    # Compute E, B, Phi
    if len(charges_q) > 0:
        E_grid, _ = electric_field(charges_pos, charges_q, grid)
    else:
        E_grid = np.zeros_like(grid)
    B_grid = np.zeros_like(grid)
    for pts, dl, I in loops:
        B_grid += biot_savart(pts, dl, I, grid)
    S_grid = poynting_vector(E_grid, B_grid)
    u_grid = 0.5 * np.sum(E_grid ** 2, axis=1) + 0.5 * np.sum(B_grid ** 2, axis=1)

    # KPIs
    E_mag = np.linalg.norm(E_grid, axis=1)
    B_mag = np.linalg.norm(B_grid, axis=1)
    S_mag = np.linalg.norm(S_grid, axis=1)
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Charges", f"{len(charges_q)}")
    k2.metric("Loops", f"{len(loops)}")
    k3.metric("max |E|", f"{E_mag.max():.2f}")
    k4.metric("max |B|", f"{B_mag.max():.2f}")
    k5.metric("max |S|", f"{S_mag.max():.2f}")
    k6.metric("∫ u dV", f"{float(u_grid.sum()):.2e}")

    # ─── (a) 3D E-field cones with charges + loops ──────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(a) ELECTRIC FIELD CONES + SOURCES</div>",
        unsafe_allow_html=True,
    )
    fig_a = go.Figure()
    fig_a.add_trace(go.Cone(
        x=XX.flatten(), y=YY.flatten(), z=ZZ.flatten(),
        u=E_grid[:, 0], v=E_grid[:, 1], w=E_grid[:, 2],
        sizemode="absolute", sizeref=cone_size,
        colorscale=[[0, "#1f3b6e"], [0.4, "#3aa9d9"], [0.7, "#ffb86b"], [1, "#ff6f6f"]],
        showscale=True, colorbar=dict(title="|E|", x=1.0),
        anchor="tail",
    ))
    # Charges
    if len(charges_q) > 0:
        fig_a.add_trace(go.Scatter3d(
            x=charges_pos[:, 0], y=charges_pos[:, 1], z=charges_pos[:, 2],
            mode="markers+text",
            marker=dict(size=12, color=["red" if qq > 0 else "blue" for qq in charges_q]),
            text=[f"{'+' if qq>0 else ''}{qq:.1f}" for qq in charges_q],
            textfont=dict(color=PAL_TEXT, size=14, family=PAL_MONO),
            name="charges",
        ))
    # Loops
    for (pts, _, I) in loops:
        loop_closed = np.vstack([pts, pts[0:1]])
        fig_a.add_trace(go.Scatter3d(
            x=loop_closed[:, 0], y=loop_closed[:, 1], z=loop_closed[:, 2],
            mode="lines",
            line=dict(color=PAL_GOLD, width=6),
            name=f"loop I={I}",
        ))
    fig_a.update_layout(
        height=620, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(title="x", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(title="y", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(title="z", color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            aspectratio=dict(x=1, y=1, z=1),
            camera=dict(eye=dict(x=1.6, y=1.6, z=0.9)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    st.plotly_chart(fig_a, width='stretch', key="em_a")

    # ─── (b) Twin potential cross-sections ──────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(b) ELECTRIC POTENTIAL Φ — z=0 AND y=0 PLANES</div>",
        unsafe_allow_html=True,
    )
    n_hi = 50
    plane_xs = np.linspace(-extent, extent, n_hi)
    plane_ys = np.linspace(-extent, extent, n_hi)
    X2, Y2 = np.meshgrid(plane_xs, plane_ys)

    if len(charges_q) > 0:
        # z = 0 plane
        grid_z0 = np.column_stack([X2.flatten(), Y2.flatten(), np.zeros(n_hi * n_hi)])
        _, Phi_z0 = electric_field(charges_pos, charges_q, grid_z0)
        Phi_z0 = Phi_z0.reshape(n_hi, n_hi)
        # y = 0 plane
        grid_y0 = np.column_stack([X2.flatten(), np.zeros(n_hi * n_hi), Y2.flatten()])
        _, Phi_y0 = electric_field(charges_pos, charges_q, grid_y0)
        Phi_y0 = Phi_y0.reshape(n_hi, n_hi)
    else:
        Phi_z0 = np.zeros((n_hi, n_hi))
        Phi_y0 = np.zeros((n_hi, n_hi))

    cmax = max(1e-9, float(np.percentile(np.abs(Phi_z0), 95)))
    fig_b = make_subplots(rows=1, cols=2, subplot_titles=("Φ on z=0", "Φ on y=0"))
    fig_b.add_trace(go.Contour(
        z=Phi_z0, x=plane_xs, y=plane_ys,
        colorscale="RdBu", zmid=0, zmin=-cmax, zmax=cmax,
        contours=dict(showlabels=True),
        colorbar=dict(title="Φ", x=0.46),
    ), row=1, col=1)
    fig_b.add_trace(go.Contour(
        z=Phi_y0, x=plane_xs, y=plane_ys,
        colorscale="RdBu", zmid=0, zmin=-cmax, zmax=cmax,
        contours=dict(showlabels=True),
        colorbar=dict(title="Φ"),
    ), row=1, col=2)
    fig_b.update_layout(
        height=440, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    fig_b.update_xaxes(scaleanchor="y", scaleratio=1, gridcolor=PAL_LINE)
    fig_b.update_yaxes(gridcolor=PAL_LINE)
    st.plotly_chart(fig_b, width='stretch', key="em_b")

    # ─── (c) Magnetic field cones ──────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(c) MAGNETIC FIELD B (Biot-Savart)</div>",
        unsafe_allow_html=True,
    )
    if loops:
        fig_c = go.Figure()
        fig_c.add_trace(go.Cone(
            x=XX.flatten(), y=YY.flatten(), z=ZZ.flatten(),
            u=B_grid[:, 0], v=B_grid[:, 1], w=B_grid[:, 2],
            sizemode="absolute", sizeref=cone_size * 1.5,
            colorscale="Cividis",
            showscale=True, colorbar=dict(title="|B|"),
            anchor="tail",
        ))
        for (pts, _, I) in loops:
            loop_closed = np.vstack([pts, pts[0:1]])
            fig_c.add_trace(go.Scatter3d(
                x=loop_closed[:, 0], y=loop_closed[:, 1], z=loop_closed[:, 2],
                mode="lines", line=dict(color=PAL_GOLD, width=6),
                showlegend=False,
            ))
        fig_c.update_layout(
            height=560, margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
            scene=dict(
                xaxis=dict(title="x", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
                yaxis=dict(title="y", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
                zaxis=dict(title="z", color=PAL_CYAN, gridcolor=PAL_LINE),
                bgcolor=PAL_PANEL,
                aspectratio=dict(x=1, y=1, z=1),
                camera=dict(eye=dict(x=1.6, y=1.6, z=0.9)),
            ),
            font=dict(family=PAL_MONO, color=PAL_TEXT),
        )
        st.plotly_chart(fig_c, width='stretch', key="em_c")
    else:
        st.info("(c) No current loops in this scenario — B field is zero.")

    # ─── (d) Poynting vector ───────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(d) POYNTING VECTOR S = E × B (energy flux)</div>",
        unsafe_allow_html=True,
    )
    if loops and len(charges_q) > 0:
        fig_d = go.Figure(data=[go.Cone(
            x=XX.flatten(), y=YY.flatten(), z=ZZ.flatten(),
            u=S_grid[:, 0], v=S_grid[:, 1], w=S_grid[:, 2],
            sizemode="absolute", sizeref=cone_size * 0.5,
            colorscale="Plasma",
            showscale=True, colorbar=dict(title="|S|"),
            anchor="tail",
        )])
        fig_d.update_layout(
            height=560, margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
            scene=dict(
                xaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
                yaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
                zaxis=dict(color=PAL_CYAN, gridcolor=PAL_LINE),
                bgcolor=PAL_PANEL,
                aspectratio=dict(x=1, y=1, z=1),
                camera=dict(eye=dict(x=1.6, y=1.6, z=0.9)),
            ),
            font=dict(family=PAL_MONO, color=PAL_TEXT),
        )
        st.plotly_chart(fig_d, width='stretch', key="em_d")
    else:
        st.info("(d) Poynting vector S = E × B requires both E and B to be non-zero.")

    # ─── (e) RK4 streamlines ───────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(e) ELECTRIC FIELD-LINE STREAMLINES (RK4)</div>",
        unsafe_allow_html=True,
    )
    fig_e = go.Figure()
    if len(charges_q) > 0:
        # Seeds on a sphere around the highest-magnitude charge
        idx_max = int(np.argmax(np.abs(charges_q)))
        seed_centre = charges_pos[idx_max]
        seed_q = charges_q[idx_max]
        sphere_t = np.linspace(0, np.pi, max(2, n_streamlines // 4))
        sphere_p = np.linspace(0, 2 * np.pi, max(2, n_streamlines // 2), endpoint=False)
        seeds = []
        for tt in sphere_t:
            for pp in sphere_p:
                seeds.append(seed_centre + 0.4 * np.array([
                    math.sin(tt) * math.cos(pp),
                    math.sin(tt) * math.sin(pp),
                    math.cos(tt),
                ]))
        seeds = seeds[: n_streamlines]
        sign = +1 if seed_q > 0 else -1

        def E_fn(rs):
            E, _ = electric_field(charges_pos, charges_q, rs)
            return sign * E
        for s in seeds:
            path = rk4_streamline(E_fn, np.array(s, dtype=float),
                                   ds=0.08, n_steps=int(stream_steps))
            if len(path) > 1:
                fig_e.add_trace(go.Scatter3d(
                    x=path[:, 0], y=path[:, 1], z=path[:, 2],
                    mode="lines",
                    line=dict(color=PAL_GOLD, width=3),
                    showlegend=False, hoverinfo="skip",
                ))
        # Charge markers
        fig_e.add_trace(go.Scatter3d(
            x=charges_pos[:, 0], y=charges_pos[:, 1], z=charges_pos[:, 2],
            mode="markers", marker=dict(size=12,
                                          color=["red" if q > 0 else "blue" for q in charges_q]),
            showlegend=False,
        ))
    fig_e.update_layout(
        height=620, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            aspectratio=dict(x=1, y=1, z=1),
            camera=dict(eye=dict(x=1.6, y=1.6, z=0.9)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_e, width='stretch', key="em_e")

    # ─── (f) Energy density volume ────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(f) ELECTROMAGNETIC ENERGY DENSITY u = ½ε₀|E|² + (1/2μ₀)|B|²</div>",
        unsafe_allow_html=True,
    )
    u_clipped = np.clip(u_grid, 0, np.percentile(u_grid, 99))
    fig_f = go.Figure(data=[
        go.Volume(
            x=XX.flatten(), y=YY.flatten(), z=ZZ.flatten(),
            value=u_clipped,
            isomin=u_clipped.max() * 0.05,
            isomax=u_clipped.max(),
            opacity=0.18,
            surface_count=15,
            colorscale=[[0, "#0d1118"], [0.3, "#1f3b6e"], [0.6, "#5ee0ff"],
                        [0.85, "#ffb86b"], [1, "#ff6f6f"]],
            colorbar=dict(title="u", tickfont=dict(color=PAL_TEXT_MID)),
        )
    ])
    fig_f.update_layout(
        height=580, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            aspectratio=dict(x=1, y=1, z=1),
            camera=dict(eye=dict(x=1.6, y=1.6, z=0.9)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_f, width='stretch', key="em_f")

    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · pure-NumPy E&M · scenario: {scenario} · "
        f"{len(charges_q)} charges · {len(loops)} loops · grid {grid_n}³ · "
        f"max|E|={E_mag.max():.2f} · max|B|={B_mag.max():.2f} · "
        f"computed {_dt.datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_em_field_lab_3d_tab",
    "electric_field",
    "biot_savart",
    "poynting_vector",
    "rk4_streamline",
    "make_loop",
]
