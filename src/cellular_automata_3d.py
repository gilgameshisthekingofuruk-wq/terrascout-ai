"""
Cellular Automata 3D Lab — Conway's Game of Life + 3D life + Lenia + Wolfram 1D.

Five articulated CA simulators in pure NumPy:

  1. Conway's Game of Life (B3/S23): classical 2D binary CA on a torus.
  2. 3D Game of Life (Bays' Life 5766): birth on 5/6, survival on 7/6.
  3. Lenia (continuous CA): kernel convolution + smooth growth function,
     producing soliton-like "creatures" in continuous-space time-space.
  4. Wolfram elementary CA: Rule N evolution from a single seed.
  5. Reaction-diffusion (Gray-Scott) producing spots/stripes/labyrinths.

Six articulated views:
  (a) 3D voxel time-stack of Conway's Life evolution (X, Y, t).
  (b) 2D Conway evolution heatmaps (4 timesteps).
  (c) 3D Bays' Life 5766 voxel cube with active cells.
  (d) Lenia continuous frame with kernel + growth visualization.
  (e) Wolfram 1D space-time diagram for any Rule 0..255.
  (f) Gray-Scott reaction-diffusion final patterns at multiple (F, k) parameter sweeps.
"""

from __future__ import annotations

import datetime as _dt
import logging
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
# 1) Conway's Game of Life (2D B3/S23, toroidal)
# ============================================================================
def conway_step(state: np.ndarray) -> np.ndarray:
    """One step of Conway's Game of Life."""
    nbrs = (
        np.roll(state, 1, 0) + np.roll(state, -1, 0)
        + np.roll(state, 1, 1) + np.roll(state, -1, 1)
        + np.roll(np.roll(state, 1, 0), 1, 1)
        + np.roll(np.roll(state, 1, 0), -1, 1)
        + np.roll(np.roll(state, -1, 0), 1, 1)
        + np.roll(np.roll(state, -1, 0), -1, 1)
    )
    birth = (nbrs == 3) & (state == 0)
    survive = ((nbrs == 2) | (nbrs == 3)) & (state == 1)
    return (birth | survive).astype(int)


# ============================================================================
# 2) Bays' 3D Life 5766 (B5/S6 with neighbour count = 26)
# ============================================================================
def life_3d_step(state: np.ndarray) -> np.ndarray:
    """3D life: count 26 neighbours; birth on 5, survive on 6/7."""
    nbrs = np.zeros_like(state)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                if di == 0 and dj == 0 and dk == 0:
                    continue
                nbrs = nbrs + np.roll(np.roll(np.roll(state, di, 0), dj, 1), dk, 2)
    birth = (nbrs == 5) & (state == 0)
    survive = ((nbrs == 6) | (nbrs == 7)) & (state == 1)
    return (birth | survive).astype(int)


# ============================================================================
# 3) Lenia continuous CA
# ============================================================================
def lenia_kernel(R: int) -> np.ndarray:
    """Bell-shaped annular kernel."""
    yy, xx = np.mgrid[-R:R+1, -R:R+1]
    r = np.sqrt(xx ** 2 + yy ** 2) / R
    K = np.where(r < 1, np.exp(4 - 1 / (r * (1 - r) + 1e-9)), 0.0)
    K[R, R] = 0  # exclude self
    s = K.sum()
    return K / s if s > 0 else K


def lenia_growth(u: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    """Gaussian-shaped growth around target mu."""
    return 2 * np.exp(-((u - mu) ** 2) / (2 * sigma ** 2)) - 1


def lenia_step(state: np.ndarray, kernel: np.ndarray,
                mu: float, sigma: float, dt: float) -> np.ndarray:
    """One Lenia time step using FFT convolution + smooth growth."""
    K = kernel
    Kh, Kw = K.shape
    pad_h, pad_w = Kh // 2, Kw // 2
    # Periodic FFT convolution
    K_padded = np.zeros_like(state)
    K_padded[:Kh, :Kw] = K
    K_padded = np.roll(K_padded, -pad_h, 0)
    K_padded = np.roll(K_padded, -pad_w, 1)
    U = np.real(np.fft.ifft2(np.fft.fft2(state) * np.fft.fft2(K_padded)))
    G = lenia_growth(U, mu, sigma)
    return np.clip(state + dt * G, 0.0, 1.0)


# ============================================================================
# 4) Wolfram elementary CA (1D, 8-rule)
# ============================================================================
def wolfram_evolve(rule: int, n_cells: int, n_steps: int) -> np.ndarray:
    """Generate space-time diagram for Wolfram elementary rule N."""
    rule_bits = [(rule >> k) & 1 for k in range(8)]  # bit k → pattern k
    out = np.zeros((n_steps, n_cells), dtype=int)
    out[0, n_cells // 2] = 1
    for t in range(1, n_steps):
        prev = out[t - 1]
        # Pattern index = 4·left + 2·center + 1·right
        idx = (
            4 * np.roll(prev, 1) + 2 * prev + np.roll(prev, -1)
        )
        out[t] = np.array([rule_bits[i] for i in idx])
    return out


# ============================================================================
# 5) Gray-Scott reaction-diffusion
# ============================================================================
def gray_scott_step(
    U: np.ndarray, V: np.ndarray, F: float, k: float, Du: float, Dv: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    ∂U/∂t = D_u ∇²U − UV² + F(1 − U)
    ∂V/∂t = D_v ∇²V + UV² − (F + k)V
    """
    lap_U = (
        np.roll(U, 1, 0) + np.roll(U, -1, 0)
        + np.roll(U, 1, 1) + np.roll(U, -1, 1)
        - 4 * U
    )
    lap_V = (
        np.roll(V, 1, 0) + np.roll(V, -1, 0)
        + np.roll(V, 1, 1) + np.roll(V, -1, 1)
        - 4 * V
    )
    UVV = U * V * V
    U_new = U + Du * lap_U - UVV + F * (1 - U)
    V_new = V + Dv * lap_V + UVV - (F + k) * V
    return np.clip(U_new, 0, 1), np.clip(V_new, 0, 1)


@st.cache_data(ttl=3600, show_spinner=False)
def gray_scott_simulate(n_gs: int, F: float, k: float,
                        Du: float = 0.16, Dv: float = 0.08,
                        steps: int = 1500) -> np.ndarray:
    """
    Run a full Gray-Scott reaction-diffusion to steady-state and return V grid.

    Cached because each call costs ~1500 NumPy steps on an n_gs×n_gs grid; the
    parameter sweep at the bottom of the render function would otherwise spend
    those cycles on every Streamlit rerun (every slider tick on the page).
    """
    Up = np.ones((n_gs, n_gs))
    Vp = np.zeros((n_gs, n_gs))
    cx = n_gs // 2
    Vp[cx - 5:cx + 5, cx - 5:cx + 5] = 1.0
    Up[cx - 5:cx + 5, cx - 5:cx + 5] = 0.5
    for _ in range(int(steps)):
        Up, Vp = gray_scott_step(Up, Vp, F=F, k=k, Du=Du, Dv=Dv)
    return Vp


# ============================================================================
# Streamlit UI
# ============================================================================
def render_cellular_automata_3d_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "▣ CELLULAR AUTOMATA 3D</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Conway's Life · Bays' 3D Life 5766 · Lenia continuous · Wolfram 1D · "
        "Gray-Scott reaction-diffusion.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        n_2d = st.slider("Conway grid n×n", 30, 80, 50, key="ca_n2d")
        steps_2d = st.slider("Conway steps", 20, 200, 60, key="ca_steps2d")
    with c2:
        n_3d = st.slider("3D Life cube n", 12, 30, 20, key="ca_n3d")
        steps_3d = st.slider("3D Life steps", 5, 30, 10, key="ca_steps3d")
    with c3:
        wolfram_rule = st.slider("Wolfram rule", 0, 255, 30, key="ca_rule")
        gs_F = st.slider("Gray-Scott F", 0.01, 0.10, 0.04, 0.005, key="ca_gs_f")
        gs_k = st.slider("Gray-Scott k", 0.04, 0.08, 0.06, 0.002, key="ca_gs_k")

    if not st.button("Run all simulations", key="ca_run", type="primary"):
        st.info("Heavy: Conway + 3D Life + Lenia + Wolfram + Gray-Scott.")
        return

    rng = np.random.RandomState(42)

    # Conway's life
    state_2d = (rng.uniform(0, 1, (n_2d, n_2d)) < 0.3).astype(int)
    history_2d = [state_2d.copy()]
    for _ in range(int(steps_2d)):
        state_2d = conway_step(state_2d)
        history_2d.append(state_2d.copy())

    # 3D life
    state_3d = (rng.uniform(0, 1, (n_3d, n_3d, n_3d)) < 0.3).astype(int)
    history_3d = [state_3d.copy()]
    for _ in range(int(steps_3d)):
        state_3d = life_3d_step(state_3d)
        history_3d.append(state_3d.copy())

    # Lenia
    R_lenia = 13
    K_lenia = lenia_kernel(R_lenia)
    n_lenia = 64
    lenia_state = np.zeros((n_lenia, n_lenia))
    cy, cx = n_lenia // 2, n_lenia // 2
    yy, xx = np.mgrid[0:n_lenia, 0:n_lenia]
    seed_radius = 8
    lenia_state[((yy - cy) ** 2 + (xx - cx) ** 2) < seed_radius ** 2] = 0.8
    for _ in range(40):
        lenia_state = lenia_step(lenia_state, K_lenia, mu=0.15, sigma=0.015, dt=0.1)

    # Wolfram
    wolfram = wolfram_evolve(int(wolfram_rule), n_cells=120, n_steps=80)

    # Gray-Scott (single param run + 4-panel sweep)
    n_gs = 60
    U = np.ones((n_gs, n_gs))
    V = np.zeros((n_gs, n_gs))
    V[n_gs//2-5:n_gs//2+5, n_gs//2-5:n_gs//2+5] = 1
    U[n_gs//2-5:n_gs//2+5, n_gs//2-5:n_gs//2+5] = 0.5
    for _ in range(2000):
        U, V = gray_scott_step(U, V, F=gs_F, k=gs_k, Du=0.16, Dv=0.08)

    # KPIs
    final_2d = history_2d[-1]
    population_2d = int(final_2d.sum())
    initial_pop_2d = int(history_2d[0].sum())
    final_3d_pop = int(history_3d[-1].sum())

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Conway final pop", f"{population_2d}", delta=f"init {initial_pop_2d}")
    k2.metric("Conway frames", f"{len(history_2d)}")
    k3.metric("3D Life final pop", f"{final_3d_pop}")
    k4.metric("Wolfram rule", f"{wolfram_rule}")
    k5.metric("Lenia mean", f"{lenia_state.mean():.3f}")
    k6.metric("Gray-Scott (F,k)", f"({gs_F:.3f}, {gs_k:.3f})")

    # ─── (a) Conway 3D time-stack ─────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(a) CONWAY 3D TIME-STACK (X, Y, t)</div>",
        unsafe_allow_html=True,
    )
    # Stack history into 3D voxel array
    n_show = min(40, len(history_2d))
    step = max(1, len(history_2d) // n_show)
    stack = np.array(history_2d[::step])  # (T, H, W)
    if stack.shape[0] > 1:
        TT, YY, XX = np.where(stack > 0)
        fig_a = go.Figure(data=[go.Scatter3d(
            x=XX, y=YY, z=TT, mode="markers",
            marker=dict(size=2.5, color=TT, colorscale="Plasma",
                        showscale=True, colorbar=dict(title="t")),
            hoverinfo="skip",
        )])
        fig_a.update_layout(
            height=600, margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
            scene=dict(
                xaxis=dict(title="x", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
                yaxis=dict(title="y", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
                zaxis=dict(title="time", color=PAL_CYAN, gridcolor=PAL_LINE),
                bgcolor=PAL_PANEL,
                aspectratio=dict(x=1, y=1, z=1.2),
                camera=dict(eye=dict(x=1.5, y=1.5, z=0.9)),
            ),
            font=dict(family=PAL_MONO, color=PAL_TEXT),
        )
        st.plotly_chart(fig_a, width='stretch', key="ca_a")

    # ─── (b) Conway 4-panel evolution ─────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(b) CONWAY EVOLUTION (4 SNAPSHOTS)</div>",
        unsafe_allow_html=True,
    )
    snaps = [0, len(history_2d) // 4, len(history_2d) // 2, len(history_2d) - 1]
    fig_b = make_subplots(rows=1, cols=4,
                           subplot_titles=[f"t = {s}" for s in snaps])
    for i, s in enumerate(snaps):
        fig_b.add_trace(
            go.Heatmap(z=history_2d[s], colorscale=[[0, "#0d1118"], [1, "#5ee0ff"]],
                       showscale=False),
            row=1, col=i + 1,
        )
    fig_b.update_layout(
        height=320, margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_b, width='stretch', key="ca_b")

    # ─── (c) 3D Life voxel cube (final frame) ─────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(c) BAYS' 3D LIFE 5766 — FINAL VOXEL CUBE</div>",
        unsafe_allow_html=True,
    )
    final_3d = history_3d[-1]
    if final_3d.sum() > 0:
        ZS, YS, XS = np.where(final_3d > 0)
        fig_c = go.Figure(data=[go.Scatter3d(
            x=XS, y=YS, z=ZS, mode="markers",
            marker=dict(
                size=6,
                color=np.sqrt((XS - n_3d/2)**2 + (YS - n_3d/2)**2 + (ZS - n_3d/2)**2),
                colorscale="Viridis", showscale=True, colorbar=dict(title="r"),
                line=dict(color="#000", width=0.5),
            ),
            hoverinfo="skip",
        )])
    else:
        fig_c = go.Figure()
        fig_c.add_annotation(text="(no live cells at final step)",
                              showarrow=False, font=dict(color=PAL_TEXT_MID, size=14))
    fig_c.update_layout(
        height=560, margin=dict(l=0, r=0, t=10, b=0),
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
    )
    st.plotly_chart(fig_c, width='stretch', key="ca_c")

    # ─── (d) Lenia state + kernel ──────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(d) LENIA CONTINUOUS CA</div>",
        unsafe_allow_html=True,
    )
    fig_d = make_subplots(rows=1, cols=2, subplot_titles=("Lenia state", "Lenia kernel K"))
    fig_d.add_trace(go.Heatmap(z=lenia_state, colorscale="Magma", colorbar=dict(title="u", x=0.43)),
                     row=1, col=1)
    fig_d.add_trace(go.Heatmap(z=K_lenia, colorscale="Cividis", colorbar=dict(title="K")),
                     row=1, col=2)
    fig_d.update_layout(
        height=440, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_d, width='stretch', key="ca_d")

    # ─── (e) Wolfram space-time ───────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(e) WOLFRAM ELEMENTARY CA — RULE {wolfram_rule}</div>",
        unsafe_allow_html=True,
    )
    fig_e = go.Figure(data=[
        go.Heatmap(z=wolfram, colorscale=[[0, "#0d1118"], [1, "#ffb86b"]], showscale=False),
    ])
    fig_e.update_xaxes(title="cell index", gridcolor=PAL_LINE)
    fig_e.update_yaxes(title="time step", gridcolor=PAL_LINE, autorange="reversed")
    fig_e.update_layout(
        height=420, margin=dict(l=20, r=20, t=10, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_e, width='stretch', key="ca_e")

    # ─── (f) Gray-Scott patterns ───────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(f) GRAY-SCOTT REACTION-DIFFUSION (4 PARAM SWEEP)</div>",
        unsafe_allow_html=True,
    )
    # Sweep four (F, k) pairs
    presets = [
        ("Spots", 0.025, 0.06),
        ("Stripes", 0.04, 0.063),
        ("Labyrinth", 0.05, 0.065),
        ("Mitosis", 0.029, 0.057),
    ]
    fig_f = make_subplots(rows=1, cols=4,
                           subplot_titles=[f"{name} (F={F:.3f}, k={k:.3f})"
                                            for name, F, k in presets])
    for i, (name, F, k) in enumerate(presets):
        Vp = gray_scott_simulate(n_gs=n_gs, F=F, k=k, Du=0.16, Dv=0.08, steps=1500)
        fig_f.add_trace(go.Heatmap(z=Vp, colorscale="Plasma", showscale=False),
                         row=1, col=i + 1)
    fig_f.update_layout(
        height=320, margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_f, width='stretch', key="ca_f")

    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · pure-NumPy CA · Conway {n_2d}×{n_2d} × {steps_2d} steps · "
        f"3D Life {n_3d}³ × {steps_3d} steps · Lenia {n_lenia}² · Wolfram rule {wolfram_rule} · "
        f"Gray-Scott 2000 iters · "
        f"computed {_dt.datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_cellular_automata_3d_tab",
    "conway_step",
    "life_3d_step",
    "lenia_kernel",
    "lenia_growth",
    "lenia_step",
    "wolfram_evolve",
    "gray_scott_step",
]
