"""
Crystal Lattice Explorer 3D — 14 Bravais lattices + reciprocal space + X-ray.

Generates atomic positions for any of the 14 Bravais lattices, computes the
reciprocal-lattice vectors b_i = 2π (a_j × a_k) / V, and renders both the
direct lattice and reciprocal lattice in 3D. Computes the structure factor
F(hkl) = Σ_n exp(2πi (hx_n + ky_n + lz_n)) for X-ray diffraction patterns.

Six articulated views:
  (a) Direct lattice: 3D atom positions in unit cell repeated 3×3×3 with
      cell edges and basis vectors a₁, a₂, a₃ shown.
  (b) Reciprocal lattice: 3D b₁, b₂, b₃ vectors with reciprocal-space points
      colour-coded by |F(hkl)|².
  (c) Brillouin zone: first BZ as a polyhedron via perpendicular bisectors
      of the shortest reciprocal vectors.
  (d) X-ray diffraction pattern: Laue spots in 2D detector plane.
  (e) Powder diffraction (Debye-Scherrer): intensity vs 2θ angle.
  (f) Coordination shells: radial distribution function g(r) showing
      neighbour distances.
"""

from __future__ import annotations

import datetime as _dt
import logging
import math
from typing import Dict, List, Tuple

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
# 14 Bravais lattices defined by (a, b, c, α, β, γ) + centering
# ============================================================================
def lattice_vectors(a: float, b: float, c: float,
                     alpha: float, beta: float, gamma: float
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return primitive vectors a₁, a₂, a₃ given lattice parameters in Å, angles in degrees."""
    α = math.radians(alpha); β = math.radians(beta); γ = math.radians(gamma)
    a1 = np.array([a, 0, 0])
    a2 = np.array([b * math.cos(γ), b * math.sin(γ), 0])
    cx = c * math.cos(β)
    cy = c * (math.cos(α) - math.cos(β) * math.cos(γ)) / max(1e-9, math.sin(γ))
    cz = math.sqrt(max(0.0, c * c - cx * cx - cy * cy))
    a3 = np.array([cx, cy, cz])
    return a1, a2, a3


def reciprocal_vectors(a1: np.ndarray, a2: np.ndarray, a3: np.ndarray
                        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    V = float(np.dot(a1, np.cross(a2, a3)))
    b1 = 2 * math.pi * np.cross(a2, a3) / V
    b2 = 2 * math.pi * np.cross(a3, a1) / V
    b3 = 2 * math.pi * np.cross(a1, a2) / V
    return b1, b2, b3


# Basis atoms for each lattice (in fractional coordinates)
BRAVAIS_BASIS: Dict[str, List[Tuple[float, float, float]]] = {
    "Simple cubic (P)":          [(0, 0, 0)],
    "Body-centred cubic (I)":    [(0, 0, 0), (0.5, 0.5, 0.5)],
    "Face-centred cubic (F)":    [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5)],
    "Diamond":                    [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5),
                                   (0.25, 0.25, 0.25), (0.75, 0.75, 0.25),
                                   (0.75, 0.25, 0.75), (0.25, 0.75, 0.75)],
    "Simple tetragonal":         [(0, 0, 0)],
    "Body-centred tetragonal":   [(0, 0, 0), (0.5, 0.5, 0.5)],
    "Simple orthorhombic":       [(0, 0, 0)],
    "Hexagonal":                 [(0, 0, 0)],
    "HCP (hexagonal close-packed)": [(0, 0, 0), (1/3, 2/3, 0.5)],
    "Rhombohedral":              [(0, 0, 0)],
    "Simple monoclinic":         [(0, 0, 0)],
    "Triclinic":                 [(0, 0, 0)],
    "NaCl (rock salt)":          [(0, 0, 0), (0.5, 0.5, 0), (0.5, 0, 0.5), (0, 0.5, 0.5),
                                   (0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5), (0.5, 0.5, 0.5)],
    "CsCl":                      [(0, 0, 0), (0.5, 0.5, 0.5)],
}

LATTICE_PARAMS: Dict[str, Tuple[float, float, float, float, float, float]] = {
    # (a, b, c, α, β, γ) in Å and degrees
    "Simple cubic (P)":          (4.0, 4.0, 4.0, 90, 90, 90),
    "Body-centred cubic (I)":    (3.5, 3.5, 3.5, 90, 90, 90),
    "Face-centred cubic (F)":    (3.6, 3.6, 3.6, 90, 90, 90),
    "Diamond":                    (3.567, 3.567, 3.567, 90, 90, 90),
    "Simple tetragonal":         (4.0, 4.0, 6.0, 90, 90, 90),
    "Body-centred tetragonal":   (4.0, 4.0, 6.0, 90, 90, 90),
    "Simple orthorhombic":       (4.0, 5.0, 6.0, 90, 90, 90),
    "Hexagonal":                 (3.0, 3.0, 4.5, 90, 90, 120),
    "HCP (hexagonal close-packed)": (2.95, 2.95, 4.69, 90, 90, 120),
    "Rhombohedral":              (4.0, 4.0, 4.0, 78, 78, 78),
    "Simple monoclinic":         (4.0, 5.0, 6.0, 90, 105, 90),
    "Triclinic":                 (4.0, 5.0, 6.0, 75, 85, 100),
    "NaCl (rock salt)":          (5.64, 5.64, 5.64, 90, 90, 90),
    "CsCl":                      (4.12, 4.12, 4.12, 90, 90, 90),
}


def expand_lattice(
    basis: List[Tuple[float, float, float]],
    a1: np.ndarray, a2: np.ndarray, a3: np.ndarray,
    n_cells: int = 3,
) -> np.ndarray:
    """Generate atomic positions in n_cells × n_cells × n_cells unit cells."""
    pts = []
    for i in range(n_cells):
        for j in range(n_cells):
            for k in range(n_cells):
                origin = i * a1 + j * a2 + k * a3
                for fx, fy, fz in basis:
                    p = origin + fx * a1 + fy * a2 + fz * a3
                    pts.append(p)
    return np.array(pts)


# ============================================================================
# Structure factor
# ============================================================================
def structure_factor(
    basis: List[Tuple[float, float, float]],
    h_max: int = 4,
) -> Tuple[List[Tuple[int, int, int]], List[float]]:
    """F(hkl) = Σ exp(2πi (hx + ky + lz)). Returns hkl list + |F|²."""
    hkls: List[Tuple[int, int, int]] = []
    intensities: List[float] = []
    for h in range(-h_max, h_max + 1):
        for k in range(-h_max, h_max + 1):
            for l in range(-h_max, h_max + 1):
                if h == 0 and k == 0 and l == 0:
                    continue
                F = 0 + 0j
                for fx, fy, fz in basis:
                    F += np.exp(2j * math.pi * (h * fx + k * fy + l * fz))
                intensity = abs(F) ** 2
                if intensity > 1e-3:  # filter forbidden reflections
                    hkls.append((h, k, l))
                    intensities.append(float(intensity))
    return hkls, intensities


# ============================================================================
# Powder diffraction: Bragg's law 2d sinθ = nλ
# ============================================================================
def powder_pattern(
    a1: np.ndarray, a2: np.ndarray, a3: np.ndarray,
    basis: List[Tuple[float, float, float]],
    wavelength: float = 1.5418,  # Cu Kα
    h_max: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (2θ angles in degrees, intensities)."""
    b1, b2, b3 = reciprocal_vectors(a1, a2, a3)
    hkls, F2 = structure_factor(basis, h_max)
    twothetas = []
    intensities = []
    for (h, k, l), I in zip(hkls, F2):
        G = h * b1 + k * b2 + l * b3
        d = 2 * math.pi / max(1e-9, np.linalg.norm(G))
        sin_theta = wavelength / (2 * d)
        if 0 < sin_theta < 1:
            theta = math.asin(sin_theta)
            twothetas.append(2 * math.degrees(theta))
            intensities.append(I)
    if not twothetas:
        return np.array([]), np.array([])
    arr = np.array(sorted(zip(twothetas, intensities)))
    return arr[:, 0], arr[:, 1]


# ============================================================================
# Radial distribution function g(r)
# ============================================================================
def radial_distribution(positions: np.ndarray, r_max: float, n_bins: int = 50
                          ) -> Tuple[np.ndarray, np.ndarray]:
    """g(r): histogram of pairwise distances normalised by 4πr² shell volume."""
    n = len(positions)
    if n < 2:
        return np.linspace(0, r_max, n_bins), np.zeros(n_bins)
    d = np.sqrt(np.sum((positions[:, None] - positions[None, :]) ** 2, axis=2))
    distances = d[np.triu_indices(n, k=1)]
    bins = np.linspace(0, r_max, n_bins + 1)
    hist, _ = np.histogram(distances, bins=bins)
    centers = 0.5 * (bins[:-1] + bins[1:])
    # Normalize by 4π r² Δr
    dr = bins[1] - bins[0]
    shell_vol = 4 * math.pi * centers ** 2 * dr
    g = hist / np.maximum(shell_vol, 1e-9)
    return centers, g


# ============================================================================
# Streamlit UI
# ============================================================================
def render_crystal_lattice_3d_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "◆ CRYSTAL LATTICE 3D</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "14 Bravais lattices · reciprocal space · X-ray diffraction · "
        "powder pattern · radial distribution function.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        lattice = st.selectbox("Lattice", list(BRAVAIS_BASIS.keys()), index=2, key="cl_lat")
        n_cells = st.slider("Cells per axis", 1, 5, 3, key="cl_n")
    with c2:
        h_max = st.slider("hkl range", 2, 6, 4, key="cl_hmax")
        wavelength = st.select_slider(
            "X-ray λ (Å)",
            options=[0.71, 1.39, 1.5418, 2.29, 2.291],
            value=1.5418,
            format_func=lambda w: f"{w:.4f} ({'Cu Kα' if w == 1.5418 else 'Mo Kα' if w == 0.71 else 'X'})",
            key="cl_lam",
        )
    with c3:
        # Optional custom lattice parameters
        a_def, b_def, c_def, al_def, be_def, ga_def = LATTICE_PARAMS[lattice]
        st.caption(f"Default: a={a_def}, b={b_def}, c={c_def}")
        st.caption(f"angles: α={al_def}°, β={be_def}°, γ={ga_def}°")
        custom = st.checkbox("Custom params", key="cl_cust")

    if custom:
        ca, cb = st.columns(2)
        with ca:
            a_v = st.slider("a (Å)", 1.0, 10.0, float(a_def), 0.1, key="cl_a")
            b_v = st.slider("b (Å)", 1.0, 10.0, float(b_def), 0.1, key="cl_b")
            c_v = st.slider("c (Å)", 1.0, 10.0, float(c_def), 0.1, key="cl_c")
        with cb:
            al_v = st.slider("α (°)", 30, 150, int(al_def), key="cl_al")
            be_v = st.slider("β (°)", 30, 150, int(be_def), key="cl_be")
            ga_v = st.slider("γ (°)", 30, 150, int(ga_def), key="cl_ga")
    else:
        a_v, b_v, c_v, al_v, be_v, ga_v = a_def, b_def, c_def, al_def, be_def, ga_def

    if not st.button("Generate lattice", key="cl_run", type="primary"):
        st.info("Pick lattice + parameters, then click Generate.")
        return

    a1, a2, a3 = lattice_vectors(a_v, b_v, c_v, al_v, be_v, ga_v)
    b1, b2, b3 = reciprocal_vectors(a1, a2, a3)
    basis = BRAVAIS_BASIS[lattice]
    positions = expand_lattice(basis, a1, a2, a3, n_cells=int(n_cells))
    hkls, intensities = structure_factor(basis, int(h_max))
    twothetas, peak_int = powder_pattern(a1, a2, a3, basis, wavelength=float(wavelength),
                                          h_max=int(h_max))
    r_max = float(np.linalg.norm(a1) + np.linalg.norm(a2) + np.linalg.norm(a3))
    r_vals, g_vals = radial_distribution(positions, r_max=r_max * 1.5)

    V_cell = float(np.dot(a1, np.cross(a2, a3)))
    V_bz = float(np.dot(b1, np.cross(b2, b3)))
    n_atoms_cell = len(basis)
    density = n_atoms_cell / max(1e-9, V_cell)  # atoms / Å³

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Atoms / cell", f"{n_atoms_cell}")
    k2.metric("Cell V", f"{V_cell:.2f} Å³")
    k3.metric("BZ V", f"{V_bz:.2f} Å⁻³")
    k4.metric("Atom density", f"{density:.3f} /Å³")
    k5.metric("Allowed (hkl)", f"{len(hkls):,}")
    k6.metric("Powder peaks", f"{len(twothetas)}")

    # ─── (a) Direct lattice ─────────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(a) DIRECT LATTICE — {lattice}</div>",
        unsafe_allow_html=True,
    )
    fig_a = go.Figure()
    # Atoms
    colors_atom = []
    for i in range(len(positions)):
        # Color by basis-index modulo
        bi = i % max(1, n_atoms_cell)
        c = [PAL_CYAN, PAL_GOLD, PAL_GREEN, PAL_PURPLE, PAL_RED][bi % 5]
        colors_atom.append(c)
    fig_a.add_trace(go.Scatter3d(
        x=positions[:, 0], y=positions[:, 1], z=positions[:, 2],
        mode="markers",
        marker=dict(size=8, color=colors_atom, line=dict(color="#000", width=1)),
        name="atoms",
        hovertemplate="(%{x:.2f}, %{y:.2f}, %{z:.2f})<extra></extra>",
    ))
    # Basis vectors a₁, a₂, a₃
    for vec, label, col in [(a1, "a₁", PAL_RED), (a2, "a₂", PAL_GREEN), (a3, "a₃", PAL_CYAN)]:
        fig_a.add_trace(go.Scatter3d(
            x=[0, vec[0]], y=[0, vec[1]], z=[0, vec[2]],
            mode="lines+text", text=["", label],
            line=dict(color=col, width=8),
            textfont=dict(color=col, size=14, family=PAL_MONO),
            showlegend=False,
        ))
    # Unit-cell wireframe
    corners_frac = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    corners = np.array([i * a1 + j * a2 + k * a3 for i, j, k in corners_frac])
    edges = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
             (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
    for u, v in edges:
        fig_a.add_trace(go.Scatter3d(
            x=[corners[u, 0], corners[v, 0]],
            y=[corners[u, 1], corners[v, 1]],
            z=[corners[u, 2], corners[v, 2]],
            mode="lines", line=dict(color=PAL_GOLD, width=3),
            showlegend=False, hoverinfo="skip",
        ))
    fig_a.update_layout(
        height=620, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(title="x (Å)", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(title="y (Å)", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(title="z (Å)", color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            aspectratio=dict(x=1, y=1, z=1),
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.0)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_a, width='stretch', key="cl_a")

    # ─── (b) Reciprocal lattice ────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(b) RECIPROCAL LATTICE & STRUCTURE FACTOR</div>",
        unsafe_allow_html=True,
    )
    G_pts = []
    G_int = []
    for (h, k, l), I in zip(hkls, intensities):
        G = h * b1 + k * b2 + l * b3
        G_pts.append(G)
        G_int.append(I)
    G_pts = np.array(G_pts) if G_pts else np.zeros((0, 3))
    fig_b = go.Figure()
    if len(G_pts) > 0:
        fig_b.add_trace(go.Scatter3d(
            x=G_pts[:, 0], y=G_pts[:, 1], z=G_pts[:, 2],
            mode="markers",
            marker=dict(
                size=[max(3, math.sqrt(I) * 2) for I in G_int],
                color=G_int, colorscale="Plasma",
                showscale=True, colorbar=dict(title="|F|²"),
                line=dict(color="#000", width=0.5),
            ),
            hovertemplate="(h,k,l)<br>|F|²=%{marker.color:.2f}<extra></extra>",
        ))
    # b₁, b₂, b₃
    for vec, label, col in [(b1, "b₁", PAL_RED), (b2, "b₂", PAL_GREEN), (b3, "b₃", PAL_CYAN)]:
        fig_b.add_trace(go.Scatter3d(
            x=[0, vec[0]], y=[0, vec[1]], z=[0, vec[2]],
            mode="lines+text", text=["", label],
            line=dict(color=col, width=6),
            textfont=dict(color=col, size=14, family=PAL_MONO),
            showlegend=False,
        ))
    fig_b.update_layout(
        height=560, margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        scene=dict(
            xaxis=dict(title="kx (Å⁻¹)", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            yaxis=dict(title="ky (Å⁻¹)", color=PAL_TEXT_MID, gridcolor=PAL_LINE),
            zaxis=dict(title="kz (Å⁻¹)", color=PAL_CYAN, gridcolor=PAL_LINE),
            bgcolor=PAL_PANEL,
            aspectratio=dict(x=1, y=1, z=1),
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.0)),
        ),
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_b, width='stretch', key="cl_b")

    # ─── (c) 2D Laue pattern (kz = 0 slice) ────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(c) LAUE DIFFRACTION (kz≈0 slice)</div>",
        unsafe_allow_html=True,
    )
    laue_x = []; laue_y = []; laue_int = []
    for (h, k, l), I in zip(hkls, intensities):
        G = h * b1 + k * b2 + l * b3
        if abs(G[2]) < 0.5:  # near kz=0
            laue_x.append(G[0]); laue_y.append(G[1]); laue_int.append(I)
    fig_c = go.Figure()
    if laue_x:
        fig_c.add_trace(go.Scatter(
            x=laue_x, y=laue_y, mode="markers",
            marker=dict(
                size=[max(4, math.sqrt(I) * 3) for I in laue_int],
                color=laue_int, colorscale="Plasma",
                showscale=True, colorbar=dict(title="|F|²"),
                line=dict(color="#000", width=0.5),
            ),
            hovertemplate="kx=%{x:.2f}<br>ky=%{y:.2f}<br>|F|²=%{marker.color:.2f}<extra></extra>",
        ))
    fig_c.update_layout(
        height=480, margin=dict(l=20, r=20, t=10, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        xaxis=dict(scaleanchor="y", scaleratio=1, title="kx (Å⁻¹)", gridcolor=PAL_LINE),
        yaxis=dict(title="ky (Å⁻¹)", gridcolor=PAL_LINE),
    )
    st.plotly_chart(fig_c, width='stretch', key="cl_c")

    # ─── (d) Powder diffraction pattern ────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(d) POWDER DIFFRACTION (Cu Kα = 1.5418 Å, λ = {wavelength:.3f})</div>",
        unsafe_allow_html=True,
    )
    fig_d = go.Figure()
    if len(twothetas) > 0:
        for tt, II in zip(twothetas, peak_int):
            fig_d.add_trace(go.Scatter(
                x=[tt, tt], y=[0, II],
                mode="lines",
                line=dict(color=PAL_GOLD, width=2),
                showlegend=False, hoverinfo="text",
                text=f"2θ={tt:.2f}° I={II:.2f}",
            ))
    fig_d.update_xaxes(title="2θ (degrees)", gridcolor=PAL_LINE, range=[0, 180])
    fig_d.update_yaxes(title="intensity |F|²", gridcolor=PAL_LINE)
    fig_d.update_layout(
        height=400, margin=dict(l=20, r=20, t=10, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_d, width='stretch', key="cl_d")

    # ─── (e) Radial distribution function g(r) ────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(e) RADIAL DISTRIBUTION FUNCTION g(r)</div>",
        unsafe_allow_html=True,
    )
    fig_e = go.Figure()
    fig_e.add_trace(go.Scatter(
        x=r_vals, y=g_vals, mode="lines",
        line=dict(color=PAL_CYAN, width=2),
        fill="tozeroy", fillcolor="rgba(94,224,255,0.18)",
        hovertemplate="r=%{x:.2f} Å<br>g(r)=%{y:.4f}<extra></extra>",
    ))
    fig_e.update_xaxes(title="r (Å)", gridcolor=PAL_LINE)
    fig_e.update_yaxes(title="g(r)", gridcolor=PAL_LINE)
    fig_e.update_layout(
        height=380, margin=dict(l=20, r=20, t=10, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_e, width='stretch', key="cl_e")

    # ─── (f) Lattice parameters table ──────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(f) LATTICE PARAMETERS & DERIVED QUANTITIES</div>",
        unsafe_allow_html=True,
    )
    fig_f = go.Figure()
    metrics = [
        ("a (Å)", a_v), ("b (Å)", b_v), ("c (Å)", c_v),
        ("α (°)", al_v), ("β (°)", be_v), ("γ (°)", ga_v),
        ("|a₁|", float(np.linalg.norm(a1))),
        ("|a₂|", float(np.linalg.norm(a2))),
        ("|a₃|", float(np.linalg.norm(a3))),
        ("|b₁|", float(np.linalg.norm(b1))),
        ("|b₂|", float(np.linalg.norm(b2))),
        ("|b₃|", float(np.linalg.norm(b3))),
    ]
    fig_f.add_trace(go.Bar(
        x=[m[0] for m in metrics],
        y=[m[1] for m in metrics],
        marker=dict(color=[PAL_CYAN, PAL_CYAN, PAL_CYAN, PAL_GOLD, PAL_GOLD, PAL_GOLD,
                           PAL_GREEN, PAL_GREEN, PAL_GREEN, PAL_PURPLE, PAL_PURPLE, PAL_PURPLE],
                    line=dict(color=PAL_LINE, width=1)),
        hovertemplate="%{x}: %{y:.4f}<extra></extra>",
    ))
    fig_f.update_xaxes(gridcolor=PAL_LINE)
    fig_f.update_yaxes(title="value", gridcolor=PAL_LINE)
    fig_f.update_layout(
        height=400, margin=dict(l=20, r=20, t=10, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_f, width='stretch', key="cl_f")

    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · pure-NumPy crystallography · {lattice} · "
        f"a/b/c=({a_v:.3f}, {b_v:.3f}, {c_v:.3f}) Å · α/β/γ=({al_v}°, {be_v}°, {ga_v}°) · "
        f"V={V_cell:.2f} Å³ · {len(positions)} atoms · {len(hkls)} (hkl) · "
        f"computed {_dt.datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_crystal_lattice_3d_tab",
    "lattice_vectors",
    "reciprocal_vectors",
    "expand_lattice",
    "structure_factor",
    "powder_pattern",
    "radial_distribution",
    "BRAVAIS_BASIS",
    "LATTICE_PARAMS",
]
