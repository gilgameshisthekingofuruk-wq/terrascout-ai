"""
Crystallography & Condensed-Matter Laboratory — 13th flagship math lab (Pi).

Eight research-grade algorithms spanning solid-state physics, X-ray
crystallography, electronic structure, and statistical mechanics.

  1.  BRAVAIS LATTICES (3D)
        Direct lattice  R = n_1 a_1 + n_2 a_2 + n_3 a_3
      14 Bravais lattices in 3D; render lattice points + unit cell for
      SC, BCC, FCC, HCP variants in coordinated 3D scenes.

  2.  X-RAY DIFFRACTION  (Bragg + structure factor)
        n lambda = 2 d sin(theta)        (Bragg's law)
        F_hkl = sum_j f_j exp(2 pi i (h x_j + k y_j + l z_j))
      Compute Miller indices, d-spacings, structure factors, and
      simulate powder diffraction pattern.

  3.  TIGHT-BINDING BAND STRUCTURE (1D)
        E(k) = epsilon_0 - 2 t cos(k a)
      1D chain with on-site energy + hopping; render dispersion.
      Generalise to 2-band model (graphene-like) for valence/conduction.

  4.  TIGHT-BINDING (2D square lattice)
        E(k) = -2 t (cos(k_x a) + cos(k_y a))
      Render 3D dispersion surface E(k_x, k_y) over Brillouin zone.

  5.  BRILLOUIN ZONE POLYHEDRON
      Wigner-Seitz cell of reciprocal lattice; for FCC, the BZ is the
      truncated octahedron; for SC, it is a cube. Render 3D polyhedron.

  6.  FERMI SURFACE
        E(k) = E_F  level set of band dispersion
      Visualise Fermi-surface intersection with BZ; show occupied vs
      empty states for half-filled tight-binding band.

  7.  ISING 2D MONTE CARLO  (Onsager phase transition)
        H = -J sum_{<ij>} s_i s_j
      Metropolis sampling on N x N spin lattice; track magnetisation,
      energy, susceptibility across critical T_c = 2J / log(1+sqrt 2).

  8.  PHONON DOS  (1D Born-von Karman + 2D square)
        omega(k) = 2 sqrt(K/M) |sin(k a / 2)|        (1D acoustic)
      Compute phonon dispersion + density of states by histogram.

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

T_C_ONSAGER = 2.0 / math.log(1.0 + math.sqrt(2.0))  # ~2.269 J/k_B


# =============================================================================
# 1.  BRAVAIS LATTICES
# =============================================================================
def bravais_lattice(kind: str = "FCC", n_cells: int = 2,
                    a: float = 1.0) -> Dict[str, np.ndarray]:
    """
    Generate lattice points for cubic Bravais lattices.
    Returns positions + primitive cell vertices/edges.
    """
    bases = {
        "SC":  [(0.0, 0.0, 0.0)],
        "BCC": [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)],
        "FCC": [(0.0, 0.0, 0.0), (0.5, 0.5, 0.0),
                (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)],
        "DIAMOND": [(0.0, 0.0, 0.0), (0.25, 0.25, 0.25),
                    (0.5, 0.5, 0.0), (0.75, 0.75, 0.25),
                    (0.5, 0.0, 0.5), (0.75, 0.25, 0.75),
                    (0.0, 0.5, 0.5), (0.25, 0.75, 0.75)],
    }
    basis = bases.get(kind, bases["SC"])
    pts = []
    for ix in range(-n_cells, n_cells + 1):
        for iy in range(-n_cells, n_cells + 1):
            for iz in range(-n_cells, n_cells + 1):
                for bx, by, bz in basis:
                    pts.append([(ix + bx) * a, (iy + by) * a, (iz + bz) * a])
    pts = np.array(pts)
    # Conventional cube vertices (single unit cell)
    cube_v = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                       [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
                      dtype=float) * a
    cube_e = [(0, 1), (1, 2), (2, 3), (3, 0),
              (4, 5), (5, 6), (6, 7), (7, 4),
              (0, 4), (1, 5), (2, 6), (3, 7)]
    return {"points": pts, "cube_v": cube_v, "cube_e": cube_e,
            "kind": kind, "a": a, "n_basis": len(basis)}


# =============================================================================
# 2.  X-RAY DIFFRACTION  (powder Bragg)
# =============================================================================
def powder_diffraction(kind: str = "FCC", a_angstrom: float = 4.05,
                       wavelength_A: float = 1.5418,
                       hkl_max: int = 4) -> Dict[str, np.ndarray]:
    """
    Compute Bragg 2-theta peaks for a given cubic structure with selection rules.

    SC:  all (h,k,l) allowed
    BCC: h+k+l even
    FCC: h,k,l all even or all odd
    Diamond: FCC rule + h+k+l != 4n+2
    """
    hs, ks, ls = np.meshgrid(
        np.arange(0, hkl_max + 1),
        np.arange(0, hkl_max + 1),
        np.arange(0, hkl_max + 1),
        indexing="ij",
    )
    h = hs.ravel(); k = ks.ravel(); l = ls.ravel()
    mask = (h + k + l) > 0  # Skip (0,0,0)
    h, k, l = h[mask], k[mask], l[mask]
    # Selection rules
    if kind == "BCC":
        sel = (h + k + l) % 2 == 0
    elif kind == "FCC":
        sel = ((h % 2 == 0) & (k % 2 == 0) & (l % 2 == 0)) | \
              ((h % 2 == 1) & (k % 2 == 1) & (l % 2 == 1))
    elif kind == "DIAMOND":
        fcc_sel = ((h % 2 == 0) & (k % 2 == 0) & (l % 2 == 0)) | \
                  ((h % 2 == 1) & (k % 2 == 1) & (l % 2 == 1))
        sel = fcc_sel & ((h + k + l) % 4 != 2)
    else:  # SC
        sel = np.ones_like(h, dtype=bool)
    h, k, l = h[sel], k[sel], l[sel]
    s2 = (h * h + k * k + l * l).astype(float)
    d = a_angstrom / np.sqrt(s2)              # d-spacing
    sin_theta = wavelength_A / (2.0 * d)
    valid = sin_theta < 1.0
    h = h[valid]; k = k[valid]; l = l[valid]; d = d[valid]; sin_theta = sin_theta[valid]
    two_theta = 2.0 * np.degrees(np.arcsin(sin_theta))
    multiplicity = np.array([_hkl_multiplicity(int(hh), int(kk), int(ll))
                             for hh, kk, ll in zip(h, k, l)])
    # Lorentz-polarisation factor (approx)
    th = np.radians(two_theta * 0.5)
    LP = (1.0 + np.cos(2 * th) ** 2) / (np.sin(th) ** 2 * np.cos(th) + 1e-9)
    intensity = multiplicity * LP / np.maximum(s2[valid], 1.0)
    intensity = intensity / intensity.max()
    # Sort by 2-theta
    idx = np.argsort(two_theta)
    return {"two_theta": two_theta[idx], "d": d[idx],
            "intensity": intensity[idx],
            "h": h[idx], "k": k[idx], "l": l[idx],
            "multiplicity": multiplicity[idx],
            "kind": kind, "wavelength": wavelength_A}


def _hkl_multiplicity(h: int, k: int, l: int) -> int:
    """Cubic multiplicity from (h,k,l) symmetry."""
    s = sorted([abs(h), abs(k), abs(l)], reverse=True)
    if s[0] == 0: return 0
    if s == [s[0], 0, 0]: return 6
    if s == [s[0], s[0], 0]: return 12
    if s == [s[0], s[0], s[0]]: return 8
    if s[1] == 0: return 6
    if s[1] == s[2]: return 24
    if s[0] == s[1]: return 24
    return 48


# =============================================================================
# 3.  TIGHT-BINDING 1D
# =============================================================================
def tight_binding_1d(t: float = 1.0, eps0: float = 0.0,
                     n_k: int = 200, t2: float = 0.3) -> Dict[str, np.ndarray]:
    """
    1D chain: E(k) = eps0 - 2 t cos(k a)
    Plus 2-band SSH-like model: E_+/-(k) = eps0 +/- |t + t2 e^(i k a)|
    """
    a = 1.0
    k = np.linspace(-np.pi / a, np.pi / a, n_k)
    E_simple = eps0 - 2 * t * np.cos(k * a)
    h12 = t + t2 * np.exp(1j * k * a)
    E_plus = eps0 + np.abs(h12)
    E_minus = eps0 - np.abs(h12)
    return {"k": k, "E_simple": E_simple, "E_plus": E_plus, "E_minus": E_minus,
            "t": t, "t2": t2}


# =============================================================================
# 4.  TIGHT-BINDING 2D
# =============================================================================
def tight_binding_2d(t: float = 1.0, n_k: int = 80,
                     mu: float = 0.0) -> Dict[str, Any]:
    """
    2D square lattice: E(k) = -2 t (cos(k_x a) + cos(k_y a))
    Returns dispersion surface + Fermi-energy level set.
    """
    a = 1.0
    k = np.linspace(-np.pi / a, np.pi / a, n_k)
    KX, KY = np.meshgrid(k, k, indexing="xy")
    E = -2 * t * (np.cos(KX * a) + np.cos(KY * a))
    # Half filling: E_F = mu = 0
    fermi_mask = np.abs(E - mu) < 0.2
    return {"KX": KX, "KY": KY, "E": E, "fermi_mask": fermi_mask, "mu": mu, "t": t}


# =============================================================================
# 5.  BRILLOUIN ZONE POLYHEDRA
# =============================================================================
def brillouin_zone(kind: str = "FCC") -> Dict[str, Any]:
    """
    Wigner-Seitz BZ polyhedron vertices/edges for cubic lattices.
    SC: cube +/- pi/a; BCC: rhombic dodecahedron; FCC: truncated octahedron.
    Returns mesh trace data (i, j, k indices for triangles).
    """
    if kind == "SC":
        verts = np.array([
            [+1, +1, +1], [+1, +1, -1], [+1, -1, +1], [+1, -1, -1],
            [-1, +1, +1], [-1, +1, -1], [-1, -1, +1], [-1, -1, -1],
        ], dtype=float) * np.pi
        faces = [
            (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5),
            (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),
            (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
        ]
    elif kind == "BCC":
        # Rhombic dodecahedron: 14 vertices
        verts = []
        for s1 in [-1, 1]:
            for s2 in [-1, 1]:
                for s3 in [-1, 1]:
                    verts.append([s1, s2, s3])
        verts.extend([[2, 0, 0], [-2, 0, 0], [0, 2, 0],
                      [0, -2, 0], [0, 0, 2], [0, 0, -2]])
        verts = np.array(verts, dtype=float) * np.pi / 2
        faces = []  # build triangulation via convex hull-like enumeration
        # Approximate: use triangle fans from face centers
        # Hardcoded faces for rhombic dodecahedron (12 rhombi -> 24 triangles)
        rhombi = [
            (8, 0, 10, 4), (8, 4, 11, 2), (8, 2, 12, 0), (8, 1, 11, 5),
            (10, 0, 13, 3), (10, 4, 14, 6), (10, 6, 13, 2),
            (11, 4, 14, 7), (11, 5, 15, 1),
            (12, 0, 13, 1), (12, 1, 11, 5),
            (9, 5, 15, 7), (9, 7, 14, 6), (9, 6, 13, 3), (9, 3, 12, 1),
        ]
        seen = set()
        for r in rhombi:
            faces.append((r[0], r[1], r[2]))
            faces.append((r[0], r[2], r[3]))
    else:  # FCC -> truncated octahedron
        # 24 vertices: permutations of (0, +/-1, +/-2)
        verts_set = set()
        for a_, b_, c_ in [(0, 1, 2), (0, 1, -2), (0, -1, 2), (0, -1, -2),
                           (0, 2, 1), (0, 2, -1), (0, -2, 1), (0, -2, -1),
                           (1, 0, 2), (1, 0, -2), (-1, 0, 2), (-1, 0, -2),
                           (2, 0, 1), (2, 0, -1), (-2, 0, 1), (-2, 0, -1),
                           (1, 2, 0), (1, -2, 0), (-1, 2, 0), (-1, -2, 0),
                           (2, 1, 0), (2, -1, 0), (-2, 1, 0), (-2, -1, 0)]:
            verts_set.add((a_, b_, c_))
        verts = np.array(sorted(verts_set), dtype=float) * np.pi
        # Generate triangles via convex hull (no scipy) -> use fan from centroid
        center = np.zeros(3)
        # Project to sphere & build by neighbors-on-hull approximation
        # Quick triangulation: connect each pair of close vertices to centroid
        faces = []
        n = len(verts)
        for i in range(n):
            d = np.linalg.norm(verts - verts[i], axis=1)
            order = np.argsort(d)
            close = order[1:5]
            for a, b in [(close[0], close[1]), (close[1], close[2]),
                         (close[2], close[3])]:
                faces.append((i, int(a), int(b)))
    return {"verts": verts, "faces": faces, "kind": kind}


# =============================================================================
# 6.  FERMI SURFACE  (3D contour from cubic-lattice tight binding)
# =============================================================================
def fermi_surface_3d(t: float = 1.0, mu: float = -2.0, n: int = 30) -> Dict[str, Any]:
    """
    3D simple-cubic tight binding E(k) = -2t (cos kx + cos ky + cos kz).
    Sample k-volume + return points near E=mu (Fermi-surface samples).
    """
    a = 1.0
    k = np.linspace(-np.pi / a, np.pi / a, n)
    KX, KY, KZ = np.meshgrid(k, k, k, indexing="ij")
    E = -2 * t * (np.cos(KX) + np.cos(KY) + np.cos(KZ))
    mask = np.abs(E - mu) < 0.4
    fermi_pts = np.column_stack([KX[mask], KY[mask], KZ[mask]])
    fermi_E = E[mask]
    # Subsample for performance
    if len(fermi_pts) > 4000:
        idx = np.random.default_rng(0).choice(len(fermi_pts), 4000, replace=False)
        fermi_pts = fermi_pts[idx]; fermi_E = fermi_E[idx]
    return {"fermi_pts": fermi_pts, "fermi_E": fermi_E, "t": t, "mu": mu}


# =============================================================================
# 7.  ISING 2D MONTE CARLO
# =============================================================================
def ising_metropolis(N: int = 32, J: float = 1.0, T: float = 2.5,
                     n_sweeps: int = 200, seed: int = 0) -> Dict[str, Any]:
    """
    2D Ising model on N x N square lattice with periodic BCs.
    Metropolis sampling; track <m>, <E>, susceptibility chi = N(<m^2>-<m>^2)/T.
    """
    rng = np.random.default_rng(seed)
    s = 2 * (rng.uniform(size=(N, N)) > 0.5).astype(int) - 1
    beta = 1.0 / max(T, 1e-3)
    M_t = []; E_t = []
    for sweep in range(n_sweeps):
        for _ in range(N * N):
            i = rng.integers(N); j = rng.integers(N)
            neigh = (s[(i + 1) % N, j] + s[(i - 1) % N, j]
                     + s[i, (j + 1) % N] + s[i, (j - 1) % N])
            dE = 2.0 * J * s[i, j] * neigh
            if dE <= 0 or rng.uniform() < math.exp(-beta * dE):
                s[i, j] = -s[i, j]
        # Energy
        E = 0.0
        for ii in range(N):
            for jj in range(N):
                E += -J * s[ii, jj] * (s[(ii + 1) % N, jj] + s[ii, (jj + 1) % N])
        M_t.append(float(np.mean(s)))
        E_t.append(E / (N * N))
    M_t = np.array(M_t); E_t = np.array(E_t)
    # Equilibration cut
    eq = n_sweeps // 4
    M_eq = M_t[eq:]; E_eq = E_t[eq:]
    chi = (np.mean(M_eq ** 2) - np.mean(M_eq) ** 2) * (N * N) / T
    Cv = (np.mean(E_eq ** 2) - np.mean(E_eq) ** 2) * (N * N) / (T * T)
    return {"s": s, "M_t": M_t, "E_t": E_t, "M_avg": float(np.mean(np.abs(M_eq))),
            "chi": float(chi), "Cv": float(Cv), "T": T, "N": N, "T_c": T_C_ONSAGER}


# =============================================================================
# 8.  PHONON DOS
# =============================================================================
def phonon_dos_2d(K: float = 1.0, M: float = 1.0,
                  n_k: int = 60, n_bins: int = 50) -> Dict[str, np.ndarray]:
    """
    Phonon dispersion on a 2D square lattice (acoustic branch).
    omega(k) = 2 sqrt(K/M) sqrt(sin^2(kx/2) + sin^2(ky/2))
    + 1D dispersion line for comparison.
    """
    a = 1.0
    omega0 = 2 * math.sqrt(K / M)
    k = np.linspace(-np.pi / a, np.pi / a, n_k)
    KX, KY = np.meshgrid(k, k, indexing="xy")
    omega = omega0 * np.sqrt(np.sin(KX * a / 2) ** 2 + np.sin(KY * a / 2) ** 2)
    # DOS by histogram (bin edges)
    hist, edges = np.histogram(omega.ravel(), bins=n_bins,
                                range=(0.0, omega0 * math.sqrt(2.0) * 1.05))
    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    # 1D dispersion
    omega_1d = omega0 * np.abs(np.sin(k * a / 2))
    return {"k": k, "KX": KX, "KY": KY, "omega": omega,
            "omega_1d": omega_1d, "dos": hist.astype(float),
            "dos_x": bin_centers, "omega0": omega0}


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
def render_crystallography_band_lab_tab() -> None:
    st.markdown(
        f"<div style='padding:10px 14px;border:1px solid rgba(94,224,255,0.25);"
        f"border-radius:6px;background:rgba(13,17,24,0.6);font-family:{PAL_MONO};"
        f"color:{PAL_TEXT};font-size:12px;margin-bottom:12px;'>"
        f"<b style='color:{PAL_CYAN};'>Pi Crystallography & Condensed-Matter Lab</b>  "
        f"<span style='color:{PAL_TEXT_MID};'>"
        f"Bravais lattices - X-ray Bragg - tight-binding 1D/2D - "
        f"Brillouin zone - Fermi surface - Ising 2D MC - phonon DOS"
        f"</span></div>",
        unsafe_allow_html=True,
    )
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        lattice_kind = st.select_slider("Bravais lattice",
                                         options=["SC", "BCC", "FCC", "DIAMOND"],
                                         value="FCC", key="cryl_lat")
        bz_kind = st.select_slider("Brillouin zone",
                                    options=["SC", "BCC", "FCC"],
                                    value="FCC", key="cryl_bz")
    with c2:
        ising_T = st.select_slider("Ising temperature T",
                                   options=[1.5, 2.0, 2.27, 2.5, 3.0, 4.0],
                                   value=2.27, key="cryl_T")
        t_hop = st.select_slider("Hopping integral t",
                                 options=[0.5, 1.0, 1.5, 2.0],
                                 value=1.0, key="cryl_t")
    with c3:
        wavelength = st.select_slider("X-ray wavelength (A)",
                                      options=[0.5, 1.0, 1.5418, 2.0, 2.5],
                                      value=1.5418, key="cryl_lam")
        mu_fermi = st.select_slider("Fermi mu (3D TB)",
                                    options=[-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0],
                                    value=-2.0, key="cryl_mu")

    if not st.button("Run condensed-matter analysis", key="cryl_run", type="primary"):
        st.info("Pick parameters, then click **Run condensed-matter analysis**.")
        return

    with st.spinner(f"Bravais lattice ({lattice_kind})..."):
        lat = bravais_lattice(kind=str(lattice_kind), n_cells=2)
    with st.spinner(f"X-ray powder diffraction ({lattice_kind})..."):
        xrd = powder_diffraction(kind=str(lattice_kind), wavelength_A=float(wavelength))
    with st.spinner("Tight-binding 1D..."):
        tb1 = tight_binding_1d(t=float(t_hop))
    with st.spinner("Tight-binding 2D..."):
        tb2 = tight_binding_2d(t=float(t_hop))
    with st.spinner(f"Brillouin zone ({bz_kind})..."):
        bz = brillouin_zone(kind=str(bz_kind))
    with st.spinner(f"Fermi surface (mu={mu_fermi})..."):
        fs = fermi_surface_3d(t=float(t_hop), mu=float(mu_fermi))
    with st.spinner(f"Ising MC (T={ising_T}, T_c={T_C_ONSAGER:.3f})..."):
        ising = ising_metropolis(N=24, T=float(ising_T), n_sweeps=120)
    with st.spinner("Phonon dispersion + DOS..."):
        ph = phonon_dos_2d()

    # KPI strip
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(f"{lattice_kind} atoms/cell", f"{lat['n_basis']}")
    k2.metric("XRD peaks", f"{len(xrd['two_theta'])}",
              delta=f"first 2θ={xrd['two_theta'][0]:.2f}°" if len(xrd['two_theta']) > 0 else "")
    k3.metric("TB band width", f"{4*t_hop:.2f}",
              delta=f"4t (2D)")
    k4.metric("BZ vertices", f"{len(bz['verts'])}")
    k5.metric("Fermi surf pts", f"{len(fs['fermi_pts'])}")
    k6.metric(f"|m| (T={ising_T})", f"{ising['M_avg']:.3f}",
              delta=f"chi={ising['chi']:.2f}")

    # (a) Bravais lattice 3D
    _section("(a)", f"Bravais lattice ({lattice_kind}) - {lat['n_basis']} atoms per conventional cell", PAL_CYAN)
    fig_a = go.Figure()
    fig_a.add_trace(go.Scatter3d(
        x=lat["points"][:, 0], y=lat["points"][:, 1], z=lat["points"][:, 2],
        mode="markers",
        marker=dict(color=lat["points"][:, 2], size=4,
                    colorscale="Plasma",
                    line=dict(width=0.3, color="white")),
        showlegend=False,
    ))
    # Conventional cell
    for i, j in lat["cube_e"]:
        fig_a.add_trace(go.Scatter3d(
            x=[lat["cube_v"][i, 0], lat["cube_v"][j, 0]],
            y=[lat["cube_v"][i, 1], lat["cube_v"][j, 1]],
            z=[lat["cube_v"][i, 2], lat["cube_v"][j, 2]],
            mode="lines", line=dict(color=PAL_GOLD, width=4),
            showlegend=False, hoverinfo="skip",
        ))
    fig_a.update_layout(**_layout(
        f"{lattice_kind} lattice points - conventional cell highlighted (gold)",
        height=520))
    fig_a.update_layout(scene=dict(
        xaxis=dict(title="x/a", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        yaxis=dict(title="y/a", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        zaxis=dict(title="z/a", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        bgcolor=PAL_PANEL,
        camera=dict(eye=dict(x=1.6, y=1.6, z=1.0)),
    ))
    st.plotly_chart(fig_a, width='stretch', key="cryl_a")

    # (b) Powder diffraction
    _section("(b)", f"X-ray powder diffraction ({lattice_kind}, λ={wavelength} Å)", PAL_GOLD)
    fig_b = go.Figure()
    for tt, I, h, k_, l_ in zip(xrd["two_theta"], xrd["intensity"],
                                 xrd["h"], xrd["k"], xrd["l"]):
        fig_b.add_trace(go.Scatter(
            x=[float(tt), float(tt)], y=[0.0, float(I)],
            mode="lines",
            line=dict(color=PAL_GOLD, width=2),
            showlegend=False, hoverinfo="text",
            hovertext=f"({int(h)},{int(k_)},{int(l_)}) 2θ={float(tt):.2f}°",
        ))
        if I > 0.3:
            fig_b.add_annotation(
                x=float(tt), y=float(I) + 0.05,
                text=f"({int(h)}{int(k_)}{int(l_)})",
                showarrow=False, font=dict(color=PAL_TEXT_MID, family=PAL_MONO, size=9),
            )
    fig_b.update_xaxes(title_text="2θ (degrees)", gridcolor=PAL_LINE, range=[0, 180])
    fig_b.update_yaxes(title_text="normalised intensity", gridcolor=PAL_LINE, range=[0, 1.2])
    fig_b.update_layout(**_layout(
        f"Bragg: nλ = 2d sin θ    selection rules for {lattice_kind}",
        height=440))
    st.plotly_chart(fig_b, width='stretch', key="cryl_b")

    # (c) Tight-binding 1D
    _section("(c)", "Tight-binding 1D dispersion (single + 2-band SSH-like)", PAL_GREEN)
    fig_c = make_subplots(rows=1, cols=2,
        subplot_titles=("simple chain  E(k) = -2t cos(ka)",
                        f"2-band SSH (t={t_hop}, t'={tb1['t2']})"))
    fig_c.add_trace(go.Scatter(x=tb1["k"], y=tb1["E_simple"], mode="lines",
        line=dict(color=PAL_CYAN, width=2), showlegend=False), row=1, col=1)
    fig_c.add_hline(y=0.0, line_dash="dot", line_color=PAL_GOLD, row=1, col=1,
                    annotation_text="E_F", annotation_font=dict(color=PAL_GOLD, family=PAL_MONO, size=10))
    fig_c.update_xaxes(title_text="k", row=1, col=1, gridcolor=PAL_LINE)
    fig_c.update_yaxes(title_text="E", row=1, col=1, gridcolor=PAL_LINE)
    fig_c.add_trace(go.Scatter(x=tb1["k"], y=tb1["E_plus"], mode="lines",
        line=dict(color=PAL_RED, width=2), name="conduction"), row=1, col=2)
    fig_c.add_trace(go.Scatter(x=tb1["k"], y=tb1["E_minus"], mode="lines",
        line=dict(color=PAL_BLUE, width=2), name="valence"), row=1, col=2)
    fig_c.update_xaxes(title_text="k", row=1, col=2, gridcolor=PAL_LINE)
    fig_c.update_yaxes(title_text="E_+/-", row=1, col=2, gridcolor=PAL_LINE)
    fig_c.update_layout(**_layout(
        "first Brillouin zone k in [-π/a, +π/a]",
        height=420))
    st.plotly_chart(fig_c, width='stretch', key="cryl_c")

    # (d) Tight-binding 2D dispersion 3D
    _section("(d)", "Tight-binding 2D dispersion E(k_x, k_y) = -2t (cos k_x + cos k_y)", PAL_PURPLE)
    fig_d = go.Figure(data=[go.Surface(
        x=tb2["KX"], y=tb2["KY"], z=tb2["E"],
        colorscale="Plasma", colorbar=dict(title="E"),
    )])
    fig_d.update_layout(**_layout(
        f"square lattice band - max width 8t = {8*t_hop:.1f}",
        height=520))
    fig_d.update_layout(scene=dict(
        xaxis=dict(title="k_x", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        yaxis=dict(title="k_y", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        zaxis=dict(title="E(k)", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        bgcolor=PAL_PANEL,
        camera=dict(eye=dict(x=1.5, y=-1.5, z=1.0)),
    ))
    st.plotly_chart(fig_d, width='stretch', key="cryl_d")

    # (e) Brillouin zone polyhedron
    _section("(e)", f"Brillouin zone Wigner-Seitz cell ({bz_kind})", PAL_BLUE)
    fig_e = go.Figure()
    if bz["faces"]:
        i = [f[0] for f in bz["faces"]]
        j = [f[1] for f in bz["faces"]]
        k = [f[2] for f in bz["faces"]]
        fig_e.add_trace(go.Mesh3d(
            x=bz["verts"][:, 0], y=bz["verts"][:, 1], z=bz["verts"][:, 2],
            i=i, j=j, k=k,
            color=PAL_CYAN, opacity=0.4,
            flatshading=True,
        ))
    # Vertices
    fig_e.add_trace(go.Scatter3d(
        x=bz["verts"][:, 0], y=bz["verts"][:, 1], z=bz["verts"][:, 2],
        mode="markers",
        marker=dict(color=PAL_GOLD, size=6,
                    line=dict(width=0.5, color="white")),
        showlegend=False,
    ))
    fig_e.update_layout(**_layout(
        f"reciprocal-lattice Wigner-Seitz cell - {len(bz['verts'])} vertices",
        height=520))
    fig_e.update_layout(scene=dict(
        xaxis=dict(title="k_x", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        yaxis=dict(title="k_y", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        zaxis=dict(title="k_z", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        bgcolor=PAL_PANEL,
        camera=dict(eye=dict(x=1.6, y=1.6, z=1.2)),
    ))
    st.plotly_chart(fig_e, width='stretch', key="cryl_e")

    # (f) Fermi surface 3D
    _section("(f)", f"Fermi surface E(k) = mu = {mu_fermi} (3D simple cubic TB)", PAL_RED)
    fig_f = go.Figure()
    fig_f.add_trace(go.Scatter3d(
        x=fs["fermi_pts"][:, 0], y=fs["fermi_pts"][:, 1], z=fs["fermi_pts"][:, 2],
        mode="markers",
        marker=dict(color=fs["fermi_E"], size=3, colorscale="Turbo",
                    colorbar=dict(title="E - mu"),
                    opacity=0.7),
        showlegend=False,
    ))
    fig_f.update_layout(**_layout(
        f"3D simple-cubic TB  E(k) = -2t (cos kx + cos ky + cos kz)    "
        f"{len(fs['fermi_pts'])} surface samples",
        height=520))
    fig_f.update_layout(scene=dict(
        xaxis=dict(title="k_x", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        yaxis=dict(title="k_y", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        zaxis=dict(title="k_z", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        bgcolor=PAL_PANEL,
        camera=dict(eye=dict(x=1.6, y=1.6, z=1.2)),
    ))
    st.plotly_chart(fig_f, width='stretch', key="cryl_f")

    # (g) Ising 2D MC
    _section("(g)", f"Ising 2D Monte Carlo (T={ising_T}, T_c={T_C_ONSAGER:.3f})", PAL_GOLD)
    fig_g = make_subplots(rows=1, cols=3, column_widths=[0.32, 0.34, 0.34],
        subplot_titles=(f"final spin configuration N={ising['N']}",
                        "magnetisation m(t)",
                        "energy E(t)"))
    fig_g.add_trace(go.Heatmap(
        z=ising["s"], colorscale=[[0, PAL_BLUE], [1, PAL_RED]],
        showscale=False, zmin=-1, zmax=1,
    ), row=1, col=1)
    fig_g.update_xaxes(visible=False, row=1, col=1)
    fig_g.update_yaxes(visible=False, row=1, col=1, scaleanchor="x", scaleratio=1)
    fig_g.add_trace(go.Scatter(
        x=np.arange(len(ising["M_t"])), y=ising["M_t"], mode="lines",
        line=dict(color=PAL_PURPLE, width=1.5), showlegend=False,
    ), row=1, col=2)
    fig_g.update_xaxes(title_text="MC sweep", row=1, col=2, gridcolor=PAL_LINE)
    fig_g.update_yaxes(title_text="m = <s>", row=1, col=2, gridcolor=PAL_LINE,
                       range=[-1.1, 1.1])
    fig_g.add_trace(go.Scatter(
        x=np.arange(len(ising["E_t"])), y=ising["E_t"], mode="lines",
        line=dict(color=PAL_GOLD, width=1.5), showlegend=False,
    ), row=1, col=3)
    fig_g.update_xaxes(title_text="MC sweep", row=1, col=3, gridcolor=PAL_LINE)
    fig_g.update_yaxes(title_text="E / N^2", row=1, col=3, gridcolor=PAL_LINE)
    fig_g.update_layout(**_layout(
        f"H = -J Σ s_i s_j   |m|={ising['M_avg']:.3f}   χ={ising['chi']:.3f}   "
        f"C_v={ising['Cv']:.3f}",
        height=440))
    st.plotly_chart(fig_g, width='stretch', key="cryl_g")

    # (h) Phonon DOS
    _section("(h)", "Phonon dispersion ω(k) + density of states", PAL_GREEN)
    fig_h = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4],
        specs=[[{"type": "surface"}, {"type": "xy"}]],
        subplot_titles=("3D dispersion ω(k_x, k_y)", "DOS g(ω)"))
    fig_h.add_trace(go.Surface(
        x=ph["KX"], y=ph["KY"], z=ph["omega"],
        colorscale="Viridis", showscale=False,
    ), row=1, col=1)
    fig_h.update_scenes(dict(
        xaxis=dict(title="k_x", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        yaxis=dict(title="k_y", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        zaxis=dict(title="ω", backgroundcolor=PAL_PANEL, gridcolor=PAL_LINE),
        bgcolor=PAL_PANEL,
    ), row=1, col=1)
    fig_h.add_trace(go.Bar(
        x=ph["dos_x"], y=ph["dos"],
        marker=dict(color=PAL_GREEN), showlegend=False,
    ), row=1, col=2)
    fig_h.update_xaxes(title_text="ω", row=1, col=2, gridcolor=PAL_LINE)
    fig_h.update_yaxes(title_text="g(ω)", row=1, col=2, gridcolor=PAL_LINE)
    fig_h.update_layout(**_layout(
        f"ω(k) = ω_0 sqrt(sin²(k_x/2) + sin²(k_y/2))   ω_0 = 2 sqrt(K/M) = {ph['omega0']:.2f}",
        height=460))
    st.plotly_chart(fig_h, width='stretch', key="cryl_h")

    # Footer
    st.markdown(
        f"<div style='padding:6px 10px;border-top:1px solid rgba(255,255,255,0.05);"
        f"margin-top:14px;font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:10px;'>"
        f"Pi Crystallography & Condensed-Matter Lab - pure NumPy - "
        f"lattice={lattice_kind} - λ={wavelength}Å - t={t_hop} - T_Ising={ising_T} - "
        f"BZ={bz_kind} - μ_Fermi={mu_fermi} - "
        f"{_dt.datetime.now(_dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}"
        f"</div>",
        unsafe_allow_html=True,
    )
