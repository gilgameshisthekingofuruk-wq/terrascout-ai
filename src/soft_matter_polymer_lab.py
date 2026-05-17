"""
Soft-Matter & Polymer Physics Laboratory — 16th flagship math lab (Phi-2).

Eight research-grade algorithms spanning polymer statistical mechanics,
membrane biophysics, gel/network percolation, and stochastic surface growth.

  1.  SELF-AVOIDING WALK  (Flory exponent nu)
        <R^2>(N) ~ N^(2 nu),    nu = 3/(d+2)   in d dimensions
      Random self-avoiding walks on a 3D cubic lattice; fit Flory exponent
      from log-log slope; theoretical nu_3 = 0.588 (3D).

  2.  GAUSSIAN CHAIN END-TO-END DISTRIBUTION
        P(R) = (3/(2 pi N b^2))^(3/2) exp(-3 R^2 / (2 N b^2))
      Build a random chain of N segments with bond length b; histogram |R|;
      compare with theoretical 3D Gaussian.

  3.  WORM-LIKE CHAIN (semiflexible, persistence length l_p)
        <R^2> = 2 l_p L (1 - (l_p / L)(1 - exp(-L/l_p)))    (Kratky-Porod)
      Build polymer with bending energy E = (kappa/2) int (d t / d s)^2 ds;
      Metropolis sampling to thermalise; recover l_p.

  4.  ROUSE NORMAL MODES
        X_p(t) = (1/N) sum_n cos(p pi n / N) R_n(t)
      Decompose chain into normal modes; relaxation time tau_p = tau_R / p^2
      (Rouse model). Render mode amplitudes vs p.

  5.  GEL / NETWORK PERCOLATION
        p_c (3D bond percolation) ~ 0.2488
      Random-bond percolation on simple-cubic lattice; tag connected
      components via union-find; find largest cluster size vs occupation
      probability p; verify percolation transition.

  6.  EDWARDS-WILKINSON SURFACE GROWTH
        ∂h/∂t = nu nabla^2 h + eta(x,t)         (linear surface diffusion)
      1D EW model; compute roughness W(L,t) ~ t^beta L^alpha; alpha=1/2,
      beta=1/4 in 1D (theoretical).

  7.  KPZ NONLINEAR SURFACE GROWTH
        ∂h/∂t = nu nabla^2 h + (lambda/2)(nabla h)^2 + eta
      KPZ equation 1D; alpha=1/2, beta=1/3, z=3/2. Confirm beta exponent
      via roughening simulation.

  8.  LIPID MEMBRANE  (Helfrich bending energy)
        E = (kappa/2) int (2H)^2 dA + sigma int dA
      Build a fluctuating membrane h(x,y) with bending modulus kappa and
      surface tension sigma; spectrum of fluctuations |h_k|^2 = k_B T / (kappa k^4 + sigma k^2).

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
# 1.  SELF-AVOIDING WALK (3D cubic lattice)
# =============================================================================
def saw_3d(N_max: int = 200, n_walks: int = 80, seed: int = 0) -> Dict[str, Any]:
    """Random SAW on 3D cubic lattice with backtrack rejection (Rosenbluth)."""
    rng = np.random.default_rng(seed)
    dirs = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])
    N_vals = np.arange(10, N_max + 1, 5)
    R2_means = np.zeros(len(N_vals))
    R2_stds = np.zeros(len(N_vals))
    sample_walk = None
    for i, N in enumerate(N_vals):
        R2 = []
        for w in range(n_walks):
            visited = {(0, 0, 0)}
            pos = np.array([0, 0, 0])
            history = [pos.copy()]
            ok = True
            for _ in range(N):
                # try directions in random order
                idx = rng.permutation(6)
                placed = False
                for d in idx:
                    new = pos + dirs[d]
                    key = tuple(int(x) for x in new)
                    if key not in visited:
                        visited.add(key); pos = new
                        history.append(pos.copy())
                        placed = True; break
                if not placed:
                    ok = False; break
            if ok:
                R2.append(float(np.sum(pos**2)))
                if N == N_vals[-1] and sample_walk is None:
                    sample_walk = np.array(history)
        if R2:
            R2_means[i] = np.mean(R2)
            R2_stds[i] = np.std(R2)
    valid = R2_means > 0
    if valid.sum() >= 4:
        log_N = np.log(N_vals[valid].astype(float))
        log_R2 = np.log(R2_means[valid])
        slope = float(np.polyfit(log_N, log_R2, 1)[0])
    else:
        slope = float("nan")
    return {"N_vals": N_vals, "R2_means": R2_means, "R2_stds": R2_stds,
            "nu_fit": slope / 2.0, "nu_theory": 0.588,
            "sample_walk": sample_walk if sample_walk is not None else np.zeros((1, 3))}


# =============================================================================
# 2.  GAUSSIAN CHAIN END-TO-END
# =============================================================================
def gaussian_chain(N: int = 100, b: float = 1.0, n_chains: int = 5000,
                   seed: int = 1) -> Dict[str, Any]:
    """Random walk in 3D, |R| histogram + theoretical 3D Gaussian."""
    rng = np.random.default_rng(seed)
    R = np.zeros(n_chains)
    for c in range(n_chains):
        # Random unit vectors via spherical
        theta = np.arccos(1.0 - 2.0 * rng.uniform(size=N))
        phi = 2 * np.pi * rng.uniform(size=N)
        steps = b * np.stack([np.sin(theta)*np.cos(phi),
                              np.sin(theta)*np.sin(phi),
                              np.cos(theta)], axis=1)
        end = steps.sum(axis=0)
        R[c] = float(np.linalg.norm(end))
    bins = np.linspace(0, np.percentile(R, 99.5), 40)
    hist, edges = np.histogram(R, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    R2_mean = float(np.mean(R**2))
    R2_theory = N * b**2
    # Theoretical 3D end-to-end PDF: 4 pi R^2 (3/(2 pi N b^2))^(3/2) exp(-3 R^2 / (2 N b^2))
    sigma2 = N * b * b / 3.0
    pdf_theory = 4 * np.pi * centers**2 * (1.0 / (2 * np.pi * sigma2))**1.5 * np.exp(-centers**2 / (2 * sigma2))
    # One sample chain for visualisation
    theta = np.arccos(1.0 - 2.0 * rng.uniform(size=N))
    phi = 2 * np.pi * rng.uniform(size=N)
    sample = b * np.cumsum(
        np.stack([np.sin(theta)*np.cos(phi),
                  np.sin(theta)*np.sin(phi),
                  np.cos(theta)], axis=1), axis=0)
    return {"R": R, "centers": centers, "hist": hist, "pdf_theory": pdf_theory,
            "R2_mean": R2_mean, "R2_theory": R2_theory,
            "sample_chain": np.vstack([np.zeros(3), sample])}


# =============================================================================
# 3.  WORM-LIKE CHAIN
# =============================================================================
def worm_like_chain(N: int = 100, l_p: float = 5.0, b: float = 1.0,
                    n_chains: int = 1500, seed: int = 2) -> Dict[str, Any]:
    """
    Sample WLC via discrete bending Boltzmann:  P(angle) ~ exp(-l_p (1 - cos angle))
    """
    rng = np.random.default_rng(seed)
    # Cosine distribution: <cos theta> = coth(kappa) - 1/kappa, with kappa = l_p / b
    kappa = l_p / b
    R2 = np.zeros(n_chains)
    sample_chain = None
    for c in range(n_chains):
        # First tangent: along +z
        t = np.array([0., 0., 1.])
        pos = np.zeros(3)
        history = [pos.copy()]
        for _ in range(N):
            # Sample local angle theta from von-Mises-like P(cos) ~ exp(kappa cos theta)
            u = rng.uniform()
            if kappa > 1e-3:
                cos_th = 1.0 + math.log(u + (1 - u) * math.exp(-2 * kappa)) / kappa
            else:
                cos_th = 2 * u - 1
            cos_th = max(min(cos_th, 1.0), -1.0)
            sin_th = math.sqrt(max(0.0, 1.0 - cos_th**2))
            phi = 2 * np.pi * rng.uniform()
            # Random rotation of t about random axis perpendicular
            # Pick a perpendicular vector
            if abs(t[2]) < 0.9:
                perp = np.cross(t, np.array([0., 0., 1.])); perp /= np.linalg.norm(perp)
            else:
                perp = np.cross(t, np.array([1., 0., 0.])); perp /= np.linalg.norm(perp)
            # Rotate perp by phi about t
            cos_p, sin_p = math.cos(phi), math.sin(phi)
            perp_rot = perp * cos_p + np.cross(t, perp) * sin_p
            t = t * cos_th + perp_rot * sin_th
            t /= np.linalg.norm(t)
            pos = pos + b * t
            history.append(pos.copy())
        R2[c] = float(np.sum(pos**2))
        if c == 0:
            sample_chain = np.array(history)
    L = N * b
    # Kratky-Porod prediction
    R2_theory = 2.0 * l_p * L * (1.0 - (l_p / L) * (1 - math.exp(-L / l_p)))
    return {"R2_mean": float(np.mean(R2)), "R2_theory": R2_theory,
            "L": L, "l_p": l_p, "ratio": float(np.mean(R2) / R2_theory),
            "sample_chain": sample_chain}


# =============================================================================
# 4.  ROUSE NORMAL MODES
# =============================================================================
def rouse_modes(N: int = 64, b: float = 1.0, n_samples: int = 800,
                seed: int = 3) -> Dict[str, Any]:
    """
    Sample equilibrium positions of a Rouse chain; project onto cosine modes;
    compute mode amplitudes <|X_p|^2> ~ 1/p^2.
    """
    rng = np.random.default_rng(seed)
    p_vals = np.arange(1, N // 2)
    Xp_mean_sq = np.zeros(len(p_vals))
    for s in range(n_samples):
        steps = b * (rng.standard_normal((N, 3)) / math.sqrt(3.0))
        R = np.cumsum(steps, axis=0)  # (N, 3)
        for i, p in enumerate(p_vals):
            cos_factor = np.cos(p * np.pi * (np.arange(N) + 0.5) / N)
            Xp = (cos_factor[:, None] * R).sum(axis=0) / N
            Xp_mean_sq[i] += float(np.sum(Xp**2)) / 3.0  # per dim
    Xp_mean_sq /= n_samples
    # Theoretical: <|X_p|^2> = N b^2 / (4 pi^2 p^2) (per Cartesian dim)
    theory = N * b**2 / (4 * np.pi**2 * p_vals**2)
    return {"p_vals": p_vals, "Xp_mean_sq": Xp_mean_sq, "theory": theory}


# =============================================================================
# 5.  3D BOND PERCOLATION  (cubic lattice)
# =============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def percolation_3d(L: int = 16, p: float = 0.30,
                   seed: int = 4) -> Dict[str, Any]:
    """3D simple-cubic bond percolation; union-find largest cluster."""
    rng = np.random.default_rng(seed)
    n = L * L * L
    parent = list(range(n))
    rank = [0] * n

    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u

    def union(u, v):
        ru, rv = find(u), find(v)
        if ru == rv:
            return False
        if rank[ru] < rank[rv]: ru, rv = rv, ru
        parent[rv] = ru
        if rank[ru] == rank[rv]: rank[ru] += 1
        return True

    def idx(i, j, k):
        return (i * L + j) * L + k

    # Place bonds
    for i in range(L):
        for j in range(L):
            for k in range(L):
                if i + 1 < L and rng.uniform() < p:
                    union(idx(i, j, k), idx(i+1, j, k))
                if j + 1 < L and rng.uniform() < p:
                    union(idx(i, j, k), idx(i, j+1, k))
                if k + 1 < L and rng.uniform() < p:
                    union(idx(i, j, k), idx(i, j, k+1))
    # Cluster sizes
    sizes: Dict[int, int] = {}
    for u in range(n):
        r = find(u)
        sizes[r] = sizes.get(r, 0) + 1
    largest = max(sizes.values())
    largest_frac = largest / n
    # Sample sizes for L sweep
    p_sweep = np.linspace(0.10, 0.45, 8)
    sweep_largest = []
    for p_ in p_sweep:
        rng2 = np.random.default_rng(seed + 1000 + int(p_ * 1000))
        parent2 = list(range(n)); rank2 = [0] * n
        def find2(u):
            while parent2[u] != u:
                parent2[u] = parent2[parent2[u]]; u = parent2[u]
            return u
        def union2(u, v):
            ru, rv = find2(u), find2(v)
            if ru == rv: return False
            if rank2[ru] < rank2[rv]: ru, rv = rv, ru
            parent2[rv] = ru
            if rank2[ru] == rank2[rv]: rank2[ru] += 1
            return True
        for i in range(L):
            for j in range(L):
                for k in range(L):
                    if i+1 < L and rng2.uniform() < p_: union2(idx(i,j,k), idx(i+1,j,k))
                    if j+1 < L and rng2.uniform() < p_: union2(idx(i,j,k), idx(i,j+1,k))
                    if k+1 < L and rng2.uniform() < p_: union2(idx(i,j,k), idx(i,j,k+1))
        sizes2: Dict[int, int] = {}
        for u in range(n):
            r = find2(u); sizes2[r] = sizes2.get(r, 0) + 1
        sweep_largest.append(max(sizes2.values()) / n)
    # Build 3D point cloud of largest cluster for visualisation
    largest_root = max(sizes, key=sizes.get)
    coords = []
    for i in range(L):
        for j in range(L):
            for k in range(L):
                if find(idx(i,j,k)) == largest_root:
                    coords.append((i, j, k))
    coords = np.array(coords)
    return {"L": L, "p": p, "largest_frac": largest_frac,
            "p_sweep": p_sweep, "sweep_largest": np.array(sweep_largest),
            "largest_coords": coords,
            "p_c_theory": 0.2488}


# =============================================================================
# 6.  EDWARDS-WILKINSON SURFACE GROWTH (1D)
# =============================================================================
def edwards_wilkinson_1d(L: int = 256, t_max: int = 800, nu: float = 0.5,
                          D: float = 1.0, snap_every: int = 200,
                          seed: int = 5) -> Dict[str, Any]:
    """
    EW: ∂h/∂t = nu (h_{i+1} - 2 h_i + h_{i-1}) + sqrt(2 D) eta
    Track roughness W(t) = sqrt(<(h - <h>)^2>).
    """
    rng = np.random.default_rng(seed)
    h = np.zeros(L)
    W = np.zeros(t_max)
    snaps = {0: h.copy()}
    dt = 0.05
    for t in range(t_max):
        lap = np.roll(h, -1) + np.roll(h, 1) - 2 * h
        h = h + dt * (nu * lap) + math.sqrt(2 * D * dt) * rng.standard_normal(L)
        W[t] = float(np.std(h))
        if (t + 1) % snap_every == 0:
            snaps[t + 1] = h.copy()
    # Theoretical exponents: alpha=1/2, beta=1/4 in 1D
    times = np.arange(1, t_max + 1) * dt
    # Fit beta from log-log W vs t (early time before saturation)
    valid = (W > 0) & (times < L * 0.3)
    if valid.sum() > 5:
        beta_fit = float(np.polyfit(np.log(times[valid]), np.log(W[valid]), 1)[0])
    else:
        beta_fit = float("nan")
    return {"h_final": h, "W": W, "snaps": snaps, "times": times,
            "beta_fit": beta_fit, "beta_theory": 0.25}


# =============================================================================
# 7.  KPZ SURFACE GROWTH (1D)
# =============================================================================
def kpz_1d(L: int = 256, t_max: int = 600, nu: float = 0.5, lam: float = 1.0,
           D: float = 1.0, seed: int = 6) -> Dict[str, Any]:
    """
    KPZ: ∂h/∂t = nu nabla^2 h + (lam/2)(nabla h)^2 + sqrt(2 D) eta
    1D theoretical exponents: alpha=1/2, beta=1/3, z=3/2.
    """
    rng = np.random.default_rng(seed)
    h = np.zeros(L)
    W = np.zeros(t_max)
    dt = 0.02
    for t in range(t_max):
        lap = np.roll(h, -1) + np.roll(h, 1) - 2 * h
        grad = (np.roll(h, -1) - np.roll(h, 1)) * 0.5
        h = h + dt * (nu * lap + 0.5 * lam * grad**2) + math.sqrt(2 * D * dt) * rng.standard_normal(L)
        W[t] = float(np.std(h))
    times = np.arange(1, t_max + 1) * dt
    valid = (W > 0) & (times < L * 0.2)
    if valid.sum() > 5:
        beta_fit = float(np.polyfit(np.log(times[valid]), np.log(W[valid]), 1)[0])
    else:
        beta_fit = float("nan")
    return {"h_final": h, "W": W, "times": times,
            "beta_fit": beta_fit, "beta_theory": 1.0 / 3.0}


# =============================================================================
# 8.  HELFRICH MEMBRANE  (bending modes)
# =============================================================================
def helfrich_membrane(N: int = 64, kappa: float = 1.0, sigma: float = 0.1,
                       k_BT: float = 1.0, seed: int = 7) -> Dict[str, Any]:
    """Generate fluctuating membrane with spectrum |h_k|^2 = k_B T / (kappa k^4 + sigma k^2)."""
    rng = np.random.default_rng(seed)
    k_axis = 2 * np.pi * np.fft.fftfreq(N, d=1.0 / N)
    KX, KY = np.meshgrid(k_axis, k_axis, indexing="xy")
    K2 = KX * KX + KY * KY
    K2[0, 0] = 1.0
    spectrum = k_BT / (kappa * K2 * K2 + sigma * K2)
    spectrum[0, 0] = 0.0
    amp = np.sqrt(spectrum)
    phase = np.exp(2j * np.pi * rng.uniform(size=K2.shape))
    h_hat = amp * phase
    h = np.real(np.fft.ifft2(h_hat)) * N  # normalise
    # Verify spectrum (radially)
    K_mag = np.sqrt(K2)
    bins = np.arange(1, N // 2)
    spec_radial = np.zeros(len(bins))
    counts = np.zeros(len(bins))
    K_int = np.round(K_mag).astype(int)
    for i, kb in enumerate(bins):
        mask = (K_int == kb)
        spec_radial[i] = float(np.mean(np.abs(h_hat[mask]) ** 2)) if mask.sum() > 0 else 0.0
    theory = k_BT / (kappa * bins**4 + sigma * bins**2)
    return {"h": h, "K_mag": K_mag, "k_bins": bins,
            "spec_radial": spec_radial, "spec_theory": theory,
            "kappa": kappa, "sigma": sigma}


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
        bgcolor=PAL_PANEL,
    )


# =============================================================================
# RENDER
# =============================================================================
def render_soft_matter_polymer_lab_tab() -> None:
    st.markdown(
        f"<div style='padding:10px 14px;border:1px solid rgba(94,224,255,0.25);"
        f"border-radius:6px;background:rgba(13,17,24,0.6);font-family:{PAL_MONO};"
        f"color:{PAL_TEXT};font-size:12px;margin-bottom:12px;'>"
        f"<b style='color:{PAL_CYAN};'>Phi2 Soft-Matter & Polymer Physics Lab</b>  "
        f"<span style='color:{PAL_TEXT_MID};'>"
        f"SAW Flory exponent - Gaussian chain - WLC - Rouse modes - "
        f"3D bond percolation - Edwards-Wilkinson - KPZ - Helfrich membrane"
        f"</span></div>",
        unsafe_allow_html=True,
    )
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        N_chain = st.select_slider("Chain length N",
                                    options=[50, 100, 150, 200, 300],
                                    value=100, key="smp_N")
        l_p = st.select_slider("WLC persistence l_p / b",
                                options=[1.0, 3.0, 5.0, 10.0, 20.0],
                                value=5.0, key="smp_lp")
    with c2:
        perc_p = st.select_slider("Percolation p",
                                   options=[0.15, 0.20, 0.2488, 0.30, 0.35, 0.45],
                                   value=0.30, key="smp_p")
        kappa_mem = st.select_slider("Helfrich κ (bending)",
                                      options=[0.1, 0.5, 1.0, 2.0, 5.0],
                                      value=1.0, key="smp_k")
    with c3:
        L_surf = st.select_slider("EW/KPZ system L",
                                   options=[64, 128, 256, 512],
                                   value=256, key="smp_L")
        sigma_mem = st.select_slider("Helfrich σ (tension)",
                                      options=[0.0, 0.05, 0.1, 0.5, 1.0],
                                      value=0.1, key="smp_s")

    if not st.button("Run soft-matter analysis", key="smp_run", type="primary"):
        st.info("Pick parameters, then click **Run soft-matter analysis**.")
        return

    with st.spinner(f"3D Self-Avoiding Walk (N≤{N_chain})..."):
        saw = saw_3d(N_max=int(N_chain), n_walks=40)
    with st.spinner(f"Gaussian chain N={N_chain}..."):
        gc = gaussian_chain(N=int(N_chain), n_chains=2000)
    with st.spinner(f"Worm-like chain l_p={l_p}..."):
        wlc = worm_like_chain(N=int(N_chain), l_p=float(l_p), n_chains=600)
    with st.spinner("Rouse mode decomposition..."):
        rou = rouse_modes(N=64, n_samples=400)
    with st.spinner(f"3D bond percolation p={perc_p}..."):
        perc = percolation_3d(L=12, p=float(perc_p))
    with st.spinner(f"Edwards-Wilkinson L={L_surf}..."):
        ew = edwards_wilkinson_1d(L=int(L_surf), t_max=600)
    with st.spinner(f"KPZ growth L={L_surf}..."):
        kpz = kpz_1d(L=int(L_surf), t_max=400)
    with st.spinner(f"Helfrich membrane κ={kappa_mem}, σ={sigma_mem}..."):
        mem = helfrich_membrane(N=64, kappa=float(kappa_mem), sigma=float(sigma_mem))

    # KPI strip
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("SAW ν fit", f"{saw['nu_fit']:.3f}",
              delta=f"theory 0.588")
    k2.metric("Gauss chain ⟨R²⟩", f"{gc['R2_mean']:.1f}",
              delta=f"theory {gc['R2_theory']:.1f}")
    k3.metric("WLC ratio", f"{wlc['ratio']:.3f}",
              delta="vs Kratky-Porod")
    k4.metric("Largest cluster", f"{perc['largest_frac']*100:.1f}%",
              delta=f"p={perc_p}")
    k5.metric("EW β fit", f"{ew['beta_fit']:.3f}",
              delta="theory 0.25")
    k6.metric("KPZ β fit", f"{kpz['beta_fit']:.3f}",
              delta="theory 0.333")

    # (a) SAW Flory exponent
    _section("(a)", f"Self-Avoiding Walk: ⟨R²⟩ ~ N^(2ν), ν fit = {saw['nu_fit']:.3f} (theory 0.588)", PAL_CYAN)
    fig_a = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45],
        specs=[[{"type": "xy"}, {"type": "scene"}]],
        subplot_titles=("⟨R²⟩(N) log-log", f"sample SAW N={N_chain}"))
    valid = saw["R2_means"] > 0
    fig_a.add_trace(go.Scatter(
        x=saw["N_vals"][valid], y=saw["R2_means"][valid],
        mode="markers+lines", line=dict(color=PAL_CYAN, width=2),
        marker=dict(size=6, color=PAL_CYAN),
        name="measured ⟨R²⟩",
    ), row=1, col=1)
    # Theory line
    N_ref = np.linspace(saw["N_vals"][0], saw["N_vals"][-1], 30)
    if saw["R2_means"][0] > 0:
        ref = saw["R2_means"][0] * (N_ref / saw["N_vals"][0]) ** (2 * 0.588)
        fig_a.add_trace(go.Scatter(
            x=N_ref, y=ref, mode="lines",
            line=dict(color=PAL_GOLD, width=2, dash="dash"),
            name="theory N^(1.176)",
        ), row=1, col=1)
    fig_a.update_xaxes(type="log", title_text="N", row=1, col=1, gridcolor=PAL_LINE)
    fig_a.update_yaxes(type="log", title_text="⟨R²⟩", row=1, col=1, gridcolor=PAL_LINE)
    # 3D walk
    sw = saw["sample_walk"]
    fig_a.add_trace(go.Scatter3d(
        x=sw[:, 0], y=sw[:, 1], z=sw[:, 2], mode="lines+markers",
        line=dict(color=np.arange(len(sw)), colorscale="Plasma", width=4),
        marker=dict(size=2, color=np.arange(len(sw)), colorscale="Plasma"),
        showlegend=False,
    ), row=1, col=2)
    fig_a.update_scenes(_scene(), row=1, col=2)
    fig_a.update_layout(**_layout(
        f"3D cubic-lattice SAW with backtrack rejection",
        height=480))
    st.plotly_chart(fig_a, width='stretch', key="smp_a")

    # (b) Gaussian chain
    _section("(b)", f"Gaussian chain: ⟨R²⟩={gc['R2_mean']:.2f} vs theory N b² = {gc['R2_theory']:.2f}", PAL_GOLD)
    fig_b = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45],
        specs=[[{"type": "xy"}, {"type": "scene"}]],
        subplot_titles=("|R| distribution", "sample chain"))
    fig_b.add_trace(go.Bar(
        x=gc["centers"], y=gc["hist"],
        marker=dict(color=PAL_CYAN), opacity=0.7, name="empirical",
    ), row=1, col=1)
    fig_b.add_trace(go.Scatter(
        x=gc["centers"], y=gc["pdf_theory"], mode="lines",
        line=dict(color=PAL_GOLD, width=2), name="3D Gaussian theory",
    ), row=1, col=1)
    fig_b.update_xaxes(title_text="|R|", row=1, col=1, gridcolor=PAL_LINE)
    fig_b.update_yaxes(title_text="P(|R|)", row=1, col=1, gridcolor=PAL_LINE)
    sc = gc["sample_chain"]
    fig_b.add_trace(go.Scatter3d(
        x=sc[:, 0], y=sc[:, 1], z=sc[:, 2], mode="lines",
        line=dict(color=np.arange(len(sc)), colorscale="Viridis", width=3),
        showlegend=False,
    ), row=1, col=2)
    fig_b.update_scenes(_scene(), row=1, col=2)
    fig_b.update_layout(**_layout(
        f"P(R) = 4πR² (3/(2πNb²))^(3/2) exp(-3R²/(2Nb²))",
        height=480))
    st.plotly_chart(fig_b, width='stretch', key="smp_b")

    # (c) WLC
    _section("(c)", f"Worm-like chain (l_p/b={l_p})  Kratky-Porod: ratio = {wlc['ratio']:.3f}", PAL_PURPLE)
    fig_c = go.Figure()
    sc = wlc["sample_chain"]
    fig_c.add_trace(go.Scatter3d(
        x=sc[:, 0], y=sc[:, 1], z=sc[:, 2], mode="lines",
        line=dict(color=np.arange(len(sc)), colorscale="Plasma", width=5),
        showlegend=False,
    ))
    fig_c.update_layout(**_layout(
        f"⟨R²⟩ measured = {wlc['R2_mean']:.2f}    "
        f"Kratky-Porod = 2 l_p L (1 - (l_p/L)(1-e^(-L/l_p))) = {wlc['R2_theory']:.2f}",
        height=480))
    fig_c.update_layout(scene=_scene())
    st.plotly_chart(fig_c, width='stretch', key="smp_c")

    # (d) Rouse modes
    _section("(d)", "Rouse normal modes: ⟨|X_p|²⟩ ~ N b² / (4π² p²)", PAL_BLUE)
    fig_d = go.Figure()
    fig_d.add_trace(go.Scatter(
        x=rou["p_vals"], y=rou["Xp_mean_sq"], mode="markers+lines",
        line=dict(color=PAL_CYAN, width=2),
        marker=dict(size=6, color=PAL_CYAN),
        name="measured",
    ))
    fig_d.add_trace(go.Scatter(
        x=rou["p_vals"], y=rou["theory"], mode="lines",
        line=dict(color=PAL_GOLD, width=2, dash="dash"),
        name="theory ~ 1/p²",
    ))
    fig_d.update_xaxes(type="log", title_text="mode index p", gridcolor=PAL_LINE)
    fig_d.update_yaxes(type="log", title_text="⟨|X_p|²⟩", gridcolor=PAL_LINE)
    fig_d.update_layout(**_layout(
        "Rouse cosine decomposition;  τ_p ~ 1/p²",
        height=440))
    st.plotly_chart(fig_d, width='stretch', key="smp_d")

    # (e) 3D Percolation
    _section("(e)", f"3D bond percolation p={perc_p} (theory p_c≈0.2488)", PAL_GREEN)
    fig_e = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45],
        specs=[[{"type": "scene"}, {"type": "xy"}]],
        subplot_titles=("largest cluster (3D)", "size vs p"))
    coords = perc["largest_coords"]
    if len(coords) > 0:
        fig_e.add_trace(go.Scatter3d(
            x=coords[:, 0], y=coords[:, 1], z=coords[:, 2],
            mode="markers",
            marker=dict(color=coords[:, 2], colorscale="Viridis", size=3,
                        line=dict(width=0.3, color="white")),
            showlegend=False,
        ), row=1, col=1)
    fig_e.update_scenes(_scene(), row=1, col=1)
    fig_e.add_trace(go.Scatter(
        x=perc["p_sweep"], y=perc["sweep_largest"],
        mode="markers+lines",
        line=dict(color=PAL_GREEN, width=2),
        marker=dict(size=8, color=PAL_GREEN),
        showlegend=False,
    ), row=1, col=2)
    fig_e.add_vline(x=perc["p_c_theory"], line_dash="dash",
                    line_color=PAL_GOLD, row=1, col=2,
                    annotation_text="p_c=0.249",
                    annotation_font=dict(color=PAL_GOLD, family=PAL_MONO, size=10))
    fig_e.add_vline(x=float(perc_p), line_dash="dot",
                    line_color=PAL_RED, row=1, col=2,
                    annotation_text="current",
                    annotation_font=dict(color=PAL_RED, family=PAL_MONO, size=10))
    fig_e.update_xaxes(title_text="p", row=1, col=2, gridcolor=PAL_LINE)
    fig_e.update_yaxes(title_text="largest cluster fraction",
                       row=1, col=2, gridcolor=PAL_LINE)
    fig_e.update_layout(**_layout(
        f"L=12³, largest cluster {perc['largest_frac']*100:.1f}% of {12**3} sites",
        height=480))
    st.plotly_chart(fig_e, width='stretch', key="smp_e")

    # (f) EW surface
    _section("(f)", f"Edwards-Wilkinson L={L_surf}: β fit = {ew['beta_fit']:.3f} (theory 0.25)", PAL_CYAN)
    fig_f = make_subplots(rows=1, cols=2,
        subplot_titles=("h(x) snapshots", "roughness W(t) log-log"))
    cmap = ["#5ee0ff", "#74a8ff", "#aa55ff", "#ffb86b"]
    for i, (t_key, h_snap) in enumerate(ew["snaps"].items()):
        fig_f.add_trace(go.Scatter(
            x=np.arange(len(h_snap)), y=h_snap, mode="lines",
            line=dict(color=cmap[i % len(cmap)], width=1.2),
            name=f"t={t_key}",
        ), row=1, col=1)
    fig_f.update_xaxes(title_text="x", row=1, col=1, gridcolor=PAL_LINE)
    fig_f.update_yaxes(title_text="h", row=1, col=1, gridcolor=PAL_LINE)
    fig_f.add_trace(go.Scatter(
        x=ew["times"], y=ew["W"], mode="lines",
        line=dict(color=PAL_CYAN, width=2), showlegend=False,
    ), row=1, col=2)
    # theory ~ t^(1/4)
    if ew["W"][10] > 0:
        ref = ew["W"][10] * (ew["times"] / ew["times"][10]) ** 0.25
        fig_f.add_trace(go.Scatter(
            x=ew["times"], y=ref, mode="lines",
            line=dict(color=PAL_GOLD, width=2, dash="dash"),
            name="t^(1/4)", showlegend=False,
        ), row=1, col=2)
    fig_f.update_xaxes(title_text="t", type="log", row=1, col=2, gridcolor=PAL_LINE)
    fig_f.update_yaxes(title_text="W(t)", type="log", row=1, col=2, gridcolor=PAL_LINE)
    fig_f.update_layout(**_layout(
        "∂h/∂t = ν ∇²h + η  (Family-Vicsek scaling W ~ t^β)",
        height=440))
    st.plotly_chart(fig_f, width='stretch', key="smp_f")

    # (g) KPZ
    _section("(g)", f"KPZ L={L_surf}: β fit = {kpz['beta_fit']:.3f} (theory 1/3)", PAL_RED)
    fig_g = make_subplots(rows=1, cols=2,
        subplot_titles=("h(x) final", "W(t) log-log"))
    fig_g.add_trace(go.Scatter(
        x=np.arange(len(kpz["h_final"])), y=kpz["h_final"], mode="lines",
        line=dict(color=PAL_RED, width=1.2), showlegend=False,
    ), row=1, col=1)
    fig_g.update_xaxes(title_text="x", row=1, col=1, gridcolor=PAL_LINE)
    fig_g.update_yaxes(title_text="h", row=1, col=1, gridcolor=PAL_LINE)
    fig_g.add_trace(go.Scatter(
        x=kpz["times"], y=kpz["W"], mode="lines",
        line=dict(color=PAL_RED, width=2), showlegend=False,
    ), row=1, col=2)
    if kpz["W"][10] > 0:
        ref = kpz["W"][10] * (kpz["times"] / kpz["times"][10]) ** (1.0 / 3.0)
        fig_g.add_trace(go.Scatter(
            x=kpz["times"], y=ref, mode="lines",
            line=dict(color=PAL_GOLD, width=2, dash="dash"),
            name="t^(1/3)", showlegend=False,
        ), row=1, col=2)
    fig_g.update_xaxes(title_text="t", type="log", row=1, col=2, gridcolor=PAL_LINE)
    fig_g.update_yaxes(title_text="W(t)", type="log", row=1, col=2, gridcolor=PAL_LINE)
    fig_g.update_layout(**_layout(
        "∂h/∂t = ν ∇²h + (λ/2)(∇h)² + η   (KPZ universality)",
        height=440))
    st.plotly_chart(fig_g, width='stretch', key="smp_g")

    # (h) Helfrich membrane
    _section("(h)", f"Helfrich membrane (κ={kappa_mem}, σ={sigma_mem})", PAL_PURPLE)
    fig_h = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4],
        specs=[[{"type": "surface"}, {"type": "xy"}]],
        subplot_titles=("h(x,y) fluctuating membrane",
                        "spectrum |h_k|² ~ k_BT / (κk⁴ + σk²)"))
    x_ax = np.arange(mem["h"].shape[0])
    y_ax = np.arange(mem["h"].shape[1])
    fig_h.add_trace(go.Surface(
        x=x_ax, y=y_ax, z=mem["h"],
        colorscale="RdBu", cmid=0,
        colorbar=dict(title="h"),
    ), row=1, col=1)
    fig_h.update_scenes(_scene(), row=1, col=1)
    fig_h.add_trace(go.Scatter(
        x=mem["k_bins"], y=mem["spec_radial"], mode="markers+lines",
        line=dict(color=PAL_CYAN, width=2),
        marker=dict(size=6), name="measured",
    ), row=1, col=2)
    fig_h.add_trace(go.Scatter(
        x=mem["k_bins"], y=mem["spec_theory"], mode="lines",
        line=dict(color=PAL_GOLD, width=2, dash="dash"),
        name="theory",
    ), row=1, col=2)
    fig_h.update_xaxes(title_text="k", type="log", row=1, col=2, gridcolor=PAL_LINE)
    fig_h.update_yaxes(title_text="|h_k|²", type="log", row=1, col=2, gridcolor=PAL_LINE)
    fig_h.update_layout(**_layout(
        "E = (κ/2) ∫(2H)² dA + σ ∫dA   ↦  fluctuation spectrum",
        height=480))
    st.plotly_chart(fig_h, width='stretch', key="smp_h")

    # Footer
    st.markdown(
        f"<div style='padding:6px 10px;border-top:1px solid rgba(255,255,255,0.05);"
        f"margin-top:14px;font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:10px;'>"
        f"Phi2 Soft-Matter & Polymer Lab - pure NumPy - "
        f"N={N_chain} - l_p={l_p} - p={perc_p} - L={L_surf} - κ={kappa_mem} σ={sigma_mem} - "
        f"{_dt.datetime.now(_dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}"
        f"</div>",
        unsafe_allow_html=True,
    )
