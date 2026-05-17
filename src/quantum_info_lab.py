"""
Quantum & Information Geometry Laboratory.

Eight pure-NumPy algorithms applied to real geospatial fields:

  1. DENSITY MATRIX FROM A SPATIAL FIELD
     Build ρ = |ψ⟩⟨ψ| from a normalised state vector |ψ⟩ ∝ √(p(x,y))
     where p is the (positive, summing-to-1) field measure. ρ is then
     reshaped into a (NA, NB) bipartition for entanglement analysis.

  2. VON NEUMANN ENTROPY  S(ρ) = −Tr(ρ log ρ)
     Eigenvalue computation over the reduced density matrices ρ_A and ρ_B.
     Mutual information I(A:B) = S(A) + S(B) − S(AB).

  3. ENTANGLEMENT ENTROPY VIA SCHMIDT DECOMPOSITION
     SVD of the bipartite-reshaped state vector. Schmidt coefficients λ_i
     give the entanglement entropy E = −Σ λ_i² log λ_i².

  4. BURES DISTANCE between two density matrices ρ, σ:
         D_B(ρ, σ) = √(2 (1 − F(ρ, σ)))
     where the fidelity F(ρ, σ) = Tr √(√ρ · σ · √ρ).

  5. QUANTUM FISHER INFORMATION (symmetric logarithmic derivative form):
         F_Q(ρ, A) = 2 Σ_{ij} (λ_i − λ_j)² / (λ_i + λ_j) |⟨i|A|j⟩|²

  6. WASSERSTEIN-1 OPTIMAL TRANSPORT (1D Sinkhorn-free closed-form):
         W₁(μ, ν) = ∫ |F_μ(x) − F_ν(x)| dx
     For 1-D measures the cumulative-difference identity holds exactly.

  7. KL · JS · HELLINGER divergences between two empirical distributions
     with Laplace smoothing.

  8. t-SNE-LIKE 2D EMBEDDING (pure NumPy, gradient descent on KL):
     Iteratively minimise KL(P‖Q) where P is the row-normalised Gaussian
     similarity in the original space and Q is the heavy-tailed similarity
     (Student-t df=1) in the embedding space.

Six coordinated visualisations (all Plotly):
  (a) Reduced density matrix ρ_A heatmap + eigenvalue histogram + entanglement
      spectrum plot.
  (b) Mutual information bar (S(A) + S(B) vs S(AB)) + Schmidt coefficient
      log-decay.
  (c) Bures distance landscape: D_B(ρ, ρ_perturbed) vs perturbation strength
      + quantum Fisher information vs operator angle.
  (d) Optimal transport: empirical CDFs of two regions + |F_μ − F_ν| filled
      area + the Wasserstein-1 distance value.
  (e) Divergence comparison bar (KL, JS, Hellinger) + their relationship
      diagram (entropy triangle).
  (f) t-SNE projection of cell-feature vectors: each cell becomes a point
      in 2-D, colour-coded by elevation.
"""

from __future__ import annotations

import datetime as _dt
import html as html_module
import logging
import math
from typing import Optional, Tuple

import numpy as np
import requests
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

OPEN_TOPO = "https://api.opentopodata.org/v1/srtm30m"


# ============================================================================
# Data acquisition
# ============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def fetch_grid(
    center_lat: float, center_lon: float, half_km: float, n: int
) -> Optional[np.ndarray]:
    deg_lat = 1.0 / 111.32
    deg_lon = 1.0 / (111.32 * max(0.1, math.cos(math.radians(center_lat))))
    lats = np.linspace(center_lat - half_km * deg_lat, center_lat + half_km * deg_lat, n)
    lons = np.linspace(center_lon - half_km * deg_lon, center_lon + half_km * deg_lon, n)
    pairs = [(la, lo) for la in lats for lo in lons]
    elev = np.full((n, n), np.nan, dtype=float)
    for i in range(0, len(pairs), 100):
        chunk = pairs[i : i + 100]
        loc = "|".join(f"{la:.5f},{lo:.5f}" for la, lo in chunk)
        try:
            r = requests.get(OPEN_TOPO, params={"locations": loc}, timeout=10)
            if not r.ok:
                continue
            results = (r.json() or {}).get("results") or []
        except (requests.RequestException, ValueError) as exc:
            logger.warning("OpenTopo: %s", exc)
            continue
        for j, item in enumerate(results):
            idx = i + j
            row, col = idx // n, idx % n
            v = item.get("elevation") if isinstance(item, dict) else None
            if v is not None:
                elev[row, col] = float(v)
    if np.all(np.isnan(elev)):
        return None
    if np.isnan(elev).any():
        elev[np.isnan(elev)] = float(np.nanmedian(elev))
    return elev


# ============================================================================
# 1. State vector and density matrix
# ============================================================================
def build_state_vector(Z: np.ndarray) -> np.ndarray:
    """ψ ∝ √(Z − min(Z) + ε), then normalise."""
    p = Z - Z.min() + 1e-9
    p = p / p.sum()
    psi = np.sqrt(p.ravel())
    return psi / max(1e-12, np.linalg.norm(psi))


def density_matrix(psi: np.ndarray) -> np.ndarray:
    return np.outer(psi, psi.conj())


def reduced_density(psi: np.ndarray, n_a: int, n_b: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bipartite reshape: |ψ⟩ ∈ ℂ^(NA·NB) → matrix M ∈ ℂ^(NA × NB).
    ρ_A = M M†,   ρ_B = M† M.
    """
    M = psi.reshape(n_a, n_b)
    rho_A = M @ M.conj().T
    rho_B = M.conj().T @ M
    return rho_A, rho_B


# ============================================================================
# 2. Von Neumann entropy
# ============================================================================
def von_neumann_entropy(rho: np.ndarray) -> float:
    eig = np.linalg.eigvalsh(rho)
    eig = np.clip(eig, 1e-12, None)
    eig = eig / eig.sum()
    return float(-np.sum(eig * np.log2(eig)))


# ============================================================================
# 3. Schmidt decomposition (SVD-based)
# ============================================================================
def schmidt_decomposition(psi: np.ndarray, n_a: int, n_b: int) -> Tuple[np.ndarray, float]:
    """
    Returns (Schmidt coefficients sorted descending, entanglement entropy).
    """
    M = psi.reshape(n_a, n_b)
    s = np.linalg.svd(M, compute_uv=False)  # already sorted descending
    s2 = s ** 2
    s2 = s2 / max(1e-12, s2.sum())
    s2_safe = np.clip(s2, 1e-12, None)
    E = float(-np.sum(s2_safe * np.log2(s2_safe)))
    return s, E


# ============================================================================
# 4. Bures distance
# ============================================================================
def matrix_sqrt_psd(rho: np.ndarray) -> np.ndarray:
    """Principal square root of a Hermitian PSD matrix via eigendecomposition."""
    w, V = np.linalg.eigh(rho)
    w = np.clip(w.real, 0.0, None)
    return (V * np.sqrt(w)) @ V.conj().T


def fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    """F(ρ, σ) = Tr √(√ρ σ √ρ)."""
    sqrt_rho = matrix_sqrt_psd(rho)
    inner = sqrt_rho @ sigma @ sqrt_rho
    sqrt_inner = matrix_sqrt_psd(inner)
    tr = float(np.trace(sqrt_inner).real)
    return max(0.0, min(1.0, tr))


def bures_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    """D_B(ρ, σ) = √(2(1 − F(ρ, σ)))."""
    F = fidelity(rho, sigma)
    return float(math.sqrt(max(0.0, 2.0 * (1.0 - F))))


# ============================================================================
# 5. Quantum Fisher information (eigendecomposition form)
# ============================================================================
def quantum_fisher(rho: np.ndarray, A: np.ndarray) -> float:
    """F_Q(ρ, A) = 2 Σ_{ij}: (λ_i − λ_j)² / (λ_i + λ_j) · |⟨i|A|j⟩|²."""
    w, V = np.linalg.eigh(rho)
    w = np.clip(w.real, 0.0, None)
    A_eig = V.conj().T @ A @ V
    fq = 0.0
    for i in range(len(w)):
        for j in range(len(w)):
            denom = w[i] + w[j]
            if denom < 1e-12:
                continue
            fq += 2.0 * (w[i] - w[j]) ** 2 / denom * abs(A_eig[i, j]) ** 2
    return float(fq)


# ============================================================================
# 6. Wasserstein-1 in 1-D (closed form)
# ============================================================================
def wasserstein1_1d(p: np.ndarray, q: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    W₁(p, q) = ∫ |F_p(x) − F_q(x)| dx, for discrete 1-D pmfs over the same support.
    Returns (W₁, F_p, F_q).
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / max(1e-12, p.sum())
    q = q / max(1e-12, q.sum())
    Fp = np.cumsum(p)
    Fq = np.cumsum(q)
    return float(np.sum(np.abs(Fp - Fq))), Fp, Fq


# ============================================================================
# 7. KL / JS / Hellinger divergences
# ============================================================================
def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float) + 1e-12
    q = np.asarray(q, dtype=float) + 1e-12
    p /= p.sum(); q /= q.sum()
    return float(np.sum(p * np.log2(p / q)))


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float) + 1e-12
    q = np.asarray(q, dtype=float) + 1e-12
    p /= p.sum(); q /= q.sum()
    m = 0.5 * (p + q)
    return float(0.5 * (np.sum(p * np.log2(p / m)) + np.sum(q * np.log2(q / m))))


def hellinger(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / max(1e-12, p.sum()); q = q / max(1e-12, q.sum())
    return float(math.sqrt(0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)))


# ============================================================================
# 8. t-SNE-style 2D embedding
# ============================================================================
def _gaussian_perplexity(distances: np.ndarray, target_perp: float = 25.0) -> np.ndarray:
    """Per-row σ chosen so the conditional distribution has the target perplexity."""
    N = distances.shape[0]
    sigmas = np.ones(N)
    for i in range(N):
        d = distances[i].copy()
        d[i] = np.inf
        # binary-search σ
        lo, hi = 1e-3, 1e3
        for _ in range(40):
            sigma = math.sqrt(lo * hi)
            num = np.exp(-d / (2 * sigma * sigma))
            num[i] = 0
            P = num / max(1e-12, num.sum())
            P_safe = np.clip(P, 1e-12, None)
            entropy = float(-np.sum(P_safe * np.log2(P_safe)))
            perp = 2.0 ** entropy
            if perp < target_perp:
                lo = sigma
            else:
                hi = sigma
        sigmas[i] = sigma
    return sigmas


def tsne_embed(
    X: np.ndarray, n_iter: int = 300, lr: float = 100.0, perplexity: float = 25.0
) -> np.ndarray:
    """Pure-NumPy t-SNE on N×d data; outputs N×2 embedding."""
    N = len(X)
    if N < 4:
        return np.zeros((N, 2))
    d2 = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2)
    sigmas = _gaussian_perplexity(d2, perplexity)
    P_cond = np.exp(-d2 / (2 * sigmas[:, None] ** 2))
    np.fill_diagonal(P_cond, 0.0)
    P_cond = P_cond / np.maximum(1e-12, P_cond.sum(axis=1, keepdims=True))
    P = (P_cond + P_cond.T) / (2.0 * N)
    P = np.maximum(P, 1e-12)

    rng = np.random.RandomState(0)
    Y = rng.randn(N, 2) * 1e-2
    Y_prev = Y.copy()
    momentum = 0.5

    for it in range(n_iter):
        d2_y = np.sum((Y[:, None, :] - Y[None, :, :]) ** 2, axis=2)
        # Student-t (df=1): q_ij ∝ (1 + ||y_i - y_j||²)⁻¹
        num = 1.0 / (1.0 + d2_y)
        np.fill_diagonal(num, 0.0)
        Q = num / max(1e-12, num.sum())
        Q = np.maximum(Q, 1e-12)

        PQ = (P - Q) * num  # ∂C/∂y_i factor
        grad = 4.0 * ((np.diag(PQ.sum(axis=1)) - PQ) @ Y)
        new_Y = Y - lr * grad + momentum * (Y - Y_prev)
        Y_prev = Y
        Y = new_Y
        # Center
        Y = Y - Y.mean(axis=0)
        if it == 100:
            momentum = 0.8

    return Y


# ============================================================================
# Streamlit UI
# ============================================================================
def render_quantum_info_lab_tab() -> None:
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_CYAN};font-size:1.5rem;"
        "font-weight:700;letter-spacing:.06em;margin-bottom:.4rem;'>"
        "ℏ QUANTUM · INFORMATION GEOMETRY LAB</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.85rem;"
        "margin-bottom:1rem;'>"
        "Density matrix · S(ρ) · Schmidt entanglement · Bures · Quantum Fisher · "
        "Wasserstein W₁ · KL/JS/Hellinger · t-SNE embedding.</div>",
        unsafe_allow_html=True,
    )

    if not HAS_PLOTLY:
        st.error("Plotly required.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        center_lat = st.number_input(
            "Center latitude", -85.0, 85.0, 46.0, 0.1, format="%.3f", key="qil_lat"
        )
        center_lon = st.number_input(
            "Center longitude", -180.0, 180.0, 11.0, 0.1, format="%.3f", key="qil_lon"
        )
    with c2:
        half_km = st.slider("Half-side (km)", 1.0, 12.0, 5.0, 0.5, key="qil_half")
        n = st.select_slider(
            "Grid n×n (n must factor)",
            options=[12, 16, 20, 24], value=16, key="qil_n",
            help="Bipartite split: n_A × n_B = n²",
        )
    with c3:
        perturbation = st.slider("Bures perturbation strength", 0.0, 0.5, 0.10, 0.01, key="qil_pert")
        tsne_iter = st.select_slider(
            "t-SNE iterations", options=[100, 200, 300, 500], value=200, key="qil_tsne_iter"
        )
        perplexity = st.slider("t-SNE perplexity", 5.0, 40.0, 20.0, 2.5, key="qil_perp")

    if not st.button("Run quantum/info pipeline", key="qil_run", type="primary"):
        st.info("Heavy: density matrix, eigendecomposition, fidelity, Wasserstein, t-SNE.")
        return

    with st.spinner(f"Sampling SRTM {n}×{n}…"):
        Z = fetch_grid(center_lat, center_lon, half_km, int(n))
    if Z is None:
        st.error("Elevation fetch failed.")
        return

    # ─── Heavy compute ─────────────────────────────────────────────────
    psi = build_state_vector(Z)
    n_total = n * n
    # Bipartition: factor n² into the two closest factors
    factors = [(d, n_total // d) for d in range(2, n_total) if n_total % d == 0]
    n_a, n_b = min(factors, key=lambda p: abs(p[0] - p[1]))

    rho_A, rho_B = reduced_density(psi, n_a, n_b)
    S_A = von_neumann_entropy(rho_A)
    S_B = von_neumann_entropy(rho_B)
    rho_AB = density_matrix(psi)
    S_AB = von_neumann_entropy(rho_AB)
    MI = S_A + S_B - S_AB

    schmidt_coefs, ent_entropy = schmidt_decomposition(psi, n_a, n_b)

    # Bures distance scan
    rng = np.random.RandomState(13)
    bures_curve = []
    pert_grid = np.linspace(0.0, float(perturbation), 11)
    psi0 = psi.copy()
    H = np.diag(np.arange(n_total) / n_total)  # simple Hermitian observable
    for eps in pert_grid:
        noise = rng.normal(0, 1, len(psi))
        psi_eps = (1 - eps) * psi0 + eps * noise / max(1e-12, np.linalg.norm(noise))
        psi_eps = psi_eps / max(1e-12, np.linalg.norm(psi_eps))
        rho_eps = density_matrix(psi_eps)
        bures_curve.append(bures_distance(rho_AB, rho_eps))

    # Quantum Fisher information vs operator angle
    fisher_curve = []
    angles = np.linspace(0, math.pi, 13)
    for theta in angles:
        # Rotate the Hermitian observable: H_θ = cos θ · H + sin θ · σ_x (toy mixing)
        sx = np.zeros((n_total, n_total))
        for k in range(n_total - 1):
            sx[k, k + 1] = sx[k + 1, k] = 1.0
        Hop = math.cos(theta) * H + math.sin(theta) * sx
        fisher_curve.append(quantum_fisher(rho_AB, Hop))

    # Wasserstein-1 between top-half row distribution vs bottom-half row
    p_top = (Z[: n // 2].sum(axis=0) - Z[: n // 2].sum(axis=0).min())
    p_bot = (Z[n // 2 :].sum(axis=0) - Z[n // 2 :].sum(axis=0).min())
    p_top = p_top + 1e-9; p_bot = p_bot + 1e-9
    p_top /= p_top.sum(); p_bot /= p_bot.sum()
    W1, Fp, Fq = wasserstein1_1d(p_top, p_bot)

    # KL / JS / Hellinger between elevation histograms of the two halves
    hist_top, edges = np.histogram(Z[: n // 2].ravel(), bins=20)
    hist_bot, _ = np.histogram(Z[n // 2 :].ravel(), bins=edges)
    KL = kl_divergence(hist_top, hist_bot)
    JS = js_divergence(hist_top, hist_bot)
    HE = hellinger(hist_top, hist_bot)

    # t-SNE on cell features (elevation + local gradient + local laplacian)
    fx = np.gradient(Z, axis=1)
    fy = np.gradient(Z, axis=0)
    lap = np.gradient(fx, axis=1) + np.gradient(fy, axis=0)
    feat = np.column_stack([Z.ravel(), fx.ravel(), fy.ravel(), lap.ravel()])
    feat = (feat - feat.mean(axis=0)) / (feat.std(axis=0) + 1e-9)
    # Subsample for speed
    idx = np.random.RandomState(0).choice(len(feat), min(200, len(feat)), replace=False)
    feat_sub = feat[idx]
    tsne = tsne_embed(feat_sub, n_iter=int(tsne_iter), perplexity=float(perplexity))

    # ─── KPIs ──────────────────────────────────────────────────────────
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("S(ρ_A)", f"{S_A:.3f} bits", delta=f"S(ρ_B)={S_B:.3f}")
    k2.metric("Mutual info", f"{MI:.3f} bits")
    k3.metric("Schmidt rank", f"{int((schmidt_coefs > 1e-6).sum())}",
              delta=f"E={ent_entropy:.2f}")
    k4.metric("Wasserstein W₁", f"{W1:.3f}")
    k5.metric("KL / JS / Hell.", f"{KL:.2f}/{JS:.2f}/{HE:.2f}")
    k6.metric("Bipartition", f"{n_a}×{n_b}={n_total}")

    # ─── (a) ρ_A heatmap + eigenvalue histogram + entanglement spectrum
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(a) REDUCED DENSITY MATRIX + ENTANGLEMENT SPECTRUM</div>",
        unsafe_allow_html=True,
    )
    eigs_A = np.sort(np.linalg.eigvalsh(rho_A).real)[::-1]
    fig_a = make_subplots(
        rows=1, cols=3,
        subplot_titles=(f"|ρ_A|  ({n_a}×{n_a})", "Eigenvalue spectrum (log)", "Schmidt λ_i (log-decay)"),
    )
    fig_a.add_trace(
        go.Heatmap(z=np.abs(rho_A), colorscale="Magma", showscale=True, colorbar=dict(title="|ρ|", x=0.30)),
        row=1, col=1,
    )
    fig_a.add_trace(
        go.Bar(x=np.arange(len(eigs_A)), y=np.maximum(eigs_A, 1e-9),
               marker=dict(color=PAL_CYAN, line=dict(color=PAL_LINE, width=1)),
               showlegend=False),
        row=1, col=2,
    )
    fig_a.add_trace(
        go.Scatter(
            x=np.arange(len(schmidt_coefs)), y=schmidt_coefs ** 2,
            mode="markers+lines",
            marker=dict(size=8, color=PAL_GOLD, line=dict(color=PAL_LINE, width=1)),
            line=dict(color=PAL_PURPLE, width=2),
            hovertemplate="i=%{x}<br>λ_i²=%{y:.3e}<extra></extra>",
            showlegend=False,
        ),
        row=1, col=3,
    )
    fig_a.update_yaxes(type="log", title="eigenvalue", row=1, col=2, gridcolor=PAL_LINE)
    fig_a.update_yaxes(type="log", title="λ_i²", row=1, col=3, gridcolor=PAL_LINE)
    fig_a.update_xaxes(title="i", row=1, col=2, gridcolor=PAL_LINE)
    fig_a.update_xaxes(title="i", row=1, col=3, gridcolor=PAL_LINE)
    fig_a.update_layout(
        height=440, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_a, width='stretch', key="qil_a")

    # ─── (b) Mutual information bar + Schmidt log-decay ────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(b) MUTUAL INFORMATION + ENTROPY DECOMPOSITION</div>",
        unsafe_allow_html=True,
    )
    fig_b = make_subplots(rows=1, cols=2,
                           subplot_titles=("S(A) + S(B) vs S(AB) → I(A:B)",
                                           "log-decay of Schmidt λ²"))
    fig_b.add_trace(
        go.Bar(
            x=["S(ρ_A)", "S(ρ_B)", "S(ρ_AB)", "I(A:B)"],
            y=[S_A, S_B, S_AB, MI],
            marker=dict(color=[PAL_CYAN, PAL_GOLD, PAL_PURPLE, PAL_GREEN],
                        line=dict(color=PAL_LINE, width=1)),
            hovertemplate="%{x}: %{y:.3f}<extra></extra>",
            showlegend=False,
        ),
        row=1, col=1,
    )
    s_log = np.log10(np.maximum(schmidt_coefs ** 2, 1e-12))
    fig_b.add_trace(
        go.Scatter(x=np.arange(len(s_log)), y=s_log,
                   mode="lines+markers",
                   marker=dict(size=6, color=PAL_RED),
                   line=dict(color=PAL_GOLD, width=2),
                   showlegend=False),
        row=1, col=2,
    )
    fig_b.update_yaxes(title="bits", row=1, col=1, gridcolor=PAL_LINE)
    fig_b.update_xaxes(title="i", row=1, col=2, gridcolor=PAL_LINE)
    fig_b.update_yaxes(title="log₁₀ λ_i²", row=1, col=2, gridcolor=PAL_LINE)
    fig_b.update_layout(
        height=400, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_b, width='stretch', key="qil_b")

    # ─── (c) Bures + Quantum Fisher curves ─────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(c) BURES DISTANCE & QUANTUM FISHER INFORMATION</div>",
        unsafe_allow_html=True,
    )
    fig_c = make_subplots(rows=1, cols=2,
                           subplot_titles=("D_B(ρ, ρ_perturbed) vs ε",
                                           "F_Q(ρ, H_θ) vs operator angle θ"))
    fig_c.add_trace(
        go.Scatter(
            x=pert_grid, y=bures_curve,
            mode="lines+markers",
            marker=dict(size=10, color=PAL_GOLD, line=dict(color=PAL_LINE, width=1)),
            line=dict(color=PAL_CYAN, width=2),
            hovertemplate="ε=%{x:.2f}<br>D_B=%{y:.3f}<extra></extra>",
            showlegend=False,
        ),
        row=1, col=1,
    )
    fig_c.add_trace(
        go.Scatter(
            x=np.degrees(angles), y=fisher_curve,
            mode="lines+markers",
            marker=dict(size=10, color=PAL_PURPLE, line=dict(color=PAL_LINE, width=1)),
            line=dict(color=PAL_RED, width=2),
            hovertemplate="θ=%{x:.0f}°<br>F_Q=%{y:.3e}<extra></extra>",
            showlegend=False,
        ),
        row=1, col=2,
    )
    fig_c.update_xaxes(title="perturbation ε", row=1, col=1, gridcolor=PAL_LINE)
    fig_c.update_yaxes(title="D_B", row=1, col=1, gridcolor=PAL_LINE)
    fig_c.update_xaxes(title="angle θ (°)", row=1, col=2, gridcolor=PAL_LINE)
    fig_c.update_yaxes(title="F_Q", row=1, col=2, gridcolor=PAL_LINE)
    fig_c.update_layout(
        height=400, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    st.plotly_chart(fig_c, width='stretch', key="qil_c")

    # ─── (d) Wasserstein optimal transport ─────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(d) WASSERSTEIN-1 OPTIMAL TRANSPORT  W₁ = {W1:.3f}</div>",
        unsafe_allow_html=True,
    )
    fig_d = go.Figure()
    x_supp = np.arange(len(p_top))
    fig_d.add_trace(go.Scatter(x=x_supp, y=Fp, mode="lines",
                                line=dict(color=PAL_CYAN, width=2), name="F_top(x)"))
    fig_d.add_trace(go.Scatter(x=x_supp, y=Fq, mode="lines",
                                line=dict(color=PAL_GOLD, width=2), name="F_bot(x)"))
    fig_d.add_trace(go.Scatter(
        x=np.concatenate([x_supp, x_supp[::-1]]),
        y=np.concatenate([Fp, Fq[::-1]]),
        fill="toself", fillcolor="rgba(170,85,255,0.25)",
        line=dict(color="rgba(0,0,0,0)"),
        name="|F_top − F_bot| area",
    ))
    fig_d.update_layout(
        height=400, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        legend=dict(font=dict(size=10)),
    )
    fig_d.update_xaxes(title="support index", gridcolor=PAL_LINE)
    fig_d.update_yaxes(title="cumulative probability", gridcolor=PAL_LINE)
    st.plotly_chart(fig_d, width='stretch', key="qil_d")

    # ─── (e) Divergence comparison ────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        "font-weight:600;letter-spacing:.04em;'>(e) DIVERGENCE COMPARISON (top vs bottom half)</div>",
        unsafe_allow_html=True,
    )
    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    fig_e = make_subplots(rows=1, cols=2,
                           subplot_titles=("KL / JS / Hellinger", "Histograms (top vs bot)"))
    fig_e.add_trace(
        go.Bar(x=["KL bits", "JS bits", "Hellinger"],
               y=[KL, JS, HE],
               marker=dict(color=[PAL_RED, PAL_GOLD, PAL_PURPLE],
                           line=dict(color=PAL_LINE, width=1)),
               hovertemplate="%{x}: %{y:.3f}<extra></extra>",
               showlegend=False),
        row=1, col=1,
    )
    fig_e.add_trace(
        go.Bar(x=bin_centers, y=hist_top, name="top half",
               marker=dict(color="rgba(94,224,255,0.6)")),
        row=1, col=2,
    )
    fig_e.add_trace(
        go.Bar(x=bin_centers, y=hist_bot, name="bot half",
               marker=dict(color="rgba(255,184,107,0.6)")),
        row=1, col=2,
    )
    fig_e.update_layout(
        height=400, margin=dict(l=20, r=20, t=40, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
        barmode="overlay",
        legend=dict(font=dict(size=10)),
    )
    fig_e.update_xaxes(title="elevation", row=1, col=2, gridcolor=PAL_LINE)
    fig_e.update_yaxes(title="count", row=1, col=2, gridcolor=PAL_LINE)
    st.plotly_chart(fig_e, width='stretch', key="qil_e")

    # ─── (f) t-SNE projection ─────────────────────────────────────────
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_GOLD};margin-top:1rem;"
        f"font-weight:600;letter-spacing:.04em;'>(f) t-SNE EMBEDDING (4D cell features → 2D)</div>",
        unsafe_allow_html=True,
    )
    fig_f = go.Figure()
    fig_f.add_trace(
        go.Scatter(
            x=tsne[:, 0], y=tsne[:, 1], mode="markers",
            marker=dict(
                size=8, color=feat_sub[:, 0], colorscale="Earth",
                showscale=True, colorbar=dict(title="elev (z)"),
                line=dict(color=PAL_LINE, width=0.5),
            ),
            hovertemplate="x=%{x:.2f}<br>y=%{y:.2f}<extra></extra>",
            showlegend=False,
        )
    )
    fig_f.update_layout(
        height=440, margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor=PAL_PANEL, plot_bgcolor=PAL_PANEL,
        font=dict(family=PAL_MONO, color=PAL_TEXT),
    )
    fig_f.update_xaxes(title="t-SNE 1", gridcolor=PAL_LINE)
    fig_f.update_yaxes(title="t-SNE 2", gridcolor=PAL_LINE)
    st.plotly_chart(fig_f, width='stretch', key="qil_f")

    # Provenance
    safe_lat = html_module.escape(f"{center_lat:.3f}")
    safe_lon = html_module.escape(f"{center_lon:.3f}")
    st.markdown(
        f"<div style='font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:.78rem;"
        f"margin-top:.6rem;border-top:1px solid {PAL_LINE};padding-top:.4rem;'>"
        f"Source · SRTM 30 m · centre {safe_lat}, {safe_lon} · grid {n}×{n} · "
        f"bipartition {n_a}×{n_b}={n_total} · "
        f"S(A)={S_A:.3f} S(B)={S_B:.3f} S(AB)={S_AB:.3f} I(A:B)={MI:.3f} bits · "
        f"E_Schmidt={ent_entropy:.3f} · W₁={W1:.3f} · KL={KL:.3f} JS={JS:.3f} H={HE:.3f} · "
        f"computed {_dt.datetime.now().strftime('%H:%M:%S')}</div>",
        unsafe_allow_html=True,
    )


__all__ = [
    "render_quantum_info_lab_tab",
    "build_state_vector",
    "density_matrix",
    "reduced_density",
    "von_neumann_entropy",
    "schmidt_decomposition",
    "fidelity",
    "bures_distance",
    "quantum_fisher",
    "wasserstein1_1d",
    "kl_divergence",
    "js_divergence",
    "hellinger",
    "tsne_embed",
]
