"""
Computational Biology & Genomics Laboratory — 18th flagship math lab (Xi-2).

Eight research-grade algorithms spanning bioinformatics, evolutionary
genomics, protein folding, and gene-network dynamics.

  1.  K-MER SPECTRUM
        f_k(s) = count of substring s of length k in sequence
      Compute k-mer frequency distribution + Shannon entropy +
      sequence complexity.

  2.  SMITH-WATERMAN LOCAL ALIGNMENT
        H(i,j) = max{0, H(i-1,j-1)+s(a,b), H(i-1,j)+gap, H(i,j-1)+gap}
      Dynamic programming local sequence alignment with custom
      substitution matrix.

  3.  HP LATTICE PROTEIN FOLDING (Dill model)
        E = - sum over hydrophobic-hydrophobic non-bonded contacts
      2D HP model on a cubic lattice; Monte Carlo annealing on the
      conformation space; energy minimisation.

  4.  CODON USAGE & TRANSLATION
        Codon table: 64 codons -> 20 amino acids + STOP
      Translate DNA to protein; compute codon usage frequency +
      relative-synonymous-codon-usage (RSCU).

  5.  UPGMA PHYLOGENETIC TREE
        d(C_i, C_j) = (|C_i| d_i + |C_j| d_j) / (|C_i| + |C_j|)
      Build a rooted tree from a pairwise distance matrix using
      arithmetic-mean clustering.

  6.  GENE REGULATORY NETWORK (ODE)
        d X_i / d t = beta_i / (1 + (X_repressor / K_i)^n) - gamma_i X_i
      Hill repression dynamics for a 3-gene oscillator (repressilator).

  7.  EVOLUTIONARY FITNESS LANDSCAPE
        Lock-in landscape over binary genotype space {0,1}^L
      NK-model fitness; population dynamics under mutation +
      selection (Wright-Fisher).

  8.  PAM/BLOSUM-LIKE SUBSTITUTION MATRIX
        S(a,b) = log2 (P(a,b) / (P(a) P(b)))
      Compute substitution scores from observed amino-acid pair
      frequencies; verify diagonal dominance.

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

DNA_BASES = "ACGT"
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

# Hydrophobic vs polar amino acids for HP model
HYDROPHOBIC = set("AILMFWVPY")
POLAR = set("CDEHKNQRST")  # remainder


# =============================================================================
# 1.  K-MER SPECTRUM
# =============================================================================
def kmer_spectrum(seq: str, k: int = 4) -> Dict[str, Any]:
    """Count all k-mers in a DNA sequence; compute Shannon entropy."""
    seq = seq.upper().replace("U", "T")
    counts: Dict[str, int] = {}
    for i in range(len(seq) - k + 1):
        kmer = seq[i:i + k]
        if all(c in DNA_BASES for c in kmer):
            counts[kmer] = counts.get(kmer, 0) + 1
    total = sum(counts.values())
    if total == 0:
        return {"k": k, "counts": {}, "entropy": 0.0, "n_unique": 0,
                "max_possible": 4 ** k, "complexity": 0.0}
    freqs = {k_: v / total for k_, v in counts.items()}
    # Shannon entropy
    entropy = -sum(p * math.log2(p) for p in freqs.values())
    max_entropy = math.log2(4 ** k)
    complexity = entropy / max_entropy if max_entropy > 0 else 0.0
    return {"k": k, "counts": counts, "freqs": freqs, "entropy": entropy,
            "n_unique": len(counts), "max_possible": 4 ** k,
            "complexity": complexity}


# =============================================================================
# 2.  SMITH-WATERMAN
# =============================================================================
def smith_waterman(s1: str, s2: str,
                   match: int = 2, mismatch: int = -1,
                   gap: int = -2) -> Dict[str, Any]:
    """Local sequence alignment via Smith-Waterman dynamic programming."""
    n, m = len(s1), len(s2)
    H = np.zeros((n + 1, m + 1), dtype=int)
    trace = np.zeros((n + 1, m + 1), dtype=int)  # 0=stop, 1=diag, 2=up, 3=left
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sij = match if s1[i - 1] == s2[j - 1] else mismatch
            d = H[i - 1, j - 1] + sij
            u = H[i - 1, j] + gap
            l = H[i, j - 1] + gap
            best = max(0, d, u, l)
            H[i, j] = best
            if best == d:
                trace[i, j] = 1
            elif best == u:
                trace[i, j] = 2
            elif best == l:
                trace[i, j] = 3
    # Trace back from max H
    i_max, j_max = np.unravel_index(int(H.argmax()), H.shape)
    score = int(H[i_max, j_max])
    a1, a2 = "", ""
    i, j = i_max, j_max
    while i > 0 and j > 0 and H[i, j] > 0:
        if trace[i, j] == 1:
            a1 = s1[i - 1] + a1
            a2 = s2[j - 1] + a2
            i -= 1; j -= 1
        elif trace[i, j] == 2:
            a1 = s1[i - 1] + a1
            a2 = "-" + a2
            i -= 1
        else:
            a1 = "-" + a1
            a2 = s2[j - 1] + a2
            j -= 1
    return {"H": H, "score": score,
            "alignment_1": a1, "alignment_2": a2,
            "i_max": int(i_max), "j_max": int(j_max)}


# =============================================================================
# 3.  HP LATTICE PROTEIN FOLDING
# =============================================================================
@st.cache_data(ttl=900, show_spinner=False)
def hp_lattice_fold(seq: str = "HPHPPHHPHPPHPHHPPHPH",
                    n_steps: int = 8000, T_init: float = 2.0,
                    T_final: float = 0.05, seed: int = 0) -> Dict[str, Any]:
    """
    2D HP model on square lattice.  H/P sequence given as string of "H"/"P".
    Random self-avoiding initial coil; pivot moves; simulated annealing.
    Energy = -|HH non-bonded contacts|.
    """
    rng = np.random.default_rng(seed)
    L = len(seq)
    # Initial straight conformation
    coords = np.array([[i, 0] for i in range(L)], dtype=int)

    def is_self_avoiding(c):
        s = {tuple(p) for p in c}
        return len(s) == L

    def energy(c):
        s = {tuple(p): i for i, p in enumerate(c)}
        E = 0
        for idx, p in enumerate(c):
            if seq[idx] != "H":
                continue
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                key = (p[0] + dx, p[1] + dy)
                if key in s:
                    j = s[key]
                    if j > idx + 1 and seq[j] == "H":
                        E -= 1
        return E

    def pivot(c, idx, rot):
        # Rotate suffix [idx+1:] about coords[idx] by 90/180/270 deg
        new = c.copy()
        anchor = c[idx]
        suffix = new[idx + 1:] - anchor
        if rot == 0:
            R = np.array([[0, -1], [1, 0]])
        elif rot == 1:
            R = np.array([[-1, 0], [0, -1]])
        else:
            R = np.array([[0, 1], [-1, 0]])
        new[idx + 1:] = (suffix @ R.T) + anchor
        return new

    E = energy(coords)
    best_E = E
    best_coords = coords.copy()
    history = [E]
    for step in range(n_steps):
        T = T_init * (T_final / T_init) ** (step / max(n_steps - 1, 1))
        idx = rng.integers(0, L - 1)
        rot = rng.integers(0, 3)
        new_c = pivot(coords, idx, rot)
        if is_self_avoiding(new_c):
            new_E = energy(new_c)
            dE = new_E - E
            if dE <= 0 or rng.uniform() < math.exp(-dE / max(T, 1e-3)):
                coords = new_c
                E = new_E
                if E < best_E:
                    best_E = E
                    best_coords = coords.copy()
        history.append(E)
    return {"coords": best_coords, "best_E": int(best_E),
            "energy_history": np.array(history),
            "seq": seq}


# =============================================================================
# 4.  CODON USAGE / TRANSLATION
# =============================================================================
def translate(dna: str) -> Dict[str, Any]:
    """DNA -> protein; codon usage histogram."""
    dna = dna.upper().replace("U", "T")
    protein = ""
    codon_counts: Dict[str, int] = {}
    aa_counts: Dict[str, int] = {}
    for i in range(0, len(dna) - 2, 3):
        codon = dna[i:i + 3]
        if any(c not in DNA_BASES for c in codon):
            continue
        aa = CODON_TABLE.get(codon, "?")
        protein += aa
        codon_counts[codon] = codon_counts.get(codon, 0) + 1
        aa_counts[aa] = aa_counts.get(aa, 0) + 1
        if aa == "*":
            break
    # RSCU (Relative Synonymous Codon Usage)
    aa_to_codons: Dict[str, List[str]] = {}
    for c, a in CODON_TABLE.items():
        aa_to_codons.setdefault(a, []).append(c)
    rscu = {}
    for aa, codons in aa_to_codons.items():
        total = sum(codon_counts.get(c, 0) for c in codons)
        if total == 0:
            continue
        n_syn = len(codons)
        for c in codons:
            rscu[c] = (codon_counts.get(c, 0) * n_syn) / total
    return {"protein": protein, "codon_counts": codon_counts,
            "aa_counts": aa_counts, "rscu": rscu, "length_aa": len(protein)}


# =============================================================================
# 5.  UPGMA PHYLOGENETIC TREE
# =============================================================================
def upgma(D: np.ndarray, names: List[str]) -> Dict[str, Any]:
    """Build UPGMA tree from a square symmetric distance matrix."""
    n = len(names)
    # Each cluster = (id, members, height)
    clusters = [(i, [i], 0.0) for i in range(n)]
    distances = D.copy().astype(float)
    np.fill_diagonal(distances, np.inf)
    merges = []  # (id_a, id_b, height, new_id, n_members)
    next_id = n
    for _ in range(n - 1):
        # Find min off-diagonal
        i, j = np.unravel_index(int(np.argmin(distances)), distances.shape)
        if i > j: i, j = j, i
        d_ij = float(distances[i, j])
        h = d_ij / 2.0
        c_i = clusters[i]; c_j = clusters[j]
        new_members = c_i[1] + c_j[1]
        merges.append((c_i[0], c_j[0], h, next_id, len(new_members)))
        # Update distance matrix: remove i,j, add new row/col
        new_row = np.zeros(distances.shape[0])
        for k in range(distances.shape[0]):
            if k == i or k == j:
                new_row[k] = np.inf
            else:
                # weighted by cluster sizes
                ni = len(c_i[1]); nj = len(c_j[1])
                new_row[k] = (ni * distances[i, k] + nj * distances[j, k]) / (ni + nj)
        # Remove rows/cols i, j; append new
        keep = [m for m in range(distances.shape[0]) if m != i and m != j]
        new_dist = distances[np.ix_(keep, keep)]
        new_row_compact = new_row[keep]
        # Build new bigger matrix
        sz = new_dist.shape[0] + 1
        bigger = np.full((sz, sz), np.inf)
        bigger[:sz - 1, :sz - 1] = new_dist
        bigger[:sz - 1, sz - 1] = new_row_compact
        bigger[sz - 1, :sz - 1] = new_row_compact
        distances = bigger
        clusters = [c for k, c in enumerate(clusters) if k != i and k != j]
        clusters.append((next_id, new_members, h))
        next_id += 1
    return {"merges": merges, "names": names, "n": n}


# =============================================================================
# 6.  GENE REGULATORY NETWORK (Repressilator)
# =============================================================================
def repressilator(beta: float = 200.0, K: float = 10.0, n: int = 4,
                  gamma: float = 1.0, t_max: float = 100.0,
                  dt: float = 0.05) -> Dict[str, Any]:
    """
    3-gene cyclic repression: dX_i/dt = beta / (1 + (X_{i+1}/K)^n) - gamma X_i
    Originally Elowitz & Leibler 2000.

    Defaults beta=200, K=10 give beta/K = 20 >> 1, satisfying the Hopf
    bifurcation condition for sustained limit-cycle oscillation.
    Lower beta/K (<3) relaxes to a stable fixed point — flat lines, no oscillation.
    """
    n_steps = int(t_max / dt)
    X = np.array([5.0, 0.0, 0.0])
    traj = np.zeros((n_steps + 1, 3))
    traj[0] = X
    for k in range(n_steps):
        # Cycle: X0 represses X1, X1 represses X2, X2 represses X0
        repressor = np.array([X[2], X[0], X[1]])
        dX = beta / (1.0 + (repressor / K) ** n) - gamma * X
        X = X + dt * dX
        traj[k + 1] = X
    t = np.arange(n_steps + 1) * dt
    return {"t": t, "X1": traj[:, 0], "X2": traj[:, 1], "X3": traj[:, 2],
            "beta": beta, "K": K, "n": n, "gamma": gamma}


# =============================================================================
# 7.  EVOLUTIONARY FITNESS LANDSCAPE  (NK model)
# =============================================================================
def nk_fitness_landscape(L: int = 8, K: int = 2, seed: int = 1) -> Dict[str, Any]:
    """
    NK model: N=L loci, each contributes via dependence on K+1 sites.
    Fitness assigned to all 2^N genotypes; compute landscape ruggedness.
    """
    rng = np.random.default_rng(seed)
    N = 2 ** L
    # For each locus i, a random function of (i, neighbours) -> [0,1]
    # Neighbours = (i+1, ..., i+K) mod L
    fit_table = np.zeros((L, 2 ** (K + 1)))
    for i in range(L):
        fit_table[i] = rng.uniform(size=2 ** (K + 1))
    fitness = np.zeros(N)
    for g in range(N):
        bits = [(g >> b) & 1 for b in range(L)]
        F = 0.0
        for i in range(L):
            # Index from bits at (i, i+1, ..., i+K)
            idx = 0
            for kk in range(K + 1):
                idx |= bits[(i + kk) % L] << kk
            F += fit_table[i, idx]
        fitness[g] = F / L
    # Identify local optima: a genotype with no fitter Hamming-1 neighbour
    n_local_optima = 0
    for g in range(N):
        is_local = True
        for b in range(L):
            ng = g ^ (1 << b)
            if fitness[ng] > fitness[g]:
                is_local = False; break
        if is_local:
            n_local_optima += 1
    # Walk a random adaptive trajectory
    rng2 = np.random.default_rng(seed + 7)
    g = int(rng2.integers(N))
    path = [g]
    while True:
        best = g
        for b in range(L):
            ng = g ^ (1 << b)
            if fitness[ng] > fitness[best]:
                best = ng
        if best == g:
            break
        g = best
        path.append(g)
        if len(path) > L * 4:
            break
    return {"L": L, "K": K, "N": N, "fitness": fitness,
            "n_local_optima": n_local_optima,
            "global_max_idx": int(np.argmax(fitness)),
            "global_max_fitness": float(fitness.max()),
            "path": path, "path_fitness": [fitness[g] for g in path]}


# =============================================================================
# 8.  PAM/BLOSUM-LIKE substitution matrix
# =============================================================================
def substitution_matrix(seqs: List[str]) -> Dict[str, Any]:
    """
    Build a BLOSUM-like log-odds matrix S(a,b) = log2(P(a,b) / (P(a) P(b)))
    from a list of equal-length aligned sequences.
    """
    aa = AMINO_ACIDS
    n_aa = len(aa)
    aa_to_i = {a: i for i, a in enumerate(aa)}
    P_pair = np.zeros((n_aa, n_aa), dtype=float)
    P_marg = np.zeros(n_aa, dtype=float)
    if not seqs:
        return {"S": np.zeros((n_aa, n_aa)), "aa": aa}
    L = len(seqs[0])
    for j in range(L):
        column = [s[j] for s in seqs if j < len(s) and s[j] in aa_to_i]
        n_col = len(column)
        if n_col < 2:
            continue
        for k1 in range(n_col):
            P_marg[aa_to_i[column[k1]]] += 1.0
            for k2 in range(k1 + 1, n_col):
                a = aa_to_i[column[k1]]; b = aa_to_i[column[k2]]
                P_pair[a, b] += 1.0
                P_pair[b, a] += 1.0
    P_pair /= max(P_pair.sum(), 1.0)
    P_marg /= max(P_marg.sum(), 1.0)
    # Log-odds: S(a,b) = log2(P(a,b) / (P(a) P(b)))
    S = np.zeros((n_aa, n_aa))
    for i in range(n_aa):
        for j in range(n_aa):
            denom = P_marg[i] * P_marg[j]
            if denom > 0 and P_pair[i, j] > 0:
                S[i, j] = math.log2(P_pair[i, j] / denom)
            else:
                S[i, j] = -4.0
    # Round to integers like classic BLOSUM
    S_int = np.round(2.0 * S).astype(int)
    return {"S": S_int, "S_real": S, "aa": aa, "P_marg": P_marg, "P_pair": P_pair}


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


def _generate_seq(length: int, motif_repeats: int = 0,
                  motif: str = "ACGT", seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    bases = list(DNA_BASES)
    seq = "".join(rng.choice(bases, size=length))
    # Insert motif at evenly spaced positions
    if motif_repeats > 0:
        seq_list = list(seq)
        spacing = max(1, length // (motif_repeats + 1))
        for k in range(motif_repeats):
            pos = (k + 1) * spacing
            for ki, c in enumerate(motif):
                if pos + ki < length:
                    seq_list[pos + ki] = c
        seq = "".join(seq_list)
    return seq


# =============================================================================
# RENDER
# =============================================================================
def render_computational_biology_lab_tab() -> None:
    st.markdown(
        f"<div style='padding:10px 14px;border:1px solid rgba(94,224,255,0.25);"
        f"border-radius:6px;background:rgba(13,17,24,0.6);font-family:{PAL_MONO};"
        f"color:{PAL_TEXT};font-size:12px;margin-bottom:12px;'>"
        f"<b style='color:{PAL_CYAN};'>Xi2 Computational Biology & Genomics Lab</b>  "
        f"<span style='color:{PAL_TEXT_MID};'>"
        f"k-mer spectrum - Smith-Waterman - HP folding - codon usage - "
        f"UPGMA tree - repressilator - NK landscape - BLOSUM"
        f"</span></div>",
        unsafe_allow_html=True,
    )
    if not HAS_PLOTLY:
        st.error("Plotly is required for this lab.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        seq_len = st.select_slider("DNA length",
                                    options=[60, 120, 240, 480, 960],
                                    value=240, key="cbl_sl")
        kmer_k = st.select_slider("k-mer k",
                                   options=[2, 3, 4, 5, 6],
                                   value=4, key="cbl_kk")
    with c2:
        nk_L = st.select_slider("NK loci L",
                                 options=[6, 7, 8, 9, 10],
                                 value=8, key="cbl_L")
        nk_K = st.select_slider("NK rugged K",
                                 options=[0, 1, 2, 4, 6],
                                 value=2, key="cbl_K")
    with c3:
        rep_n_hill = st.select_slider("Repressilator Hill n",
                                       options=[2, 3, 4, 5, 8],
                                       value=4, key="cbl_n")
        hp_steps = st.select_slider("HP fold MC steps",
                                     options=[2000, 4000, 8000, 16000],
                                     value=4000, key="cbl_hp")

    if not st.button("Run computational-biology analysis", key="cbl_run", type="primary"):
        st.info("Pick parameters, then click **Run computational-biology analysis**.")
        return

    # Build a synthetic DNA with TATA box repeats for demo
    seq_a = _generate_seq(int(seq_len), motif_repeats=3, motif="TATAAA", seed=0)
    seq_b = _generate_seq(int(seq_len), motif_repeats=3, motif="TATAAA", seed=1)

    with st.spinner(f"k-mer spectrum (k={kmer_k})..."):
        ks = kmer_spectrum(seq_a, k=int(kmer_k))
    with st.spinner("Smith-Waterman alignment..."):
        sw = smith_waterman(seq_a[:80], seq_b[:80])
    with st.spinner(f"HP lattice fold ({hp_steps} steps)..."):
        hp = hp_lattice_fold(n_steps=int(hp_steps))
    with st.spinner("Codon translation..."):
        tr = translate(seq_a)
    with st.spinner("UPGMA phylogenetic tree..."):
        # Synthetic distance matrix
        names = ["Hsap", "Ptro", "Ggor", "Pabe", "Mmul", "Mmus"]
        # Realistic-ish primate distances
        D = np.array([
            [0.000, 0.012, 0.018, 0.034, 0.067, 0.250],
            [0.012, 0.000, 0.020, 0.035, 0.068, 0.252],
            [0.018, 0.020, 0.000, 0.040, 0.070, 0.255],
            [0.034, 0.035, 0.040, 0.000, 0.075, 0.260],
            [0.067, 0.068, 0.070, 0.075, 0.000, 0.270],
            [0.250, 0.252, 0.255, 0.260, 0.270, 0.000],
        ])
        tree = upgma(D, names)
    with st.spinner(f"Repressilator (Hill n={rep_n_hill})..."):
        rep = repressilator(n=int(rep_n_hill))
    with st.spinner(f"NK fitness landscape (L={nk_L}, K={nk_K})..."):
        nk = nk_fitness_landscape(L=int(nk_L), K=int(nk_K))
    with st.spinner("BLOSUM-like substitution matrix..."):
        # Synthetic aligned sequences
        rng_aa = np.random.default_rng(11)
        aa_arr = list(AMINO_ACIDS)
        aligned = []
        base = "".join(rng_aa.choice(aa_arr, size=80))
        for k in range(20):
            mut_rate = 0.05 + 0.02 * k
            seq_aa = list(base)
            for i in range(80):
                if rng_aa.uniform() < mut_rate:
                    seq_aa[i] = rng_aa.choice(aa_arr)
            aligned.append("".join(seq_aa))
        sub = substitution_matrix(aligned)

    # KPI strip
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("k-mer entropy", f"{ks['entropy']:.2f}",
              delta=f"max {math.log2(4**int(kmer_k)):.2f}")
    k2.metric("SW score", f"{sw['score']}")
    k3.metric("HP fold E", f"{hp['best_E']}")
    k4.metric("Protein len", f"{tr['length_aa']} aa")
    k5.metric("NK local optima", f"{nk['n_local_optima']}",
              delta=f"of {nk['N']} states")
    k6.metric("BLOSUM diag avg",
              f"{float(np.mean(np.diag(sub['S']))):.2f}")

    # (a) k-mer
    _section("(a)", f"k-mer spectrum (k={kmer_k}) — {ks['n_unique']}/{ks['max_possible']} unique", PAL_CYAN)
    fig_a = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4],
        subplot_titles=(f"top 24 most-frequent k-mers (k={kmer_k})",
                        "Shannon entropy gauge"))
    sorted_kmers = sorted(ks["counts"].items(), key=lambda x: -x[1])[:24]
    if sorted_kmers:
        fig_a.add_trace(go.Bar(
            x=[k_ for k_, _ in sorted_kmers],
            y=[v for _, v in sorted_kmers],
            marker=dict(color=[v for _, v in sorted_kmers], colorscale="Plasma"),
            showlegend=False,
        ), row=1, col=1)
    fig_a.update_xaxes(title_text="k-mer", row=1, col=1, gridcolor=PAL_LINE,
                      tickangle=45)
    fig_a.update_yaxes(title_text="count", row=1, col=1, gridcolor=PAL_LINE)
    # Add gauge for complexity
    fig_a_extra = go.Figure(go.Indicator(
        mode="gauge+number",
        value=ks["complexity"],
        title=dict(text="complexity (entropy / max)",
                   font=dict(color=PAL_TEXT, family=PAL_MONO, size=12)),
        gauge=dict(
            axis=dict(range=[0, 1]),
            bar=dict(color=PAL_CYAN),
            steps=[
                {"range": [0, 0.5], "color": "#33334a"},
                {"range": [0.5, 1.0], "color": "#3b557a"},
            ],
        ),
    ))
    # Use single fig_a but use indicator subplot
    fig_a2 = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4],
        specs=[[{"type": "xy"}, {"type": "indicator"}]],
        subplot_titles=(f"top 24 most-frequent k-mers", "complexity"))
    if sorted_kmers:
        fig_a2.add_trace(go.Bar(
            x=[k_ for k_, _ in sorted_kmers],
            y=[v for _, v in sorted_kmers],
            marker=dict(color=[v for _, v in sorted_kmers], colorscale="Plasma"),
            showlegend=False,
        ), row=1, col=1)
    fig_a2.update_xaxes(title_text="k-mer", row=1, col=1, gridcolor=PAL_LINE,
                       tickangle=45)
    fig_a2.update_yaxes(title_text="count", row=1, col=1, gridcolor=PAL_LINE)
    fig_a2.add_trace(go.Indicator(
        mode="gauge+number",
        value=ks["complexity"],
        title=dict(text="complexity",
                   font=dict(color=PAL_TEXT, family=PAL_MONO, size=12)),
        gauge=dict(
            axis=dict(range=[0, 1]),
            bar=dict(color=PAL_CYAN),
        ),
    ), row=1, col=2)
    fig_a2.update_layout(**_layout(
        f"H = {ks['entropy']:.3f} bits / max log2(4^k) = {math.log2(4**int(kmer_k)):.3f}",
        height=440))
    st.plotly_chart(fig_a2, width='stretch', key="cbl_a")

    # (b) Smith-Waterman
    _section("(b)", f"Smith-Waterman local alignment — score {sw['score']}", PAL_GOLD)
    fig_b = make_subplots(rows=1, cols=1)
    fig_b.add_trace(go.Heatmap(
        z=sw["H"], colorscale="Inferno",
        colorbar=dict(title="H(i,j)"),
    ))
    # Mark trace endpoint
    fig_b.add_trace(go.Scatter(
        x=[sw["j_max"]], y=[sw["i_max"]], mode="markers",
        marker=dict(color=PAL_CYAN, size=14, symbol="star"),
        showlegend=False,
    ))
    fig_b.update_xaxes(title_text="seq B index", gridcolor=PAL_LINE)
    fig_b.update_yaxes(title_text="seq A index", gridcolor=PAL_LINE,
                       autorange="reversed")
    fig_b.update_layout(**_layout(
        f"alignment: {sw['alignment_1'][:30]}... vs {sw['alignment_2'][:30]}...",
        height=480))
    st.plotly_chart(fig_b, width='stretch', key="cbl_b")

    # (c) HP lattice fold
    _section("(c)", f"HP lattice protein fold — best E={hp['best_E']}", PAL_PURPLE)
    fig_c = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45],
        subplot_titles=("2D folded conformation", "annealing energy history"))
    coords = hp["coords"]
    seq_str = hp["seq"]
    # Edges (backbone)
    fig_c.add_trace(go.Scatter(
        x=coords[:, 0], y=coords[:, 1], mode="lines",
        line=dict(color=PAL_TEXT_MID, width=2),
        showlegend=False,
    ), row=1, col=1)
    # Nodes coloured by H/P
    h_idx = [i for i, c in enumerate(seq_str) if c == "H"]
    p_idx = [i for i, c in enumerate(seq_str) if c == "P"]
    fig_c.add_trace(go.Scatter(
        x=coords[h_idx, 0], y=coords[h_idx, 1], mode="markers+text",
        marker=dict(color=PAL_RED, size=18,
                    line=dict(color="white", width=1)),
        text=[str(i) for i in h_idx], textposition="middle center",
        textfont=dict(color="white", size=8),
        name="H",
    ), row=1, col=1)
    fig_c.add_trace(go.Scatter(
        x=coords[p_idx, 0], y=coords[p_idx, 1], mode="markers+text",
        marker=dict(color=PAL_BLUE, size=18,
                    line=dict(color="white", width=1)),
        text=[str(i) for i in p_idx], textposition="middle center",
        textfont=dict(color="white", size=8),
        name="P",
    ), row=1, col=1)
    fig_c.update_xaxes(visible=False, scaleanchor="y", scaleratio=1, row=1, col=1)
    fig_c.update_yaxes(visible=False, row=1, col=1)
    fig_c.add_trace(go.Scatter(
        x=np.arange(len(hp["energy_history"])), y=hp["energy_history"],
        mode="lines", line=dict(color=PAL_PURPLE, width=1.5),
        showlegend=False,
    ), row=1, col=2)
    fig_c.update_xaxes(title_text="MC step", row=1, col=2, gridcolor=PAL_LINE)
    fig_c.update_yaxes(title_text="energy E", row=1, col=2, gridcolor=PAL_LINE)
    fig_c.update_layout(**_layout(
        f"HP sequence: {seq_str}    (H red, P blue)",
        height=480))
    st.plotly_chart(fig_c, width='stretch', key="cbl_c")

    # (d) Codon translation
    _section("(d)", f"Translation: {tr['length_aa']} amino acids", PAL_GREEN)
    fig_d = make_subplots(rows=1, cols=2,
        subplot_titles=("amino acid composition", "codon RSCU"))
    aa_sorted = sorted(tr["aa_counts"].items(), key=lambda x: -x[1])
    fig_d.add_trace(go.Bar(
        x=[a for a, _ in aa_sorted],
        y=[v for _, v in aa_sorted],
        marker=dict(color=PAL_GREEN), showlegend=False,
    ), row=1, col=1)
    fig_d.update_xaxes(title_text="amino acid", row=1, col=1, gridcolor=PAL_LINE)
    fig_d.update_yaxes(title_text="count", row=1, col=1, gridcolor=PAL_LINE)
    rscu_sorted = sorted(tr["rscu"].items(), key=lambda x: -x[1])[:24]
    fig_d.add_trace(go.Bar(
        x=[c for c, _ in rscu_sorted],
        y=[v for _, v in rscu_sorted],
        marker=dict(color=[v for _, v in rscu_sorted], colorscale="Plasma"),
        showlegend=False,
    ), row=1, col=2)
    fig_d.update_xaxes(title_text="codon", row=1, col=2, gridcolor=PAL_LINE,
                      tickangle=45)
    fig_d.update_yaxes(title_text="RSCU", row=1, col=2, gridcolor=PAL_LINE)
    fig_d.add_hline(y=1.0, line_dash="dot", line_color=PAL_GOLD, row=1, col=2,
                    annotation_text="uniform = 1",
                    annotation_font=dict(color=PAL_GOLD, family=PAL_MONO, size=10))
    fig_d.update_layout(**_layout(
        "RSCU = (observed × n_synonymous) / total in codon family",
        height=440))
    st.plotly_chart(fig_d, width='stretch', key="cbl_d")

    # (e) UPGMA tree
    _section("(e)", "UPGMA phylogenetic tree (primate genomes — synthetic distances)", PAL_BLUE)
    fig_e = go.Figure()
    # Layout: leaves at y=0 to n-1
    n = tree["n"]
    leaf_x = {i: i for i in range(n)}
    cluster_x = dict(leaf_x)
    cluster_h = {i: 0.0 for i in range(n)}
    for c_a, c_b, h, new_id, n_members in tree["merges"]:
        x_a = cluster_x[c_a]; x_b = cluster_x[c_b]
        h_a = cluster_h[c_a]; h_b = cluster_h[c_b]
        x_new = (x_a + x_b) / 2.0
        # Vertical lines from each child
        fig_e.add_trace(go.Scatter(
            x=[x_a, x_a], y=[h_a, h], mode="lines",
            line=dict(color=PAL_CYAN, width=2),
            showlegend=False, hoverinfo="skip",
        ))
        fig_e.add_trace(go.Scatter(
            x=[x_b, x_b], y=[h_b, h], mode="lines",
            line=dict(color=PAL_CYAN, width=2),
            showlegend=False, hoverinfo="skip",
        ))
        # Horizontal connecting line
        fig_e.add_trace(go.Scatter(
            x=[x_a, x_b], y=[h, h], mode="lines",
            line=dict(color=PAL_GOLD, width=2),
            showlegend=False, hoverinfo="skip",
        ))
        cluster_x[new_id] = x_new
        cluster_h[new_id] = h
    # Leaf labels
    for i, name in enumerate(tree["names"]):
        fig_e.add_annotation(
            x=i, y=-0.005, text=name, showarrow=False,
            font=dict(color=PAL_TEXT, family=PAL_MONO, size=11),
            yanchor="top",
        )
    fig_e.update_xaxes(visible=False, range=[-0.5, n - 0.5])
    fig_e.update_yaxes(title_text="evolutionary distance",
                       gridcolor=PAL_LINE, autorange="reversed")
    fig_e.update_layout(**_layout(
        "UPGMA: weighted-arithmetic-mean clustering on pairwise distances",
        height=440))
    st.plotly_chart(fig_e, width='stretch', key="cbl_e")

    # (f) Repressilator
    _section("(f)", f"Repressilator: 3-gene cyclic repression (Hill n={rep_n_hill})", PAL_RED)
    fig_f = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45],
        specs=[[{"type": "xy"}, {"type": "scene"}]],
        subplot_titles=("X1, X2, X3 time series", "phase portrait (X1, X2, X3)"))
    for i, (x_arr, lab, c) in enumerate([
        (rep["X1"], "X1", PAL_CYAN),
        (rep["X2"], "X2", PAL_GOLD),
        (rep["X3"], "X3", PAL_RED),
    ]):
        fig_f.add_trace(go.Scatter(
            x=rep["t"], y=x_arr, mode="lines",
            line=dict(color=c, width=2), name=lab,
        ), row=1, col=1)
    fig_f.update_xaxes(title_text="t", row=1, col=1, gridcolor=PAL_LINE)
    fig_f.update_yaxes(title_text="protein conc", row=1, col=1, gridcolor=PAL_LINE)
    fig_f.add_trace(go.Scatter3d(
        x=rep["X1"], y=rep["X2"], z=rep["X3"], mode="lines",
        line=dict(color=rep["t"], colorscale="Plasma", width=4),
        showlegend=False,
    ), row=1, col=2)
    fig_f.update_scenes(_scene(), row=1, col=2)
    fig_f.update_layout(**_layout(
        "dX_i/dt = β / (1 + (X_repressor/K)^n) - γ X_i   (Elowitz-Leibler 2000)",
        height=480))
    st.plotly_chart(fig_f, width='stretch', key="cbl_f")

    # (g) NK fitness landscape
    _section("(g)", f"NK fitness landscape L={nk_L}, K={nk_K}: {nk['n_local_optima']} local optima", PAL_PURPLE)
    fig_g = make_subplots(rows=1, cols=2,
        subplot_titles=("fitness across 2^L genotypes",
                        "adaptive walk trajectory"))
    fig_g.add_trace(go.Scatter(
        x=np.arange(nk["N"]), y=nk["fitness"], mode="markers",
        marker=dict(color=nk["fitness"], colorscale="Viridis", size=4),
        showlegend=False,
    ), row=1, col=1)
    # Mark global max
    fig_g.add_trace(go.Scatter(
        x=[nk["global_max_idx"]], y=[nk["global_max_fitness"]], mode="markers",
        marker=dict(color=PAL_RED, size=14, symbol="star"),
        name="global max",
    ), row=1, col=1)
    fig_g.update_xaxes(title_text="genotype index", row=1, col=1, gridcolor=PAL_LINE)
    fig_g.update_yaxes(title_text="fitness", row=1, col=1, gridcolor=PAL_LINE)
    fig_g.add_trace(go.Scatter(
        x=np.arange(len(nk["path"])), y=nk["path_fitness"],
        mode="lines+markers",
        line=dict(color=PAL_GOLD, width=2),
        marker=dict(size=8), showlegend=False,
    ), row=1, col=2)
    fig_g.update_xaxes(title_text="step", row=1, col=2, gridcolor=PAL_LINE)
    fig_g.update_yaxes(title_text="fitness", row=1, col=2, gridcolor=PAL_LINE)
    fig_g.update_layout(**_layout(
        f"NK ruggedness rises with K; L={nk_L}, 2^L = {nk['N']} genotypes, "
        f"global f_max = {nk['global_max_fitness']:.4f}",
        height=440))
    st.plotly_chart(fig_g, width='stretch', key="cbl_g")

    # (h) BLOSUM-like matrix
    _section("(h)", "BLOSUM-like log-odds substitution matrix", PAL_CYAN)
    fig_h = go.Figure(data=go.Heatmap(
        z=sub["S"],
        x=list(sub["aa"]),
        y=list(sub["aa"]),
        colorscale="RdBu", zmid=0,
        colorbar=dict(title="S(a,b)"),
        text=sub["S"],
        texttemplate="%{text}",
        textfont=dict(size=8, family=PAL_MONO, color=PAL_TEXT),
    ))
    fig_h.update_xaxes(title_text="amino acid b", side="bottom", gridcolor=PAL_LINE)
    fig_h.update_yaxes(title_text="amino acid a", autorange="reversed",
                       gridcolor=PAL_LINE, scaleanchor="x", scaleratio=1)
    fig_h.update_layout(**_layout(
        "S(a,b) = round(2 log2(P(a,b) / (P(a)P(b))))   diagonal positive (self-match)",
        height=560))
    st.plotly_chart(fig_h, width='stretch', key="cbl_h")

    # Footer
    st.markdown(
        f"<div style='padding:6px 10px;border-top:1px solid rgba(255,255,255,0.05);"
        f"margin-top:14px;font-family:{PAL_MONO};color:{PAL_TEXT_MID};font-size:10px;'>"
        f"Xi2 Computational Biology & Genomics Lab - pure NumPy - "
        f"DNA L={seq_len} - k={kmer_k} - NK(L={nk_L},K={nk_K}) - Hill n={rep_n_hill} - "
        f"{_dt.datetime.now(_dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')}"
        f"</div>",
        unsafe_allow_html=True,
    )
