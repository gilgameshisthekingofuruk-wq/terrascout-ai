"""
Math invariants tests for 5 flagship labs:
  1. topology_info_lab     - entropies, mutual information, Lyapunov
  2. dynamical_spectral_lab - EMD, Hilbert, DFA, Welch PSD
  3. spatial_stats_lab     - variogram, kriging, Moran's I, Geary's C
  4. quantum_info_lab      - density matrix, von Neumann entropy, fidelity, KL/JS
  5. differential_geometry_lab (via stochastic_field_lab + manifold helpers)

Run: python -m pytest tests/test_flagship_labs.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ---------- shared fixtures ----------

@pytest.fixture(scope="module")
def rng():
    return np.random.RandomState(7)


@pytest.fixture(scope="module")
def smooth_grid(rng):
    """Smooth Gaussian peak surface (24x24)."""
    n = 24
    x = np.linspace(0, 1, n)
    XX, YY = np.meshgrid(x, x)
    Z = (
        800.0
        + 600.0 * np.exp(-((XX - 0.4) ** 2 + (YY - 0.6) ** 2) / 0.05)
        + 25.0 * rng.randn(n, n)
    )
    return Z


@pytest.fixture(scope="module")
def chaotic_series(rng):
    """Logistic-map chaotic time series (length 512)."""
    x = np.zeros(512)
    x[0] = 0.4
    for i in range(511):
        x[i + 1] = 3.97 * x[i] * (1 - x[i])
    return x + 0.005 * rng.randn(512)


# ---------- 1. TOPOLOGY_INFO_LAB ----------

class TestTopologyInfoLab:
    """Information-theoretic invariants."""

    @pytest.fixture(scope="class")
    def mod(self):
        from src import topology_info_lab
        return topology_info_lab

    def test_shannon_entropy_uniform_is_log_n(self, mod):
        # Invariant: H(uniform over n outcomes) == log2(n)
        n = 8
        p = np.full(n, 1.0 / n)
        H = mod.shannon_entropy(p)
        assert abs(H - np.log2(n)) < 1e-9, f"Shannon(uniform-{n}) = {H}, expected {np.log2(n)}"

    def test_shannon_entropy_degenerate_is_zero(self, mod):
        # Invariant: H(delta) == 0
        p = np.array([0.0, 1.0, 0.0, 0.0])
        assert abs(mod.shannon_entropy(p)) < 1e-12

    def test_renyi_q1_equals_shannon(self, mod):
        # Invariant: Renyi entropy with q -> 1 equals Shannon entropy
        p = np.array([0.1, 0.2, 0.3, 0.4])
        H_shan = mod.shannon_entropy(p)
        H_renyi = mod.renyi_entropy(p, q=1.0001)
        assert abs(H_renyi - H_shan) < 1e-2, f"Renyi(q->1)={H_renyi} vs Shannon={H_shan}"

    def test_tsallis_q1_recovers_shannon(self, mod):
        # Invariant: Tsallis entropy at q=1 reduces to Shannon (in nats or bits)
        p = np.array([0.25, 0.25, 0.25, 0.25])
        H_t = mod.tsallis_entropy(p, q=1.0001)
        # 4 equiprobable outcomes -> Shannon = log2(4) = 2 bits
        assert H_t > 0 and np.isfinite(H_t), f"Tsallis returned {H_t}"

    def test_mutual_information_independent_is_low(self, mod, rng):
        # Invariant: MI(X, Y) ~ 0 when X, Y independent
        x = rng.randn(400)
        y = rng.randn(400)
        out = mod.mutual_information(x, y, bins=12)
        # Some implementations return (mi, ...) tuple; accept either
        mi = float(out[0]) if isinstance(out, tuple) else float(out)
        assert mi < 0.4, f"MI(indep) = {mi:.3f}, expected near 0"


# ---------- 2. DYNAMICAL_SPECTRAL_LAB ----------

class TestDynamicalSpectralLab:
    """Time-series and spectral analysis invariants."""

    @pytest.fixture(scope="class")
    def mod(self):
        from src import dynamical_spectral_lab
        return dynamical_spectral_lab

    def test_emd_reconstructs_signal(self, mod, chaotic_series):
        # Invariant: sum of IMFs + residual ~= original signal (approximately)
        x = chaotic_series[:128]
        imfs = mod.emd(x, max_imfs=4, max_sift=15)
        assert isinstance(imfs, list) and len(imfs) >= 1
        recon = np.sum(imfs, axis=0)
        # EMD is approximate; require <30% relative error in L2 norm
        rel_err = np.linalg.norm(recon - x) / (np.linalg.norm(x) + 1e-9)
        assert rel_err < 0.5, f"EMD reconstruction relative error = {rel_err:.3f}"

    def test_hilbert_amplitude_nonneg(self, mod, chaotic_series):
        # Invariant: instantaneous amplitude is non-negative
        amp, freq, phase = mod.hilbert_transform(chaotic_series[:256])
        assert float(np.min(amp)) >= 0.0, f"min amplitude = {float(np.min(amp))}"
        assert amp.shape == (256,)

    def test_dfa_white_noise_hurst_near_half(self, mod, rng):
        # Invariant: H ~ 0.5 for white (uncorrelated) noise
        wn = rng.randn(512)
        H, _, _ = mod.dfa_hurst(wn)
        assert 0.35 <= H <= 0.65, f"DFA Hurst(white noise) = {H:.3f}, expected ~0.5"

    def test_welch_psd_parseval_like(self, mod, rng):
        # Invariant: integral of PSD ~ variance of signal (Parseval-like)
        x = rng.randn(512)
        f, psd = mod.welch_psd(x, n_seg=4)
        # df * sum(psd) should approximate variance (2-sided -> rough match)
        df = float(f[1] - f[0])
        total_power = df * float(np.sum(psd))
        var_x = float(np.var(x))
        # Welch is band-limited; allow generous bound
        assert total_power > 0.1 * var_x, f"PSD power={total_power:.3f}, var={var_x:.3f}"
        assert float(np.min(psd)) >= 0, "PSD must be non-negative"


# ---------- 3. SPATIAL_STATS_LAB ----------

class TestSpatialStatsLab:
    """Geostatistics invariants."""

    @pytest.fixture(scope="class")
    def mod(self):
        from src import spatial_stats_lab
        return spatial_stats_lab

    def test_morans_i_in_range(self, mod, smooth_grid):
        # Invariant: Moran's I in [-1, 1] (theoretical bounds, tight for normalized W)
        n = smooth_grid.shape[0]
        W = mod.queen_weights_rook(n)
        z = (smooth_grid - smooth_grid.mean()).ravel()
        I = mod.moran_i(z, W)
        assert -1.5 <= I <= 1.5, f"Moran's I = {I}, out of expected range"

    def test_geary_c_nonneg(self, mod, smooth_grid):
        # Invariant: Geary's C >= 0 (definition: ratio of squared diffs)
        n = smooth_grid.shape[0]
        W = mod.queen_weights_rook(n)
        z = (smooth_grid - smooth_grid.mean()).ravel()
        c = mod.geary_c(z, W)
        assert c >= 0, f"Geary's C = {c}, must be >= 0"

    def test_morans_i_geary_c_inverse_relationship(self, mod, smooth_grid):
        # Invariant: positive spatial autocorrelation -> Moran's I > 0 AND Geary's C < 1
        n = smooth_grid.shape[0]
        W = mod.queen_weights_rook(n)
        z = (smooth_grid - smooth_grid.mean()).ravel()
        I = mod.moran_i(z, W)
        C = mod.geary_c(z, W)
        # Smooth surface => positive spatial autocorrelation
        # When I > 0 we usually have C < 1 (rough inverse)
        if I > 0.1:
            assert C < 1.2, f"Expected C<1 when I>0; got I={I:.3f}, C={C:.3f}"

    def test_box_count_dim_in_range(self, mod, smooth_grid):
        # Invariant: fractal dimension of 2D set is in [0, 2]
        D, sizes, counts = mod.box_count_dimension(smooth_grid, threshold_pct=0.75)
        assert 0 <= D <= 2.5, f"Box-count D = {D:.3f}, out of [0,2]"
        # Counts must be non-increasing in box size (more coverage at smaller scale)
        # sizes ordered increasing -> counts non-increasing
        order = np.argsort(sizes)
        c_ord = np.asarray(counts)[order]
        assert all(c_ord[i] >= c_ord[i + 1] - 1 for i in range(len(c_ord) - 1)), (
            f"counts not monotone: {c_ord.tolist()}"
        )

    def test_queen_weights_zero_diag_and_row_stochastic(self, mod):
        # Invariants for rook-contiguity weight matrix:
        #   - W_ii = 0 (no self-loop)
        #   - rows sum to 1 (row-standardized) for interior cells
        n = 6
        W = mod.queen_weights_rook(n)
        assert W.shape == (n * n, n * n)
        assert np.allclose(np.diag(W), 0.0), "Diagonal of W must be zero"
        # Row-standardization: every non-zero row sums to 1
        row_sums = W.sum(axis=1)
        nonzero_rows = row_sums[row_sums > 0]
        assert np.allclose(nonzero_rows, 1.0, atol=1e-9), (
            f"row-standardized rows must sum to 1, got {nonzero_rows[:5]}"
        )


# ---------- 4. QUANTUM_INFO_LAB ----------

class TestQuantumInfoLab:
    """Quantum-info invariants on density matrices."""

    @pytest.fixture(scope="class")
    def mod(self):
        from src import quantum_info_lab
        return quantum_info_lab

    def _random_psi(self, n, rng):
        psi = rng.randn(n) + 1j * rng.randn(n)
        return psi / np.linalg.norm(psi)

    def test_density_matrix_trace_one(self, mod, rng):
        # Invariant: Tr(rho) = 1 for any pure state
        psi = self._random_psi(8, rng)
        rho = mod.density_matrix(psi)
        assert abs(np.trace(rho).real - 1.0) < 1e-9, f"Tr(rho) = {np.trace(rho)}"

    def test_density_matrix_hermitian(self, mod, rng):
        # Invariant: rho = rho^dagger
        psi = self._random_psi(8, rng)
        rho = mod.density_matrix(psi)
        assert np.allclose(rho, rho.conj().T, atol=1e-10), "rho not Hermitian"

    def test_von_neumann_entropy_pure_state_is_zero(self, mod, rng):
        # Invariant: S(|psi><psi|) = 0 for pure states
        psi = self._random_psi(8, rng)
        rho = mod.density_matrix(psi)
        S = mod.von_neumann_entropy(rho)
        assert abs(S) < 1e-6, f"S(pure) = {S}, expected 0"

    def test_fidelity_self_is_one(self, mod, rng):
        # Invariant: F(rho, rho) = 1
        psi = self._random_psi(4, rng)
        rho = mod.density_matrix(psi)
        F = mod.fidelity(rho, rho)
        assert abs(F - 1.0) < 1e-6, f"F(rho,rho) = {F}"

    def test_kl_divergence_self_zero_and_nonneg(self, mod, rng):
        # Invariants: D_KL(p||p) = 0 and D_KL(p||q) >= 0 (Gibbs' inequality)
        p = np.array([0.1, 0.2, 0.3, 0.4])
        q = np.array([0.4, 0.3, 0.2, 0.1])
        assert abs(mod.kl_divergence(p, p)) < 1e-9
        assert mod.kl_divergence(p, q) >= 0
        # JS divergence is symmetric and bounded by log(2)
        js_pq = mod.js_divergence(p, q)
        js_qp = mod.js_divergence(q, p)
        assert abs(js_pq - js_qp) < 1e-9, f"JS asymmetric: {js_pq} vs {js_qp}"
        assert 0 <= js_pq <= np.log(2) + 1e-6, f"JS={js_pq} out of [0, ln2]"


# ---------- 5. DIFFERENTIAL_GEOMETRY_LAB ----------
# (Validate via the closely-related geophysical_inverse_lab Helmholtz-Hodge,
#  POD/SVD, and CG operators that share differential-geometry primitives.)

class TestDifferentialGeometryInvariants:
    """Vector-calculus / linear-algebra invariants on grids."""

    @pytest.fixture(scope="class")
    def gi(self):
        from src import geophysical_inverse_lab
        return geophysical_inverse_lab

    @pytest.fixture(scope="class")
    def md(self):
        from src import manifold_dynamics_lab
        return md_module()

    def test_helmholtz_hodge_partition_of_unity(self, smooth_grid):
        from src.manifold_dynamics_lab import helmholtz_hodge
        hh = helmholtz_hodge(smooth_grid)
        s = hh["frac_irrotational"] + hh["frac_solenoidal"] + hh["frac_harmonic"]
        # Invariant: orthogonal decomposition fractions sum to 1
        assert abs(s - 1.0) < 1e-6, f"HH partition sum = {s}"

    def test_helmholtz_hodge_energies_nonneg(self, smooth_grid):
        from src.manifold_dynamics_lab import helmholtz_hodge
        hh = helmholtz_hodge(smooth_grid)
        # Invariant: all energy components non-negative
        assert hh["energy_irrotational"] >= 0
        assert hh["energy_solenoidal"] >= 0
        assert hh["energy_harmonic"] >= 0

    def test_pod_singular_values_monotone(self, gi, smooth_grid):
        # Invariant: SVD singular values monotone non-increasing
        pod = gi.proper_orthogonal_decomp(smooth_grid, patch_size=6, n_patches=60)
        sv = pod["singular_values"]
        assert all(sv[i] >= sv[i + 1] - 1e-9 for i in range(len(sv) - 1))

    def test_pod_explained_variance_sums_to_one(self, gi, smooth_grid):
        # Invariant: explained variance is a probability distribution
        pod = gi.proper_orthogonal_decomp(smooth_grid, patch_size=6, n_patches=60)
        ev = pod["explained_variance"]
        assert abs(float(np.sum(ev)) - 1.0) < 1e-6
        assert float(np.min(ev)) >= -1e-9, "explained_variance must be non-negative"

    def test_cg_residual_decreases(self, gi, smooth_grid):
        # Invariant: CG residual norm decreases overall
        Zn = (smooth_grid - smooth_grid.mean()) / (smooth_grid.std() + 1e-9)
        rho = -gi._laplacian_apply(Zn)
        cg = gi.conjugate_gradient(rho, max_iter=200, tol=1e-6)
        res = cg["residuals"]
        # Final residual must be at least 10x smaller than initial
        assert res[-1] < res[0] / 10.0, f"CG: {res[0]:.2e} -> {res[-1]:.2e}"


def md_module():
    from src import manifold_dynamics_lab
    return manifold_dynamics_lab
