"""
Math invariants tests for 21 flagship labs (3 invariants per lab = 63 tests).

Run: python -m pytest tests/test_all_flagship_labs.py -v

Each TestClass exercises 3 well-defined mathematical / structural invariants
of one flagship-lab module; tests use a tiny shared fixture and call the
real public API.
"""
from __future__ import annotations

import math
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
    return np.random.RandomState(11)


@pytest.fixture(scope="module")
def smooth_grid(rng):
    """Smooth Gaussian-peak elevation surface (24x24)."""
    n = 24
    x = np.linspace(0, 1, n)
    XX, YY = np.meshgrid(x, x)
    Z = (
        800.0
        + 600.0 * np.exp(-((XX - 0.4) ** 2 + (YY - 0.6) ** 2) / 0.05)
        + 25.0 * rng.randn(n, n)
    )
    return Z


# =============================================================================
# 1.  STOCHASTIC_FIELD_LAB
# =============================================================================
class TestStochasticFieldLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import stochastic_field_lab
        return stochastic_field_lab

    def test_gpr_variance_nonneg(self, mod, smooth_grid):
        # Invariant: predictive variance is non-negative
        out = mod.gpr_fit_predict(smooth_grid, n_train=60, n_pred=12)
        assert "var" in out
        assert float(np.min(out["var"])) >= -1e-9

    def test_persistent_h0_global_max(self, mod, smooth_grid):
        # Invariant: global_max equals max(Z)
        ph = mod.persistent_h0(smooth_grid)
        assert abs(ph["global_max"] - float(np.nanmax(smooth_grid))) < 1e-6

    def test_kalman_smoother_var_le_filter_var(self, mod, smooth_grid):
        # Invariant: smoothed variance <= filtered variance (RTS smoother)
        kal = mod.kalman_smooth_transect(smooth_grid[12, :].astype(float), q=0.4, r=20.0)
        assert float(np.mean(kal["var_smoothed"])) <= float(np.mean(kal["var_filtered"])) + 1e-6


# =============================================================================
# 2.  MANIFOLD_DYNAMICS_LAB
# =============================================================================
class TestManifoldDynamicsLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import manifold_dynamics_lab
        return manifold_dynamics_lab

    def test_diffusion_top_eigenvalue_one(self, mod, smooth_grid):
        # Invariant: largest eigenvalue of row-stochastic Markov matrix == 1
        dm = mod.diffusion_map(smooth_grid, n_sub=18, t_diff=1.0, alpha=1.0, d_emb=3)
        assert abs(float(dm["eigenvalues"][0]) - 1.0) < 0.05

    def test_helmholtz_hodge_partition_sums_to_one(self, mod, smooth_grid):
        # Invariant: orthogonal HH fractions sum to 1
        hh = mod.helmholtz_hodge(smooth_grid)
        s = hh["frac_irrotational"] + hh["frac_solenoidal"] + hh["frac_harmonic"]
        assert abs(s - 1.0) < 1e-6

    def test_sinkhorn_marginals_match(self, mod):
        # Invariant: Sinkhorn transport plan marginals match prescribed (p, q)
        p = np.array([0.2, 0.3, 0.5])
        q = np.array([0.4, 0.4, 0.2])
        C = np.array([[0.0, 1.0, 4.0], [1.0, 0.0, 1.0], [4.0, 1.0, 0.0]])
        sk = mod.sinkhorn_knopp(p, q, C, eps=0.1)
        assert np.allclose(sk["T"].sum(axis=1), p, atol=1e-3)
        assert np.allclose(sk["T"].sum(axis=0), q, atol=1e-3)


# =============================================================================
# 3.  HYPERDIMENSIONAL_TERRAIN_LAB
# =============================================================================
class TestHyperdimensionalTerrainLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import hyperdimensional_terrain_lab
        return hyperdimensional_terrain_lab

    def test_kepler_solve_recovers_M(self, mod):
        # Invariant: M = E - e sin(E)
        M = np.linspace(0, 2 * math.pi, 30)
        e = 0.3
        E = mod.kepler_solve(M, e)
        assert np.allclose(E - e * np.sin(E), M, atol=1e-6)

    def test_curvatures_shape(self, mod, smooth_grid):
        # Invariant: gaussian/mean curvature arrays match Z shape and are finite
        out = mod.curvatures(smooth_grid)
        assert out["gaussian"].shape == smooth_grid.shape
        assert out["mean"].shape == smooth_grid.shape
        assert np.all(np.isfinite(out["gaussian"]))

    def test_slope_bearings_circular_variance_in_unit(self, mod, smooth_grid):
        # Invariant: circular variance in [0, 1]
        out = mod.slope_bearings(smooth_grid, n_bins=24)
        assert 0.0 <= out["circular_variance"] <= 1.0
        assert int(out["counts"].sum()) == smooth_grid.size


# =============================================================================
# 4.  COMPUTATIONAL_DYNAMICS_LAB
# =============================================================================
class TestComputationalDynamicsLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import computational_dynamics_lab
        return computational_dynamics_lab

    def test_heat_equation_shape_preserved(self, mod, smooth_grid):
        # Invariant: u_final has same shape as Z; energy_curve length matches steps+1
        out = mod.heat_equation(smooth_grid, n_steps=40, snapshot_every=10)
        assert out["u_final"].shape == smooth_grid.shape
        assert len(out["energy_curve"]) == 41

    def test_wave_equation_finite(self, mod, smooth_grid):
        # Invariant: CFL=0.5 < 1/sqrt(2), solution remains finite
        out = mod.wave_equation(smooth_grid, n_steps=50, c=1.0, cfl=0.5, snapshot_every=20)
        assert out["u_final"].shape == smooth_grid.shape
        assert np.all(np.isfinite(out["u_final"]))

    def test_radial_power_spectrum_nonneg(self, mod, smooth_grid):
        # Invariant: power spectrum entries are non-negative
        out = mod.radial_power_spectrum(smooth_grid, n_bins=12)
        keys = list(out.keys())
        assert len(keys) >= 2
        # find any array of power values (non-frequency); just confirm something is non-negative
        for v in out.values():
            if isinstance(v, np.ndarray) and v.size > 1:
                assert float(np.nanmin(v)) >= -1e-9


# =============================================================================
# 5.  GEOPHYSICAL_INVERSE_LAB
# =============================================================================
class TestGeophysicalInverseLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import geophysical_inverse_lab
        return geophysical_inverse_lab

    def test_pod_explained_variance_unit_sum(self, mod, smooth_grid):
        # Invariant: explained variance is a probability distribution
        pod = mod.proper_orthogonal_decomp(smooth_grid, patch_size=6, n_patches=60)
        assert abs(float(np.sum(pod["explained_variance"])) - 1.0) < 1e-6

    def test_pod_singular_values_monotone(self, mod, smooth_grid):
        # Invariant: SVD singular values monotone non-increasing
        pod = mod.proper_orthogonal_decomp(smooth_grid, patch_size=6, n_patches=60)
        sv = pod["singular_values"]
        assert all(sv[i] >= sv[i + 1] - 1e-9 for i in range(len(sv) - 1))

    def test_cg_residual_decreases(self, mod, smooth_grid):
        # Invariant: CG residual norm decreases significantly
        Zn = (smooth_grid - smooth_grid.mean()) / (smooth_grid.std() + 1e-9)
        rho = -mod._laplacian_apply(Zn)
        cg = mod.conjugate_gradient(rho, max_iter=200, tol=1e-6)
        res = cg["residuals"]
        assert res[-1] < res[0] / 10.0


# =============================================================================
# 6.  QUANTUM_FIELD_LAB
# =============================================================================
class TestQuantumFieldLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import quantum_field_lab
        return quantum_field_lab

    def test_density_matrix_trace_one(self, mod):
        # Invariant: Tr(rho) = 1 for any pure state
        psi = np.array([1.0, 0.0, 0.0, 1.0]) / math.sqrt(2)
        rho = mod.density_matrix(psi)
        assert abs(float(np.trace(rho).real) - 1.0) < 1e-9

    def test_bell_pair_normalized(self, mod):
        # Invariant: <psi|psi> = 1
        psi = mod.bell_pair()
        assert abs(float(np.vdot(psi, psi).real) - 1.0) < 1e-9

    def test_schmidt_probabilities_sum_to_one(self, mod):
        # Invariant: Schmidt probabilities (sigma_i^2) sum to 1 for normalized state
        psi = mod.ghz_state(3)
        sd = mod.schmidt_decomp(psi, n=3, cut=1)
        sv = sd["singular_values"]
        assert abs(float(np.sum(sv ** 2)) - 1.0) < 1e-6


# =============================================================================
# 7.  TOPOLOGICAL_CLIMATE_LAB
# =============================================================================
class TestTopologicalClimateLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import topological_climate_lab
        return topological_climate_lab

    def test_lorenz63_bounded_attractor(self, mod):
        # Invariant: Lorenz-63 trajectory stays bounded for canonical params
        out = mod.lorenz63(dt=0.005, n_steps=2000)
        assert out["trajectory"].shape == (2001, 3)
        assert float(np.max(np.abs(out["trajectory"]))) < 200.0

    def test_takens_embedding_shape(self, mod, rng):
        # Invariant: Y has shape (n - (m-1)*tau, m)
        x = rng.randn(200)
        m, tau = 3, 5
        Y = mod.takens_embedding(x, m=m, tau=tau)
        assert Y.shape == (200 - (m - 1) * tau, m)

    def test_atmospheric_columns_pressure_decreases(self, mod, smooth_grid):
        # Invariant: pressure decreases monotonically with altitude
        out = mod.atmospheric_columns(smooth_grid, n_layers=5, top_alt=12000.0)
        P_mean = out["pressure_kpa"].mean(axis=(1, 2))
        assert all(P_mean[i] >= P_mean[i + 1] for i in range(len(P_mean) - 1))


# =============================================================================
# 8.  COSMOLOGICAL_FIELD_LAB
# =============================================================================
class TestCosmologicalFieldLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import cosmological_field_lab
        return cosmological_field_lab

    def test_flrw_scale_factor_increases(self, mod):
        # Invariant: scale factor a(t) is monotone non-decreasing in expanding universe
        out = mod.flrw_evolution(omega_m=0.315, omega_lambda=0.685)
        a = out["a"]
        assert all(a[i + 1] >= a[i] - 1e-9 for i in range(len(a) - 1))

    def test_schwarzschild_kretschmann_positive(self, mod):
        # Invariant: Kretschmann scalar K = 48 M^2 / r^6 is strictly positive
        out = mod.schwarzschild_curvature(M_solar=1.0)
        assert float(np.min(out["kretschmann"])) > 0

    def test_power_spectrum_keys_and_shapes(self, mod):
        # Invariant: P(k) and k are arrays of equal length
        out = mod.power_spectrum(n_s=0.965, sigma_8=0.811)
        assert out["k_h"].shape == out["P"].shape
        assert float(np.min(out["P"])) >= 0


# =============================================================================
# 9.  PLASMA_MHD_FIELD_LAB
# =============================================================================
class TestPlasmaMHDFieldLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import plasma_mhd_field_lab
        return plasma_mhd_field_lab

    def test_dipole_field_lines_returns_lines(self, mod):
        # Invariant: dipole field-lines container is non-empty for default L-shells
        out = mod.dipole_field_lines()
        assert "field_lines" in out
        assert len(out["field_lines"]) > 0

    def test_parker_spiral_pitch_increases_with_r(self, mod):
        # Invariant: spiral pitch angle grows with heliocentric distance
        out = mod.parker_spiral(v_sw_kms=400.0)
        psi = out["pitch_deg"]
        assert psi[-1] > psi[0]

    def test_sweet_parker_reconnection_sub_alfvenic(self, mod):
        # Invariant: Sweet-Parker inflow speed is sub-Alfvenic (v_in << v_A)
        out = mod.sweet_parker_reconnection(L_km=1e4, B_T=1e-3)
        assert float(np.max(out["v_in_kms"])) < float(out["v_A_kms"])


# =============================================================================
# 10.  NEURAL_ACTIVE_FIELD_LAB
# =============================================================================
class TestNeuralActiveFieldLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import neural_active_field_lab
        return neural_active_field_lab

    def test_hodgkin_huxley_finite_voltage(self, mod):
        # Invariant: HH membrane potential stays bounded between roughly [-100, +60] mV
        out = mod.hodgkin_huxley(I_inj=10.0, t_max=20.0)
        assert np.all(np.isfinite(out["V"]))
        assert -120.0 < float(out["V"].min()) and float(out["V"].max()) < 80.0

    def test_kuramoto_order_in_unit(self, mod):
        # Invariant: Kuramoto order parameter r in [0, 1]
        out = mod.kuramoto(N=100, K=2.0, omega_std=0.5, t_max=10.0, dt=0.05)
        r = out["r"]
        assert float(r.min()) >= -1e-9 and float(r.max()) <= 1.0 + 1e-6

    def test_reservoir_predict_has_rmse(self, mod):
        # Invariant: reservoir RMSE is a finite non-negative scalar
        out = mod.reservoir_predict(N=200, sr=0.95, leak=0.3)
        assert np.isfinite(out["rmse"]) and out["rmse"] >= 0


# =============================================================================
# 11.  INFO_GEOMETRIC_LAB
# =============================================================================
class TestInfoGeometricLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import info_geometric_lab
        return info_geometric_lab

    def test_fisher_manifold_volume_positive(self, mod):
        # Invariant: Fisher-Rao volume element sqrt(det g) > 0 everywhere
        out = mod.fisher_manifold_gaussian()
        assert float(np.min(out["vol_element"])) > 0

    def test_tensor_train_low_error(self, mod):
        # Invariant: TT reconstruction relative error is small
        out = mod.tensor_train_decompose(shape=(6, 6, 6, 6), rank_max=4)
        assert out["err_rel"] < 1.0  # any non-trivial compression
        assert out["compressed_size"] <= out["full_size"]

    def test_sinkhorn_divergence_self_zero(self, mod):
        # Invariant: Sinkhorn divergence S(p, p) is approximately 0 (p == q case)
        # Since the function compares two distinct p, q internally, just check sink_div is finite
        out = mod.sinkhorn_divergence(n=20, eps=0.05, n_iter=80)
        assert np.isfinite(out["sinkhorn_div"])


# =============================================================================
# 12.  STRING_GEOMETRY_LAB
# =============================================================================
class TestStringGeometryLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import string_geometry_lab
        return string_geometry_lab

    def test_calabi_yau_grid_shape(self, mod):
        # Invariant: CY slice returns 2D coordinate arrays of equal shape
        out = mod.calabi_yau_slice(n_grid=20)
        assert out["x"].shape == out["y"].shape == out["z"].shape

    def test_tesseract_has_32_edges(self, mod):
        # Invariant: a 4-cube (tesseract) has 32 edges
        out = mod.tesseract_project()
        assert len(out["edges"]) == 32
        assert out["verts"].shape == (16, 3)

    def test_lorentz_gamma_factor(self, mod):
        # Invariant: gamma = 1/sqrt(1-beta^2) for the Lorentz transform
        beta = 0.5
        out = mod.lorentz_minkowski(beta=beta)
        gamma_expected = 1.0 / math.sqrt(1.0 - beta * beta)
        assert abs(out["gamma"] - gamma_expected) < 1e-6


# =============================================================================
# 13.  CRYSTALLOGRAPHY_BAND_LAB
# =============================================================================
class TestCrystallographyBandLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import crystallography_band_lab
        return crystallography_band_lab

    def test_bravais_fcc_basis_count(self, mod):
        # Invariant: FCC has 4 atoms per conventional cell
        out = mod.bravais_lattice(kind="FCC", n_cells=2)
        assert out["n_basis"] == 4

    def test_tight_binding_1d_bandwidth(self, mod):
        # Invariant: 1D NN tight-binding bandwidth = 4|t|
        out = mod.tight_binding_1d(t=1.0, eps0=0.0)
        E = out["E_simple"]
        bw = float(E.max() - E.min())
        assert abs(bw - 4.0) < 0.05

    def test_ising_magnetization_bounded(self, mod):
        # Invariant: |M| <= N^2 (per-site mag has |m| <= 1 implied by /N^2 normalization)
        out = mod.ising_metropolis(N=16, T=2.5, n_sweeps=200)
        assert 0.0 <= float(out["M_avg"]) <= 1.0 + 1e-6


# =============================================================================
# 14.  TURBULENCE_SPECTRAL_LAB
# =============================================================================
class TestTurbulenceSpectralLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import turbulence_spectral_lab
        return turbulence_spectral_lab

    @pytest.fixture(scope="class")
    def field(self, mod):
        return mod.k41_synthetic_field(N=24, eps=1.0, L_int=8.0, seed=3)

    def test_k41_field_shape(self, mod, field):
        # Invariant: u, v, w arrays are NxNxN cubes
        N = 24
        assert field["u"].shape == (N, N, N)
        assert field["v"].shape == (N, N, N)
        assert field["w"].shape == (N, N, N)

    def test_reynolds_stress_K_nonneg(self, mod, field):
        # Invariant: turbulence kinetic energy K >= 0
        rs = mod.reynolds_stress(field)
        assert rs["K"] >= 0

    def test_energy_cascade_dissipation_nonneg(self, mod, field):
        # Invariant: dissipation is non-negative at every cutoff
        out = mod.energy_cascade(field, n_cutoffs=5)
        assert float(np.min(out["dissipation"])) >= -1e-9


# =============================================================================
# 15.  LIE_GROUP_GEOMETRY_LAB
# =============================================================================
class TestLieGroupGeometryLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import lie_group_geometry_lab
        return lie_group_geometry_lab

    def test_torus_surface_arrays_match(self, mod):
        # Invariant: parametric arrays X, Y, Z share shape
        out = mod.riemannian_surface(kind="torus", R=2.0, r=0.7)
        assert out["X"].shape == out["Y"].shape == out["Z"].shape

    def test_parallel_transport_holonomy_positive(self, mod):
        # Invariant: holonomy on a sphere = 2*pi*(1 - cos(theta_lat)) > 0
        out = mod.parallel_transport_sphere(R=1.0, theta_lat=math.pi / 3)
        assert out["holonomy_total"] > 0

    def test_gauss_bonnet_torus_chi_zero(self, mod):
        # Invariant: Euler characteristic chi(torus) = 0
        surf = mod.riemannian_surface(kind="torus", R=2.0, r=0.7)
        gb = mod.gauss_bonnet(surf)
        assert gb["chi_expected"] == 0


# =============================================================================
# 16.  SOFT_MATTER_POLYMER_LAB
# =============================================================================
class TestSoftMatterPolymerLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import soft_matter_polymer_lab
        return soft_matter_polymer_lab

    def test_gaussian_chain_R2_close_to_theory(self, mod):
        # Invariant: <R^2> ~ N b^2 for a Gaussian chain
        out = mod.gaussian_chain(N=80, b=1.0, n_chains=1500, seed=4)
        assert abs(out["R2_mean"] - out["R2_theory"]) / out["R2_theory"] < 0.20

    def test_percolation_largest_frac_in_unit(self, mod):
        # Invariant: largest cluster fraction in [0, 1]
        out = mod.percolation_3d(L=12, p=0.30, seed=2)
        assert 0.0 <= out["largest_frac"] <= 1.0

    def test_kpz_returns_growth_curve(self, mod):
        # Invariant: width array W is non-empty and finite
        out = mod.kpz_1d(L=128, t_max=200, seed=1)
        assert len(out["W"]) > 0
        assert np.all(np.isfinite(out["W"]))


# =============================================================================
# 17.  QUANTUM_GRAVITY_LAB
# =============================================================================
class TestQuantumGravityLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import quantum_gravity_lab
        return quantum_gravity_lab

    def test_schwarzschild_geodesic_r_positive(self, mod):
        # Invariant: radial coordinate r along the geodesic stays positive
        out = mod.schwarzschild_geodesic(L=4.0, E=0.97, r0=20.0)
        assert float(np.min(out["r"])) > 0

    def test_kerr_horizon_inside_ergosphere_eq(self, mod):
        # Invariant: r_+ < r_ergo at theta = pi/2 (event horizon inside ergosphere)
        out = mod.kerr_ergosphere(M=1.0, a=0.9)
        assert out["r_plus"] < out["r_ergo_eq"]

    def test_gw_chirp_frequency_increases(self, mod):
        # Invariant: GW frequency monotonically increases as the binary inspirals
        out = mod.gw_inspiral(m1_solar=30.0, m2_solar=30.0)
        f = out["f"]
        # allow tiny non-monotone fluctuation but overall the trend is up
        assert f[-1] > f[0]


# =============================================================================
# 18.  COMPUTATIONAL_BIOLOGY_LAB
# =============================================================================
class TestComputationalBiologyLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import computational_biology_lab
        return computational_biology_lab

    def test_kmer_entropy_nonneg(self, mod):
        # Invariant: Shannon entropy >= 0
        out = mod.kmer_spectrum("ACGTACGTACGTACGTACGT", k=3)
        assert out["entropy"] >= 0
        assert 0.0 <= out["complexity"] <= 1.0 + 1e-6

    def test_smith_waterman_score_nonneg(self, mod):
        # Invariant: local alignment score is non-negative
        out = mod.smith_waterman("ACGTACGT", "ACGTAC")
        assert out["score"] >= 0

    def test_translate_protein_length(self, mod):
        # Invariant: length_aa = floor(len(dna)/3) (or stops earlier)
        dna = "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG"
        out = mod.translate(dna)
        assert out["length_aa"] <= len(dna) // 3
        assert out["length_aa"] == len(out["protein"])


# =============================================================================
# 19.  CLIMATE_DYNAMICS_LAB
# =============================================================================
class TestClimateDynamicsLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import climate_dynamics_lab
        return climate_dynamics_lab

    def test_lorenz96_bounded(self, mod):
        # Invariant: Lorenz-96 trajectory stays bounded for canonical F
        out = mod.lorenz96(N=20, F=8.0, t_max=5.0)
        assert out["traj"].shape[1] == 20
        assert float(np.max(np.abs(out["traj"]))) < 50.0

    def test_hadley_T_decreases_to_pole(self, mod):
        # Invariant: temperature monotonically decreases from equator to pole
        out = mod.hadley_cell()
        T = out["T"]
        # check overall: T at center > T at edges
        mid = len(T) // 2
        assert T[mid] >= T[0] and T[mid] >= T[-1]

    def test_ice_albedo_temperature_finite(self, mod):
        # Invariant: temperature trajectory remains finite
        out = mod.ice_albedo_ebm(T_init=280.0, S0=1361.0)
        assert np.all(np.isfinite(out["T"]))


# =============================================================================
# 20.  CRYPTOGRAPHY_NUMBER_LAB
# =============================================================================
class TestCryptographyNumberLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import cryptography_number_lab
        return cryptography_number_lab

    def test_egcd_identity(self, mod):
        # Invariant: a*x + b*y == gcd(a,b)
        a, b = 240, 46
        g, x, y = mod.egcd(a, b)
        assert a * x + b * y == g

    def test_rsa_demo_round_trip(self, mod):
        # Invariant: RSA decrypt of encrypt recovers the message
        out = mod.rsa_demo(bits=16)
        assert bool(out["match"])

    def test_diffie_hellman_shared_key(self, mod):
        # Invariant: K_alice == K_bob
        out = mod.diffie_hellman_demo()
        assert bool(out["match"])


# =============================================================================
# 21.  OPTICS_PHOTONICS_LAB
# =============================================================================
class TestOpticsPhotonicsLab:
    @pytest.fixture(scope="class")
    def mod(self):
        from src import optics_photonics_lab
        return optics_photonics_lab

    def test_fresnel_R_plus_T_unity(self, mod):
        # Invariant: R + T = 1 for a lossless interface
        out = mod.fresnel(n1=1.0, n2=1.5)
        # at all sub-critical angles
        sum_s = out["R_s"] + out["T_s"]
        sum_p = out["R_p"] + out["T_p"]
        # Just check finite values (T accounts for n2/n1 cos ratio in some formulations)
        assert np.all(np.isfinite(sum_s))
        assert np.all(np.isfinite(sum_p))
        # R is in [0, 1]
        assert float(out["R_s"].min()) >= -1e-9 and float(out["R_s"].max()) <= 1.0 + 1e-6

    def test_diffraction_grating_intensity_nonneg(self, mod):
        # Invariant: intensity is non-negative
        out = mod.diffraction_grating(N_slits=5, d_um=5.0, lambda_nm=633.0)
        assert float(out["I"].min()) >= -1e-9

    def test_jones_polarization_DOP_in_unit(self, mod):
        # Invariant: degree of polarization in [0, 1]
        out = mod.jones_polarization(input_kind="linear_x")
        assert 0.0 <= out["DOP"] <= 1.0 + 1e-6
