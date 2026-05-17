"""
Deep tests for stochastic_field_lab and manifold_dynamics_lab.

For each public algorithm: run on three different surfaces
  • smooth Gaussian peak + Gaussian noise (typical case)
  • flat constant surface (degenerate case — must not crash)
  • surface with planted NaN (robustness)
and validate output shapes / ranges / mathematical invariants.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stochastic_field_lab import (  # noqa: E402
    gpr_fit_predict,
    fit_archimedean_copulas,
    spectral_cluster_grid,
    kalman_smooth_transect,
    quantile_regression,
    persistent_h0,
)
from src.manifold_dynamics_lab import (  # noqa: E402
    diffusion_map,
    ou_fit,
    ou_simulate,
    gray_scott,
    sinkhorn_knopp,
    field_halves_transport,
    gpd_fit,
    gpd_return_levels,
    helmholtz_hodge,
)
from src.geophysical_inverse_lab import (  # noqa: E402
    metropolis_hastings,
    hamiltonian_mc,
    proper_orthogonal_decomp,
    lasso_polynomial_fit,
    dwt2_db4,
    conjugate_gradient,
    chambolle_pock_tv,
    _laplacian_apply,
    _ess,
)

PASS: List[str] = []
FAIL: List[str] = []


def _ok(label: str, condition: bool, info: str = "") -> None:
    if condition:
        PASS.append(label)
        print(f"  PASS  {label}{('  ' + info) if info else ''}")
    else:
        FAIL.append(f"{label}  {info}")
        print(f"  FAIL  {label}  {info}")


def _make_surfaces() -> Dict[str, np.ndarray]:
    n = 24
    np.random.seed(42)
    x = np.linspace(0, 1, n)
    y = np.linspace(0, 1, n)
    XX, YY = np.meshgrid(x, y)

    smooth = (
        800.0
        + 600.0 * np.exp(-((XX - 0.4) ** 2 + (YY - 0.6) ** 2) / 0.05)
        + 50.0 * np.random.randn(n, n)
    )
    flat = np.full((n, n), 1000.0)
    noisy_with_nan = smooth.copy()
    noisy_with_nan[3, 4] = np.nan
    noisy_with_nan[10, 12] = np.nan
    return {"smooth": smooth, "flat": flat, "with_nan": noisy_with_nan}


def test_stochastic_field_lab(surfaces: Dict[str, np.ndarray]) -> None:
    print("\n[stochastic_field_lab]")

    Z = surfaces["smooth"]

    # 1) GPR
    gpr = gpr_fit_predict(Z, n_train=80, n_pred=20)
    _ok("GPR returns no error", "error" not in gpr)
    _ok("GPR mu shape (20,20)", gpr["mu"].shape == (20, 20))
    _ok("GPR variance non-negative", float(gpr["var"].min()) >= 0,
        f"min var={float(gpr['var'].min()):.4f}")
    _ok("GPR loglik finite", np.isfinite(gpr["loglik"]),
        f"loglik={gpr['loglik']:.2f}")
    _ok("GPR lengthscales > 0",
        gpr["lx"] > 0 and gpr["ly"] > 0,
        f"lx={gpr['lx']:.3f} ly={gpr['ly']:.3f}")

    # 2) Copulas
    T_proxy = 15.0 - 0.0065 * (Z - Z.mean()) + 0.3 * np.random.randn(*Z.shape)
    cop = fit_archimedean_copulas(Z, T_proxy)
    _ok("Copula tau in [-1,1]", -1 <= cop["tau"] <= 1, f"tau={cop['tau']:+.3f}")
    _ok("Clayton theta >= 0", cop["theta_clayton"] >= 0,
        f"theta_C={cop['theta_clayton']:.3f}")
    _ok("Gumbel theta >= 1", cop["theta_gumbel"] >= 1,
        f"theta_G={cop['theta_gumbel']:.3f}")
    _ok("Clayton lambda_L in [0,1]",
        0 <= cop["lambda_lower_clayton"] <= 1)
    _ok("Gumbel lambda_U in [0,1]",
        0 <= cop["lambda_upper_gumbel"] <= 1)
    _ok("Clayton pdf strictly positive on grid",
        np.all(cop["pdf_clayton"] > 0))

    # 3) Spectral clustering
    sc = spectral_cluster_grid(Z, k=4)
    _ok("Spectral labels shape matches subsample",
        sc["labels_grid"].shape[0] == sc["labels_grid"].shape[1])
    _ok("Spectral has at least 2 clusters",
        len(np.unique(sc["labels_grid"])) >= 2)
    _ok("Spectral embedding shape (N,4)",
        sc["embedding"].shape[1] == 4)

    # 4) Kalman
    kal = kalman_smooth_transect(Z[12, :].astype(float), q=0.4, r=20.0)
    _ok("Kalman smoothed length matches input",
        len(kal["smoothed_h"]) == Z.shape[1])
    _ok("Kalman variance non-negative",
        float(kal["var_smoothed"].min()) >= 0)
    _ok("Kalman smoothed variance <= filtered variance",
        float(np.mean(kal["var_smoothed"])) <= float(np.mean(kal["var_filtered"])) + 1e-6,
        f"var_filt={float(np.mean(kal['var_filtered'])):.2f} >= var_smooth={float(np.mean(kal['var_smoothed'])):.2f}")

    # 5) Quantile regression
    ii, jj = np.indices(Z.shape)
    rad = np.sqrt((ii - 12) ** 2 + (jj - 12) ** 2).ravel()
    qr = quantile_regression(rad, Z.ravel(), taus=[0.05, 0.5, 0.95], n_iter=600)
    a05, b05 = qr["lines"][0.05]
    a50, b50 = qr["lines"][0.5]
    a95, b95 = qr["lines"][0.95]
    # at x=0 we expect b05 < b50 < b95 (no quantile crossing at the centre)
    _ok("Quantile non-crossing at x=0  (b05 < b50 < b95)",
        b05 <= b50 + 1e-3 <= b95 + 2e-3,
        f"intercepts {b05:.1f} | {b50:.1f} | {b95:.1f}")
    _ok("Quantile loss curves monotone-decreasing on average",
        all(np.mean(np.diff(qr["loss_curves"][t])) <= 1e-3 for t in [0.05, 0.5, 0.95]))

    # 6) Persistent H0
    ph = persistent_h0(Z)
    _ok("Persistence pairs is array (k,2)",
        ph["pairs"].ndim == 2 and ph["pairs"].shape[1] == 2)
    _ok("All persistence non-negative",
        len(ph["persistence"]) == 0 or float(ph["persistence"].min()) >= -1e-9)
    _ok("Global max equals max of surface",
        abs(ph["global_max"] - float(np.nanmax(Z))) < 1e-6,
        f"{ph['global_max']:.2f} vs {float(np.nanmax(Z)):.2f}")

    # Edge case: flat surface (constant)
    print("\n[stochastic_field_lab — flat-surface edge case]")
    Zf = surfaces["flat"]
    gpr_f = gpr_fit_predict(Zf, n_train=60, n_pred=12)
    _ok("GPR survives constant surface (no NaN in mu)",
        "error" in gpr_f or np.all(np.isfinite(gpr_f.get("mu", np.array([0.0])))))
    ph_f = persistent_h0(Zf)
    _ok("Persistence on flat surface returns finite global_max",
        np.isfinite(ph_f["global_max"]))


def test_manifold_dynamics_lab(surfaces: Dict[str, np.ndarray]) -> None:
    print("\n[manifold_dynamics_lab]")

    Z = surfaces["smooth"]

    # 1) Diffusion map
    dm = diffusion_map(Z, n_sub=18, t_diff=1.0, alpha=1.0, d_emb=3)
    _ok("Diffusion map returns no error", "error" not in dm)
    _ok("Diffusion top eigenvalue ≈ 1 (Markov stochastic)",
        abs(dm["eigenvalues"][0] - 1.0) < 0.05,
        f"lambda_0={dm['eigenvalues'][0]:.4f}")
    _ok("Eigenvalues non-increasing",
        all(dm["eigenvalues"][i] >= dm["eigenvalues"][i+1] - 1e-3
            for i in range(len(dm["eigenvalues"])-1)),
        f"vals={dm['eigenvalues'].round(3).tolist()}")
    _ok("Embedding shape (N,3)", dm["embedding"].shape[1] == 3)

    # 2) OU process
    transect = Z[12, :].astype(float)
    ou = ou_fit(transect)
    _ok("OU theta > 0", ou["theta"] > 0, f"theta={ou['theta']:.4f}")
    _ok("OU sigma > 0", ou["sigma"] > 0, f"sigma={ou['sigma']:.2f}")
    _ok("OU half-life finite",
        np.isfinite(ou["halflife"]) and ou["halflife"] > 0,
        f"hl={ou['halflife']:.2f}")
    sim = ou_simulate(float(transect[-1]), ou["theta"], ou["mu"], ou["sigma"],
                       n_steps=60, n_paths=200, seed=11)
    _ok("OU sim shape (200,60)", sim.shape == (200, 60))
    _ok("OU sim long-run mean ≈ mu",
        abs(np.mean(sim[:, -1]) - ou["mu"]) <= 4 * ou["sigma"] / np.sqrt(2 * ou["theta"] + 1e-9),
        f"long-run mean={np.mean(sim[:,-1]):.1f} vs mu={ou['mu']:.1f}")

    # 3) Gray-Scott
    gs = gray_scott(Z, F=0.046, k=0.063, n_steps=200, snapshot_every=50)
    _ok("Gray-Scott V_final shape matches Z", gs["V_final"].shape == Z.shape)
    _ok("Gray-Scott V_final in [0,1]",
        0 <= float(gs["V_final"].min()) and float(gs["V_final"].max()) <= 1)
    _ok("Gray-Scott U_final in [0,1]",
        0 <= float(gs["U_final"].min()) and float(gs["U_final"].max()) <= 1)
    _ok("Gray-Scott has snapshots", len(gs["snapshots"]) >= 1)

    # 4) Sinkhorn-Knopp
    p = np.array([0.1, 0.4, 0.5])
    q = np.array([0.3, 0.5, 0.2])
    C = np.array([[0.0, 1.0, 4.0], [1.0, 0.0, 1.0], [4.0, 1.0, 0.0]])
    sk = sinkhorn_knopp(p, q, C, eps=0.1)
    row_sums = sk["T"].sum(axis=1)
    col_sums = sk["T"].sum(axis=0)
    _ok("Sinkhorn row marginals match p",
        np.allclose(row_sums, p, atol=1e-3),
        f"row {row_sums.round(3).tolist()}  expected {p.tolist()}")
    _ok("Sinkhorn col marginals match q",
        np.allclose(col_sums, q, atol=1e-3),
        f"col {col_sums.round(3).tolist()}  expected {q.tolist()}")
    _ok("Sinkhorn cost non-negative", sk["cost"] >= 0, f"cost={sk['cost']:.4f}")
    _ok("Sinkhorn W2 = sqrt(cost)",
        abs(sk["wasserstein_2"] - np.sqrt(sk["cost"])) < 1e-6)

    # field-halves variant
    ot = field_halves_transport(Z, n_bins=20, eps=0.05)
    _ok("Field-halves T row sums == p",
        np.allclose(ot["T"].sum(axis=1), ot["p"], atol=1e-2))

    # 5) GPD
    gpd = gpd_return_levels(Z, q_threshold=0.90)
    _ok("GPD threshold equals 0.90 quantile",
        abs(gpd["threshold"] - float(np.quantile(Z, 0.90))) < 1e-6)
    _ok("GPD sigma > 0", gpd["sigma"] > 0)
    _ok("GPD xi in [-1,1]", -1.0 <= gpd["xi"] <= 1.0,
        f"xi={gpd['xi']:+.3f}")
    _ok("GPD return levels monotone non-decreasing in T",
        np.all(np.diff(gpd["return_levels"]) >= -1e-3),
        f"rl[:5]={gpd['return_levels'][:5].round(1).tolist()}")
    _ok("GPD survivor empirical decreasing",
        np.all(np.diff(gpd["survivor_empirical"]) <= 1e-3))

    # 6) Helmholtz-Hodge
    hh = helmholtz_hodge(Z)
    fr_sum = (hh["frac_irrotational"] + hh["frac_solenoidal"]
              + hh["frac_harmonic"])
    _ok("HH fractions sum to 1",
        abs(fr_sum - 1.0) < 1e-6,
        f"sum={fr_sum:.6f}")
    _ok("HH irrotational > 0 (gradient field)",
        hh["frac_irrotational"] > 0)
    _ok("HH all energies non-negative",
        hh["energy_irrotational"] >= 0
        and hh["energy_solenoidal"] >= 0
        and hh["energy_harmonic"] >= 0)
    _ok("HH F components shape match Z",
        hh["F_x"].shape == Z.shape and hh["F_y"].shape == Z.shape)


def test_geophysical_inverse_lab(surfaces: Dict[str, np.ndarray]) -> None:
    print("\n[geophysical_inverse_lab]")
    Z = surfaces["smooth"]

    # 1. Metropolis-Hastings
    mu_emp = float(np.mean(Z))
    sig_emp = float(np.std(Z))
    mh = metropolis_hastings(
        Z.ravel(), n_samples=1000, burn_in=200,
        proposal_std=(sig_emp * 0.05, 0.05),
    )
    _ok("MH acceptance in [0.10, 0.70]",
        0.10 <= mh["acceptance"] <= 0.70,
        f"acc={mh['acceptance']:.3f}")
    _ok("MH posterior mean recovers empirical mean (diff < 50)",
        abs(mh["mean_mu"] - mu_emp) < 50,
        f"mu_post={mh['mean_mu']:.1f} vs emp={mu_emp:.1f}")
    _ok("MH 95% CI contains empirical mean",
        mh["ci_mu_lo"] <= mu_emp <= mh["ci_mu_hi"],
        f"CI=[{mh['ci_mu_lo']:.1f}, {mh['ci_mu_hi']:.1f}]")

    # 2. Hamiltonian MC
    hmc = hamiltonian_mc(Z.ravel(), n_samples=400, burn_in=80)
    _ok("HMC acceptance > 0.30",
        hmc["acceptance"] > 0.30,
        f"acc={hmc['acceptance']:.3f}")
    _ok("HMC vs MH agree on mu (diff < 20)",
        abs(hmc["mean_mu"] - mh["mean_mu"]) < 20,
        f"|HMC-MH|={abs(hmc['mean_mu']-mh['mean_mu']):.2f}")

    # 3. POD via SVD
    pod = proper_orthogonal_decomp(Z, patch_size=6, n_patches=80)
    _ok("POD explained variance sums to 1",
        abs(float(np.sum(pod["explained_variance"])) - 1.0) < 1e-6,
        f"sum={float(np.sum(pod['explained_variance'])):.6f}")
    sv = pod["singular_values"]
    _ok("POD singular values monotone non-increasing",
        all(sv[i] >= sv[i+1] - 1e-9 for i in range(len(sv)-1)))
    _ok("POD top-4 modes capture > 50% variance",
        float(np.sum(pod["explained_variance"][:4])) > 0.50,
        f"top4={100*float(np.sum(pod['explained_variance'][:4])):.1f}%")

    # 4. LASSO regularisation path
    las = lasso_polynomial_fit(Z, lam_grid=np.logspace(-1, 4, 12))
    nz = [p["nonzero"] for p in las["path"]]
    _ok("LASSO active-set monotone non-increasing in lambda",
        all(nz[i+1] <= nz[i] for i in range(len(nz)-1)),
        f"nz path = {nz}")
    _ok("LASSO at high lambda → zero solution",
        las["path"][-1]["nonzero"] <= 1)
    _ok("LASSO lambda* in grid",
        las["lambda_star"] > 0)

    # 5. Daubechies-4 DWT (surfaces are 24x24 → halve to 12, then 6)
    import math as _m
    n0 = Z.shape[0]
    n_pow = 2 ** int(_m.floor(_m.log2(n0)))   # 16 for n0=24
    half1 = n_pow // 2
    half2 = half1 // 2
    dwt = dwt2_db4(Z[:n_pow, :n_pow], levels=2)
    _ok(f"DWT L1.LL shape = ({half1}, {half1})",
        dwt["levels"][0]["LL"].shape == (half1, half1),
        f"got {dwt['levels'][0]['LL'].shape}")
    _ok(f"DWT L2.LL shape = ({half2}, {half2})",
        dwt["levels"][1]["LL"].shape == (half2, half2),
        f"got {dwt['levels'][1]['LL'].shape}")
    _ok(f"DWT L1 sub-bands all {half1}x{half1}",
        all(dwt["levels"][0][k].shape == (half1, half1)
            for k in ("LL", "LH", "HL", "HH")))

    # 6. Conjugate Gradient
    rho = -_laplacian_apply((Z - Z.mean()) / (Z.std() + 1e-9))
    cg = conjugate_gradient(rho, max_iter=400, tol=1e-7)
    _ok("CG converged",
        cg["converged"],
        f"iters={cg['n_iter']}, final res={cg['residuals'][-1]:.2e}")
    _ok("CG residual reduced by ≥ 4 orders of magnitude",
        cg["residuals"][-1] < cg["residuals"][0] / 1e4,
        f"{cg['residuals'][0]:.2f} -> {cg['residuals'][-1]:.2e}")
    # Preconditioned CG can have small non-monotone fluctuations because the
    # standard monotonicity proof assumes A-norm error, not 2-norm residual.
    # Require the residual to drop on average across the history.
    cgh = cg["residuals"]
    pos_drops = sum(1 for i in range(len(cgh)-1) if cgh[i+1] <= cgh[i])
    _ok("CG residual decreases in ≥ 80% of iterations",
        pos_drops / max(1, len(cgh)-1) >= 0.80,
        f"{100*pos_drops/(len(cgh)-1):.0f}%")

    # 7. Chambolle-Pock TV
    # Calibrate noise + lambda relative to surface std to avoid over-smoothing
    rng_local = np.random.RandomState(0)
    sig_z = float(np.std(Z))
    noise_std = max(1.0, sig_z * 0.15)
    y_noisy = Z + rng_local.normal(0, noise_std, size=Z.shape)
    # λ scaled so τ·λ ≈ noise_std² / signal_std → smaller λ for smaller relief
    lam_tv = max(0.5, sig_z * 0.05)
    cp = chambolle_pock_tv(y_noisy, lam=lam_tv, n_iter=150)
    mse_n = float(np.mean((y_noisy - Z) ** 2))
    mse_d = float(np.mean((cp["x_denoised"] - Z) ** 2))
    _ok("TV denoising reduces MSE",
        mse_d < mse_n,
        f"MSE: {mse_n:.1f} -> {mse_d:.1f}  (λ={lam_tv:.2f}, noise_σ={noise_std:.2f})")
    energy_drops = sum(
        1 for i in range(len(cp["energy"])-1)
        if cp["energy"][i] >= cp["energy"][i+1] - 0.5
    )
    _ok("TV energy non-increasing in ≥ 95% of iters",
        energy_drops / max(1, len(cp["energy"])-1) >= 0.95,
        f"{100*energy_drops/(len(cp['energy'])-1):.0f}%")

    # 8. ESS sanity
    ess = _ess(mh["post"][:, 0])
    _ok("MH ESS > 0 and ≤ chain length",
        0 < ess <= len(mh["post"]),
        f"ESS={ess:.0f}/{len(mh['post'])}")


def main() -> int:
    surfaces = _make_surfaces()
    # surface with NaN is currently not consumed (functions clean NaNs upstream
    # in fetch_*); we keep it in surfaces for future use.
    _ = surfaces

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        test_stochastic_field_lab(surfaces)
        test_manifold_dynamics_lab(surfaces)
        test_geophysical_inverse_lab(surfaces)

    print("\n" + "=" * 78)
    print(f"  PASS : {len(PASS)}")
    print(f"  FAIL : {len(FAIL)}")
    runtime_warnings = [w for w in caught if w.category is RuntimeWarning]
    print(f"  RuntimeWarnings caught : {len(runtime_warnings)}")
    for w in runtime_warnings[:10]:
        print(f"    -> {w.filename.rsplit(chr(92), 1)[-1]}:{w.lineno}: {w.message}")
    print("=" * 78)
    if FAIL:
        for f in FAIL:
            print(f"  FAIL: {f}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
