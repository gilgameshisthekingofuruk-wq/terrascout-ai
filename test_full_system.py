"""Full system test: compile + import + render-fn + 9 flagship lab math invariants.
See FORENSIC_MAPPING_2026_05_02 for full audit report.
"""
import sys, os, importlib, py_compile, pathlib, traceback
sys.path.insert(0, "src"); sys.path.insert(0, ".")
import numpy as np

rng = np.random.default_rng(0)

def make_Z(n=20):
    x = np.linspace(0, 1, n); y = np.linspace(0, 1, n)
    X, Y = np.meshgrid(x, y)
    return 1000 + 200 * np.sin(3 * X) * np.cos(2 * Y) + 30 * rng.standard_normal((n, n))

# ── 1. COMPILE ALL .py ────────────────────────────────────────────
ok = fail = 0
errs = []
for f in pathlib.Path(".").rglob("*.py"):
    try:
        py_compile.compile(str(f), doraise=True); ok += 1
    except Exception as e:
        fail += 1; errs.append((str(f), str(e)[:100]))
print(f"[1] COMPILE:  {ok}/{ok+fail} ok ({100*ok/(ok+fail):.2f}%)  fail={fail}")

# ── 2. IMPORT + RENDER FN CHECK ───────────────────────────────────
import module_loader as ml
imp_map = ml.MODULE_IMPORT_MAP; fn_map = ml.CUSTOM_FUNCTION_NAMES
imp_ok = imp_fail = fn_missing = 0
fails = []
for name, path in imp_map.items():
    mod_path = path.split(".", 1)[1] if path.startswith("src.") else path
    try:
        m = importlib.import_module(mod_path)
        fn = fn_map.get(name, f"render_{name}_tab")
        if hasattr(m, fn) and callable(getattr(m, fn)):
            imp_ok += 1
        else:
            fn_missing += 1
    except Exception as e:
        imp_fail += 1
        fails.append((name, type(e).__name__, str(e)[:80]))
print(f"[2] IMPORT+RENDER:  {imp_ok}/{len(imp_map)} ok  imp_fail={imp_fail}  fn_missing={fn_missing}")
for n, t, e in fails[:5]:
    print(f"    FAIL {n}: {t}: {e}")

# ── 3. DEEP MATH INVARIANTS — 9 FLAGSHIP LABS ─────────────────────
results = {}
def run(name, fn):
    try:
        fn(); results[name] = "PASS"
    except Exception as e:
        results[name] = f"FAIL: {type(e).__name__}: {str(e)[:80]}"

def t1():
    from stochastic_field_lab import gpr_fit_predict, fit_archimedean_copulas, kalman_smooth_transect, persistent_h0
    Z = make_Z(20)
    res = gpr_fit_predict(Z, n_train=20, n_pred=15)
    assert isinstance(res, dict) and len(res) > 0
    cop = fit_archimedean_copulas(Z.ravel()[:50], Z.ravel()[:50] + rng.standard_normal(50) * 5)
    assert isinstance(cop, dict)
    res = kalman_smooth_transect(Z[10])
    assert isinstance(res, dict)
    h0 = persistent_h0(Z)
    assert isinstance(h0, dict)
run("1.N stochastic_field_lab", t1)

def t2():
    from manifold_dynamics_lab import diffusion_map, helmholtz_hodge, sinkhorn_knopp, ou_fit, ou_simulate, gpd_fit
    Z = make_Z(20)
    res = diffusion_map(Z, n_sub=12)
    assert isinstance(res, dict)
    hh = helmholtz_hodge(Z)
    assert isinstance(hh, dict)
    a = rng.uniform(0.5, 1.5, 8); b = rng.uniform(0.5, 1.5, 8)
    a /= a.sum(); b /= b.sum()
    C = np.abs(rng.standard_normal((8, 8)))
    P = sinkhorn_knopp(a, b, C)
    assert P is not None
    x = np.cumsum(rng.standard_normal(200)) * 0.1
    fit = ou_fit(x)
    assert isinstance(fit, dict)
    sim = ou_simulate(theta=1.0, mu=0.0, sigma=0.5, n_steps=100, x0=0.0)
    assert sim is not None
    g = gpd_fit(np.abs(rng.standard_normal(50)))
    assert isinstance(g, dict)
run("2.M manifold_dynamics_lab", t2)

def t3():
    from hyperdimensional_terrain_lab import lla_to_ecef, kepler_solve, barometric_pressure, fast_march_geodesic, curvatures
    x, y, z = lla_to_ecef(np.array([45.0]), np.array([9.0]), np.array([100.0]))
    r = float(np.sqrt(x[0] ** 2 + y[0] ** 2 + z[0] ** 2))
    assert 6.3e6 < r < 6.4e6, f"ECEF radius {r}"
    p = barometric_pressure(np.array([0.0]))
    assert 100000 < float(p[0]) < 102000
    M = np.linspace(0, 2 * np.pi, 50)
    E = kepler_solve(M, 0.3)
    assert np.allclose(E - 0.3 * np.sin(E), M, atol=1e-5)
    Z = make_Z(20)
    fm = fast_march_geodesic(Z, (0, 0), (19, 19))
    assert isinstance(fm, dict)
    cur = curvatures(Z)
    assert isinstance(cur, dict) and len(cur) > 0
run("3.+ hyperdimensional_terrain_lab", t3)

def t4():
    from computational_dynamics_lab import heat_equation, wave_equation, brusselator, particle_tracker
    Z = make_Z(16)
    h = heat_equation(Z, n_steps=80)
    assert isinstance(h, dict)
    w = wave_equation(Z, n_steps=60)
    assert isinstance(w, dict)
    pt = particle_tracker(Z, n_particles=20, n_steps=50)
    assert isinstance(pt, dict)
run("4.d computational_dynamics_lab", t4)

def t5():
    from geophysical_inverse_lab import metropolis_hastings, hamiltonian_mc, dwt2_db4, conjugate_gradient, chambolle_pock_tv
    data = rng.standard_normal(100) * 1.2 + 0.5
    mh = metropolis_hastings(data, n_samples=300, burn_in=100)
    assert isinstance(mh, dict)
    hm = hamiltonian_mc(data, n_samples=200, burn_in=50)
    assert isinstance(hm, dict)
    Z = make_Z(16)
    dw = dwt2_db4(Z, levels=2)
    assert isinstance(dw, dict)
    rho = np.zeros((16, 16)); rho[8, 8] = 1.0
    cg = conjugate_gradient(rho, max_iter=80)
    assert isinstance(cg, dict)
    y = Z + 20 * rng.standard_normal(Z.shape)
    tv = chambolle_pock_tv(y, lam=0.1, n_iter=40)
    assert isinstance(tv, dict)
run("5.V-1 geophysical_inverse_lab", t5)

def t6():
    from quantum_field_lab import bell_pair, density_matrix, schmidt_decomp, ghz_state, w_state, apply_cnot
    psi = bell_pair()
    assert abs(np.sum(np.abs(psi) ** 2) - 1.0) < 1e-10
    rho = density_matrix(psi)
    assert rho.shape == (4, 4)
    psi3 = ghz_state(3)
    assert abs(np.sum(np.abs(psi3) ** 2) - 1.0) < 1e-10
    psi3w = w_state(3)
    assert abs(np.sum(np.abs(psi3w) ** 2) - 1.0) < 1e-10
    sd = schmidt_decomp(psi, n=2, cut=1)
    assert isinstance(sd, dict)
run("6.Psi quantum_field_lab", t6)

def t7():
    from topological_climate_lab import lorenz63, navier_stokes_2d, persistent_h1, mutual_information_lag
    lor = lorenz63(n_steps=2000, dt=0.005)
    assert isinstance(lor, dict)
    N = 32
    omega0 = np.sin(2 * np.pi * np.arange(N) / N)[None, :] * np.cos(2 * np.pi * np.arange(N) / N)[:, None]
    ns = navier_stokes_2d(omega0, n_steps=50, nu=1e-3, dt=0.005)
    assert isinstance(ns, dict)
    pts = rng.standard_normal((40, 2))
    h1 = persistent_h1(pts, max_radius=2.0, n_thresholds=20)
    assert isinstance(h1, dict)
    sig = np.sin(np.linspace(0, 40, 500))
    mi = mutual_information_lag(sig, max_lag=20)
    assert mi.shape[0] in (20, 21)
run("7.Theta topological_climate_lab", t7)

def t8():
    from cosmological_field_lab import flrw_evolution, schwarzschild_curvature, cmb_power_spectrum, nfw_profile, lensing_trajectories, press_schechter_mass_function, power_spectrum
    f = flrw_evolution()
    assert f["a"][0] < f["a"][-1]
    s = schwarzschild_curvature(M_solar=1.0)
    assert 2950 < s["r_s"] < 2960
    c = cmb_power_spectrum()
    peak = c["ell"][int(np.argmax(c["D_l"]))]
    assert 200 <= peak <= 240
    n = nfw_profile()
    assert n["v_c_kms"].max() > 0
    l = lensing_trajectories()
    assert "paths" in l
    p = press_schechter_mass_function()
    assert (p["dn_dlnM"] >= 0).all()
    pk = power_spectrum()
    assert pk["transfer"].max() <= 1.0001
run("8.Lambda cosmological_field_lab", t8)

def t9():
    from plasma_mhd_field_lab import dipole_field_lines, parker_spiral, sweet_parker_reconnection, vlasov_landau, magnetopause_standoff, mhd_dispersion, auroral_oval, mhd_induction_2d
    d = dipole_field_lines()
    assert len(d["field_lines"]) == 144
    p = parker_spiral(v_sw_kms=400)
    idx = int(np.argmin(np.abs(p["r_AU"] - 1.0)))
    assert 40 < p["pitch_deg"][idx] < 55
    r = sweet_parker_reconnection(L_km=1e4, B_T=1e-3, n_density_m3=1e15)
    assert 500 < r["v_A_kms"] < 900
    v = vlasov_landau(k_mode=0.5, n_steps=15)
    assert v["gamma_Landau"] < 0
    m = magnetopause_standoff()
    assert 8 < m["r_mp_RE"] < 13
    di = mhd_dispersion()
    assert (di["omega_fast"] >= di["omega_alfven"] - 1e-10).all()
    a = auroral_oval(Kp=3.0)
    assert 19 < float(a["theta_eq_deg"].mean()) < 25
    mh = mhd_induction_2d(n_steps=30)
    assert "frames" in mh
run("9.Phi plasma_mhd_field_lab", t9)

# ── REPORT ─────────────────────────────────────────────────────────
print("\n" + "=" * 64)
n_pass = sum(1 for v in results.values() if v == "PASS")
print(f"[3] FLAGSHIP LABS:  {n_pass}/9 PASS")
print("=" * 64)
for k, v in results.items():
    sym = "OK" if v == "PASS" else "XX"
    print(f"  [{sym}] {k}: {v}")

print("\n" + "=" * 64)
print(f"FINAL VERDICT")
print("=" * 64)
print(f"  Compile:        {ok}/{ok+fail}     ({100*ok/(ok+fail):.2f}%)")
print(f"  Import+Render:  {imp_ok}/{len(imp_map)}  ({100*imp_ok/len(imp_map):.2f}%)")
print(f"  Math labs:      {n_pass}/9       ({100*n_pass/9:.2f}%)")
