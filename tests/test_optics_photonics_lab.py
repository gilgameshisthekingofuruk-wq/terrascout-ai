"""
Smallest-possible invariant tests for src.optics_photonics_lab.

Five physical invariants (one per algorithm whose closed form is exact):

  1. Brewster angle:    theta_B = atan(n2 / n1)              [fresnel]
  2. Rayleigh criterion: theta_R = 1.22 * lambda / D          [airy_disk]
  3. Gaussian Rayleigh range: z_R = pi * w0^2 / lambda        [gaussian_beam]
  4. Step-index fiber NA: NA = sqrt(n_core^2 - n_clad^2)      [optical_fiber]
  5. Quarter-wave Bragg stack: R_max > 0.9                    [photonic_crystal_1d]

Each test is a single assertion against a closed-form reference value, so
the file stays minimal yet covers all five required invariants.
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

from src.optics_photonics_lab import (  # noqa: E402
    airy_disk,
    fresnel,
    gaussian_beam,
    optical_fiber,
    photonic_crystal_1d,
)


# ---------------------------------------------------------------------------
# 1. Brewster angle:  tan(theta_B) = n2 / n1
# ---------------------------------------------------------------------------
def test_brewster_angle_matches_atan_n2_over_n1():
    n1, n2 = 1.0, 1.5
    out = fresnel(n1=n1, n2=n2, n_angles=400)
    expected_deg = math.degrees(math.atan(n2 / n1))
    assert out["brewster_deg"] == pytest.approx(expected_deg, abs=1e-6)
    # And R_p must collapse near zero at the Brewster angle.
    idx = int(np.argmin(np.abs(out["theta_deg"] - expected_deg)))
    assert out["R_p"][idx] < 5e-3, (
        f"R_p at Brewster ({expected_deg:.3f} deg) = {out['R_p'][idx]:.4f}, "
        "expected ~0"
    )


# ---------------------------------------------------------------------------
# 2. Rayleigh resolution:  theta_R = 1.22 * lambda / D
# ---------------------------------------------------------------------------
def test_rayleigh_resolution_matches_1p22_lambda_over_D():
    D_mm = 2.0
    lambda_nm = 550.0
    out = airy_disk(D_mm=D_mm, lambda_nm=lambda_nm,
                    theta_max_arcsec=120.0, n_pts=400)
    lam_m = lambda_nm * 1e-9
    D_m = D_mm * 1e-3
    expected_arcsec = 1.22 * lam_m / D_m * (180 * 3600 / math.pi)
    assert out["rayleigh_arcsec"] == pytest.approx(expected_arcsec, rel=1e-9)


# ---------------------------------------------------------------------------
# 3. Gaussian Rayleigh range:  z_R = pi * w0^2 / lambda
# ---------------------------------------------------------------------------
def test_gaussian_rayleigh_range_matches_pi_w0sq_over_lambda():
    w0_um = 50.0
    lambda_nm = 633.0
    out = gaussian_beam(w0_um=w0_um, lambda_nm=lambda_nm,
                        z_max_mm=20.0, n_z=64, n_r=32)
    w0_m = w0_um * 1e-6
    lam_m = lambda_nm * 1e-9
    expected_zR_mm = (math.pi * w0_m * w0_m / lam_m) * 1000.0
    assert out["z_R_mm"] == pytest.approx(expected_zR_mm, rel=1e-9)
    # Beam waist at z = z_R must be sqrt(2) * w0 (definition of Rayleigh range).
    z_mm = out["z_mm"]
    w_um = out["w_z_um"]
    idx = int(np.argmin(np.abs(z_mm - expected_zR_mm)))
    assert w_um[idx] == pytest.approx(w0_um * math.sqrt(2.0), rel=2e-2)


# ---------------------------------------------------------------------------
# 4. Step-index fiber numerical aperture:  NA = sqrt(n_core^2 - n_clad^2)
# ---------------------------------------------------------------------------
def test_fiber_NA_matches_sqrt_ncore_sq_minus_nclad_sq():
    n_core, n_clad = 1.466, 1.460
    out = optical_fiber(n_core=n_core, n_clad=n_clad,
                        a_um=4.1, lambda_nm=1310.0)
    expected_NA = math.sqrt(n_core ** 2 - n_clad ** 2)
    assert out["NA"] == pytest.approx(expected_NA, rel=1e-12)
    # And V-number monotone-decreases with wavelength (positive NA, fixed a).
    V = out["V_sweep"]
    assert np.all(np.diff(V) <= 1e-9), "V should decrease as lambda grows"


# ---------------------------------------------------------------------------
# 5. Photonic crystal Bragg mirror:  peak reflectivity > 0.9
# ---------------------------------------------------------------------------
def test_photonic_crystal_peak_reflectivity_exceeds_0p9():
    # Quarter-wave stack: n1*d1 = n2*d2 = lambda_0 / 4 with lambda_0 ~ 550 nm.
    # 95 nm * 1.45 = 137.75 nm  ;  60 nm * 2.30 = 138.0 nm  -> matched.
    out = photonic_crystal_1d(
        n1=1.45, n2=2.30, d1_nm=95.0, d2_nm=60.0,
        n_periods=12, lambda_min_nm=400.0, lambda_max_nm=800.0,
        n_lambda=400,
    )
    R_max = float(np.max(out["R"]))
    assert R_max > 0.9, (
        f"Bragg-mirror R_max = {R_max:.4f}, expected > 0.9 for a "
        "12-period quarter-wave stack"
    )
    # Reflectivity must remain a valid probability everywhere.
    assert float(np.min(out["R"])) >= 0.0
    assert float(np.max(out["R"])) <= 1.0 + 1e-9
