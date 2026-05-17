# 21 — Optics & Photonics Lab (Pi-2)

**Module:** `src/optics_photonics_lab.py`

Eight algorithms across classical electromagnetism, diffraction,
Fourier optics, polarisation, and photonic-crystal physics.

## Algorithms (8)
1. Maxwell FDTD 1D (Yee scheme).
2. Fresnel reflection / refraction.
3. Diffraction grating + Airy disk.
4. Photonic crystal band gap (Kronig-Penney).
5. Optical fibre V-number + mode count.
6. Jones polarisation calculus + Stokes parameters.
7. Gaussian beam propagation + Rayleigh range.
8. Off-axis holography.

## Key formulas

$$\partial_t E = -\tfrac{1}{\varepsilon}\,\partial_x H, \qquad \partial_t H = -\tfrac{1}{\mu}\,\partial_x E$$

$$r_s = \frac{n_1 \cos\theta_1 - n_2 \cos\theta_2}{n_1 \cos\theta_1 + n_2 \cos\theta_2}, \qquad I(\theta) = \left(\frac{2 J_1(x)}{x}\right)^2$$

$$V = \frac{2 \pi a}{\lambda}\,\sqrt{n_{\text{core}}^2 - n_{\text{clad}}^2}$$

$$w(z) = w_0 \sqrt{1 + (z/z_R)^2}, \qquad z_R = \frac{\pi w_0^2}{\lambda}$$

## Parameters
| Parameter | Default     | Meaning                       |
|-----------|-------------|-------------------------------|
| `lambda`  | 633 nm      | Wavelength                    |
| `(n1,n2)` | (1.5, 1.0)  | Refractive indices            |
| `w_0`     | 1 mm        | Gaussian beam waist           |

## Sample usage
```python
from src.optics_photonics_lab import render_optics_photonics_lab_tab
render_optics_photonics_lab_tab()
```

**References:** Yee 1966 FDTD; Born-Wolf "Principles of Optics".
