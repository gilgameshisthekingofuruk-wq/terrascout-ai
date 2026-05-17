# 05 — Dynamical Systems & Spectral Analysis Lab (Theta-1)

**Module:** `src/dynamical_spectral_lab.py`

Eight pure-NumPy time-frequency-phase-space decompositions of an
elevation profile + Open-Meteo temperature time series.

## Algorithms (8)
1. 2-D Discrete Fourier Transform + radial spectrum.
2. 2-D Continuous Wavelet Transform (Morlet).
3. Empirical Mode Decomposition (sifting).
4. Hilbert Transform — instantaneous amplitude / phase / frequency.
5. Time-delay Embedding + Grassberger-Procaccia D_2.
6. Recurrence Plot + RQA metrics (RR, DET, L, ENTR, LAM).
7. Detrended Fluctuation Analysis — Hurst H.
8. Welch Power Spectral Density.

## Key formulas

$$\psi(x,y) = \exp\!\left(-\tfrac{x^2+y^2}{2 s^2}\right) \cos(\omega_0 x / s)$$

$$z(t) = x(t) + i\,\mathcal{H}[x(t)] = a(t)\,e^{i\varphi(t)}, \quad \omega(t) = \dot\varphi$$

$$C(r) = \frac{2}{N(N-1)} \sum_{i<j} \Theta(r - \|X_i - X_j\|), \quad D_2 = \lim_{r\to0}\frac{\log C(r)}{\log r}$$

$$F(w) \sim w^H$$

## Parameters
| Parameter | Default | Meaning                                |
|-----------|---------|----------------------------------------|
| `m`       | 5       | Embedding dimension                    |
| `tau`     | first MI min | Time-delay lag                    |
| `eps`     | 0.1     | Recurrence threshold                   |

## Sample usage
```python
from src.dynamical_spectral_lab import render_dynamical_spectral_lab_tab
render_dynamical_spectral_lab_tab()
```

**References:** GrassbergerProcaccia1983; TakensEmbedding1981; HurstDFA1995; Welch1967.
