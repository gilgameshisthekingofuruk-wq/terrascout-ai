# 19 — Climate Dynamics & Atmospheric Lab (Omega-3)

**Module:** `src/climate_dynamics_lab.py`

Eight algorithms across ocean circulation, ENSO, atmospheric chaos,
paleoclimate, and hurricane thermodynamics.

## Algorithms (8)
1. Stommel two-box ocean (THC bistability).
2. ENSO Zebiak-Cane delay oscillator.
3. Lorenz-96 atmospheric model.
4. Hadley cell (Held-Hou).
5. Ice-albedo feedback Budyko-Sellers EBM.
6. Milankovitch orbital forcing.
7. Hurricane Carnot heat engine (Emanuel MPI).
8. Jet-stream Rossby wave dispersion.

## Key formulas

$$\dot T = \eta_1 - T(1 + |T - S|), \qquad \dot S = \eta_2 - S(\eta_3 + |T - S|)$$

$$\dot h = -h/\tau - \alpha\,h(t - \delta) \quad \text{(ENSO delay)}$$

$$\dot X_i = (X_{i+1} - X_{i-2}) X_{i-1} - X_i + F$$

$$v_{\max}^2 = \frac{T_s - T_o}{T_o}\,\frac{C_k}{C_d}\,(k_0^* - k_a), \qquad \omega = U k - \frac{\beta k}{k^2 + l^2}$$

## Parameters
| Parameter | Default | Meaning                         |
|-----------|---------|---------------------------------|
| `F`       | 8       | Lorenz-96 forcing (chaotic)     |
| `(T_s,T_o)`| (302, 200) K | Hurricane SST + outflow T  |
| `tau`     | 6 mo    | ENSO delay                      |

## Sample usage
```python
from src.climate_dynamics_lab import render_climate_dynamics_lab_tab
render_climate_dynamics_lab_tab()
```

**References:** Stommel1961; SuarezSchopf1988; HeldHou1980; Emanuel1986; Milankovitch1941.
