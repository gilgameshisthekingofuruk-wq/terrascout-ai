# 10 — Neural Field & Active-Matter Lab (Xi-1)

**Module:** `src/neural_active_field_lab.py`

Eight algorithms across computational neuroscience, active matter,
chaos, and reservoir computing.

## Algorithms (8)
1. Hodgkin-Huxley action potential (squid axon).
2. FitzHugh-Nagumo excitable phase plane.
3. Wilson-Cowan neural mass model.
4. Izhikevich neuron zoo (20+ firing patterns).
5. Vicsek self-propelled flocking.
6. Kuramoto coupled oscillators.
7. Echo state reservoir (Mackey-Glass prediction).
8. Leaky integrate-and-fire network (80E + 20I).

## Key formulas

$$C \frac{dV}{dt} = -g_{Na} m^3 h (V - E_{Na}) - g_K n^4 (V - E_K) - g_L (V - E_L) + I$$

$$\dot v = v - v^3/3 - w + I, \qquad \dot w = \varepsilon (v + a - b w)$$

$$\dot \varphi_i = \omega_i + \frac{K}{N} \sum_j \sin(\varphi_j - \varphi_i)$$

$$x(t+1) = \tanh(W_{in} u(t) + W x(t))$$

## Parameters
| Parameter   | Default | Meaning                        |
|-------------|---------|--------------------------------|
| `eta`       | 0.1     | Vicsek noise (phase transition)|
| `K`         | varied  | Kuramoto coupling              |
| `N_resv`    | 400     | Reservoir size                 |

## Sample usage
```python
from src.neural_active_field_lab import render_neural_active_field_lab_tab
render_neural_active_field_lab_tab()
```

**References:** HodgkinHuxley1952; Izhikevich2003; Kuramoto1975; Vicsek1995.
