# 06 — Quantum Field & Tensor Network Lab (Psi-1)

**Module:** `src/quantum_field_lab.py`

Pure-NumPy quantum-information playground seeded by an elevation field
remapped to a normalised complex amplitude vector.

## Algorithms (8)
1. State-vector quantum simulator (1-8 qubits).
2. Schmidt decomposition + von Neumann entropy.
3. Trotter-Suzuki time evolution (Transverse-field Ising).
4. Matrix Product State compression via SVD.
5. Discrete Wigner quasi-probability (qubit).
6. GHZ / W / Bell state generators.
7. Density matrix and partial trace.
8. Circuit-diagram renderer.

## Key formulas

$$|\psi'\rangle = (I \otimes \cdots \otimes G \otimes \cdots \otimes I)|\psi\rangle$$

$$M = U \Sigma V^\dagger, \quad S(\rho_A) = -\sum_k \lambda_k^2 \log_2 \lambda_k^2$$

$$H = -J \sum_{\langle i,j\rangle} Z_i Z_j - h \sum_i X_i$$

$$U(\Delta t) \approx e^{-i \Delta t H_X / 2}\,e^{-i \Delta t H_{ZZ}}\,e^{-i \Delta t H_X / 2}$$

## Parameters
| Parameter | Default | Meaning                          |
|-----------|---------|----------------------------------|
| `n_qubits`| 4       | Total qubits                     |
| `chi`     | {2,4,8,16} | MPS bond dimensions           |
| `J,h`     | (1,1)   | TFI coupling, transverse field   |

## Sample usage
```python
from src.quantum_field_lab import render_quantum_field_lab_tab
render_quantum_field_lab_tab()
```

**References:** Wootters1987; Schollwock 2011 (DMRG/MPS).
