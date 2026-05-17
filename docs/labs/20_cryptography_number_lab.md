# 20 — Cryptography & Number Theory Lab (Lambda)

**Module:** `src/cryptography_number_lab.py`

Eight algorithms across analytic number theory, public-key
cryptography, elliptic curves, and finite-field arithmetic.

## Algorithms (8)
1. RSA key generation + encryption.
2. Elliptic curve y^2 = x^3 + a x + b — point doubling/addition.
3. Prime gap distribution (Sieve + Cramer conjecture).
4. Riemann zeta on the critical line (Euler-Maclaurin).
5. Modular arithmetic Cayley table.
6. Hash avalanche effect (xorshift mixer).
7. AES S-box (GF(2^8) inversion + affine).
8. Diffie-Hellman key exchange.

## Key formulas

$$N = p q, \quad e d \equiv 1 \pmod{\varphi(N)}, \qquad c = m^e \bmod N, \quad m = c^d \bmod N$$

$$2 P = (\lambda^2 - 2 x_P,\ \lambda(x_P - x_R) - y_P), \quad \lambda = (3 x_P^2 + a)/(2 y_P)$$

$$\zeta(1/2 + i t) \quad \text{via Euler-Maclaurin}$$

$$S(x) = \mathrm{Aff}(x^{-1} \in \mathrm{GF}(2^8)), \qquad K = A^b = B^a \bmod p$$

## Parameters
| Parameter | Default | Meaning                          |
|-----------|---------|----------------------------------|
| `e`       | 65537   | RSA public exponent              |
| `(a,b)`   | (-1, 1) | Elliptic-curve coefficients      |
| `p`       | small prime | Educational DH modulus       |

## Sample usage
```python
from src.cryptography_number_lab import render_cryptography_number_lab_tab
render_cryptography_number_lab_tab()
```

**References:** RivestShamirAdleman1978; DiffieHellman1976.
