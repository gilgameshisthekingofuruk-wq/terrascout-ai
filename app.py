import html as html_module
import streamlit as st
import os
import json

# --- PROJ FIX ---
# PROJ_LIB is now handled by start_pocket_gis.bat
# ----------------

# ═══════════════════════════════════════════
# LAZY LOADING OPTIMIZATION
# Modules are now loaded on-demand to reduce startup time from 15-20s to 2-3s
# ═══════════════════════════════════════════
from src.module_loader import load_module_render_function
from src.analyzer import GeoAnalyzer
from src.ui import render_sidebar, render_map, display_results, display_dataframe, render_project_sidebar, render_image_uploader, render_history_gallery
from src.project_manager import ProjectManager
import streamlit.components.v1 as components

try:
    from streamlit_folium import st_folium
    HAS_ST_FOLIUM = True
except ImportError:
    HAS_ST_FOLIUM = False

# --- SESSION PERSISTENCE ---
SESSION_FILE = "output/last_session.json"

def save_session(results):
    try:
        os.makedirs("output", exist_ok=True)
        with open(SESSION_FILE, "w") as f:
            json.dump(results, f, indent=2)
    except Exception:
        pass

def load_session():
    try:
        if os.path.exists(SESSION_FILE):
            with open(SESSION_FILE, "r") as f:
                return json.load(f)
    except Exception:
        pass
    return None

# Page Config
st.set_page_config(
    page_title="TerraScout AI",
    layout="wide",
    page_icon="🌍",
    initial_sidebar_state="expanded"
)


# ═══════════════════════════════════════════
# MODULE REGISTRY
# ═══════════════════════════════════════════
MODULE_REGISTRY = [
    {
        "category": "Analysis & AI",
        "color": "cyan",
        "modules": [
            {"id": "open_buildings",  "icon": "🛖", "name": "Open Buildings AI", "desc": "Instantly overlay Google & Microsoft AI building detections in any remote forest", "render": "_lazy_load"},
            {"id": "stage1_cv",       "icon": "📐", "name": "Stage-1 CV Pre-Processor", "desc": "Local OpenCV pipeline: Canny/Sobel + Hough lines/circles + 90° corner detection — finds hidden man-made geometric anomalies", "render": "_lazy_load"},
            {"id": "terrain_3d_explorer", "icon": "🏔️", "name": "Terrain 3D Explorer", "desc": "Hardware-accelerated 3D terrain mesh with extruded OSM buildings + POI pins via deck.gl — pan/rotate/zoom in real time", "render": "_lazy_load"},
            {"id": "timelapse_satellite", "icon": "🛰️", "name": "Satellite Time-Lapse", "desc": "NASA GIBS multi-year imagery (MODIS / VIIRS / Landsat / fires / NDVI) with date slider for deforestation, urban growth, fire scars", "render": "_lazy_load"},
            {"id": "hillshade_relief", "icon": "▲", "name": "Hillshade Relief Explorer", "desc": "Directional 3D shaded relief — Horn's slope/aspect + sun azimuth/altitude controls on SRTM 30 m elevation", "render": "_lazy_load"},
            {"id": "heatmap_animator", "icon": "◈", "name": "Animated Seismic Heatmap", "desc": "USGS earthquake catalog with time-bucketed playback — watch swarm migration & aftershock decay in motion", "render": "_lazy_load"},
            {"id": "wind_flow_3d", "icon": "≋", "name": "Wind Flow 3D", "desc": "Atmospheric vector field at 6 pressure levels (1000–300 hPa) — directional cones colour-coded by speed via Open-Meteo", "render": "_lazy_load"},
            {"id": "aurora_density_3d", "icon": "✦", "name": "Aurora Density 3D", "desc": "Volumetric event density (lon × lat × time) with isosurface + volume rendering — USGS / NASA EONET sources", "render": "_lazy_load"},
            {"id": "spatial_stats_lab", "icon": "∮", "name": "Spatial Statistics Lab", "desc": "Anisotropic variogram + Kriging + Moran's I + LISA + Getis-Ord Gi* + Ripley's K + Fractal D + PCA — pure-NumPy geostatistics with 5 coordinated views", "render": "_lazy_load"},
            {"id": "stochastic_field_lab", "icon": "𝒩", "name": "Stochastic Field Lab", "desc": "Cholesky-stable Gaussian Process Regression (anisotropic ARD-RBF + marginal-likelihood tuning) + Archimedean copulas (Clayton/Gumbel/Frank with λ_L, λ_U tail dependence) + Spectral clustering on normalised Laplacian + Kalman filter & RTS smoother + Quantile regression at τ∈{0.05,0.5,0.95} via pinball loss + Persistent H₀ super-level filtration — 6 coordinated probabilistic views", "render": "_lazy_load"},
            {"id": "manifold_dynamics_lab", "icon": "ℳ", "name": "Manifold · Dynamics Lab", "desc": "Diffusion maps (Coifman-Lafon α-normalised heat kernel) + Ornstein-Uhlenbeck SDE fit & 200-path simulation + Gray-Scott reaction-diffusion PDE (Turing patterns) + Sinkhorn-Knopp entropic optimal transport with W₂ + Generalised Pareto Distribution (peaks-over-threshold) + return-level curves + Helmholtz-Hodge decomposition (DCT spectral inversion) — 6 nonlinear-dynamics views", "render": "_lazy_load"},
            {"id": "hyperdimensional_terrain_lab", "icon": "⨁", "name": "Hyperdimensional Terrain Lab", "desc": "WGS-84 ECEF earth-curvature-corrected 3-D surface + 3 Keplerian satellite orbits (LEO/MEO/GEO with Newton-iteration Kepler solver) + barometric ISA volumetric pressure column + Dijkstra eikonal geodesics from centre to N/S/E/W + Gaussian & mean curvature overlay + cross-section tomography slice + animated 36-frame fly-through camera + Welch PSD + slope-aspect circular-variance compass — 7 coordinated 3-D views", "render": "_lazy_load"},
            {"id": "computational_dynamics_lab", "icon": "∂", "name": "Computational Dynamics Lab", "desc": "Heat equation FTCS + Wave equation leapfrog + Saint-Venant shallow-water 2-D Lax-Friedrichs + Filtered Back-Projection (Radon inverse, ramp filter) + Brusselator reaction-diffusion (Hopf-bifurcation spirals) + RK4 Lagrangian particle tracking on −∇h + Tikhonov-regularised inverse deblur with L-curve λ search + radial PSD diagnostics — 8 coordinated PDE/inverse-problem views", "render": "_lazy_load"},
            {"id": "geophysical_inverse_lab", "icon": "∇⁻¹", "name": "Geophysical Inverse & Operator Lab", "desc": "Metropolis-Hastings random-walk MCMC + Hamiltonian Monte Carlo (leapfrog) for Bayesian (μ,σ) posterior + Proper Orthogonal Decomposition via SVD with rank-k Eckart-Young reconstruction + LASSO ℓ₁ coordinate descent regularisation path on polynomial basis + 2-D Daubechies-4 multi-level discrete wavelet transform + Conjugate Gradient Poisson solver with Jacobi preconditioner + Chambolle-Pock primal-dual TV denoising + autocorrelation/ESS/scree diagnostics — 8 coordinated inverse-problem & operator views", "render": "_lazy_load"},
            {"id": "quantum_field_lab", "icon": "Ψ", "name": "Quantum Field & Tensor Network Lab", "desc": "Pure-NumPy 1-8 qubit state-vector simulator (Hadamard/CNOT/CZ/Pauli/phase/rotation gates) + Schmidt decomposition with von Neumann entanglement entropy + Trotter-Suzuki second-order time evolution under transverse-field Ising Hamiltonian + Matrix Product State left-canonical SVD compression with bond-dimension truncation χ + discrete Wootters Wigner function with non-classicality witnesses + GHZ/W/Bell/elevation-seeded state preparations + density matrix Re/Im heatmaps + per-qubit Bloch sphere projections + auto-generated circuit diagram — 8 coordinated quantum-information views", "render": "_lazy_load"},
            {"id": "topological_climate_lab", "icon": "Θ", "name": "Topological Atmosphere & Climate Lab", "desc": "Barotropic 2-D Navier-Stokes (vorticity-streamfunction, FFT spectral Poisson + Adams-Bashforth advection + integrating factor diffusion) + Lorenz-63 chaotic attractor (RK4 + Poincaré section) + FTLE Finite-Time Lyapunov Exponent for Lagrangian Coherent Structures via Cauchy-Green tensor + ISA atmospheric multi-layer tomography (5-layer pressure/temperature stack) + Persistent cohomology H₁ via Vietoris-Rips on FTLE high-points + Takens delay-embedding with mutual-information lag selection — 8 coordinated chaos & topology views", "render": "_lazy_load"},
            {"id": "cosmological_field_lab", "icon": "Λ", "name": "Cosmological & Relativistic Field Lab", "desc": "FLRW Friedmann scale-factor evolution (RK4 backward + forward, ΛCDM Ω_m + Ω_Λ + Ω_r + Ω_k) + Schwarzschild Kretschmann scalar K = 48G²M²/(c⁴r⁶) + Flamm's paraboloid 3D embedding + gravitational lensing photon trajectories with deflection α = 4GM/(c²b) + CMB angular power spectrum D_ℓ with acoustic peaks + Silk damping + Press-Schechter halo mass function dn/dlnM with f(ν) = √(2/π) ν exp(-ν²/2) + NFW dark matter density profile ρ ∝ 1/[(r/r_s)(1+r/r_s)²] with circular velocity + primordial P(k) with BBKS transfer function + cosmic energy budget Ω_i(a) — 8 coordinated General Relativity & cosmology views", "render": "_lazy_load"},
            {"id": "plasma_mhd_field_lab", "icon": "Φ", "name": "Plasma & Magnetohydrodynamic Field Lab", "desc": "Earth dipole magnetosphere McIlwain L-shells r(θ)=L sin²θ in 3D + Parker heliospheric spiral B_φ/B_r=-Ω(r-r_⊙)/v_sw with pitch-angle profile + 2D resistive MHD induction ∂B/∂t=∇×(v×B)+η∇²B on Taylor-Green carrier with magnetic Reynolds R_m + Sweet-Parker reconnection scaling R=1/√S vs Petschek + 1D1V Vlasov-Poisson Cheng-Knorr semi-Lagrangian Landau damping with theoretical γ_L = -√(π/8)/k³ exp(-1/2k²-3/2) + MHD wave dispersion (fast/slow/Alfvén) ω(k,θ) 3D surfaces + Feldstein auroral oval north-pole stereographic with K_p forcing + Chapman-Ferraro magnetopause stand-off r_mp/R_E = (2B_E²/μ₀ρv²)^(1/6) + Shue '97 magnetopause shape + bow shock geometry + solar-wind ram-pressure arrows — 8 coordinated kinetic & MHD plasma views", "render": "_lazy_load"},
            {"id": "neural_active_field_lab", "icon": "Ξ", "name": "Neural Field & Active-Matter Lab", "desc": "Hodgkin-Huxley action potentials with full 4D ion-channel dynamics (m³h Na⁺ activation/inactivation, n⁴ K⁺ rectifier, leak conductance) + FitzHugh-Nagumo excitable phase plane with cubic nullclines + 3D limit cycle (v,w,t) + Wilson-Cowan E/I neural mass with sigmoid activation and gamma-band oscillations + Izhikevich neuron zoo (RS/IB/CH/FS/LTS/TC firing patterns via 4 parameters a,b,c,d) + Vicsek self-propelled flocking with periodic boundaries and polar order parameter Φ=|<exp(iθ)>| measuring orientational synchrony + Kuramoto coupled-oscillator network with N=200 Lorentzian-frequency oscillators and synchronisation onset at K_c=2/(πg(0)) + Echo State Reservoir Computing with N=400 sparse recurrent units forecasting Mackey-Glass τ=17 chaos via ridge regression + Leaky Integrate-and-Fire spiking network (80 excitatory + 20 inhibitory) with raster + population firing rate + ISI distribution — 8 coordinated computational-neuroscience & active-matter views", "render": "_lazy_load"},
            {"id": "info_geometric_lab", "icon": "Ω", "name": "Information-Geometric & Tensor-Network Lab", "desc": "Fisher information manifold for Gaussian family I=diag(1/σ², 2/σ²) with constant negative curvature K=-1/2 (3D Plotly surface + heatmap of volume element √(det I)) + Natural Gradient Descent θ←θ−ηI⁻¹∇L vs vanilla SGD trajectory comparison on MLE loss + Wasserstein-2 barycenter via Sinkhorn iteration of K=4 Gaussian-mixture distributions on 2D grid + Tensor Train (TT) decomposition with TT-SVD adaptive bond-dimension truncation and compression-ratio reporting + Poincaré hyperbolic embedding of binary tree (depth=5) via Riemannian SGD on hyperbolic-distortion loss with disk-boundary visualization + Persistent H₁ cohomology via Vietoris-Rips union-find tracking Betti₀ and Betti₁ across filtration radii on annular point clouds + KL divergence geometry on 3-simplex with I-projection onto constrained subset (q₃=0.4) rendered as ternary plot with barycentric→Cartesian map + bias-corrected Sinkhorn divergence S_ε(p,q)=OT_ε(p,q)−½OT_ε(p,p)−½OT_ε(q,q) with optimal transport coupling matrix heatmap — 8 coordinated information-geometry & optimal-transport views", "render": "_lazy_load"},
            {"id": "game_theory_lab", "icon": "Γ⁷", "name": "Game Theory & Evolutionary Dynamics Lab (Gamma-27)", "desc": "Nash equilibrium support-enumeration solver for 4 canonical 2x2 bimatrix games (Prisoner's Dilemma, Battle of the Sexes, Chicken, Matching Pennies) finding all pure + mixed equilibria with row/column expected payoffs and payoff-matrix mosaic + 3-strategy replicator dynamics x_i'=x_i(f_i-<f>) for Rock-Paper-Scissors with 12 random initial conditions on the 2-simplex showing neutral spirals around the (1/3,1/3,1/3) mixed ESS (zero-sum games are conservative) + Axelrod-style round-robin Iterated Prisoner's Dilemma tournament with 7 strategies (AllC, AllD, TFT, GTFT, Pavlov win-stay-lose-shift, Random, Grudger) at T=5/R=3/P=1/S=0 payoffs across 200 rounds + pairwise score heatmap + ranked bar chart + Hawk-Dove ESS landscape p_H* = min(V/C, 1) on a 60x60 (V, C) parameter grid with V=C diagonal marker showing pure-Hawk vs mixed regimes + Cournot quantity duopoly best-response convergence q_i = (a-c-q_j)/2 to Nash q* = (a-c)/3 + Bertrand price duopoly best-response showing prices collapse to marginal cost + first-price sealed-bid auction symmetric BNE bidding b(v) = v(n-1)/n vs truthful 45-degree line + revenue-equivalence verification 1st vs 2nd price vs theoretical (n-1)/(n+1) on 5000 Monte Carlo samples + exact Shapley-value cooperative-game allocation phi_i = sum over permutations of marginal contributions for the airport-runway 5-player cost game with efficiency check (sum = grand-coalition value) + VCG (Vickrey-Clarke-Groves) mechanism truthfulness proof showing utility u(b) is constant for all b > opponent_bid (truthful bidding is dominant strategy) — 8 coordinated game-theory & mechanism-design views", "render": "_lazy_load"},
            {"id": "wave_acoustics_lab", "icon": "Ψ⁶", "name": "Wave Propagation & Acoustics Lab (Psi-26)", "desc": "2D wave-equation FDTD u_tt = c^2 (u_xx + u_yy) on a 96x96 reflecting box with Ricker-wavelet point source showing diffraction + interference snapshots at 6 timesteps with stable CFL = 0.49 + image-source-method 3D room impulse response with N=4-image axis mirroring + per-bounce wall-absorption decay (1-alpha)^n + Schroeder backward-integrated decay curve and RT60 reverberation time estimate to -60 dB threshold + linear N-mic delay-and-sum beamforming with steering vector tau_n = d*sin(theta_steer)/c rendered as polar dB pattern AND linear-axis dB curve with main-lobe + side-lobe pattern at configurable frequency 500-6000 Hz + Doppler-shift moving source f_obs = f_src*(c +- v_obs)/(c -+ v_src) with line-of-sight projection at retarded time showing instantaneous frequency curve as siren passes observer at 5 m miss distance + KdV soliton collision via spectral split-step Fourier u_t + 6 u u_x + u_xxx = 0 with 2 sech^2 solitons of different amplitude where taller overtakes shorter and asymptotic shape recovers (integrable PDE inverse-scattering signature) rendered as 3D space-time surface + water-wave dispersion omega = sqrt(g k tanh(k h)) with phase velocity c_p = omega/k and group velocity c_g = d omega/dk plotted vs wavelength for configurable depth showing deep-water (kh>>1) vs shallow-water (kh<<1) limit + Helmholtz resonator f_H = (c/2pi) sqrt(A/(VL)) with Lorentzian frequency response |H(f)|^2 = 1/(1+Q^2(f/f_H - f_H/f)^2) and Q-factor bandwidth marker + 9 lowest 2D rectangular-room eigenmodes u_mn(x,y) = sin(m pi x/Lx) sin(n pi y/Ly) at f_mn = (c/2)sqrt((m/Lx)^2+(n/Ly)^2) rendered as 3x3 mosaic of 3D Plotly surfaces — 8 coordinated wave & acoustics views", "render": "_lazy_load"},
            {"id": "fractal_geometry_lab", "icon": "Φ⁵", "name": "Fractal Geometry & IFS Lab (Phi-25)", "desc": "Fully vectorized Mandelbrot escape-time renderer z_{n+1}=z_n^2+c with smooth log-iteration coloring, configurable zoom (0.5-50x) and 120-iteration depth on a 400x300 grid + Julia set parameter sweep with 4 canonical c-values (-0.7+0.27i, -0.4+0.6i, 0.285+0.01i, -0.835-0.232i) showing connected vs Cantor-dust topology + iterated function system attractors via the chaos game (Barnsley fern with 4 affine maps + probabilities, Sierpinski triangle 3-vertex chaos game, Heighway dragon 2-map IFS with sqrt(0.5) scaling and 45 deg+135 deg rotations) on 25k-60k random iterations + Lindenmayer L-system turtle graphics with axiom + production-rule iteration rendering Koch snowflake (F+F--F+F at 60 deg), Heighway dragon (FX with X->X+YF+, Y->-FX-Y at 90 deg), and branching plant (X->F+[[X]-X]-F[-FX]+X with stack-based bracket recursion at 25 deg) + 4 strange attractors in 3D R^3 (Lorenz-63 sigma=10 rho=28 beta=8/3, Roessler a=b=0.2 c=5.7, Aizawa with z-coupled cubic feedback, Halvorsen cyclic) integrated via RK4 with speed-colored Plotly Scatter3d traces + Minkowski-Bouligand box-counting dimension D=lim log N(eps)/log(1/eps) numerically estimated on the Sierpinski IFS attractor verifying D=log(3)/log(2) ~ 1.585 + multifractal singularity spectrum f(alpha) for binomial cascade with mass split p_left:1-p_left, computing tau(q)=-log_2(p^q+(1-p)^q), Legendre transform alpha(q)=-dtau/dq, f(alpha)=q*alpha+tau, and analytic information dimension D_1 = -p log_2 p - (1-p) log_2(1-p) + complex Newton's method basins for f(z)=z^3-1 with 3-color basin map showing Wada continuum boundaries (every boundary point touches all 3 basins) — 8 coordinated fractal-geometry views", "render": "_lazy_load"},
            {"id": "symplectic_chaos_lab", "icon": "Σ⁴", "name": "Symplectic Geometry & Hamiltonian Chaos Lab (Sigma-24)", "desc": "Chirikov-Taylor standard map p'=p+K sin(theta), theta'=theta+p' with 25 simultaneous orbits across the KAM-breakdown threshold K_c=0.97163 (Greene's golden number) showing transition from invariant tori to global chaotic sea + Henon-Heiles Poincare section x=0 with 4D RK4 integration of H=(px^2+py^2)/2 + (x^2+y^2)/2 + x^2 y - y^3/3 across 12 orbits at energy E approaching the 1/6 escape threshold revealing nested KAM tori at low E and chaotic ergodicity at high E + symplectic Stormer-Verlet leapfrog vs non-symplectic RK4 energy-drift comparison on the pendulum H=p^2/2 - cos(q) demonstrating leapfrog conserves modified Hamiltonian forever while RK4 dissipates linearly + action-angle (I, theta) transformation on harmonic oscillator across 8 energy shells with side-by-side (q,p) phase space and (theta, I) trivialization + Arnold tongues mode-locking heatmap on the circle map theta'=theta + Omega + (K/2pi) sin(2 pi theta) computing rotation number rho across 200x120 (Omega, K) grid with golden-criticality K=1 marker + Bunimovich stadium billiard with rectangle + 2 semicircular caps and exact specular-reflection geometry showing 500 ergodic bounces + Kepler orbit symplectic-integrated with Runge-Lenz A=p x L - hat r vector conservation visualized as 8 fixed-direction arrows + |A|(t) drift curve proving zero perihelion precession + Hopf-link Gauss linking number Lk = (1/4pi) integral over C1 x C2 of (r1-r2) cdot (dr1 x dr2)/|r1-r2|^3 in 3D verifying topological invariant equals +1 — 8 coordinated symplectic-geometry & nonlinear-dynamics views", "render": "_lazy_load"},
            {"id": "qcd_particle_lab", "icon": "Λ³", "name": "QCD & Particle Physics Lab (Lambda-23)", "desc": "1-loop perturbative QCD running coupling alpha_s(Q^2) = 12pi/[(33-2N_f)log(Q^2/Lambda_QCD^2)] across 1 GeV to 3 TeV with tau, M_Z, M_top, LHC scale markers showing asymptotic freedom + Cornell quark-antiquark static potential V(r) = -alpha_s/r + sigma*r decomposed into Coulomb + linear-confinement components with dissociation radius marker + lattice SU(2) gauge theory on 6^3 periodic 3D lattice with Metropolis-Hastings on Wilson action measuring mean plaquette <P> vs beta=4/g^2 across the strong-to-weak coupling crossover + DGLAP-evolved parton distribution functions x*f(x,Q^2) for valence u,d, gluon, sea at Q=2,10,100 GeV showing Bjorken scaling violation and small-x gluon rise + e+e- -> mu+mu- via virtual photon QED amplitude with full angular distribution dsigma/dOmega = alpha^2/(4s)(1+cos^2 theta) on polar plot + 3D Feynman vertex visualization + deep inelastic scattering F2(x,Q^2) structure function with charge-weighted parton sum across 4 Q^2 scales + anti-k_T jet clustering algorithm (Cacciari-Salam-Soyez) on synthetic 30-particle event with R=0.4 cone showing 3D pT-eta-phi space + jet 4-momenta reconstruction + |V_CKM|^2 quark-mixing matrix heatmap + 2-flavor neutrino oscillation P(nu_mu->nu_tau) = sin^2(2theta) sin^2(1.27 dm^2 L/E) vs L/E baseline-energy ratio — 8 coordinated high-energy & lattice-QCD views", "render": "_lazy_load"},
            {"id": "holographic_spacetime_lab", "icon": "ℵ", "name": "Holographic Spacetime Lab (Aleph-22)", "desc": "AdS/CFT-correspondence playground in the Poincaré patch + Ryu-Takayanagi entanglement entropy S(L)=(c/3)log(L/ε) with explicit semicircle minimal-surface render in the (x,z) bulk + Page curve for evaporating Schwarzschild BH showing fine-grained S_Page=min(S_rad,S_BH) and Page-time t_Page where Hawking radiation entropy crosses horizon entropy + Susskind complexity-equals-volume CV duality with maximal-volume slice exhibiting late-time linear growth dC_V/dt~M + MERA tensor network coarse-graining with bond dimension χ producing log(χ)-per-layer entanglement entropy and matching CFT log scaling + Van Raamsdonk emergent metric from mutual information I(A:B) on N=24 boundary regions with MDS embedding showing geometry literally arising from entanglement structure + full Bekenstein-Hawking thermodynamics across 5 mass scales (1 M☉ → M87* 10⁹ M☉) with T_H=ℏc³/(8πGMk_B) and S_BH=k_B·A/(4ℓ_P²) on log scale + Calabrese-Cardy replica trick computing Renyi S_n=(c/6)(1+1/n)log(L/ε) for n=2..6 with numerical n→1 extrapolation matching RT prediction to machine precision — 8 coordinated quantum-gravity & holography views", "render": "_lazy_load"},
            {"id": "optics_photonics_lab", "icon": "Π²", "name": "Optics & Photonics Lab", "desc": "1D Maxwell FDTD with Yee staggered grid + Mur absorbing boundary + dielectric slab transmission/reflection at CFL=0.5 + Fresnel s/p reflectance R_s,R_p across full 0-90° angle range with Brewster angle (R_p=0) and total-internal-reflection critical-angle markers + N-slit diffraction grating I=(sin(Nδ/2)/sin(δ/2))² with principal-maxima orders + Airy disk circular-aperture diffraction (2J₁(x)/x)² with Rayleigh resolution criterion 1.22λ/D + 1D photonic-crystal DBR transfer-matrix M=(M₂M₁)^N reflectivity vs wavelength showing photonic stop bands + step-index optical fiber V=(2πa/λ)NA with single-mode cutoff V_c=2.405 + Jones polarization calculus chain (linear→QWP→polarizer) with Stokes (S₀,S₁,S₂,S₃) parameters + 3D Poincaré sphere mapping + degree-of-polarization + polarization-ellipse rendering + Gaussian beam waist evolution w(z)=w₀√(1+(z/z_R)²) with intensity heatmap I(r,z) and Rayleigh range markers + off-axis hologram I=|E_obj+E_ref|² with FFT spectrum showing 3 spectral peaks and reconstruction via +1-order spatial-frequency mask — 8 coordinated electromagnetism & Fourier-optics views", "render": "_lazy_load"},
            {"id": "cryptography_number_lab", "icon": "Λ²", "name": "Cryptography & Number Theory Lab", "desc": "Educational RSA key generation with Miller-Rabin primality test, extended-Euclidean modular inverse, encryption c=m^e mod N and decryption m=c^d mod N round-trip + elliptic curve y²=x³+ax+b real plot with iterated point doubling P→2P→4P→8P showing the geometric tangent-chord rule + Sieve of Eratosthenes prime gap distribution histogram + Cramer conjecture gap_n vs (log p_n)² scatter + Riemann zeta on critical line ζ(½+it) with first 12 known non-trivial zeros marked + modular Cayley table heatmap of Z_m multiplication with primitive-root identification + xorshift32 hash avalanche bar chart vs ideal 16/32 strict-avalanche line + AES S-box 16×16 hex heatmap + 32×32 differential distribution table proving max-differential ≤ 4 (S-box optimal) + Diffie-Hellman key exchange demonstration in Z_p* with Alice/Bob secret-key agreement — 8 coordinated cryptography & number-theory views", "render": "_lazy_load"},
            {"id": "climate_dynamics_lab", "icon": "Ω³", "name": "Climate Dynamics & Atmospheric Lab", "desc": "Stommel two-box thermohaline circulation with bistable Q=T-S equilibria + ENSO Suarez-Schopf delay differential oscillator dh/dt=h-h³-α·h(t-δ) with Fourier spectrum showing 36-72 month period + Lorenz-96 atmospheric proxy with 40 chaotic variables under forcing F + Hadley cell Held-Hou angular-momentum-conserving zonal wind u(φ) and ITCZ latitude φ_H + zero-D ice-albedo energy-balance model with bistable Snowball↔warm equilibria + Milankovitch orbital forcing (eccentricity 100kyr, obliquity 41kyr, precession 23kyr) with 65°N insolation + Hurricane Maximum Potential Intensity (Emanuel) v_max² = (T_s-T_o)/T_o · Cₖ/C_d · L_v q_sat (1-RH) with Saffir-Simpson categorisation + barotropic Rossby wave dispersion ω = Uk - βk/(k²+l²) jet-stream meanders 3D streamfunction surface — 8 coordinated geophysical-fluid-dynamics views", "render": "_lazy_load"},
            {"id": "computational_biology_lab", "icon": "Ξ²", "name": "Computational Biology & Genomics Lab", "desc": "DNA k-mer spectrum analysis with Shannon entropy + sequence-complexity index = H/log2(4^k) + Smith-Waterman local alignment via dynamic programming with traceback, scoring matrix H(i,j) heatmap and aligned subsequence + 2D HP lattice protein folding (Dill model) with simulated-annealing pivot moves, energy E = -|HH non-bonded contacts|, side-by-side fold conformation + energy history + DNA-to-protein translation via 64-codon table with codon usage histogram and Relative Synonymous Codon Usage RSCU = (observed×n_synonymous)/total + UPGMA phylogenetic tree from pairwise distance matrix with weighted-arithmetic-mean clustering and dendrogram visualization + 3-gene Repressilator (Elowitz-Leibler 2000) ODE dX_i/dt = β/(1+(X_repressor/K)^n)-γ X_i with Hill repression giving sustained oscillations + 3D phase portrait + NK fitness landscape with L loci × K-rugged neighbour dependence, local optima count, adaptive walk trajectory + BLOSUM-like log-odds substitution matrix S(a,b) = round(2 log2(P(a,b)/(P(a)P(b)))) with diagonal-positive validation — 8 coordinated bioinformatics & genomics views", "render": "_lazy_load"},
            {"id": "quantum_gravity_lab", "icon": "Ω²", "name": "Quantum Gravity & Black Hole Lab", "desc": "Schwarzschild geodesic RK4 integration in equatorial plane with effective-potential V(r)=(1-r_s/r)(1+L²/r²) showing photon-sphere capture at r=3M and ISCO at r=6M + Kerr black hole rotating-spacetime 3D rendering with event horizon r_+ = M+√(M²-a²) (red sphere) and ergosphere r_ergo(θ) = M+√(M²-a²cos²θ) (gold envelope) + 3D gravitational lensing photon ray-trace past Schwarzschild BH with critical impact parameter b_crit = 3√3 M ≈ 5.196 M discriminating capture vs deflection + thin Keplerian accretion disk with combined gravitational-redshift × Doppler-beaming colormap (blue-shifted approaching limb, red-shifted receding) at user-tunable inclination + binary-inspiral gravitational wave chirp h+(t)/h×(t) from quadrupole formula f(t)~(t_c-t)^(-3/8) with chirp-mass M_chirp=(m₁m₂)^(3/5)/(m₁+m₂)^(1/5) and ISCO frequency cutoff + Penrose conformal diagram of Schwarzschild exterior with future/past horizons and singularity + Hawking temperature T_H = ℏc³/(8πGMk_B) Planck spectrum + mass-temperature curve from primordial 10⁻¹⁵ M⊙ to supermassive 10⁹ M⊙ + ADM 3+1 decomposition of slow Kerr lapse α(r,θ) and shift β^φ(r,θ) frame-dragging — 8 coordinated General-Relativity & black-hole-physics views", "render": "_lazy_load"},
            {"id": "soft_matter_polymer_lab", "icon": "Φ²", "name": "Soft-Matter & Polymer Physics Lab", "desc": "3D Self-Avoiding Walk on cubic lattice with Rosenbluth backtrack rejection + Flory exponent ν fit from log-log ⟨R²⟩(N) (theory ν₃=0.588) + Gaussian chain end-to-end |R| histogram with theoretical 3D PDF P(R) = 4πR²(3/(2πNb²))^(3/2) exp(-3R²/(2Nb²)) overlay + Worm-Like Chain (Kratky-Porod) with discrete bending Boltzmann sampling and persistence-length recovery via ⟨R²⟩=2l_pL(1-(l_p/L)(1-e^(-L/l_p))) + Rouse normal-mode decomposition X_p = (1/N)Σcos(pπn/N)R_n with verified ⟨|X_p|²⟩~1/p² scaling + 3D bond percolation on cubic lattice with union-find largest-cluster identification + critical-fraction sweep across Onsager-Hammersley critical p_c≈0.2488 + Edwards-Wilkinson surface ∂h/∂t=ν∇²h+η with Family-Vicsek roughness W~t^β β=1/4 in 1D + nonlinear KPZ equation ∂h/∂t=ν∇²h+(λ/2)(∇h)²+η with β=1/3 universality class + Helfrich fluctuating membrane h(x,y) with bending modulus κ and surface tension σ giving spectrum |h_k|²=k_BT/(κk⁴+σk²) — 8 coordinated soft-matter & statistical-mechanics views", "render": "_lazy_load"},
            {"id": "lie_group_geometry_lab", "icon": "Γ", "name": "Differential Geometry & Lie Group Lab", "desc": "Riemannian metric on embedded 2-manifolds (sphere R²+R²sin²θ, torus (R+r cos v)²+r², saddle z=u²-v²) with closed-form Gauss curvature K coloured 3D Plotly Surface + RK4 geodesic integration of the geodesic equation d²x^k/ds²+Γ^k_ij dx^i/ds dx^j/ds=0 on the torus with closed-form Christoffel symbols + parallel transport around latitude circle on sphere with holonomy angle = 2π(1-cos θ) = enclosed solid angle, animated tangent vectors along the loop + exponential map exp_p showing 16 radial geodesics from p∈S² with cut-locus structure + Killing vector fields rendered as Plotly Cone fields (sphere: 3 so(3) rotation generators K_x,K_y,K_z; torus: u(1)⊕u(1) ∂_u and ∂_v) + SO(3) Lie algebra basis matrices J_x,J_y,J_z with verified commutator [J_x,J_y]=J_z (numerical err <1e-15) and exp(t J_z) curve in R³ + principal curvatures k_1,k_2 = H±√(H²-K) with side-by-side surfaces + umbilical-point detection + Gauss-Bonnet integral ∫_M K dA = 2π χ(M) numerically verified to recover χ(sphere)=2 and χ(torus)=0 with gauge indicator — 8 coordinated Riemannian-geometry & Lie-theory views", "render": "_lazy_load"},
            {"id": "turbulence_spectral_lab", "icon": "Δ", "name": "Fluid Turbulence & Spectral Lab", "desc": "Kolmogorov K41 isotropic turbulence with synthetic 3D divergence-free field via FFT-mode population at E(k)=C_K ε^(2/3) k^(-5/3) and verified inertial-range slope + Taylor-Green 3D vortex with 12 RK4 streamline ribbons through u=sin x cos y cos z + Reynolds stress tensor R_ij=<u'_i u'_j> with anisotropy invariants II=-tr(b²)/2 and III=det(b) on Lumley triangle + Karman vortex street with Strouhal-determined frequency f=St·U/D + Smagorinsky LES sub-grid eddy viscosity ν_t=(C_s Δ)²|S| with strain-magnitude side-by-side + vortex stretching ω_z(t)=ω_0 e^(αt) Burgers solution with core-radius decay + multi-scale energy cascade with cutoff-dependent sub-grid TKE and viscous dissipation ε=2ν∫k²E(k)dk + intermittency structure functions S_p(r)=<|Δu|^p> fitted ζ_p exponents compared against K41 (p/3) and She-Leveque corrections — 8 coordinated turbulence-physics views", "render": "_lazy_load"},
            {"id": "crystallography_band_lab", "icon": "Π", "name": "Crystallography & Condensed-Matter Lab", "desc": "3D Bravais lattices SC/BCC/FCC/Diamond with conventional cubic cell highlighted + X-ray powder diffraction with Bragg formula nλ=2d sin θ, structure-factor selection rules per crystal system, Lorentz-polarisation correction, multiplicity-weighted intensities + tight-binding 1D dispersion E(k)=ε₀-2t cos(ka) and 2-band SSH-like model with valence/conduction bands + tight-binding 2D square lattice E(k_x,k_y)=-2t(cos k_x+cos k_y) as 3D Plotly surface over first Brillouin zone + Brillouin zone Wigner-Seitz polyhedra (cube for SC, rhombic dodecahedron for BCC, truncated octahedron for FCC) as 3D mesh + 3D Fermi surface scatter for simple-cubic 3D tight binding at user-tunable chemical potential μ + 2D Ising Metropolis Monte Carlo with magnetisation/energy time series + final spin configuration heatmap, susceptibility χ and specific heat C_v computed across Onsager critical T_c=2J/log(1+√2)≈2.269 + phonon dispersion ω(k)=ω_0√(sin²(k_x/2)+sin²(k_y/2)) on 2D square lattice with histogram density-of-states g(ω) — 8 coordinated solid-state-physics views", "render": "_lazy_load"},
            {"id": "string_geometry_lab", "icon": "Σ", "name": "String-Theory & Higher-Dimensional Geometry Lab", "desc": "Calabi-Yau quintic threefold slice z₁⁵+z₂⁵=1 in CP⁴ rendered as 3D surface (Re z₁, Im z₁, Re z₂) colored by Im z₂ + 4D Tesseract hypercube with 16 vertices/32 edges/24 faces rotated in 4 independent planes (xy, xz, xw, yw) and stereographically projected to 3D + Riemann zeta function ζ(s)=Σ1/n^s computed over critical strip [0,1]×[0,50] via direct Dirichlet sum with first 12 known non-trivial zeros marked on critical line Re(s)=½ + Modular j-invariant j(τ)=E₄³/Δ on upper half-plane fundamental domain via q-expansion of Eisenstein E₄ and discriminant Δ to 16 terms + Poincaré half-plane H² geodesics (vertical lines + semi-circles centered on x-axis) and horocycles tangent to boundary, ds²=(dx²+dy²)/y² + Lorentz boost Minkowski diagram with light cone, worldlines, boosted axes (t', x' simultaneity hyperplane), and τ=const proper-time hyperbolic invariant curves + Penrose P3 aperiodic 5-fold tiling generated by depth-d substitution rules on Robinson L/S triangles using golden ratio φ=(1+√5)/2 + Mandelbrot set in c-plane and Julia set J(c) for arbitrary c with smooth fractional-iteration coloring of escape-time z_{n+1}=z_n²+c — 8 coordinated higher-dimensional & complex-dynamics views", "render": "_lazy_load"},
            {"id": "topology_info_lab", "icon": "∂", "name": "Topology · Information Lab", "desc": "Persistent H0 + Morse-Smale + Hessian + curl/div + multifractal f(α) + Shannon/Tsallis/Rényi/SampEn/KL + MI(elev↔temp) + Lyapunov — 6 articulated views", "render": "_lazy_load"},
            {"id": "dynamical_spectral_lab", "icon": "ℱ", "name": "Dynamical · Spectral Lab", "desc": "2-D FFT + Morlet CWT + EMD/Hilbert + phase-space embedding + Grassberger-Procaccia D₂ + RQA + DFA Hurst + Welch PSD — 6 coordinated views", "render": "_lazy_load"},
            {"id": "voxel_cosmos", "icon": "▦", "name": "Voxel Cosmos", "desc": "Volumetric 3-D occupancy lattice of OSM structures (buildings · towers · peaks · viewpoints · historic · wind turbines · skyscrapers) with isosurface + per-category bars + vertical density profile", "render": "_lazy_load"},
            {"id": "solar_pathfinder_globe", "icon": "☀", "name": "Solar Pathfinder Globe", "desc": "3-D sun-path dome over a year + polar sky map + daylight-minutes curve + ray-traced terrain shadows for any instant — closed-form NOAA solar geometry", "render": "_lazy_load"},
            {"id": "magnetic_globe_3d", "icon": "⚡", "name": "Magnetic Globe 3D", "desc": "IGRF-13 spherical-harmonic geomagnetic field on a 3D Earth + RK4 field-line integration + global declination/inclination/intensity contour maps + magnetic equator overlay", "render": "_lazy_load"},
            {"id": "climate_phase_space", "icon": "♨", "name": "Climate Phase Space", "desc": "3-D parametric trajectory through (T, RH, P) state space with shadow projections + Hilbert envelope + recurrence + PCA + Lyapunov divergence — Open-Meteo hourly", "render": "_lazy_load"},
            {"id": "quantum_info_lab", "icon": "ℏ", "name": "Quantum · Information Geometry Lab", "desc": "Density matrix · Schmidt entanglement · Bures distance · Quantum Fisher · Wasserstein W₁ · KL/JS/Hellinger · t-SNE — pure-NumPy quantum + information-geometry pipeline", "render": "_lazy_load"},
            {"id": "bloch_sphere_3d", "icon": "◯", "name": "Bloch Sphere 3D", "desc": "Geographic-derived qubit states on the Bloch sphere · animated unitary gate trajectories · Pauli expectation values · multi-qubit entanglement from city grid", "render": "_lazy_load"},
            {"id": "nbody_gravity_sandbox", "icon": "🪐", "name": "N-Body Gravity Sandbox", "desc": "3D Newtonian N-body simulator with symplectic leapfrog · 4 scenarios (inner solar system / Sun-Earth-Moon / Sun-Jupiter-L4 / random cluster) · energy + angular-momentum conservation diagnostics", "render": "_lazy_load"},
            {"id": "differential_geometry_lab", "icon": "△", "name": "Differential Geometry Lab", "desc": "Metric tensor + Christoffel symbols + Riemann tensor + Ricci + scalar R + Gauss/mean curvature + geodesic RK4 + parallel transport with Gauss-Bonnet holonomy verification", "render": "_lazy_load"},
            {"id": "hyperbolic_geometry_3d", "icon": "⊙", "name": "Hyperbolic Geometry 3D", "desc": "Poincaré disk + Klein model + upper half-plane · {p,q} regular tessellations · Möbius isometries · Gauss-Bonnet on hyperbolic triangles · 6 articulated views", "render": "_lazy_load"},
            {"id": "em_field_lab_3d", "icon": "⚛", "name": "EM Field Lab 3D", "desc": "Point-charge electric fields + Biot-Savart magnetic loops + Poynting vector + RK4 streamlines + 3D energy-density volume — 4 scenarios (dipole / quadrupole / charge+loop / Helmholtz)", "render": "_lazy_load"},
            {"id": "spherical_harmonic_globe", "icon": "🌐", "name": "Spherical Harmonic Globe", "desc": "Decompose any global scalar field (SRTM elevation, synthetic Y_l^m) into real spherical-harmonic coefficients · Schmidt-normalised P_l^m · Parseval power spectrum · 3D Earth reconstruction at user-chosen truncation L", "render": "_lazy_load"},
            {"id": "fluid_dynamics_3d", "icon": "≈", "name": "Fluid Dynamics 3D", "desc": "2D incompressible Navier-Stokes (vorticity-streamfunction) with RK4 + Jacobi Poisson · 4 IC modes · optional terrain obstacles · streamlines / pressure / Kolmogorov k⁻⁵/³ spectrum", "render": "_lazy_load"},
            {"id": "crystal_lattice_3d", "icon": "◆", "name": "Crystal Lattice 3D", "desc": "14 Bravais lattices + reciprocal space + structure factor F(hkl) + Laue diffraction + powder pattern (Bragg) + radial distribution g(r) — pure-NumPy crystallography", "render": "_lazy_load"},
            {"id": "black_hole_spacetime", "icon": "●", "name": "Black Hole Spacetime", "desc": "Schwarzschild geometry · Flamm's paraboloid embedding · photon-orbit RK4 with capture cross-section · ISCO/photon-sphere/event-horizon rings · time dilation + tidal forces + V_eff", "render": "_lazy_load"},
            {"id": "cellular_automata_3d", "icon": "▣", "name": "Cellular Automata 3D", "desc": "Conway's Life · Bays' 3D Life 5766 voxel cube · Lenia continuous CA · Wolfram elementary 1D rules · Gray-Scott reaction-diffusion 4-param sweep — pure-NumPy", "render": "_lazy_load"},
            {"id": "stochastic_mc_lab", "icon": "𝕊", "name": "Stochastic Processes · Monte Carlo Lab", "desc": "Brownian motion + QV theorem · Ornstein-Uhlenbeck · GBM + Black-Scholes (MC vs closed-form) · Metropolis-Hastings + Hamiltonian MC · Gaussian Process regression · Kalman filter · Lévy α-stable", "render": "_lazy_load"},
            {"id": "knot_theory_3d", "icon": "∞", "name": "Knot Theory 3D Lab", "desc": "Parametric trefoil / figure-8 / torus T(p,q) / Lissajous · Frenet (T,N,B) frame · curvature κ + torsion τ · writhe + linking number · Hopf link & Borromean rings · Möbius energy", "render": "_lazy_load"},
            {"id": "remote_explorer", "icon": "🛰️", "name": "Remote Explorer", "desc": "Find pristine structures, logging, airstrips & mining in Amazon, Congo, Borneo & remote areas", "render": "_lazy_load"},
            {"id": "map_analysis",    "icon": "🗺️", "name": "Map Analysis",    "desc": "Draw areas on the map for AI segmentation",       "render": "_inline"},
            {"id": "image_analysis",  "icon": "🖼️", "name": "Image Analysis",  "desc": "Upload aerial/drone images for object detection",  "render": "_inline"},
            {"id": "lidar_upload",    "icon": "📡", "name": "LiDAR Upload",    "desc": "Upload LAS/LAZ for elevation and 3D views",        "render": "_inline"},
            {"id": "map_catalog",     "icon": "🧭", "name": "Map Catalog",     "desc": "4100+ tile layers from NASA, USGS, Esri, OSM & 2403 categories",       "render": "_lazy_load"},
            {"id": "zone_intel",      "icon": "🛰️", "name": "Zone Intelligence", "desc": "Select any area — ALL data layers: terrain, weather, species, infrastructure, risks & real-time", "render": "_lazy_load"},
            {"id": "deep_analysis",   "icon": "🔬", "name": "Deep Zone Analysis", "desc": "Click any point — AI interpolation: terrain, soil, climate, species, water table, geology & risk", "render": "_lazy_load"},
            {"id": "compare_locations", "icon": "📊", "name": "Location Comparison", "desc": "Compare 2-4 locations: elevation, weather, soil, biodiversity & risk", "render": "_lazy_load"},
            {"id": "route_analysis", "icon": "🛤️", "name": "Route Analyzer", "desc": "Analyze elevation, weather & hazards along any route", "render": "_lazy_load"},
            {"id": "ai_scoring", "icon": "🧠", "name": "AI Scoring Engine", "desc": "Multi-dimensional AI scoring: habitability, agriculture, tourism, ecology & construction", "render": "_lazy_load"},
            {"id": "smart_insights", "icon": "💡", "name": "Smart Insights AI", "desc": "AI-powered cross-domain analysis — opportunities, risks & recommendations", "render": "_lazy_load"},
            {"id": "environmental_dna", "icon": "🧬", "name": "Environmental DNA", "desc": "Unique environmental fingerprint with comparison & similarity analysis", "render": "_lazy_load"},
            {"id": "suitability_analyzer", "icon": "🎯", "name": "Suitability Analyzer", "desc": "Purpose-specific land evaluation: farming, solar, wind, housing, conservation", "render": "_lazy_load"},
            {"id": "anomaly_detector", "icon": "🔍", "name": "Anomaly Detector", "desc": "Detect environmental anomalies — statistical deviations from global baselines", "render": "_lazy_load"},
            {"id": "resource_scanner", "icon": "💎", "name": "Resource Scanner", "desc": "Scan for water, soil, solar, wind, minerals & timber potential", "render": "_lazy_load"},
            {"id": "threat_matrix", "icon": "🛡️", "name": "Threat Matrix AI", "desc": "Multi-domain unified threat assessment with cross-correlation analysis", "render": "_lazy_load"},
            {"id": "pattern_recognizer", "icon": "🔬", "name": "Pattern Recognizer AI", "desc": "Multi-dimensional geospatial pattern detection with confidence scoring", "render": "_lazy_load"},
            {"id": "mission_planner", "icon": "📋", "name": "Mission Planner AI", "desc": "AI-powered project planning with environmental intelligence", "render": "_lazy_load"},
            {"id": "correlation_engine", "icon": "🔗", "name": "Correlation Engine AI", "desc": "Cross-domain data correlation discovery across 8 dimensions", "render": "_lazy_load"},
            {"id": "change_detector", "icon": "📈", "name": "Change Detector AI", "desc": "Temporal change detection and environmental trend forecasting", "render": "_lazy_load"},
            {"id": "strategic_report", "icon": "📊", "name": "Strategic Report AI", "desc": "Intelligence-grade comprehensive strategic location assessment", "render": "_lazy_load"},
            {"id": "terrain_classifier", "icon": "🏔️", "name": "Terrain Classifier AI", "desc": "Landform classification with slope, aspect & roughness analysis", "render": "_lazy_load"},
            {"id": "water_intelligence", "icon": "💧", "name": "Water Intelligence AI", "desc": "Water resource analysis: groundwater, drought risk & watershed", "render": "_lazy_load"},
            {"id": "geo_profiler", "icon": "🌐", "name": "Geo Profiler AI", "desc": "10-dimension geographic profiling with reference comparison", "render": "_lazy_load"},
            {"id": "site_ranker", "icon": "🏆", "name": "Site Ranker AI", "desc": "Compare & rank 2-5 locations with weighted multi-criteria scoring", "render": "_lazy_load"},
            {"id": "network_analysis", "icon": "🕸️", "name": "Network Analysis AI", "desc": "Road network connectivity: intersections, bridges, railways, water crossings & reachability", "render": "_lazy_load"},
            {"id": "multi_hazard", "icon": "⚠️", "name": "Multi-Hazard AI", "desc": "Compound disaster scenario modeling with cascading effect analysis", "render": "_lazy_load"},
            {"id": "data_fusion", "icon": "🔀", "name": "Data Fusion AI", "desc": "Unified 10-source data aggregation dashboard with quality scoring", "render": "_lazy_load"},
            {"id": "accessibility_mapper", "icon": "🗺️", "name": "Accessibility Mapper AI", "desc": "6-dimension accessibility scoring: roads, emergency, education, transport, utilities & water", "render": "_lazy_load"},
            {"id": "resource_potential", "icon": "⛏️", "name": "Resource Potential AI", "desc": "8-category natural resource assessment: agriculture, water, solar, wind, mineral, timber, geothermal, tourism", "render": "_lazy_load"},
            {"id": "soil_intelligence", "icon": "🟤", "name": "Soil Intelligence AI", "desc": "Deep soil analysis: texture triangle, fertility index, drainage, erosion & carbon sequestration", "render": "_lazy_load"},
            {"id": "microclimate_ai", "icon": "🌤️", "name": "Microclimate AI", "desc": "Local microclimate: thermal comfort, wind exposure, frost risk, sun & growing season", "render": "_lazy_load"},
            {"id": "environmental_score", "icon": "🏅", "name": "Environmental Score AI", "desc": "ESG-style sustainability rating: natural capital, quality, resilience, integrity & potential", "render": "_lazy_load"},
            {"id": "vulnerability_index", "icon": "🛡️", "name": "Vulnerability Index AI", "desc": "7-domain vulnerability: seismic, hydrological, climate, geological, ecological, infrastructure & compound", "render": "_lazy_load"},
            {"id": "land_use_ai", "icon": "🏗️", "name": "Land Use Intelligence AI", "desc": "10-type land use classification with optimal use recommendations & transition planning", "render": "_lazy_load"},
            {"id": "water_quality_ai", "icon": "🧪", "name": "Water Quality AI", "desc": "8-parameter water quality index: pH, turbidity, DO, nitrate, phosphate, metals, bacterial & salinity", "render": "_lazy_load"},
            {"id": "carbon_footprint", "icon": "🌱", "name": "Carbon & Emissions AI", "desc": "Carbon storage, emission sources, sinks, net balance & sequestration potential", "render": "_lazy_load"},
            {"id": "settlement_ai", "icon": "🏘️", "name": "Settlement Planning AI", "desc": "8-factor settlement evaluation: terrain, water, climate, foundation, hazards, access & resources", "render": "_lazy_load"},
            {"id": "agriculture_ai", "icon": "🌾", "name": "Agricultural Intelligence AI", "desc": "12-crop suitability analysis with soil fertility, climate match & recommendations", "render": "_lazy_load"},
            {"id": "energy_potential", "icon": "⚡", "name": "Energy Potential AI", "desc": "5-source renewable energy: solar, wind, hydro, geothermal & biomass potential", "render": "_lazy_load"},
            {"id": "geo_intelligence", "icon": "🎖️", "name": "Geo Intelligence Briefing", "desc": "10-section intelligence summary: climate, soil, water, bio, seismic, infra & opportunities", "render": "_lazy_load"},
            {"id": "urban_planning_ai", "icon": "🏙️", "name": "Urban Planning AI", "desc": "8-metric urban analysis with 8-zone development suitability & livability scoring", "render": "_lazy_load"},
            {"id": "terrain_traversal", "icon": "🥾", "name": "Terrain Traversal AI", "desc": "5-mode traversability: walking, cycling, vehicle, off-road & heavy vehicle analysis", "render": "_lazy_load"},
            {"id": "noise_pollution", "icon": "🔊", "name": "Noise Pollution AI", "desc": "Environmental noise estimation: traffic, industrial, transport, social & natural quiet index", "render": "_lazy_load"},
            {"id": "biodiversity_hotspot", "icon": "🦜", "name": "Biodiversity Hotspot AI", "desc": "Conservation priority: species richness, habitat quality, ecosystem integrity & genetic diversity", "render": "_lazy_load"},
            {"id": "logistics_ai", "icon": "🚛", "name": "Logistics & Supply Chain AI", "desc": "7-index logistics: road, rail, air, maritime, storage, terrain & weather reliability", "render": "_lazy_load"},
            {"id": "tourism_potential", "icon": "🏖️", "name": "Tourism Potential AI", "desc": "8-type tourism suitability: nature, adventure, cultural, wellness, eco, beach, mountain & rural", "render": "_lazy_load"},
            {"id": "air_quality_ai", "icon": "🌬️", "name": "Air Quality AI", "desc": "Real-time AQI, PM2.5/PM10/O3/NO2/SO2/CO monitoring with health risk assessment", "render": "_lazy_load"},
            {"id": "strategic_value", "icon": "🎯", "name": "Strategic Value AI", "desc": "5-stakeholder strategic land value: government, military, commercial, conservation & research", "render": "_lazy_load"},
            {"id": "contamination_ai", "icon": "☢️", "name": "Contamination Risk AI", "desc": "7-pathway contamination risk: industrial, agricultural, water, soil, air, radiation & biological", "render": "_lazy_load"},
            {"id": "population_density", "icon": "👥", "name": "Population Density AI", "desc": "Building density, amenity richness, urbanization level & service coverage analysis", "render": "_lazy_load"},
            {"id": "mineral_prospecting", "icon": "💎", "name": "Mineral Prospecting AI", "desc": "Geological mineral assessment: gold, copper, iron, lithium, rare earths & deposit probability", "render": "_lazy_load"},
            {"id": "archaeological_ai", "icon": "🏛️", "name": "Archaeological Potential AI", "desc": "Archaeological site discovery: terrain, geology, settlement patterns & preservation conditions", "render": "_lazy_load"},
            {"id": "military_terrain", "icon": "🎖️", "name": "Military Terrain AI", "desc": "KOCOA terrain analysis: observation, cover, obstacles, key terrain & avenues of approach", "render": "_lazy_load"},
            {"id": "health_geography", "icon": "🏥", "name": "Health Geography AI", "desc": "Healthcare access, disease vectors, air quality, water safety & wellness scoring", "render": "_lazy_load"},
            {"id": "privacy_index", "icon": "🔒", "name": "Privacy & Isolation AI", "desc": "Physical isolation, visual/acoustic/digital privacy, access difficulty & light pollution", "render": "_lazy_load"},
            {"id": "survival_score", "icon": "🏕️", "name": "Survival Score AI", "desc": "Wilderness survival: water, shelter, food, climate, navigation, hazards & resources", "render": "_lazy_load"},
            {"id": "real_estate_ai", "icon": "🏠", "name": "Real Estate Intelligence AI", "desc": "8-dimension site assessment: desirability, transport, education, healthcare, commercial & green spaces", "render": "_lazy_load"},
            {"id": "forestry_ai", "icon": "🌲", "name": "Forestry Intelligence AI", "desc": "Forest coverage, growth potential, timber value, fire risk, conservation & harvesting feasibility", "render": "_lazy_load"},
            {"id": "hydrology_ai", "icon": "💧", "name": "Hydrology Intelligence AI", "desc": "Surface water, groundwater, precipitation, drainage, flood risk & water infrastructure", "render": "_lazy_load"},
            {"id": "geopolitical_ai", "icon": "🏴", "name": "Geopolitical Analysis AI", "desc": "Border proximity, strategic infrastructure, resource control, terrain advantage & stability", "render": "_lazy_load"},
            {"id": "renewable_grid", "icon": "⚡", "name": "Renewable Energy Grid AI", "desc": "Solar & wind potential, grid connectivity, installation feasibility & environmental impact", "render": "_lazy_load"},
            {"id": "soil_erosion_ai", "icon": "🏜️", "name": "Soil Erosion Risk AI", "desc": "RUSLE-inspired erosion estimation: rainfall erosivity, erodibility, slope, cover & conservation", "render": "_lazy_load"},
            {"id": "wildlife_corridor", "icon": "🦌", "name": "Wildlife Corridor AI", "desc": "Habitat connectivity: patches, barriers, water corridors, species richness & terrain passability", "render": "_lazy_load"},
            {"id": "infrastructure_age", "icon": "🏚️", "name": "Infrastructure Age AI", "desc": "Building stock age, road quality, utility coverage, maintenance level & modernization", "render": "_lazy_load"},
            {"id": "viewshed_ai", "icon": "👁️", "name": "Viewshed & Panorama AI", "desc": "Visibility analysis: elevation advantage, viewshed coverage, scenic value & atmospheric clarity", "render": "_lazy_load"},
            {"id": "unified_intelligence", "icon": "🧠", "name": "Unified Intelligence AI", "desc": "Master aggregator: 10 domains, cross-correlations, SWOT analysis & decision recommendations", "render": "_lazy_load"},
            {"id": "decision_matrix", "icon": "📋", "name": "Decision Matrix AI", "desc": "8-scenario decision support: residence, agriculture, commercial, conservation, tourism, energy, shelter & research", "render": "_lazy_load"},
            {"id": "intelligence_briefing", "icon": "📊", "name": "Intelligence Briefing", "desc": "Unified briefing: 10 domains, 8 scenarios, cross-correlations, SWOT, recommendations & aggregated charts", "render": "_lazy_load"},
            {"id": "proximity_scanner", "icon": "📡", "name": "Proximity Scanner AI", "desc": "Everything near a point: terrain, weather, soil, water, infrastructure, species, hazards & geology", "render": "_lazy_load"},
            {"id": "smart_zoning", "icon": "🏗️", "name": "Smart Zoning AI", "desc": "AI-powered land use recommendation: 8 scenarios ranked by terrain, soil, climate & infrastructure", "render": "_lazy_load"},
            {"id": "vegetation_index", "icon": "🌿", "name": "Vegetation & Biomass AI", "desc": "Vegetation density, green cover, species diversity, tree cover & synthetic NDVI estimation", "render": "_lazy_load"},
            {"id": "boundary_intel", "icon": "🗺️", "name": "Boundary Intelligence AI", "desc": "Administrative boundaries, jurisdictions, nearby cities, borders & timezone analysis", "render": "_lazy_load"},
            {"id": "signal_coverage", "icon": "📡", "name": "Signal Coverage AI", "desc": "Cell towers, radio infrastructure, internet, emergency comms & satellite visibility", "render": "_lazy_load"},
            {"id": "terrain_mobility", "icon": "🚁", "name": "Terrain Mobility AI", "desc": "Multi-mode traversability: foot, 4x4, truck, tracked, bicycle & helicopter analysis", "render": "_lazy_load"},
            {"id": "resource_mapping", "icon": "💎", "name": "Resource Mapping AI", "desc": "Natural resource survey: water, timber, agricultural, mineral, solar, wind & materials", "render": "_lazy_load"},
            {"id": "threat_assessment", "icon": "⚠️", "name": "Threat Assessment AI", "desc": "Unified threat analysis: seismic, weather, flood, landslide, industrial, wildfire, air & isolation", "render": "_lazy_load"},
            {"id": "livability_score", "icon": "🏘️", "name": "Livability Score AI", "desc": "Quality-of-life: climate, air, healthcare, education, commerce, green spaces, transport & safety", "render": "_lazy_load"},
            {"id": "cross_domain_ai", "icon": "🔗", "name": "Cross-Domain AI", "desc": "Hidden patterns across 6 data domains: 12 correlation detectors, contradictions & insights", "render": "_lazy_load"},
            {"id": "water_security", "icon": "💧", "name": "Water Security AI", "desc": "Water access, groundwater, precipitation, infrastructure, contamination & drought risk", "render": "_lazy_load"},
            {"id": "construction_ai", "icon": "🏗️", "name": "Construction Feasibility AI", "desc": "Site assessment: foundation soil, terrain, seismic zone, access, utilities & weather", "render": "_lazy_load"},
            {"id": "grazing_potential", "icon": "🐄", "name": "Grazing Potential AI", "desc": "Livestock suitability: pasture quality, water, terrain, climate & infrastructure", "render": "_lazy_load"},
            {"id": "landing_zone", "icon": "🚁", "name": "Landing Zone AI", "desc": "Helicopter LZ & drop zone: surface flatness, obstacles, wind, visibility & approach paths", "render": "_lazy_load"},
            {"id": "expedition_planner", "icon": "🧭", "name": "Expedition Planner AI", "desc": "Field mission planning: weather window, terrain, water, shelter, comms & hazards", "render": "_lazy_load"},
            {"id": "radio_propagation", "icon": "📻", "name": "Radio Propagation AI", "desc": "RF signal analysis: path loss, terrain obstruction, coverage radius & frequency planning", "render": "_lazy_load"},
            {"id": "camp_site", "icon": "⛺", "name": "Camp Site Selection AI", "desc": "Camping suitability: ground flatness, drainage, water, cover, wind, wildlife & access", "render": "_lazy_load"},
            {"id": "ground_truth", "icon": "✅", "name": "Ground Truth & Confidence AI", "desc": "Data reliability: OSM coverage, elevation, soil, weather, seismic, geology & biodiversity quality", "render": "_lazy_load"},
            {"id": "mining_suitability", "icon": "⛏️", "name": "Mining Suitability AI", "desc": "Mining feasibility: geology, terrain, soil, infrastructure, environmental constraints & operations", "render": "_lazy_load"},
        ],
    },
    {
        "category": "Earth Science",
        "color": "violet",
        "modules": [
            {"id": "geology",    "icon": "🪨", "name": "Geology",    "desc": "Macrostrat geological formations & lithology",  "render": "_lazy_load"},
            {"id": "elevation",  "icon": "⛰️", "name": "Elevation",  "desc": "Open Topo Data elevation profiles",             "render": "_lazy_load"},
            {"id": "soil",       "icon": "🌱", "name": "Soil Data",  "desc": "ISRIC SoilGrids soil properties worldwide",      "render": "_lazy_load"},
            {"id": "earthquake","icon": "🌋", "name": "Earthquakes","desc": "USGS real-time earthquake data & history",        "render": "_lazy_load"},
            {"id": "ocean",      "icon": "🌊", "name": "Ocean & Marine","desc": "Wave height, swell, sea conditions worldwide",   "render": "_lazy_load"},
            {"id": "extreme_geo","icon": "🌋", "name": "Extreme Geography", "desc": "Deepest caves, highest peaks, largest deserts, volcanic islands, sinkholes & 10 maps", "render": "_lazy_load"},
            {"id": "archaeology_deep", "icon": "🏺", "name": "Archaeology Deep", "desc": "Seven Wonders, megalithic sites, lost cities, pyramids, Roman ruins, fossils & 10 maps", "render": "_lazy_load"},
            {"id": "volcanoes", "icon": "🌋", "name": "Volcanology", "desc": "Active volcanoes, Ring of Fire, supervolcanoes, eruption history & 10 maps", "render": "_lazy_load"},
            {"id": "deserts",  "icon": "🏜️", "name": "Deserts & Arid Lands", "desc": "World deserts, sand seas, oases, salt flats, desert civilizations & 10 maps", "render": "_lazy_load"},
            {"id": "islands",  "icon": "🏝️", "name": "Islands & Archipelagos", "desc": "Largest islands, volcanic islands, atolls, island nations, prison islands & 10 maps", "render": "_lazy_load"},
            {"id": "caves",    "icon": "🕳️", "name": "Caves & Underground", "desc": "Longest caves, cenotes, lava tubes, underground rivers, crystal caves, karst & 10 maps", "render": "_lazy_load"},
            {"id": "waterfalls", "icon": "🌊", "name": "Waterfalls & Rivers", "desc": "Greatest waterfalls, river systems, gorges, rapids, deltas, confluences & 10 maps", "render": "_lazy_load"},
            {"id": "glaciers",   "icon": "🏔️", "name": "Glaciers & Polar",   "desc": "Major glaciers, Antarctic stations, Arctic routes, ice cores, permafrost & 10 maps", "render": "_lazy_load"},
            {"id": "mountains",  "icon": "⛰️", "name": "Mountains & Peaks",  "desc": "Eight-thousanders, Seven Summits, sacred mountains, alpine huts & 10 maps", "render": "_lazy_load"},
            {"id": "fjords",     "icon": "🏔️", "name": "Fjords & Coastlines", "desc": "Norwegian fjords, dramatic coastlines, coral reefs, sea cliffs, tidal phenomena & 10 maps", "render": "_lazy_load"},
            {"id": "waterways",  "icon": "🌊", "name": "Waterways & Rivers", "desc": "World's greatest rivers, canals, deltas, locks, sacred waters, bridges, watersheds & 10 maps", "render": "_lazy_load"},
            {"id": "hidden_structures", "icon": "🛖", "name": "Global Hidden Structures", "desc": "Worldwide database of remote ruins, outposts, mystery structures & 10 maps", "render": "_lazy_load"},
            {"id": "isolated_buildings", "icon": "🏚️", "name": "Local Isolated Structures", "desc": "Scan any local forest or desert for isolated buildings via Overpass API", "render": "_lazy_load"},
            {"id": "timeline", "icon": "📅", "name": "Historical Timeline", "desc": "Temperature, earthquake & deforestation trends over decades", "render": "_lazy_load"},
            {"id": "terrain_3d", "icon": "🏔️", "name": "3D Terrain Viewer", "desc": "Interactive 3D terrain with elevation color-coding", "render": "_lazy_load"},
            {"id": "ocean_proximity", "icon": "🌊", "name": "Ocean Proximity AI", "desc": "Coastal distance, maritime weather, marine infrastructure & ocean influence analysis", "render": "_lazy_load"},
            {"id": "climate_zone", "icon": "🌍", "name": "Climate Zone AI", "desc": "Köppen climate classification, monthly profiles, comfort index & vegetation suitability", "render": "_lazy_load"},
            {"id": "climate_dashboard", "icon": "🌡️", "name": "Climate Dashboard", "desc": "14-day forecast, 5-year trends, monthly profiles & climate classification", "render": "_lazy_load"},
            {"id": "ecosystem_health", "icon": "🌿", "name": "Ecosystem Health Index", "desc": "6-dimension ecosystem health: biodiversity, soil, water, climate, human impact & conservation", "render": "_lazy_load"},
            {"id": "land_capability", "icon": "🏞️", "name": "Land Capability Class", "desc": "USDA 8-class land capability with soil, slope, drainage & climate limitations", "render": "_lazy_load"},
            {"id": "climate_forecast", "icon": "🌦️", "name": "Climate Forecast AI", "desc": "16-day forecast, hourly detail, historical averages, anomalies & comfort index", "render": "_lazy_load"},
            {"id": "elevation_profiler", "icon": "⛰️", "name": "Elevation Profiler AI", "desc": "Advanced terrain profiles, slope analysis, aspect mapping & terrain statistics", "render": "_lazy_load"},
            {"id": "seasonal_analysis", "icon": "🍂", "name": "Seasonal Analysis AI", "desc": "Monthly temperature, precipitation, daylight, wind patterns & best visit month", "render": "_lazy_load"},
            {"id": "soil_health_ai", "icon": "🌱", "name": "Soil Health & Fertility AI", "desc": "Texture triangle, fertility index, depth profile, drainage, carbon storage & remediation", "render": "_lazy_load"},
            {"id": "wind_analysis", "icon": "💨", "name": "Wind Pattern AI", "desc": "Wind rose, energy potential, Beaufort scale, terrain effects & impact assessment", "render": "_lazy_load"},
            {"id": "solar_analysis", "icon": "☀️", "name": "Solar Energy AI", "desc": "Solar irradiance, sunshine hours, panel sizing, shading risk & energy potential", "render": "_lazy_load"},
            {"id": "satellite_imagery", "icon": "🛰️", "name": "Satellite Imagery", "desc": "Real-time satellite views: MODIS, VIIRS, Sentinel-2, NDVI, elevation & date comparison", "render": "_lazy_load"},
        ],
    },
    {
        "category": "Environment & Life",
        "color": "emerald",
        "modules": [
            {"id": "biodiversity", "icon": "🦋", "name": "Biodiversity", "desc": "iNaturalist species observations explorer",       "render": "_lazy_load"},
            {"id": "air_quality",  "icon": "💨", "name": "Air Quality",  "desc": "Open-Meteo real-time air quality monitor",         "render": "_lazy_load"},
            {"id": "wildfires",    "icon": "🔥", "name": "Wildfires",    "desc": "NASA FIRMS active fire tracking",                  "render": "_lazy_load"},
            {"id": "nasa_events",  "icon": "🌍", "name": "NASA Events",  "desc": "Real-time volcanoes, storms, icebergs from EONET","render": "_lazy_load"},
            {"id": "climate",      "icon": "🌡️", "name": "Climate Monitor","desc": "CO2 levels, temperature anomaly, climate history","render": "_lazy_load"},
            {"id": "climate_history", "icon": "🧊", "name": "Paleoclimate", "desc": "Ice ages, glaciation, sea level history, glacier retreat, desertification & 10 maps", "render": "_lazy_load"},
            {"id": "water",        "icon": "💧", "name": "Water",        "desc": "Hydrology features via Overpass API",              "render": "_lazy_load"},
            {"id": "weather",      "icon": "🌤️", "name": "Weather",      "desc": "Open-Meteo weather data & forecasts",              "render": "_lazy_load"},
            {"id": "weather_radar","icon": "📡", "name": "Weather Radar", "desc": "Real-time precipitation radar from RainViewer",   "render": "_lazy_load"},
            {"id": "biogeography", "icon": "🦁", "name": "Biogeography Maps", "desc": "Animal kingdoms, species ranges, coral reefs, rainforests, biodiversity hotspots", "render": "_lazy_load"},
            {"id": "botanical",    "icon": "🌿", "name": "Botanical & Gardens", "desc": "Botanical gardens, national parks, rainforests, endemic plants, cherry blossoms & 10 maps", "render": "_lazy_load"},
            {"id": "cuisine",      "icon": "🍕", "name": "World Cuisine",       "desc": "Cuisine origins, Michelin stars, street food, coffee, tea, chocolate, spice routes & 10 maps", "render": "_lazy_load"},
            {"id": "trad_med",     "icon": "🌱", "name": "Traditional Medicine", "desc": "Chinese medicine, Ayurveda, African healing, Amazonian plants, hot springs & 10 maps", "render": "_lazy_load"},
            {"id": "agriculture", "icon": "🌾", "name": "Agriculture & Food", "desc": "Crop regions, wine zones, fishing areas, livestock, spice routes & 10 food maps", "render": "_lazy_load"},
            {"id": "biodiv_global", "icon": "🌍", "name": "Global Biodiversity Heatmap", "desc": "Species density worldwide with viridis heatmap — mammals, birds, reptiles, plants, fungi & all life", "render": "_lazy_load"},
            {"id": "photography", "icon": "📷", "name": "Photography & Scenic", "desc": "Northern lights, waterfalls, deserts, mountain panoramas, underwater spots & 10 maps", "render": "_lazy_load"},
            {"id": "gastronomy",  "icon": "🍽️", "name": "Gastronomy & Food", "desc": "Michelin stars, coffee culture, wine regions, street food, spice routes & 10 food maps", "render": "_lazy_load"},
            {"id": "animal_maps", "icon": "🦁", "name": "Animal Distribution", "desc": "Zoogeographic realms, big cats, marine megafauna, marsupials, bird flyways, extinct species & 10 maps", "render": "_lazy_load"},
            {"id": "wine",       "icon": "🍷", "name": "Wine, Beer & Spirits", "desc": "Wine regions, craft breweries, whisky distilleries, champagne, terroir & 10 maps", "render": "_lazy_load"},
            {"id": "renewable", "icon": "🌿", "name": "Renewable Energy",   "desc": "Solar farms, wind farms, hydroelectric, geothermal, EV infrastructure & 10 maps", "render": "_lazy_load"},
            {"id": "textile",  "icon": "🧵", "name": "Textile & Fabric",    "desc": "Silk Road, weaving traditions, cotton mills, carpet arts, batik, lace, dye origins & 10 maps", "render": "_lazy_load"},
            {"id": "garden", "icon": "🌺", "name": "Gardens & Parks",     "desc": "Royal gardens, Japanese gardens, urban parks, tulip gardens, sculpture gardens & 10 maps", "render": "_lazy_load"},
            {"id": "spa",     "icon": "♨️", "name": "Hot Springs & Spas",   "desc": "Japanese onsen, Roman baths, Iceland geothermal, Turkish hammam, European spa towns & 10 maps", "render": "_lazy_load"},
            {"id": "pottery", "icon": "🏺", "name": "Pottery & Ceramics",  "desc": "Chinese porcelain, Japanese pottery, Islamic tiles, Delft, majolica, kilns & 10 maps", "render": "_lazy_load"},
            {"id": "dinosaur", "icon": "🦕", "name": "Dinosaurs & Fossils", "desc": "Dig sites, T-Rex, sauropod tracks, Jurassic Coast, amber fossils, mass extinctions & 10 maps", "render": "_lazy_load"},
            {"id": "coral_reef", "icon": "🪸", "name": "Coral Reefs & Oceans", "desc": "Great Barrier Reef, Coral Triangle, Red Sea, Caribbean, bleaching events, restoration & 10 maps", "render": "_lazy_load"},
            {"id": "coffee",     "icon": "☕", "name": "Coffee & Café Culture", "desc": "Coffee belt, espresso heritage, kissaten, specialty roasters, plantations & 10 maps", "render": "_lazy_load"},
            {"id": "honey",      "icon": "🍯", "name": "Honey & Beekeeping", "desc": "Apiaries, bee sanctuaries, manuka honey, urban beekeeping, mead heritage & 10 maps", "render": "_lazy_load"},
            {"id": "olive",     "icon": "🫒", "name": "Olive & Oil Heritage", "desc": "Mediterranean groves, oil mills, ancient olive trees, tasting routes & 10 maps", "render": "_lazy_load"},
            {"id": "bamboo",     "icon": "🎋", "name": "Bamboo & Eco Materials", "desc": "Bamboo forests, architecture, rattan crafts, sustainable building & 10 maps", "render": "_lazy_load"},
            {"id": "rice",       "icon": "🌾", "name": "Rice & Paddy Heritage", "desc": "Ancient rice terraces, paddy fields, rice mills, heritage varieties & 10 maps", "render": "_lazy_load"},
            {"id": "corn",       "icon": "🌽", "name": "Corn & Maize Heritage", "desc": "Ancient maize, modern corn fields, corn belt, popcorn heritage & 10 maps", "render": "_lazy_load"},
            {"id": "wheat",      "icon": "🥖", "name": "Wheat & Grain Heritage", "desc": "Global wheat fields, historic grain mills, ancient grains, breadbaskets & 10 maps", "render": "_lazy_load"},
            {"id": "potato",     "icon": "🥔", "name": "Potato Heritage",      "desc": "Andean origins, global cultivation, historic famines, varieties & 10 maps", "render": "_lazy_load"},
            {"id": "soy",        "icon": "🌱", "name": "Soybean Cultivation",  "desc": "Asian origins, modern soy fields, tofu heritage, tempeh & 10 maps", "render": "_lazy_load"},
            {"id": "cotton",     "icon": "🧵", "name": "Cotton & Textile",     "desc": "Historic cotton mills, global fields, organic cotton, silk road & 10 maps", "render": "_lazy_load"},
            {"id": "spice",       "icon": "🌶️", "name": "Spice Routes & Heritage", "desc": "Spice Islands, Indian markets, saffron, vanilla, pepper, historic spice trade & 10 maps", "render": "_lazy_load"},
            {"id": "salt",        "icon": "🧂", "name": "Salt & Mining Heritage", "desc": "Historic salt mines, evaporation ponds, Himalayan salt, salt trade, salt museums & 10 maps", "render": "_lazy_load"},
            {"id": "habitat_analyzer", "icon": "🦎", "name": "Habitat Analyzer AI", "desc": "8-habitat suitability analysis: forest, grassland, wetland, desert, alpine, coastal, Mediterranean", "render": "_lazy_load"},
        ],
    },
    {
        "category": "People & Society",
        "color": "pink",
        "modules": [
            {"id": "demographics", "icon": "👥", "name": "World Demographics", "desc": "Population, languages, religions, cultures worldwide", "render": "_lazy_load"},
            {"id": "infra_density", "icon": "🏙️", "name": "Infrastructure Density", "desc": "Building counts, road networks, urbanization & population estimates from OSM", "render": "_lazy_load"},
            {"id": "global_health", "icon": "🏥", "name": "Global Health",      "desc": "Disease tracking, WHO indicators, healthcare map",     "render": "_lazy_load"},
            {"id": "medical",      "icon": "💊", "name": "Medical & Health",   "desc": "Hospitals, disease history, life expectancy, pharma, traditional medicine & 10 maps", "render": "_lazy_load"},
            {"id": "world_data",   "icon": "📊", "name": "World Data Maps",   "desc": "Cost of living, education, inequality, CO2, internet & 12 global indicators", "render": "_lazy_load"},
            {"id": "linguistic",   "icon": "🗣️", "name": "Linguistic & Genetic", "desc": "Language families, writing systems, haplogroups, migration, blood types & 10 maps", "render": "_lazy_load"},
            {"id": "pilgrimage",   "icon": "🕌", "name": "Pilgrimage & Religion", "desc": "Sacred sites, pilgrimage routes, temples, churches, mosques, holy mountains & 10 maps", "render": "_lazy_load"},
            {"id": "music_culture","icon": "🎵", "name": "Music & Culture",      "desc": "Music origins, UNESCO intangible heritage, festivals, theaters, dance traditions & 10 maps", "render": "_lazy_load"},
            {"id": "sports",       "icon": "⚽", "name": "Sports & Events",      "desc": "Olympic venues, stadiums, FIFA World Cup, Formula 1, tennis, golf courses & 10 maps", "render": "_lazy_load"},
            {"id": "migration",    "icon": "🚶", "name": "Migration & Diaspora", "desc": "Human migration, refugee flows, Silk Road, exploration voyages, slave trade routes & 10 maps", "render": "_lazy_load"},
            {"id": "cinema",       "icon": "🎬", "name": "Cinema & Film",       "desc": "Film studios, LOTR locations, Bond sites, Star Wars, festivals & 10 movie maps", "render": "_lazy_load"},
            {"id": "fashion",      "icon": "👗", "name": "Fashion & Design",    "desc": "Fashion capitals, luxury brands, textiles, jewelry, perfume, watches & 10 maps", "render": "_lazy_load"},
            {"id": "genetics",     "icon": "🧬", "name": "Genetics & DNA",     "desc": "Y-DNA haplogroups, mtDNA, human migration, Neanderthal DNA, blood types, lactose tolerance & 10 maps", "render": "_lazy_load"},
            {"id": "population", "icon": "👥", "name": "Population Maps",     "desc": "World population, megacities, density, urbanization, growth rates, projections & 10 maps", "render": "_lazy_load"},
            {"id": "religion",   "icon": "🕌", "name": "World Religions",     "desc": "Religion distribution, holy cities, temples, mosques, monasteries, pilgrimage routes & 10 maps", "render": "_lazy_load"},
            {"id": "tattoo",    "icon": "🎨", "name": "Tattoo & Body Art",   "desc": "Tattoo traditions, tribal ink, Japanese irezumi, sacred markings, modern tattoo culture & 10 maps", "render": "_lazy_load"},
            {"id": "festival",  "icon": "🎪", "name": "Festivals & Events",  "desc": "World festivals, Carnival, Oktoberfest, music festivals, film festivals, cultural celebrations & 10 maps", "render": "_lazy_load"},
            {"id": "street_art", "icon": "🎨", "name": "Street Art & Murals", "desc": "Banksy, Wynwood Walls, Berlin murals, political art, 3D street art, graffiti history & 10 maps", "render": "_lazy_load"},
            {"id": "amusement",  "icon": "🎢", "name": "Amusement & Theme Parks", "desc": "Disney, Universal, roller coasters, water parks, zoos, aquariums, casinos & 10 maps", "render": "_lazy_load"},
            {"id": "language",  "icon": "🗣️", "name": "Languages & Scripts",  "desc": "Language families, endangered languages, writing systems, isolates, constructed languages & 10 maps", "render": "_lazy_load"},
            {"id": "martial_arts", "icon": "🥋", "name": "Martial Arts & Combat", "desc": "Karate, Kung Fu, Muay Thai, BJJ, Judo, Taekwondo, fencing, wrestling, capoeira & 10 maps", "render": "_lazy_load"},
            {"id": "games",       "icon": "🎮", "name": "Games & Esports",      "desc": "Game studios, esports arenas, arcade culture, chess, board games, conventions & 10 maps", "render": "_lazy_load"},
            {"id": "perfume",     "icon": "🌸", "name": "Perfume & Fragrance",  "desc": "Grasse, perfume houses, aromatic plants, incense origins, spice routes & 10 maps", "render": "_lazy_load"},
            {"id": "toy",        "icon": "🧸", "name": "Toys & Collectibles",  "desc": "LEGO, toy museums, doll traditions, model trains, teddy bears, action figures & 10 maps", "render": "_lazy_load"},
            {"id": "dance",       "icon": "💃", "name": "Dance & Performing Arts", "desc": "Ballet, flamenco, tango, Indian classical, African dance, hip-hop, Irish dance & 10 maps", "render": "_lazy_load"},
            {"id": "instrument", "icon": "🎻", "name": "Musical Instruments", "desc": "Violin luthiers, piano makers, guitar workshops, organs, bells, drums & 10 maps", "render": "_lazy_load"},
            {"id": "chocolate",   "icon": "🍫", "name": "Chocolate & Confectionery", "desc": "Cacao origins, chocolate factories, Belgian & Swiss heritage, patisseries & 10 maps", "render": "_lazy_load"},
            {"id": "circus",      "icon": "🎪", "name": "Circus & Performance",    "desc": "Historic circuses, street performance, magic schools, carnival, puppets & 10 maps", "render": "_lazy_load"},
            {"id": "horse",      "icon": "🐴", "name": "Horses & Equestrian",    "desc": "Famous racetracks, horse breeds, polo clubs, wild horses, cavalry history & 10 maps", "render": "_lazy_load"},
            {"id": "tea",         "icon": "🍵", "name": "Tea & Tea Culture",      "desc": "Tea plantations, ceremonies, teahouses, origins, varieties, British tea, matcha & 10 maps", "render": "_lazy_load"},
            {"id": "marathon",    "icon": "🏃", "name": "Marathon & Running",    "desc": "World marathon majors, ultramarathons, trail running, parkrun, ironman venues & 10 maps", "render": "_lazy_load"},
            {"id": "candy",       "icon": "🍬", "name": "Candy & Sweets",        "desc": "Candy traditions, chocolate factories, marzipan, gummy bears, cotton candy & 10 maps", "render": "_lazy_load"},
            {"id": "pasta",       "icon": "🍝", "name": "Pasta & Noodles",       "desc": "Italian pasta regions, Asian noodles, dumplings, couscous, gnocchi origins & 10 maps", "render": "_lazy_load"},
            {"id": "carnival",    "icon": "🎭", "name": "Carnival & Festivals",  "desc": "Rio, Venice, Mardi Gras, mask traditions, fire festivals, lantern festivals & 10 maps", "render": "_lazy_load"},
            {"id": "ice_cream",   "icon": "🍦", "name": "Ice Cream & Gelato",   "desc": "Gelato origins, ice cream history, frozen desserts, parlors, artisan makers & 10 maps", "render": "_lazy_load"},
            {"id": "street_food", "icon": "🍢", "name": "Street Food & Markets", "desc": "Bangkok, Tokyo, Mexico City, Istanbul street food, night markets, hawker centers & 10 maps", "render": "_lazy_load"},
            {"id": "waterpark",   "icon": "🏊", "name": "Water Parks & Pools",  "desc": "World's greatest water parks, historic pools, wave machines, lazy rivers & 10 maps", "render": "_lazy_load"},
            {"id": "cheese",      "icon": "🧀", "name": "Cheese & Dairy",       "desc": "French AOC, Italian DOP, Swiss, British, Dutch, Greek, artisan cheese & 10 maps", "render": "_lazy_load"},
            {"id": "mask",       "icon": "🎭", "name": "Traditional Masks",    "desc": "African, Asian, Oceanic, Venetian, Noh, Day of the Dead masks & ceremonies", "render": "_lazy_load"},
            {"id": "bread",       "icon": "🍞", "name": "World Bread Heritage", "desc": "Historic bakeries, sourdough, boulangeries, flatbreads, bread museums & 10 maps", "render": "_lazy_load"},
            {"id": "indigenous", "icon": "🪶", "name": "Indigenous Heritage", "desc": "Aboriginal, Native American, Maori, Sami, tribal lands, rock art & 10 maps", "render": "_lazy_load"},
            {"id": "beer",        "icon": "🍺", "name": "Beer & Brewing",       "desc": "Trappist, German, Czech, British pub, craft beer, hops, Oktoberfest & 10 maps", "render": "_lazy_load"},
            {"id": "food_security", "icon": "🌾", "name": "Food Security AI", "desc": "Agricultural capacity: soil fertility, water availability, crop suitability & food resilience", "render": "_lazy_load"},
            {"id": "cultural_heritage", "icon": "🏛️", "name": "Cultural Heritage AI", "desc": "Cultural heritage assessment: historical sites, traditions, archaeological potential & preservation", "render": "_lazy_load"},
            {"id": "demographic_profiler", "icon": "👥", "name": "Demographic Profiler AI", "desc": "Settlement patterns: building density, services, commerce, recreation & education analysis", "render": "_lazy_load"},
        ],
    },
    {
        "category": "Infrastructure & Territory",
        "color": "amber",
        "modules": [
            {"id": "osm_explorer",  "icon": "🏗️", "name": "OSM Explorer",  "desc": "OpenStreetMap features via Overpass API",        "render": "_lazy_load"},
            {"id": "landuse",      "icon": "🏘️", "name": "Land Use",      "desc": "Urban patterns & land use analysis",             "render": "_lazy_load"},
            {"id": "archaeology",   "icon": "🏛️", "name": "Archaeology",   "desc": "Heritage & archaeological sites explorer",       "render": "_lazy_load"},
            {"id": "lidar_browser", "icon": "📐", "name": "LiDAR Browser", "desc": "OpenTopography & USGS 3DEP datasets",            "render": "_lazy_load"},
            {"id": "energy",        "icon": "⚡", "name": "Energy & Power", "desc": "Power plants, renewables, energy grid infrastructure", "render": "_lazy_load"},
            {"id": "transport",     "icon": "✈️", "name": "Transport Maps", "desc": "Airports, railways, shipping routes, metro, ferries, canals & 12 transport maps", "render": "_lazy_load"},
            {"id": "urban",         "icon": "🏙️", "name": "Urban Analytics", "desc": "Green spaces, hospitals, schools, sports, parking, building heights & 12 city maps", "render": "_lazy_load"},
            {"id": "economics",     "icon": "💰", "name": "Economics & Trade", "desc": "GDP, trade blocs, stock exchanges, shipping ports, oil fields & 10 economic maps", "render": "_lazy_load"},
            {"id": "technology",    "icon": "💻", "name": "Internet & Tech",  "desc": "Submarine cables, data centers, tech hubs, particle accelerators & 10 tech maps", "render": "_lazy_load"},
            {"id": "education",    "icon": "🎓", "name": "Education & Research", "desc": "Universities, libraries, museums, Nobel prizes, science parks, botanical gardens & 10 maps", "render": "_lazy_load"},
            {"id": "cost_living", "icon": "💰", "name": "Cost of Living",      "desc": "Living costs, Big Mac index, salaries, real estate, GDP, tax rates, digital nomad index & 10 maps", "render": "_lazy_load"},
            {"id": "railway",     "icon": "🚂", "name": "Railway & Trains",    "desc": "World railways, high-speed trains, Trans-Siberian, metro systems, scenic routes & 10 maps", "render": "_lazy_load"},
            {"id": "airport",   "icon": "✈️", "name": "Airports & Aviation",  "desc": "Busiest airports, extreme runways, aviation history, military bases, spaceports & 10 maps", "render": "_lazy_load"},
            {"id": "bridge",    "icon": "🌉", "name": "Bridges & Engineering", "desc": "Greatest bridges, tunnels, dams, ancient engineering, mega-construction & 10 maps", "render": "_lazy_load"},
            {"id": "mining",     "icon": "⛏️", "name": "Mining & Resources",  "desc": "World mines, gold, rare earth, oil fields, diamonds, lithium triangle & 10 maps", "render": "_lazy_load"},
            {"id": "prison",   "icon": "🔒", "name": "Prisons & Justice",   "desc": "Famous prisons, Alcatraz, gulags, justice systems, incarceration rates & 10 maps", "render": "_lazy_load"},
            {"id": "clock",    "icon": "🕰️", "name": "Clocks & Timekeeping", "desc": "Clock towers, watchmaking, sundials, atomic clocks, observatories, time capsules & 10 maps", "render": "_lazy_load"},
            {"id": "fortress", "icon": "🏰", "name": "Fortresses & Castles", "desc": "Medieval castles, crusader forts, star forts, great walls, citadels, underground bunkers & 10 maps", "render": "_lazy_load"},
            {"id": "market",  "icon": "🏪", "name": "Markets & Bazaars",   "desc": "Grand bazaars, flea markets, floating markets, night markets, stock exchanges & 10 maps", "render": "_lazy_load"},
            {"id": "coin",    "icon": "🪙", "name": "Coins & Numismatics", "desc": "Ancient mints, coin hoards, numismatic museums, gold rush, cryptocurrency & 10 maps", "render": "_lazy_load"},
            {"id": "jewelry",  "icon": "💎", "name": "Jewelry & Gemstones", "desc": "Diamond mines, gemstone origins, pearl farms, crown jewels, cutting centers & 10 maps", "render": "_lazy_load"},
            {"id": "ancient_weapons", "icon": "⚔️", "name": "Ancient Weapons & Armor", "desc": "Katana forges, European swords, Damascus steel, battlefields, armor workshops & 10 maps", "render": "_lazy_load"},
            {"id": "gemstone", "icon": "💎", "name": "Gemstones & Crystals", "desc": "Diamond, emerald, ruby mines, opal, jade, amber, pearl farms, gem cutting & 10 maps", "render": "_lazy_load"},
            {"id": "ancient",   "icon": "🏺", "name": "Ancient World",       "desc": "Oldest cities, ancient libraries, ports, observatories, mining, cave art, roads & 10 maps", "render": "_lazy_load"},
            {"id": "skyscraper", "icon": "🏙️", "name": "Skyscrapers & Towers", "desc": "Tallest buildings, observation decks, TV towers, sky bridges, iconic skylines & 10 maps", "render": "_lazy_load"},
            {"id": "connectivity_score", "icon": "📶", "name": "Connectivity Score AI", "desc": "Digital infrastructure: cell towers, internet coverage, fiber optic & connectivity index", "render": "_lazy_load"},
            {"id": "transportation_ai", "icon": "🚗", "name": "Transportation AI", "desc": "Transport infrastructure: roads, transit, airports, ports, cycling & pedestrian access", "render": "_lazy_load"},
            {"id": "infrastructure_scan", "icon": "🏗️", "name": "Infrastructure Scan AI", "desc": "10-category infrastructure completeness: healthcare, education, emergency, utilities & more", "render": "_lazy_load"},
        ],
    },
    {
        "category": "Thematic & Composite Maps",
        "color": "violet",
        "modules": [
            {"id": "thematic",      "icon": "🗺️", "name": "Thematic Maps",     "desc": "Languages, religions, cost of living, empires & more composite maps",  "render": "_lazy_load"},
            {"id": "historical",    "icon": "📜", "name": "Historical Maps",   "desc": "Ancient maps overlaid on modern, empire boundaries, historical events","render": "_lazy_load"},
            {"id": "civilization",  "icon": "🏛️", "name": "Civilization Maps", "desc": "Agriculture origins, writing systems, trade routes, colonialism, UNESCO","render": "_lazy_load"},
            {"id": "architecture", "icon": "🏰", "name": "Architecture Maps", "desc": "Castles, skyscrapers, bridges, cathedrals, ancient ruins, modern wonders & 10 maps", "render": "_lazy_load"},
            {"id": "mythology",    "icon": "🐉", "name": "Mythology & Legends", "desc": "Greek, Norse, Egyptian, Celtic, Hindu, Japanese, Mesoamerican myths & cryptid sightings", "render": "_lazy_load"},
            {"id": "paranormal",   "icon": "👽", "name": "Paranormal & UFO",    "desc": "UFO sightings, haunted places, Bermuda Triangle, crop circles, ley lines & 10 maps", "render": "_lazy_load"},
            {"id": "literature",   "icon": "📚", "name": "Literature & Books",  "desc": "Nobel laureates, literary cities, authors, libraries, bookshops, festivals & 10 maps", "render": "_lazy_load"},
            {"id": "empires",     "icon": "👑", "name": "Ancient Empires",     "desc": "Roman, Greek, Egyptian, Mongol, Ottoman, British, Chinese, Persian empires & famous battles", "render": "_lazy_load"},
            {"id": "unesco",      "icon": "🏛️", "name": "UNESCO Heritage",    "desc": "World Heritage, biosphere reserves, geoparks, endangered sites, creative cities & 10 maps", "render": "_lazy_load"},
            {"id": "exploration", "icon": "🧭", "name": "Exploration & Discovery", "desc": "Great expeditions, polar routes, mountain ascents, space launch sites & 10 maps", "render": "_lazy_load"},
            {"id": "trade_routes", "icon": "🐪", "name": "Ancient Trade Routes", "desc": "Silk Road, spice routes, amber road, Viking routes, modern shipping & 10 maps", "render": "_lazy_load"},
            {"id": "crypto",       "icon": "🔐", "name": "Cryptography & Codes", "desc": "Enigma, spy networks, unsolved codes, number stations, treasure maps & 10 maps", "render": "_lazy_load"},
            {"id": "treasure",     "icon": "💎", "name": "Treasure & Lost Cities", "desc": "El Dorado, Atlantis, pirate treasure, sunken gold, lost civilizations & 10 maps", "render": "_lazy_load"},
            {"id": "glass",        "icon": "🔮", "name": "Glass & Crystal Heritage", "desc": "Murano glass, Bohemian crystal, stained glass, glassblowing, Art Nouveau & 10 maps", "render": "_lazy_load"},
            {"id": "ruins",        "icon": "🏚️", "name": "Ruins & Lost Cities",  "desc": "Ancient wonders, Pompeii, megalithic sites, underwater ruins, ghost towns & 10 maps", "render": "_lazy_load"},
            {"id": "calendar",     "icon": "📅", "name": "Calendars & Observatories", "desc": "Stonehenge, Mayan calendars, sun temples, stone circles, modern telescopes & 10 maps", "render": "_lazy_load"},
            {"id": "cryptid",      "icon": "🦎", "name": "Cryptids & Monsters",  "desc": "Loch Ness, Bigfoot, sea serpents, Mothman, dragon legends, werewolves & 10 maps", "render": "_lazy_load"},
            {"id": "myth_locations",     "icon": "⚡", "name": "Myth & Legend Sites", "desc": "Olympus, Norse sites, Egyptian temples, Celtic Avalon, Arthurian legends & 10 maps", "render": "_lazy_load"},
            {"id": "writing",      "icon": "📝", "name": "Ancient Writing",    "desc": "Cuneiform, hieroglyphs, undeciphered scripts, ancient libraries, printing press & 10 maps", "render": "_lazy_load"},
            {"id": "haunted",      "icon": "👻", "name": "Haunted Places",    "desc": "Haunted houses, ghost towns, catacombs, witch trials, abandoned asylums & 10 maps", "render": "_lazy_load"},
            {"id": "conspiracy",   "icon": "🔺", "name": "Mystery & Conspiracy", "desc": "Secret bases, ancient aliens, crop circles, UFO sites, ley lines, lost civilizations & 10 maps", "render": "_lazy_load"},
            {"id": "museum",      "icon": "🏛️", "name": "Museums & Galleries", "desc": "World greatest museums, modern art, science, natural history, war museums & 10 maps", "render": "_lazy_load"},
            {"id": "opera",        "icon": "🎭", "name": "Opera & Theater",     "desc": "Opera houses, Shakespeare, ancient theaters, Broadway, concert halls, composers & 10 maps", "render": "_lazy_load"},
            {"id": "cemetery",     "icon": "⚰️", "name": "Cemeteries & Memorials", "desc": "Famous cemeteries, war memorials, mausoleums, celebrity graves, ossuary & 10 maps", "render": "_lazy_load"},
            {"id": "library",    "icon": "📚", "name": "Libraries & Archives",  "desc": "World greatest libraries, ancient archives, rare books, scriptoriums & 10 maps", "render": "_lazy_load"},
            {"id": "medieval",     "icon": "🏰", "name": "Medieval Heritage",   "desc": "Castles, walled cities, monasteries, cathedrals, Knights Templar, Viking sites & 10 maps", "render": "_lazy_load"},
            {"id": "zodiac",       "icon": "♈", "name": "Astrology & Zodiac",   "desc": "Ancient observatories, zodiac origins, planetariums, ley lines, solstice sites & 10 maps", "render": "_lazy_load"},
            {"id": "calligraphy", "icon": "✒️", "name": "Calligraphy & Writing Art", "desc": "Chinese, Japanese, Arabic calligraphy, illuminated manuscripts, typography & 10 maps", "render": "_lazy_load"},
            {"id": "sculpture",   "icon": "🗿", "name": "Sculpture & Statues",   "desc": "Tallest statues, Greek classics, Renaissance, megalithic monuments, sculpture parks & 10 maps", "render": "_lazy_load"},
            {"id": "robot",      "icon": "🤖", "name": "Robots & AI",          "desc": "Robot factories, AI labs, humanoid robots, Mars rovers, automaton history & 10 maps", "render": "_lazy_load"},
            {"id": "silk_road",   "icon": "🐫", "name": "Silk Road & Caravans", "desc": "Ancient Silk Road, caravanserais, Samarkand, spice routes, maritime silk road & 10 maps", "render": "_lazy_load"},
            {"id": "dragon",     "icon": "🐲", "name": "Dragons & Legends",   "desc": "Dragon legends, dragon-themed sites, medieval bestiaries, komodo, sea serpents & 10 maps", "render": "_lazy_load"},
            {"id": "origami",     "icon": "🦢", "name": "Origami & Paper Arts", "desc": "Japanese origami, paper making history, kirigami, kite traditions, paper architecture & 10 maps", "render": "_lazy_load"},
            {"id": "train_journey", "icon": "🚂", "name": "Epic Train Journeys", "desc": "Trans-Siberian, Orient Express, Glacier Express, Shinkansen, The Ghan & 10 routes", "render": "_lazy_load"},
            {"id": "mythology_deep", "icon": "⚡", "name": "Deep Mythology",    "desc": "Creation myths, underworld legends, trickster gods, divine weapons, sacred animals & 10 maps", "render": "_lazy_load"},
        ],
    },
    {
        "category": "Disasters & Risk",
        "color": "red",
        "modules": [
            {"id": "disaster",  "icon": "⚠️", "name": "Disaster Maps",  "desc": "Tectonic plates, volcanoes, tsunamis, hurricanes, nuclear risk & 10 hazard maps", "render": "_lazy_load"},
            {"id": "military",   "icon": "🎖️", "name": "Military & Geopolitics", "desc": "NATO, nuclear powers, disputed territories, border walls, conflict zones", "render": "_lazy_load"},
            {"id": "pollution",  "icon": "☢️", "name": "Pollution & Crises",  "desc": "Ocean plastic, oil spills, endangered species, nuclear zones, dead zones", "render": "_lazy_load"},
            {"id": "crime_safety",      "icon": "🔒", "name": "Crime & Safety",     "desc": "Peace index, safest cities, travel advisories, piracy, cybercrime & 10 maps", "render": "_lazy_load"},
            {"id": "borders",   "icon": "🏴", "name": "Borders & Conflicts", "desc": "Border walls, disputed territories, DMZ, enclaves, micronations, divided cities & 10 maps", "render": "_lazy_load"},
            {"id": "pandemic", "icon": "🦠", "name": "Pandemics & Disease", "desc": "Black Death, Spanish Flu, COVID-19, cholera, malaria, vaccination coverage & 10 maps", "render": "_lazy_load"},
            {"id": "nuclear",  "icon": "☢️", "name": "Nuclear & Radiation", "desc": "Nuclear plants, Chernobyl, test sites, weapons, waste storage, Hiroshima & 10 maps", "render": "_lazy_load"},
            {"id": "volcano_deep", "icon": "🌋", "name": "Deep Volcanology", "desc": "Supervolcanoes, calderas, lava tubes, submarine volcanoes, volcanic wine & 10 maps", "render": "_lazy_load"},
            {"id": "volcano_live",   "icon": "🌋", "name": "Live Volcanoes",   "desc": "Currently erupting, Ring of Fire, Iceland, Etna, Indonesia, Hawaii, Japan & seismicity", "render": "_lazy_load"},
            {"id": "predictive_risk", "icon": "🔥", "name": "Predictive Risk Model", "desc": "Fire, flood & landslide risk prediction with heatmap", "render": "_lazy_load"},
            {"id": "climate_risk_ai", "icon": "🌡️", "name": "Climate Risk Intelligence", "desc": "14-day climate risk forecast: heat, cold, flood, drought, wind, UV & storm risk", "render": "_lazy_load"},
            {"id": "flood_model", "icon": "🌊", "name": "Flood Risk Model AI", "desc": "Detailed flood risk: precipitation, terrain drainage, soil runoff, water proximity & capacity", "render": "_lazy_load"},
            {"id": "wildfire_model", "icon": "🔥", "name": "Wildfire Risk AI", "desc": "Fire Weather Index: drought, fuel load, terrain fire risk, ignition & suppression difficulty", "render": "_lazy_load"},
            {"id": "seismic_profiler", "icon": "📊", "name": "Seismic Intelligence AI", "desc": "Deep seismic analysis: magnitude distribution, depth profile, ground stability & trend", "render": "_lazy_load"},
            {"id": "disaster_resilience", "icon": "🏰", "name": "Disaster Resilience AI", "desc": "6-disaster resilience: earthquake, flood, wildfire, landslide, storm & drought preparedness", "render": "_lazy_load"},
            {"id": "coastal_analysis", "icon": "🌊", "name": "Coastal Intelligence AI", "desc": "7-index coastal analysis: erosion, sea level rise, storm surge, marine resources & flood risk", "render": "_lazy_load"},
            {"id": "emergency_response", "icon": "🚑", "name": "Emergency Response AI", "desc": "6-index emergency readiness: services, evacuation, shelter, comms, medical & response time", "render": "_lazy_load"},
            {"id": "climate_adaptation", "icon": "🌡️", "name": "Climate Adaptation AI", "desc": "Climate change resilience: heat stress, drought risk, flood adaptation & 30-year trends", "render": "_lazy_load"},
            {"id": "pollution_tracker", "icon": "☢️", "name": "Pollution Tracker AI", "desc": "Environmental pollution: air quality, industrial sources, water & noise pollution tracking", "render": "_lazy_load"},
            {"id": "shelter_analysis", "icon": "🏕️", "name": "Shelter Analysis AI", "desc": "Habitability assessment: terrain, ground stability, water access, weather & hazard exposure", "render": "_lazy_load"},
            {"id": "geological_risk", "icon": "🪨", "name": "Geological Risk AI", "desc": "Ground stability: seismic activity, slope, soil composition, bedrock, karst & volcanic proximity", "render": "_lazy_load"},
            {"id": "security_assessment", "icon": "🛡️", "name": "Security Assessment AI", "desc": "Physical security: surveillance, lighting, emergency services, access control & visibility", "render": "_lazy_load"},
            {"id": "fire_weather", "icon": "🔥", "name": "Fire Weather Index AI", "desc": "Real-time fire danger: weather, drought, fuel load, terrain spread & suppression difficulty", "render": "_lazy_load"},
            {"id": "evacuation_route", "icon": "🚨", "name": "Evacuation Route AI", "desc": "Escape routes, safe zones, chokepoints, transport options & hazard zones for 4 scenarios", "render": "_lazy_load"},
            {"id": "scenario_simulator", "icon": "🎭", "name": "Scenario Simulator AI", "desc": "Simulate flood, earthquake, wildfire, spill & sea level rise with impact projections", "render": "_lazy_load"},
        ],
    },
    {
        "category": "Space & Tracking",
        "color": "indigo",
        "modules": [
            {"id": "space",      "icon": "🚀", "name": "Space & ISS",    "desc": "ISS tracker, astronauts, near-Earth objects, NASA APOD", "render": "_lazy_load"},
            {"id": "astronomy",  "icon": "🔭", "name": "Astronomy Maps", "desc": "Observatories, light pollution, impact craters, launch sites, dark sky reserves", "render": "_lazy_load"},
            {"id": "maritime",   "icon": "⚓", "name": "Maritime & Navigation", "desc": "Lighthouses, shipwrecks, straits, ocean currents, naval battles, exploration voyages", "render": "_lazy_load"},
            {"id": "shipwreck", "icon": "🚢", "name": "Shipwrecks & Disasters", "desc": "Titanic, treasure ships, WW2 wrecks, ghost ships, submarine graves & 10 maps", "render": "_lazy_load"},
            {"id": "lighthouse", "icon": "🏠", "name": "Lighthouses & Beacons", "desc": "Famous lighthouses, ancient beacons, haunted towers, remote & extreme lighthouses & 10 maps", "render": "_lazy_load"},
            {"id": "underwater", "icon": "🤿", "name": "Underwater World",    "desc": "Dive sites, ocean trenches, coral reefs, cenotes, hydrothermal vents, submarine volcanoes & 10 maps", "render": "_lazy_load"},
            {"id": "space_tracker", "icon": "🛸", "name": "Space Exploration",  "desc": "Launch sites, observatories, radio telescopes, meteorite craters, Deep Space Network & 10 maps", "render": "_lazy_load"},
            {"id": "submarine", "icon": "🔱", "name": "Submarines & Deep Sea", "desc": "Submarine bases, deep sea exploration, U-boats, nuclear subs, submersibles & 10 maps", "render": "_lazy_load"},
            {"id": "pirate",    "icon": "🏴‍☠️", "name": "Pirates & Buccaneers", "desc": "Pirate havens, treasure islands, famous raids, corsairs, privateer routes & 10 maps", "render": "_lazy_load"},
            {"id": "telescope", "icon": "🔭", "name": "Telescopes & Observatories", "desc": "Greatest telescopes, radio dishes, dark sky preserves, gravitational wave detectors & 10 maps", "render": "_lazy_load"},
            {"id": "night_vision", "icon": "🌙", "name": "Night Sky & Light Pollution", "desc": "Light pollution map, Bortle scale & best stargazing spots", "render": "_lazy_load"},
            {"id": "night_ops", "icon": "🌑", "name": "Night Operations AI", "desc": "Darkness assessment, Bortle scale, moon phase, cloud forecast & concealment analysis", "render": "_lazy_load"},
        ],
    },
    {
        "category": "Real-Time Monitoring",
        "color": "cyan",
        "modules": [
            {"id": "realtime",  "icon": "📡", "name": "Real-Time Dashboard", "desc": "Live weather, earthquakes, air quality, ocean & solar conditions worldwide", "render": "_lazy_load"},
            {"id": "composite", "icon": "🔄", "name": "Composite Aggregator", "desc": "Multi-source fusion maps: livability, hazard risk, climate vulnerability & 10 composite maps", "render": "_lazy_load"},
            {"id": "global_realtime", "icon": "🌍", "name": "Global Real-Time Intel", "desc": "Live worldwide: earthquakes, fires, aircraft, disasters, ISS, space weather & real-time feeds", "render": "_lazy_load"},
            {"id": "global_dashboard", "icon": "🌐", "name": "Global Data Aggregator", "desc": "Worldwide intelligence: fuel/oil prices, cryptocurrency, currency exchange, weather summary, earthquakes & commodity data", "render": "_lazy_load"},
            {"id": "api_health", "icon": "🏥", "name": "API Health Monitor", "desc": "Real-time monitoring of all external API endpoints: status, response times, rate limits & health diagnostics", "render": "_lazy_load"},
        ],
    },
    {
        "category": "Tools",
        "color": "cyan",
        "modules": [
            {"id": "geocoder", "icon": "📍", "name": "Geocoder", "desc": "Nominatim address & coordinate lookup",    "render": "_lazy_load"},
            {"id": "history",  "icon": "📜", "name": "History",  "desc": "Browse & restore previous analyses",        "render": "_inline"},
            {"id": "ai_chat",  "icon": "🤖", "name": "AI Chat",  "desc": "Ask questions about geospatial analysis",   "render": "_inline"},
            {"id": "browser_use_chat", "icon": "🛰️", "name": "Browser-Use Chat", "desc": "Click a point → AI dossier + chat (browser-use / Ollama / fallback)", "render": "_lazy_load"},
            {"id": "report_gen", "icon": "📋", "name": "Report Generator", "desc": "Generate downloadable HTML reports for any location", "render": "_lazy_load"},
        ],
    },
]

# Build flat lookup
_MODULE_LOOKUP = {}
for cat in MODULE_REGISTRY:
    for mod in cat["modules"]:
        if mod["id"] in _MODULE_LOOKUP:
            import logging as _log
            _log.getLogger(__name__).warning(
                f"Duplicate module ID '{mod['id']}' in category '{cat['category']}' "
                f"(already in '{_MODULE_LOOKUP[mod['id']]['category']}')")
        _MODULE_LOOKUP[mod["id"]] = {**mod, "category": cat["category"], "color": cat["color"]}


# ═══════════════════════════════════════════
# INLINE MODULE RENDERERS
# ═══════════════════════════════════════════

def _render_map_analysis(prompt, box_threshold, text_threshold, zoom_level, model_type, tile_size, overlap):
    """Map Analysis - draw areas for AI segmentation."""
    m = render_map()
    output = None
    try:
        if HAS_ST_FOLIUM:
            output = st_folium(m, height=550, width=None, returned_objects=["all_drawings", "last_clicked"], key="map_analysis_folium")
        else:
            raise ImportError("st_folium not available")
    except Exception:
        components.html(m._repr_html_(), height=550)
        st.warning("Interactive drawing unavailable. Install streamlit-folium: `pip install -U streamlit-folium`")

    # --- COORDINATE FEEDBACK ---
    last_clicked = output.get("last_clicked") if output else None
    if last_clicked:
        click_lat = last_clicked.get("lat", last_clicked.get("latitude"))
        click_lng = last_clicked.get("lng", last_clicked.get("longitude"))
        if click_lat is not None and click_lng is not None:
            from src.click_info import build_click_info
            active_rasters = []
            if 'results' in st.session_state:
                img = st.session_state.results.get("image")
                if img:
                    active_rasters.append(img)
            click_info = build_click_info(click_lat, click_lng, active_rasters)
            terrain_html = f' | Terrain: {click_info["terrain"]}' if click_info.get('terrain') else ''
            st.markdown(f"""
            <div class="coord-display">
                <span style="color:#06b6d4; font-weight:700;">Lat</span> {click_info['latitude']:.6f}
                &nbsp;&nbsp;
                <span style="color:#06b6d4; font-weight:700;">Lon</span> {click_info['longitude']:.6f}
                {terrain_html}
            </div>
            """, unsafe_allow_html=True)
            if click_info.get("pixel_data"):
                with st.expander("Band Values at Click Point"):
                    for band_name, val in click_info["pixel_data"].items():
                        st.write(f"**{band_name}**: {val:.1f}")

    # --- CONTROLS & DASHBOARD (below map) ---
    ctrl_col, dash_col = st.columns([1, 1])

    with ctrl_col:
        with st.expander("Analysis Controls", expanded=True):
            drawings = output.get("all_drawings") if output else None

            if drawings and len(drawings) > 0:
                num_areas = len(drawings)

                # Tile estimation
                total_est_tiles = 0
                for drawing in drawings:
                    geometry = drawing["geometry"]
                    coords = geometry["coordinates"][0]
                    lons = [c[0] for c in coords]
                    lats = [c[1] for c in coords]
                    bbox = [min(lons), min(lats), max(lons), max(lats)]
                    total_est_tiles += st.session_state.analyzer.estimate_tile_count(bbox, zoom=zoom_level, tile_size=tile_size)

                c1, c2 = st.columns(2)
                with c1:
                    st.metric("Selected Areas", num_areas)
                with c2:
                    st.metric("Estimated Tiles", total_est_tiles)

                can_analyze = True
                use_batched = total_est_tiles > 30
                if total_est_tiles > 2000:
                    st.error(f"Area too large ({total_est_tiles:,} tiles). Maximum 2,000 tiles allowed. Select a smaller area or lower zoom.")
                    can_analyze = False
                elif total_est_tiles > 500:
                    est_mb = total_est_tiles * 0.05
                    st.warning(f"Large area ({total_est_tiles:,} tiles, ~{est_mb:.0f} MB). Batched mode will be used.")

                if st.button(f"Analyze {num_areas} Area{'s' if num_areas > 1 else ''}", type="primary", disabled=not can_analyze, help="Run AI segmentation on selected map areas"):
                    if 'results' in st.session_state:
                        del st.session_state.results

                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    partial_download = st.empty()
                    stop_placeholder = st.empty()

                    combined_features = []
                    last_image = None
                    last_mask = None
                    last_csv = None
                    st.session_state.stop_analysis = False

                    def _save_partial(features, output_dir):
                        if not features:
                            return None
                        partial = {"type": "FeatureCollection", "features": features}
                        path = os.path.join(output_dir, "vectors_partial.geojson")
                        with open(path, 'w') as fp:
                            json.dump(partial, fp)
                        return path

                    try:
                        for i, drawing in enumerate(drawings):
                            if stop_placeholder.button("Stop & Export Partial", key=f"stop_{i}"):
                                st.session_state.stop_analysis = True
                            if st.session_state.get("stop_analysis", False):
                                st.warning(f"Stopped after {i}/{num_areas} areas.")
                                break

                            status_text.text(f"Processing area {i+1}/{num_areas}...")

                            geometry = drawing["geometry"]
                            coords = geometry["coordinates"][0]
                            lons = [c[0] for c in coords]
                            lats = [c[1] for c in coords]
                            bbox = [min(lons), min(lats), max(lons), max(lats)]

                            st.session_state.analyzer.download_image(bbox, zoom=zoom_level)
                            st.session_state.analyzer.split_image(tile_size=tile_size, overlap=overlap)

                            if use_batched:
                                def batch_progress(done, total):
                                    frac = ((i + done / max(total, 1)) / num_areas)
                                    progress_bar.progress(min(frac, 1.0))
                                    status_text.text(f"Area {i+1}/{num_areas} - tile {done}/{total}")
                                mask_path = st.session_state.analyzer.analyze_batched(
                                    prompt, box_threshold, text_threshold,
                                    model_type=model_type, batch_size=20,
                                    progress_callback=batch_progress)
                            else:
                                mask_path = st.session_state.analyzer.analyze(prompt, box_threshold, text_threshold, model_type=model_type)

                            gdf, csv_path = st.session_state.analyzer.process_results()

                            if gdf is not None and not gdf.empty:
                                with open(os.path.join(st.session_state.analyzer.output_dir, "vectors.geojson"), 'r') as f:
                                    feat_collection = json.load(f)
                                    combined_features.extend(feat_collection['features'])

                            last_image = st.session_state.analyzer.image_path
                            last_mask = mask_path
                            last_csv = csv_path
                            progress_bar.progress((i + 1) / num_areas)

                            if combined_features:
                                partial_path = _save_partial(combined_features, st.session_state.analyzer.output_dir)
                                if partial_path:
                                    with open(partial_path, 'r') as fp:
                                        partial_download.download_button(
                                            f"Download Partial ({len(combined_features)} features)",
                                            data=fp.read(),
                                            file_name="partial_results.geojson",
                                            mime="application/json",
                                            key=f"partial_dl_{i}"
                                        )

                        stop_placeholder.empty()
                        partial_download.empty()

                        if combined_features:
                            master_geojson = {"type": "FeatureCollection", "features": combined_features}
                            master_vector_path = os.path.join(st.session_state.analyzer.output_dir, "vectors_batch.geojson")
                            with open(master_vector_path, 'w') as f:
                                json.dump(master_geojson, f)

                            st.session_state.results = {
                                "image": last_image, "mask": last_mask,
                                "csv": last_csv, "vector": master_vector_path, "bbox": bbox
                            }
                            st.session_state.last_prompt = prompt
                            save_session(st.session_state.results)

                            from datetime import datetime
                            proj_name = f"{prompt}_{datetime.now().strftime('%H%M')}"
                            proj_id, _ = st.session_state.pm.create_project(proj_name)
                            st.session_state.pm.save_project(proj_id, {
                                "settings": {"prompt": prompt},
                                "image_path": last_image,
                                "mask_path": last_mask,
                                "vector_path": master_vector_path,
                                "csv_path": last_csv
                            })
                            st.rerun()
                        else:
                            st.warning("No objects found in any area.")

                    except Exception as e:
                        st.error("Analysis error:")
                        st.exception(e)
                        if combined_features:
                            partial_path = _save_partial(combined_features, st.session_state.analyzer.output_dir)
                            st.warning(f"Partial: {len(combined_features)} features saved before error.")
                            if partial_path:
                                with open(partial_path, 'r') as fp:
                                    st.download_button(
                                        f"Download Partial ({len(combined_features)} features)",
                                        data=fp.read(),
                                        file_name="partial_results.geojson",
                                        mime="application/json",
                                        key="partial_dl_error"
                                    )
            else:
                st.info("Draw a rectangle on the map to select an analysis area.", icon="🖊️")

    # --- DASHBOARD PANEL (Power BI style) ---
    with dash_col:
        if 'results' in st.session_state:
            res = st.session_state.results
            feature_count = 0
            if res.get("vector") and os.path.exists(res["vector"]):
                try:
                    with open(res["vector"], 'r') as f:
                        fc = json.load(f)
                    feature_count = len(fc.get("features", []))
                except Exception:
                    pass

            m1, m2, m3 = st.columns(3)
            with m1:
                st.metric("Objects Found", feature_count, help="Total detected features")
            with m2:
                st.metric("Prompt", st.session_state.get("last_prompt", "—"))
            with m3:
                area_str = "—"
                if res.get("bbox"):
                    b = res["bbox"]
                    area_str = f"{abs(b[2]-b[0])*111:.1f} x {abs(b[3]-b[1])*111:.1f} km"
                st.metric("Area", area_str)

            display_results(
                res["image"], res["mask"],
                res.get("vector"), res.get("bbox")
            )
            display_dataframe(res.get("csv"))
        else:
            st.markdown("""
            <div class="glass-panel" style="text-align:center; padding:3rem 2rem;">
                <p style="color:#8b97b0; font-size:1.1rem; margin:0;">No analysis results yet</p>
                <p style="color:#8a8a93; font-size:0.85rem; margin:0.5rem 0 0;">Draw an area on the map and click Analyze to see results here</p>
            </div>
            """, unsafe_allow_html=True)


def _render_image_analysis(prompt, box_threshold, text_threshold, model_type):
    """Image Analysis - upload aerial/drone images."""
    st.markdown("""
    <div class="tab-header violet">
        <h4>Image Analysis</h4>
        <p>Upload aerial or drone images for AI-powered segmentation and object detection.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])
    with col1:
        image_path = render_image_uploader()
    with col2:
        if image_path:
            with st.expander("Analysis Settings", expanded=True):
                st.markdown(f"**Prompt**: {prompt}")
                st.markdown(f"**Model**: {model_type}")
                if st.button("Run Image Analysis", type="primary", help="Detect objects in uploaded image"):
                    with st.spinner("Scanning image..."):
                        try:
                            mask_path = st.session_state.analyzer.analyze_image(image_path, prompt, box_threshold, text_threshold, model_type=model_type)
                            gdf, csv_path = st.session_state.analyzer.process_results()
                            st.session_state.results = {
                                "image": image_path, "mask": mask_path,
                                "csv": csv_path,
                                "vector": os.path.join(st.session_state.analyzer.output_dir, "vectors.geojson"),
                                "bbox": None
                            }
                            st.success("Analysis complete!")
                            st.session_state.last_prompt = prompt
                            save_session(st.session_state.results)
                            from datetime import datetime
                            proj_name = f"{prompt}_{datetime.now().strftime('%H%M')}"
                            proj_id, _ = st.session_state.pm.create_project(proj_name)
                            st.session_state.pm.save_project(proj_id, {
                                "settings": {"prompt": prompt},
                                "image_path": image_path, "mask_path": mask_path,
                                "vector_path": os.path.join(st.session_state.analyzer.output_dir, "vectors.geojson"),
                                "csv_path": csv_path
                            })
                        except Exception as e:
                            st.error(f"Error: {e}")

    if 'results' in st.session_state and st.session_state.results.get("bbox") is None:
        st.divider()
        display_results(
            st.session_state.results["image"],
            st.session_state.results["mask"],
            st.session_state.results.get("vector"),
            st.session_state.results.get("bbox")
        )
        display_dataframe(st.session_state.results.get("csv"))


def _render_lidar_upload():
    """LiDAR Upload - LAS/LAZ point cloud processing."""
    st.markdown("""
    <div class="tab-header amber">
        <h4>LiDAR Point Cloud</h4>
        <p>Upload LAS/LAZ files for elevation heatmaps, 3D visualization, and DEM export.</p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_lidar = st.file_uploader(
        "Upload LiDAR File",
        type=['las', 'laz'],
        help="LiDAR point cloud in LAS or LAZ format"
    )

    if uploaded_lidar:
        try:
            lidar_dir = "output/lidar"
            os.makedirs(lidar_dir, exist_ok=True)
            # Sanitize filename: strip path components, allow only safe chars
            safe_name = os.path.basename(uploaded_lidar.name)
            safe_name = "".join(c for c in safe_name if c.isalnum() or c in "._- ")
            if not safe_name.lower().endswith(('.las', '.laz')):
                safe_name += ".las"
            lidar_path = os.path.join(lidar_dir, safe_name)
            with open(lidar_path, "wb") as f:
                f.write(uploaded_lidar.getbuffer())

            from src.lidar_processor import LidarProcessor
            lp = LidarProcessor()
            try:
                lp.load_point_cloud(lidar_path)
            except ImportError:
                st.error("laspy library not installed")
                st.code("pip install laspy[lazrs]", language="bash")
                st.stop()

            stats = lp.get_statistics()

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Points", f"{stats['total_points']:,}")
            c2.metric("Max Elev.", f"{stats['z_max']:.1f} m")
            c3.metric("Min Elev.", f"{stats['z_min']:.1f} m")
            c4.metric("Mean Elev.", f"{stats['z_mean']:.1f} m")

            lidar_view, lidar_3d, lidar_export = st.tabs(["2D Elevation", "3D View", "Export"])

            with lidar_view:
                with st.spinner("Generating elevation map..."):
                    try:
                        elev_img = lp.create_2d_elevation_map(resolution=1.0)
                        st.image(elev_img, caption="Elevation Heatmap", width='stretch')
                    except Exception as e:
                        st.warning(f"Could not generate map: {e}")

                las = lp.las
                if hasattr(las, 'classification'):
                    import pandas as pd
                    class_labels = {
                        0: "Never Classified", 1: "Unassigned", 2: "Ground",
                        3: "Low Vegetation", 4: "Medium Vegetation", 5: "High Vegetation",
                        6: "Building", 7: "Low Point", 9: "Water",
                        11: "Road Surface", 17: "Bridge Deck",
                    }
                    vc = pd.Series(las.classification).value_counts()
                    class_df = pd.DataFrame({
                        "Classification": [class_labels.get(c, f"Class {c}") for c in vc.index],
                        "Points": vc.values,
                        "%": [f"{(v / stats['total_points'] * 100):.1f}%" for v in vc.values]
                    })
                    with st.expander("Classification Breakdown"):
                        st.dataframe(class_df, width='stretch', hide_index=True)

            with lidar_3d:
                with st.spinner("Preparing 3D view..."):
                    try:
                        import pydeck as pdk
                        df_3d = lp.create_3d_pydeck_data(max_points=300_000)
                        cx, cy = float(df_3d["x"].mean()), float(df_3d["y"].mean())
                        layer = pdk.Layer("ScatterplotLayer", data=df_3d,
                            get_position=["x", "y", "z"],
                            get_fill_color=["r", "g", "b", 200],
                            get_radius=0.5, pickable=True)
                        deck = pdk.Deck(layers=[layer],
                            initial_view_state=pdk.ViewState(latitude=cy, longitude=cx, zoom=18, pitch=60, bearing=30),
                            map_provider=None)
                        st.pydeck_chart(deck)
                    except Exception as e:
                        st.warning(f"3D view failed: {e}")

            with lidar_export:
                ec1, ec2 = st.columns(2)
                with ec1:
                    if st.button("Export DEM GeoTIFF", help="Generate Digital Elevation Model"):
                        with st.spinner("Generating DEM..."):
                            dem_path = os.path.join(lidar_dir, "dem_output.tif")
                            lp.export_dem_raster(dem_path, resolution=1.0)
                            with open(dem_path, "rb") as f_dem:
                                st.download_button("Download DEM", f_dem, file_name="dem.tif", mime="image/tiff")
                with ec2:
                    if st.button("Export Point Sample CSV", help="Download 10k random points as CSV"):
                        import pandas as pd
                        import numpy as np
                        las = lp.las
                        sample_size = min(10000, stats['total_points'])
                        indices = np.random.choice(stats['total_points'], sample_size, replace=False)
                        csv_data = pd.DataFrame({
                            "X": las.x[indices], "Y": las.y[indices], "Z": las.z[indices],
                            "Intensity": las.intensity[indices] if hasattr(las, 'intensity') else None,
                            "Class": las.classification[indices] if hasattr(las, 'classification') else None,
                        })
                        csv_path = os.path.join(lidar_dir, f"{safe_name}_sample.csv")
                        csv_data.to_csv(csv_path, index=False)
                        with open(csv_path, "rb") as f_csv:
                            st.download_button("Download CSV", f_csv, file_name=f"{uploaded_lidar.name}_sample.csv", mime="text/csv")

        except Exception as e:
            st.error(f"Error processing LiDAR: {e}")
            import traceback
            st.code(traceback.format_exc())
    else:
        st.info("Upload a LAS/LAZ file to begin LiDAR analysis.")


def _render_history():
    """History - browse and restore previous analyses."""
    st.markdown("""
    <div class="tab-header pink">
        <h4>Analysis History</h4>
        <p>Previous analyses are saved automatically. Click Load to restore results.</p>
    </div>
    """, unsafe_allow_html=True)
    selected = render_history_gallery(st.session_state.pm)
    if selected:
        data = st.session_state.pm.load_project(selected)
        if data:
            files = data.get("files", {})
            st.session_state.results = {
                "image": files.get("image.tif"),
                "mask": files.get("mask.tif"),
                "csv": files.get("data.csv"),
                "vector": files.get("vectors.geojson")
            }
            st.session_state.last_prompt = data.get("prompt", "")
            st.rerun()


def _render_ai_chat():
    """AI Chat - ask questions about geospatial analysis."""
    st.markdown("""
    <div class="tab-header cyan">
        <h4>AI Assistant</h4>
        <p>Ask questions about geospatial analysis, data interpretation, or platform usage.</p>
    </div>
    """, unsafe_allow_html=True)
    from src.ai_agent import get_agent
    MAX_CHAT_HISTORY = 200
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    # Evict old messages to prevent memory bloat
    if len(st.session_state.chat_history) > MAX_CHAT_HISTORY:
        st.session_state.chat_history = st.session_state.chat_history[-MAX_CHAT_HISTORY:]
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    user_input = st.chat_input("Ask about TerraScout AI...")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)
        agent = get_agent("rule_based")
        response = agent.run(user_input)
        st.session_state.chat_history.append({"role": "assistant", "content": response})
        with st.chat_message("assistant"):
            st.markdown(response)


# ═══════════════════════════════════════════
# CATALOG HOME PAGE
# ═══════════════════════════════════════════

def render_catalog_home():
    """Render the catalog home with category sections and module cards (ops-center style)."""
    # Navigation bar
    nav1, nav2, nav3 = st.columns([1, 3, 1])
    with nav1:
        if st.button("\u2190 Command Center", key="catalog_top_back", width='stretch'):
            st.session_state.current_page = "command_center"
            st.rerun()

    # Total module count
    total_modules = sum(len(cat.get("modules", [])) for cat in MODULE_REGISTRY)
    st.markdown(
        f'<div style="text-align:center;margin-bottom:1.2rem;">'
        f'<h2 style="color:#e0e8f0;margin:0 0 4px;font-family:JetBrains Mono,monospace;">'
        f'MODULE CATALOG</h2>'
        f'<p style="color:#5a7090;margin:0;font-family:JetBrains Mono,monospace;font-size:0.82rem;">'
        f'{total_modules} modules across {len(MODULE_REGISTRY)} categories</p></div>',
        unsafe_allow_html=True,
    )

    # Category quick-jump strip
    cat_names = [cat["category"] for cat in MODULE_REGISTRY]
    _cat_ops = {
        "cyan": "#00f0ff", "violet": "#aa55ff", "emerald": "#00ff88",
        "pink": "#ff66aa", "amber": "#ffaa00", "red": "#ff3344",
        "indigo": "#4488ff", "blue": "#4488ff", "orange": "#ffaa00",
        "teal": "#00f0ff",
    }
    jump_items = []
    for cat in MODULE_REGISTRY:
        c = _cat_ops.get(cat.get("color", ""), "#00f0ff")
        cnt = len(cat.get("modules", []))
        jump_items.append(
            f'<span style="padding:4px 10px;border:1px solid {c}44;border-radius:6px;'
            f'font-size:0.7rem;color:{c};font-family:JetBrains Mono,monospace;'
            f'white-space:nowrap;">{cat["category"]} ({cnt})</span>'
        )
    st.markdown(
        f'<div style="display:flex;flex-wrap:wrap;gap:6px;justify-content:center;'
        f'margin-bottom:1.2rem;">{"".join(jump_items)}</div>',
        unsafe_allow_html=True,
    )

    # Inline search
    search_query = st.text_input(
        "Filter modules", placeholder="Type to filter by name...",
        key="catalog_search", label_visibility="collapsed",
    )
    sq = search_query.strip().lower() if search_query else ""

    for cat in MODULE_REGISTRY:
        color = cat["color"]
        modules = cat["modules"]
        # Filter if search active
        if sq:
            modules = [m for m in modules if sq in m.get("name", "").lower() or sq in m.get("desc", "").lower()]
            if not modules:
                continue
        count = len(modules)
        c = _cat_ops.get(color, "#00f0ff")

        st.markdown(
            f'<div style="margin:1rem 0 0.5rem;padding:6px 0;border-bottom:1px solid {c}22;">'
            f'<span style="font-family:JetBrains Mono,monospace;font-size:0.7rem;'
            f'color:{c};font-weight:600;text-transform:uppercase;letter-spacing:0.1em;">'
            f'{cat["category"]}</span>'
            f'<span style="color:#5a7090;font-size:0.7rem;margin-left:8px;">({count})</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        cols = st.columns(4)
        for idx, mod in enumerate(modules):
            with cols[idx % 4]:
                st.markdown(
                    f'<div class="module-card {color}">'
                    f'<div class="module-icon">{mod["icon"]}</div>'
                    f'<div class="module-name">{mod["name"]}</div>'
                    f'<div class="module-desc">{mod["desc"]}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if st.button(f"Open", key=f"nav_{mod['id']}", width='stretch'):
                    st.session_state.current_page = mod["id"]
                    st.rerun()

    if sq and not any(
        any(sq in m.get("name", "").lower() or sq in m.get("desc", "").lower() for m in cat["modules"])
        for cat in MODULE_REGISTRY
    ):
        st.markdown(
            f'<div style="text-align:center;padding:2rem;color:#5a7090;'
            f'font-family:JetBrains Mono,monospace;">'
            f'No modules match "{html_module.escape(search_query)}"</div>',
            unsafe_allow_html=True,
        )

    # Back to Command Center button at end
    st.markdown("---")
    if st.button("\u2190 Back to Command Center", key="catalog_back_cc", width='stretch'):
        st.session_state.current_page = "command_center"
        st.rerun()


# ═══════════════════════════════════════════
# MODULE PAGE RENDERER
# ═══════════════════════════════════════════

def render_module_page(page_id, prompt, box_threshold, text_threshold, zoom_level, model_type, tile_size, overlap):
    """Render a single module page with back button and breadcrumb."""
    mod = _MODULE_LOOKUP.get(page_id)
    if not mod:
        st.error(f"Unknown module: {page_id}")
        st.session_state.current_page = "command_center"
        st.rerun()
        return

    # Navigation breadcrumb with back buttons (ops-center style)
    bc1, bc2, bc3 = st.columns([1, 1, 4])
    with bc1:
        if st.button("\u2190 Command Center", key="back_to_cc", width='stretch'):
            st.session_state.current_page = "command_center"
            st.rerun()
    with bc2:
        if st.button("\u2630 Catalog", key="back_to_catalog", width='stretch'):
            st.session_state.current_page = "catalog"
            st.rerun()
    with bc3:
        _cat_ops = {
            "cyan": "#00f0ff", "violet": "#aa55ff", "emerald": "#00ff88",
            "pink": "#ff66aa", "amber": "#ffaa00", "red": "#ff3344",
            "indigo": "#4488ff", "blue": "#4488ff", "orange": "#ffaa00",
            "teal": "#00f0ff",
        }
        cat_color = _cat_ops.get(mod.get("color", ""), "#00f0ff")
        st.markdown(
            f'<div style="display:flex;align-items:center;height:100%;padding:0.4rem 0;'
            f'font-family:JetBrains Mono,monospace;">'
            f'<span style="color:#5a7090;font-size:0.72rem;">CMD</span>'
            f'<span style="color:#1a2540;margin:0 0.3rem;">\u203a</span>'
            f'<span style="color:{cat_color};font-size:0.72rem;">{mod["category"]}</span>'
            f'<span style="color:#1a2540;margin:0 0.3rem;">\u203a</span>'
            f'<span style="color:#e0e8f0;font-size:0.78rem;font-weight:600;">'
            f'{mod["icon"]} {mod["name"]}</span></div>',
            unsafe_allow_html=True,
        )

    # Render the module
    render_mode = mod["render"]
    if render_mode == "_inline":
        # Inline modules (rendered directly in app.py)
        if page_id == "map_analysis":
            _render_map_analysis(prompt, box_threshold, text_threshold, zoom_level, model_type, tile_size, overlap)
        elif page_id == "image_analysis":
            _render_image_analysis(prompt, box_threshold, text_threshold, model_type)
        elif page_id == "lidar_upload":
            _render_lidar_upload()
        elif page_id == "history":
            _render_history()
        elif page_id == "ai_chat":
            _render_ai_chat()
    elif render_mode == "_lazy_load":
        # Lazy-loaded modules (loaded on-demand from src/)
        render_fn = load_module_render_function(page_id)
        if render_fn:
            render_fn()
    else:
        # Fallback for legacy direct function references
        st.error(f"⚠️ Invalid render mode for {page_id}: {render_mode}")


# ═══════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════

def main():
    # Load CSS
    try:
        with open("src/styles_professional.css", "r", encoding="utf-8") as f:
            st.markdown(f.read(), unsafe_allow_html=True)
    except FileNotFoundError:
        pass

    # Force sidebar visible with basic content
    st.sidebar.markdown("# \U0001f30d TERRASCOUT AI")
    st.sidebar.markdown("---")

    # ═══════════════════════════════════════════
    # UNIFIED INTELLIGENCE INIT
    # ═══════════════════════════════════════════
    from src.location_context import init_location_context
    from src.data_hub import init_data_hub
    init_location_context()
    init_data_hub()

    # ═══════════════════════════════════════════
    # INITIALIZATION
    # ═══════════════════════════════════════════
    if 'analyzer' not in st.session_state:
        st.session_state.analyzer = GeoAnalyzer()
    if 'pm' not in st.session_state:
        st.session_state.pm = ProjectManager()

    # Auto-load previous session
    if 'results' not in st.session_state and 'session_loaded' not in st.session_state:
        previous_session = load_session()
        if (previous_session
                and previous_session.get("image")
                and previous_session.get("mask")
                and os.path.exists(previous_session["image"])
                and os.path.exists(previous_session["mask"])):
            st.session_state.results = previous_session
            st.session_state.session_loaded = True
        else:
            st.session_state.session_loaded = True

    # ═══════════════════════════════════════════
    # PAGE ROUTER (determine current page first)
    # ═══════════════════════════════════════════
    if "current_page" not in st.session_state:
        st.session_state.current_page = "home"

    # Migrate old "home" to "command_center" (new default)
    if st.session_state.current_page == "home":
        st.session_state.current_page = "command_center"

    current = st.session_state.current_page
    analysis_pages = {"map_analysis", "image_analysis"}

    # ═══════════════════════════════════════════
    # SIDEBAR (contextual)
    # ═══════════════════════════════════════════
    if current in analysis_pages:
        # Full analysis sidebar with SAM controls
        prompt, box_threshold, text_threshold, zoom_level, model_type, hf_token, tile_size, overlap = render_sidebar()
        if hf_token:
            os.environ["HF_TOKEN"] = hf_token
        # Project save/load only relevant for SAM analysis sessions
        render_project_sidebar(st.session_state.pm)
    else:
        # ---- OPS-CENTER SIDEBAR ----
        try:
            sb = st.sidebar
            sb.markdown("**Navigation**")

            if current != "command_center":
                if sb.button("\U0001f3e0 Command Center", key="sidebar_nav_cc", width='stretch'):
                    st.session_state.current_page = "command_center"
                    st.rerun()
            else:
                sb.markdown(
                    '<div style="background:rgba(0,240,255,0.1);border:1px solid rgba(0,240,255,0.25);'
                    'border-radius:6px;padding:0.45rem 0.7rem;margin:2px 0;'
                    'font-size:0.82rem;color:#00f0ff;font-weight:600;">'
                    '\U0001f3e0 Command Center</div>',
                    unsafe_allow_html=True,
                )

            if current != "fusion_console":
                if sb.button("\U0001f9e0 Fusion Console", key="sidebar_nav_fusion", width='stretch'):
                    st.session_state.current_page = "fusion_console"
                    st.rerun()
            else:
                sb.markdown(
                    '<div style="background:rgba(255,51,68,0.1);border:1px solid rgba(255,51,68,0.25);'
                    'border-radius:6px;padding:0.45rem 0.7rem;margin:2px 0;'
                    'font-size:0.82rem;color:#ff3344;font-weight:600;">'
                    '\U0001f9e0 Fusion Console</div>',
                    unsafe_allow_html=True,
                )

            if current != "intelligence_dossier":
                if sb.button("\U0001f4dc Intelligence Dossier", key="sidebar_nav_dossier", width='stretch'):
                    st.session_state.current_page = "intelligence_dossier"
                    st.rerun()
            else:
                sb.markdown(
                    '<div style="background:rgba(170,85,255,0.1);border:1px solid rgba(170,85,255,0.25);'
                    'border-radius:6px;padding:0.45rem 0.7rem;margin:2px 0;'
                    'font-size:0.82rem;color:#aa55ff;font-weight:600;">'
                    '\U0001f4dc Intelligence Dossier</div>',
                    unsafe_allow_html=True,
                )

            if current != "location_comparator":
                if sb.button("\U0001f4cd Location Comparator", key="sidebar_nav_comparator", width='stretch'):
                    st.session_state.current_page = "location_comparator"
                    st.rerun()
            else:
                sb.markdown(
                    '<div style="background:rgba(0,255,136,0.1);border:1px solid rgba(0,255,136,0.25);'
                    'border-radius:6px;padding:0.45rem 0.7rem;margin:2px 0;'
                    'font-size:0.82rem;color:#00ff88;font-weight:600;">'
                    '\U0001f4cd Location Comparator</div>',
                    unsafe_allow_html=True,
                )

            if current != "temporal_dashboard":
                if sb.button("\u23f3 Temporal Dashboard", key="sidebar_nav_temporal", width='stretch'):
                    st.session_state.current_page = "temporal_dashboard"
                    st.rerun()
            else:
                sb.markdown(
                    '<div style="background:rgba(255,170,0,0.1);border:1px solid rgba(255,170,0,0.25);'
                    'border-radius:6px;padding:0.45rem 0.7rem;margin:2px 0;'
                    'font-size:0.82rem;color:#ffaa00;font-weight:600;">'
                    '\u23f3 Temporal Dashboard</div>',
                    unsafe_allow_html=True,
                )

            if current != "executive_brief":
                if sb.button("\U0001f4cb Executive Brief", key="sidebar_nav_execbrief", width='stretch'):
                    st.session_state.current_page = "executive_brief"
                    st.rerun()
            else:
                sb.markdown(
                    '<div style="background:rgba(255,51,68,0.1);border:1px solid rgba(255,51,68,0.25);'
                    'border-radius:6px;padding:0.45rem 0.7rem;margin:2px 0;'
                    'font-size:0.82rem;color:#ff3344;font-weight:600;">'
                    '\U0001f4cb Executive Brief</div>',
                    unsafe_allow_html=True,
                )

            if current != "strategic_planner":
                if sb.button("\U0001f3af Strategic Planner", key="sidebar_nav_stratplan", width='stretch'):
                    st.session_state.current_page = "strategic_planner"
                    st.rerun()
            else:
                sb.markdown(
                    '<div style="background:rgba(170,68,255,0.1);border:1px solid rgba(170,68,255,0.25);'
                    'border-radius:6px;padding:0.45rem 0.7rem;margin:2px 0;'
                    'font-size:0.82rem;color:#aa44ff;font-weight:600;">'
                    '\U0001f3af Strategic Planner</div>',
                    unsafe_allow_html=True,
                )

            if current != "globe_intelligence":
                if sb.button("\U0001f310 Global Intelligence Globe", key="sidebar_nav_globe", width='stretch'):
                    st.session_state.current_page = "globe_intelligence"
                    st.rerun()
            else:
                sb.markdown(
                    '<div style="background:rgba(255,215,0,0.1);border:1px solid rgba(255,215,0,0.25);'
                    'border-radius:6px;padding:0.45rem 0.7rem;margin:2px 0;'
                    'font-size:0.82rem;color:#ffd700;font-weight:600;">'
                    '\U0001f310 Global Intelligence Globe</div>',
                    unsafe_allow_html=True,
                )

            # ── Foundry-style modules ──
            if current != "zone_dossier":
                if sb.button("\U0001f4cd Zone Dossier", key="sidebar_nav_zd", width='stretch'):
                    st.session_state.current_page = "zone_dossier"
                    st.rerun()
            else:
                sb.markdown(
                    '<div style="background:rgba(94,224,255,0.1);border:1px solid rgba(94,224,255,0.3);'
                    'border-radius:4px;padding:0.45rem 0.7rem;margin:2px 0;'
                    'font-size:0.82rem;color:#5ee0ff;font-weight:600;">'
                    '\U0001f4cd Zone Dossier</div>',
                    unsafe_allow_html=True,
                )

            if current != "browser_use_agent":
                if sb.button("\U0001f916 Browser-Use Agent", key="sidebar_nav_bua", width='stretch'):
                    st.session_state.current_page = "browser_use_agent"
                    st.rerun()
            else:
                sb.markdown(
                    '<div style="background:rgba(255,184,107,0.1);border:1px solid rgba(255,184,107,0.3);'
                    'border-radius:4px;padding:0.45rem 0.7rem;margin:2px 0;'
                    'font-size:0.82rem;color:#ffb86b;font-weight:600;">'
                    '\U0001f916 Browser-Use Agent</div>',
                    unsafe_allow_html=True,
                )

            if current != "global_intel_chat":
                if sb.button("\U0001f4ac Realtime Intel Chat", key="sidebar_nav_gic", width='stretch'):
                    st.session_state.current_page = "global_intel_chat"
                    st.rerun()
            else:
                sb.markdown(
                    '<div style="background:rgba(74,222,128,0.1);border:1px solid rgba(74,222,128,0.3);'
                    'border-radius:4px;padding:0.45rem 0.7rem;margin:2px 0;'
                    'font-size:0.82rem;color:#4ade80;font-weight:600;">'
                    '\U0001f4ac Realtime Intel Chat</div>',
                    unsafe_allow_html=True,
                )

            if current != "tile_segmenter":
                if sb.button("\u26f6 Tile Segmenter", key="sidebar_nav_ts", width='stretch'):
                    st.session_state.current_page = "tile_segmenter"
                    st.rerun()
            else:
                sb.markdown(
                    '<div style="background:rgba(170,85,255,0.1);border:1px solid rgba(170,85,255,0.3);'
                    'border-radius:4px;padding:0.45rem 0.7rem;margin:2px 0;'
                    'font-size:0.82rem;color:#aa55ff;font-weight:600;">'
                    '\u26f6 Tile Segmenter</div>',
                    unsafe_allow_html=True,
                )

            if current != "auto_analyzer":
                if sb.button("\u2699 Auto Analyzer", key="sidebar_nav_aa", width='stretch'):
                    st.session_state.current_page = "auto_analyzer"
                    st.rerun()
            else:
                sb.markdown(
                    '<div style="background:rgba(74,222,128,0.1);border:1px solid rgba(74,222,128,0.3);'
                    'border-radius:4px;padding:0.45rem 0.7rem;margin:2px 0;'
                    'font-size:0.82rem;color:#4ade80;font-weight:600;">'
                    '\u2699 Auto Analyzer</div>',
                    unsafe_allow_html=True,
                )

            if current != "foundry_pipeline":
                if sb.button("\u26db Foundry Pipeline", key="sidebar_nav_fp", width='stretch'):
                    st.session_state.current_page = "foundry_pipeline"
                    st.rerun()
            else:
                sb.markdown(
                    '<div style="background:rgba(255,184,107,0.12);border:1px solid rgba(255,184,107,0.35);'
                    'border-radius:4px;padding:0.45rem 0.7rem;margin:2px 0;'
                    'font-size:0.82rem;color:#ffb86b;font-weight:600;">'
                    '\u26db Foundry Pipeline</div>',
                    unsafe_allow_html=True,
                )

            if current != "key_swap_manager":
                if sb.button("\U0001f511 Key Swap Manager", key="sidebar_nav_ksw", width='stretch'):
                    st.session_state.current_page = "key_swap_manager"
                    st.rerun()
            else:
                sb.markdown(
                    '<div style="background:rgba(94,224,255,0.1);border:1px solid rgba(94,224,255,0.3);'
                    'border-radius:4px;padding:0.45rem 0.7rem;margin:2px 0;'
                    'font-size:0.82rem;color:#5ee0ff;font-weight:600;">'
                    '\U0001f511 Key Swap Manager</div>',
                    unsafe_allow_html=True,
                )

            if current != "user_session":
                if sb.button("\U0001f464 Session Sandbox", key="sidebar_nav_us", width='stretch'):
                    st.session_state.current_page = "user_session"
                    st.rerun()
            else:
                sb.markdown(
                    '<div style="background:rgba(74,222,128,0.1);border:1px solid rgba(74,222,128,0.3);'
                    'border-radius:4px;padding:0.45rem 0.7rem;margin:2px 0;'
                    'font-size:0.82rem;color:#4ade80;font-weight:600;">'
                    '\U0001f464 Session Sandbox</div>',
                    unsafe_allow_html=True,
                )

            if current != "catalog":
                if sb.button("\U0001f4da Module Catalog", key="sidebar_nav_catalog", width='stretch'):
                    st.session_state.current_page = "catalog"
                    st.rerun()
            else:
                sb.markdown(
                    '<div style="background:rgba(0,240,255,0.1);border:1px solid rgba(0,240,255,0.25);'
                    'border-radius:6px;padding:0.45rem 0.7rem;margin:2px 0;'
                    'font-size:0.82rem;color:#00f0ff;font-weight:600;">'
                    '\U0001f4da Module Catalog</div>',
                    unsafe_allow_html=True,
                )

            # Current module info (when on a module page)
            if current not in ("command_center", "catalog", "fusion_console", "intelligence_dossier", "location_comparator", "temporal_dashboard", "executive_brief", "strategic_planner", "globe_intelligence", "zone_dossier", "browser_use_agent", "global_intel_chat", "tile_segmenter", "auto_analyzer", "foundry_pipeline", "key_swap_manager", "user_session"):
                mod_info = _MODULE_LOOKUP.get(current)
                if mod_info:
                    _cat_ops_sb = {
                        "cyan": "#00f0ff", "violet": "#aa55ff", "emerald": "#00ff88",
                        "pink": "#ff66aa", "amber": "#ffaa00", "red": "#ff3344",
                        "indigo": "#4488ff", "blue": "#4488ff", "orange": "#ffaa00",
                        "teal": "#00f0ff",
                    }
                    mc = _cat_ops_sb.get(mod_info.get("color", ""), "#00f0ff")
                    sb.markdown(
                        f'<div style="background:rgba(0,240,255,0.04);border:1px solid {mc}44;'
                        f'border-radius:6px;padding:0.5rem 0.7rem;margin:0.5rem 0;">'
                        f'<div style="font-size:0.6rem;color:#8b97b0;text-transform:uppercase;'
                        f'letter-spacing:0.08em;">ACTIVE MODULE</div>'
                        f'<div style="margin-top:3px;">'
                        f'<span style="font-size:1.1rem;">{mod_info["icon"]}</span> '
                        f'<span style="color:#e0e8f0;font-weight:600;font-size:0.85rem;">'
                        f'{mod_info["name"]}</span></div>'
                        f'<div style="color:{mc};font-size:0.7rem;margin-top:2px;">'
                        f'{mod_info["category"]}</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

            # Module search
            sb.markdown("---")
            sb.caption("SEARCH MODULES")
            mod_search = sb.text_input(
                "Search modules", placeholder="e.g. soil, flood, tourism...",
                key="sidebar_mod_search", label_visibility="collapsed",
            )
            if mod_search and mod_search.strip():
                query = mod_search.strip().lower()
                matches = [
                    m for m in _MODULE_LOOKUP.values()
                    if query in m.get("name", "").lower() or query in m.get("desc", "").lower()
                ]
                if matches:
                    for m in matches[:10]:
                        if sb.button(
                            f"{m.get('icon', '')} {m['name']}",
                            key=f"search_{m['id']}",
                            width='stretch',
                        ):
                            st.session_state.current_page = m["id"]
                            st.rerun()
                else:
                    sb.caption("No modules found.")

            # Category quick-nav
            sb.markdown("---")
            sb.caption("CATEGORIES")
            _sb_cat_ops = {
                "cyan": "#00f0ff", "violet": "#aa55ff", "emerald": "#00ff88",
                "pink": "#ff66aa", "amber": "#ffaa00", "red": "#ff3344",
                "indigo": "#4488ff", "blue": "#4488ff", "orange": "#ffaa00",
                "teal": "#00f0ff",
            }
            for cat in MODULE_REGISTRY:
                cat_count = len(cat.get("modules", []))
                cat_c = _sb_cat_ops.get(cat.get("color", ""), "#00f0ff")
                sb.markdown(
                    f'<div style="display:flex;justify-content:space-between;align-items:center;'
                    f'padding:3px 0;">'
                    f'<span style="color:#e0e8f0;font-size:0.78rem;">{cat["category"]}</span>'
                    f'<span style="color:{cat_c};font-size:0.72rem;font-weight:700;">{cat_count}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            # Bookmarks
            sb.markdown("---")
            from src.bookmarks import render_bookmarks_sidebar
            render_bookmarks_sidebar()
        except Exception as e:
            st.sidebar.error(f"Sidebar error: {e}")

        # Defaults (not used on non-analysis pages)
        prompt, box_threshold, text_threshold = "tree", 0.24, 0.24
        zoom_level, model_type, tile_size, overlap = 19, "vit_b", 1000, 96

    # ═══════════════════════════════════════════
    # RENDER PAGE
    # ═══════════════════════════════════════════
    if current == "command_center":
        from src.command_center import render_command_center
        render_command_center()
    elif current == "fusion_console":
        from src.fusion_console import render_fusion_console
        render_fusion_console()
    elif current == "intelligence_dossier":
        from src.intelligence_dossier import render_intelligence_dossier
        render_intelligence_dossier()
    elif current == "location_comparator":
        from src.location_comparator import render_location_comparator
        render_location_comparator()
    elif current == "temporal_dashboard":
        from src.temporal_dashboard import render_temporal_dashboard
        render_temporal_dashboard()
    elif current == "executive_brief":
        from src.executive_brief import render_executive_brief
        render_executive_brief()
    elif current == "strategic_planner":
        from src.strategic_planner import render_strategic_planner
        render_strategic_planner()
    elif current == "globe_intelligence":
        from src.globe_intelligence import render_globe_intelligence
        render_globe_intelligence()
    elif current == "zone_dossier":
        from src.zone_dossier import render_zone_dossier_tab
        render_zone_dossier_tab()
    elif current == "browser_use_agent":
        from src.browser_use_agent import render_browser_use_agent_tab
        render_browser_use_agent_tab()
    elif current == "global_intel_chat":
        from src.global_intel_chat import render_global_intel_chat_tab
        render_global_intel_chat_tab()
    elif current == "tile_segmenter":
        from src.tile_segmenter import render_tile_segmenter_tab
        render_tile_segmenter_tab()
    elif current == "auto_analyzer":
        from src.auto_analyzer import render_auto_analyzer_tab
        render_auto_analyzer_tab()
    elif current == "foundry_pipeline":
        from src.foundry_pipeline import render_foundry_pipeline_tab
        render_foundry_pipeline_tab()
    elif current == "key_swap_manager":
        from src.key_swap_manager import render_key_swap_dashboard
        render_key_swap_dashboard()
    elif current == "user_session":
        from src.user_isolation import render_session_dashboard
        render_session_dashboard()
    elif current == "catalog":
        render_catalog_home()
    else:
        # Show context bar on module pages
        from src.context_bar import render_context_bar
        render_context_bar()

        render_module_page(
            current,
            prompt, box_threshold, text_threshold,
            zoom_level, model_type, tile_size, overlap
        )


if __name__ == "__main__":
    main()
