# Changelog

All notable changes to TerraScout AI are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
the project adheres (loosely) to [Semantic Versioning](https://semver.org/).

---

## [Unreleased] — Hardening sprint (Tier 0 / 1 / 2 / 3)

This release closes 12 audit rounds (Rounds 1–12, 55+ specialist agents) with
24+ confirmed fixes spanning correctness, security, performance, accessibility,
and deployment infrastructure.

### Added
- `.env.example` template documenting all 14+ required environment variables.
- `SECURITY.md` with a private vulnerability-reporting channel, a documented
  threat model, and the list of hardening already applied.
- `Dockerfile` (Python 3.11-slim, non-root user, healthcheck) and
  `.dockerignore` for reproducible container builds.
- `packages.txt` and `runtime.txt` for Streamlit Cloud parity with local /
  container builds (GDAL, GEOS, PROJ, libspatialindex).
- `.github/workflows/test.yml` running compile, lint, and pytest on Python
  3.11 + 3.12 with a fast-fail compile gate.
- `CONTRIBUTING.md` documenting the **module registration triad** and the
  **widget-key prefix policy**.
- LRU cache for `_render_function_cache` in `src/module_loader.py`
  (`OrderedDict`, cap = 64) — bounds memory growth on long-running sessions.
- Reduced-motion CSS (`prefers-reduced-motion`), focus-visible outlines, and
  selection styling in `src/styles_professional.css` (WCAG 2.2 conformance).
- Rotating log handlers (10 MB cap, 7-file retention) and `TS_LOG_DIR` /
  `PYTEST_CURRENT_TEST` env detection in `src/app_logger.py` to keep
  production logs clean during CI / pytest runs.
- Coordinate validation at `src/location_context.py` and `src/data_hub.py`:
  rejects NaN, ±inf, and out-of-range latitude/longitude before they can
  poison the cache.

### Changed
- **2 082 sites across 382 files**: migrated `use_container_width=True/False`
  to `width="stretch"/"content"` ahead of the Streamlit 2.0 deprecation
  deadline (2025-12-31).
- **44 sites across 28 files**: replaced `datetime.utcnow()` with
  `datetime.now(datetime.UTC)` ahead of the Python 3.14 deprecation.
- HTTP retry policy in `src/http_client.py` separated `RETRY_CONNECT` /
  `RETRY_READ` from `RETRY_TOTAL` and reduced `BACKOFF_FACTOR` from 1.0 → 0.3
  to prevent retry storms on flaky upstreams.
- `requirements.txt` adds upper bounds on `streamlit`, `pandas`, `numpy`, and
  promotes `plotly`, `requests`, `urllib3` from transitive to explicit deps.
- `.streamlit/config.toml`: `enableXsrfProtection = true`,
  `showErrorDetails = false`, `maxUploadSize = 50` MB.
- `tests/test_smoke.py` refactored: each `_compute_*` helper returns a dict
  for inspection; thin `test_*` wrappers issue assertions. 11/11 PASS, 0
  pytest return-value warnings.

### Fixed (correctness)
- **Doppler shift sign** in `src/wave_acoustics_lab.py:220` — radial velocity
  for the source now uses `+los_x` (Halliday-Resnick-Walker convention).
  Verified: approach at t=−4 s → 877 Hz, recede at t=+4 s → 736 Hz.
- **Multifractal exponents** in `src/fractal_geometry_lab.py:332-333` — fixed
  signs in α = dτ/dq and f(α) = qα − τ (Halsey-Jensen-Kadanoff-Procaccia-
  Shraiman 1986). Verified: α > 0, f_max = 1.000 = D₀.
- **Wilson plaquette link order** in `src/qcd_particle_lab.py:199-202`
  swapped to match Gattringer-Lang 2010 eq. 2.55.
- **`all([])` vacuous-truth trap** in `app.py:1186-1196` replaced with
  explicit non-empty check.
- **Hopf-link sign** in `src/symplectic_chaos_lab.py:391` — gives
  Lk = +0.998 as expected.
- **Strategic-assessment confidence** wired through `src/auto_analyzer.py`,
  `src/intelligence_dossier.py`, and `src/command_center.py` (was always
  stuck at 0.5 because confidence was never injected into `raw_data`).
- **Repressilator parameters** in `src/computational_biology_lab.py:340`
  bumped to β=200, K=10 so the Hopf-bifurcation condition is actually met.
- **Elevation key compatibility** in `src/advanced_fusion_algorithms.py:742`
  reads both `center_elev` and `center_elevation`.

### Fixed (security)
- 9 bare `except:` clauses → `except Exception:` (no more silently
  swallowing `KeyboardInterrupt` / `SystemExit`).
- 22 cross-site-scripting hardenings: untrusted data passed to
  `st.markdown(unsafe_allow_html=True)` now flows through `html.escape()`.
- 4 Wikipedia-URL injection points (food-map modules) defended in depth.

### Fixed (UX / a11y)
- 196 `folium` and 112 `plotly` imports wrapped in `try/except ImportError`
  with `HAS_FOLIUM` / `HAS_PLOTLY` flags so missing optional deps degrade
  gracefully instead of crashing the page.
- 411 missing `key=` arguments added to `st.plotly_chart` and
  `st_folium` to fix duplicate-element ID errors.
- 25 cross-file duplicate widget keys prefixed with module-unique tokens.
- `cbl_*` → `cryl_*` (15 keys) and `cdl_*` → `clim_*` (15 keys) widget-key
  collisions resolved between Crystallography and Climate labs.

---

## Older history

Pre-Unreleased history lives in commit log; this is the first formally
maintained CHANGELOG entry.
