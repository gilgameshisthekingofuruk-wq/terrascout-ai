# Contributing to TerraScout AI

Thank you for considering a contribution. This document covers the patterns
that are not obvious from the code and that, if violated, are most likely to
cause regressions in production.

---

## 1. Local setup

```bash
git clone <repo-url>
cd "process batches with gis"
python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env          # then fill in real keys
streamlit run app.py
```

System dependencies (GDAL, GEOS, PROJ, libspatialindex) are listed in
`packages.txt` for Streamlit Cloud and installed into the `Dockerfile`
container image.

---

## 2. The Module Registration Triad

TerraScout has **313+ modules** loaded lazily via a registry. Adding a new
module means touching **three files in lockstep**, and missing any one of
them produces a confusing runtime failure (404, blank page, or wrong tab).

When you add `src/my_new_module.py` exposing `render_my_new_module_tab()`,
you must also:

1. **`app.py` → `MODULE_REGISTRY`**
   - Add the module's metadata: `id`, `title`, `category`, `description`,
     and any nav hints. Without this, the module never appears in the catalog.

2. **`src/module_loader.py` → `MODULE_IMPORT_MAP`**
   - Map `module_id → "src.my_new_module"` so the lazy loader knows which
     file to import. Without this, clicking the module raises `KeyError`.

3. **`src/module_loader.py` → `CUSTOM_FUNCTION_NAMES`**
   - Only required if the entry function is **not** named
     `render_<module_id>_tab`. If your entry function follows the convention,
     you can skip this step.

> **Tip:** If a module renders a blank page, this triad is the first thing
> to check.

---

## 3. Widget-key prefix policy

Streamlit raises a hard error on duplicate widget keys across the whole app.
Because every module is rendered in the same Streamlit session, **every
widget must use a module-unique key prefix**.

The convention is a short module-specific token followed by an underscore:

| Module                       | Prefix     |
| ---------------------------- | ---------- |
| `crystallography_band_lab`   | `cryl_`    |
| `climate_dynamics_lab`       | `clim_`    |
| `game_theory_lab`            | `gtl_`     |
| `wave_acoustics_lab`         | `wal_`     |
| `fractal_geometry_lab`       | `fgl_`     |

Any new module must pick a unique 3–5-character prefix and use it on **every**
`st.button`, `st.selectbox`, `st.text_input`, `st.plotly_chart`, `st_folium`,
and `st.dataframe` call in that module.

A common subtle case: `st.plotly_chart(fig)` *needs* a key. The 411 missing
keys we fixed in the Tier-0 sprint were silently producing duplicate-element
errors after the second module page load.

---

## 4. Optional dependency guards

Heavy / optional libraries (`folium`, `plotly`, `streamlit_folium`, `pydeck`)
must be imported defensively so a missing dep degrades the page instead of
crashing the whole app:

```python
try:
    import folium
    from streamlit_folium import st_folium
    HAS_FOLIUM = True
except ImportError:
    HAS_FOLIUM = False

# ... later ...
if HAS_FOLIUM:
    map_ = folium.Map(...)
    st_folium(map_, key="mymod_map")
else:
    st.warning("Install folium + streamlit-folium to enable the map view.")
```

The same pattern applies to `plotly` (`HAS_PLOTLY`) and `pydeck`.

---

## 5. External-data hygiene

All HTTP calls flow through `src/http_client.py`, which provides:

- Bounded retries (1 connect, 1 read, 0.3 s backoff).
- A 10-second default timeout (override only with a documented reason).
- A shared `User-Agent` header.

**Never** call `requests.get(...)` directly without `timeout=` and `try/except`;
the audit found these patterns produce hangs that brick the Streamlit thread.

API responses must be **shape-validated** before use. The `MEMORY.md` file at
the project root documents the canonical response shapes for SoilGrids,
Open Topo Data, Overpass, USGS, and the ensemble classifier — read it before
parsing a new endpoint.

---

## 6. Cross-site-scripting hygiene

When rendering external strings inside `st.markdown(..., unsafe_allow_html=True)`,
**always** pass through `html.escape()`:

```python
import html as html_module
st.markdown(
    f"<b>Source:</b> {html_module.escape(str(api_field))}",
    unsafe_allow_html=True,
)
```

22 modules were retrofitted in the Tier-0 sprint after the audit found
unescaped API responses being rendered into the DOM.

---

## 7. Tests

```bash
pytest tests/ -v
```

Smoke tests follow a **compute / assert split**: each `_compute_X()` returns
a dict for inspection and the thin `test_X()` wrapper makes assertions.
Do not return values from `def test_*` functions directly — pytest 8 raises
`PytestReturnNotNoneWarning` and will eventually fail the run.

Tests automatically redirect logs to `logs/test_runs/` via `app_logger.py`'s
`PYTEST_CURRENT_TEST` detection, so you don't need to clean up production
logs after a CI run.

---

## 8. Pull-request checklist

Before opening a PR:

- [ ] `python -m compileall -q app.py src tests` exits 0
- [ ] `pytest tests/ -v` passes
- [ ] New modules touch all three registration files (§ 2)
- [ ] New widgets carry a unique key prefix (§ 3)
- [ ] Optional deps are import-guarded (§ 4)
- [ ] HTTP calls use `src/http_client.py` (§ 5)
- [ ] User-rendered HTML is `html.escape()`-d (§ 6)
- [ ] `CHANGELOG.md` has an `### Added/Changed/Fixed` entry under
      `[Unreleased]`
- [ ] No secrets in the diff (`.env`, API keys, tokens)

---

## 9. Reporting bugs

For non-security bugs: open a GitHub issue with reproduction steps.

For **security** issues: see [`SECURITY.md`](./SECURITY.md) — please use
the private email channel rather than a public issue.
