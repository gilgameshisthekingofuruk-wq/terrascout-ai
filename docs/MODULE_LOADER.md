# Module Loader — Lazy Import Dispatcher

**File**: `src/module_loader.py` (744 lines)

## Purpose

Resolves a `module_id` (e.g. `"stage1_cv"`) to its render function
(`render_stage1_cv_tab`) on demand, avoiding the 15-20 s startup cost of
importing all 314 modules eagerly.

## Two lookup tables

### `CUSTOM_FUNCTION_NAMES`

Override map for non-standard function names (~200 entries):

```python
CUSTOM_FUNCTION_NAMES = {
    "open_buildings": "render_open_buildings_explorer_tab",
    "stage1_cv":      "render_stage1_cv_tab",
    "remote_explorer": "render_remote_explorer",   # no _tab suffix
    "geology":         "render_geology_tab",
    ...
}
```

When `CUSTOM_FUNCTION_NAMES[id]` is missing, the loader defaults to
`f"render_{id}_tab"`.

### `MODULE_IMPORT_MAP`

Maps `module_id` → import path (~314 entries):

```python
MODULE_IMPORT_MAP = {
    "stage1_cv":     "src.stage1_cv",
    "remote_explorer": "src.remote_explorer",
    "geology":       "src.geology",
    "open_buildings": "src.open_buildings_explorer",
    ...
}
```

The two tables together drive `load_module_render_function`:

```python
def load_module_render_function(module_id, render_function_name=None):
    fn_name = render_function_name or CUSTOM_FUNCTION_NAMES.get(
        module_id, f"render_{module_id}_tab",
    )
    cache_key = f"{module_id}:{fn_name}"
    if cache_key in _render_function_cache:
        return _render_function_cache[cache_key]

    module_path = MODULE_IMPORT_MAP.get(module_id)
    if not module_path:
        return None

    try:
        module = importlib.import_module(module_path)
        if not hasattr(module, fn_name):
            st.error(f"Function {fn_name} not found in {module_path}")
            return None
        fn = getattr(module, fn_name)
        _render_function_cache[cache_key] = fn
        return fn
    except ImportError as e:
        # Friendly hint for missing optional deps
        ...
```

## Cache

`_render_function_cache: Dict[str, Callable]` is a process-global dict.
Cache key format: `f"{module_id}:{render_function_name}"`. The colon
separator allows the same module to expose multiple render functions
(e.g. summary view + detail view).

Cleared on:
- `clear_module_cache()` — called by dev/debug tooling
- Streamlit reload (process restart)

## Import error UX

When `importlib.import_module(...)` raises `ImportError`, the loader
suggests the right `pip install` command based on the missing module:

```python
hint = ""
if "matplotlib" in msg:
    hint = " — pip install matplotlib"
elif "google.cloud" in msg:
    hint = " — pip install google-cloud-bigquery"
elif "lonboard" in msg:
    hint = " — pip install lonboard"
elif "laspy" in msg:
    hint = " — pip install 'laspy[lazrs]'"
elif "earthengine" in msg:
    hint = " — pip install earthengine-api"
elif "geemap" in msg:
    hint = " — pip install geemap"
elif "yfinance" in msg:
    hint = " — pip install yfinance"
elif "browser_use" in msg:
    hint = " — pip install browser-use"
st.error(f"⚠️ Failed to import {module_path}: {e}{hint}")
```

## Generic exception UX

For non-Import errors, the loader shows the message inline and offers a
collapsed `Traceback` expander so the user can copy-paste:

```python
except Exception as e:
    st.error(f"⚠️ Error loading {module_id}: {e}")
    import traceback
    with st.expander("Traceback", expanded=False):
        st.code(traceback.format_exc())
    return None
```

## Preload core modules

Three modules are eagerly imported at startup (`preload_core_modules()`):
- `analyzer` — provides `GeoAnalyzer` to inline `_render_map_analysis`
- `ui` — provides shared widgets (sidebar, header)
- `project_manager` — provides save/load

These are <1s combined and saved from per-click latency on the inline
pages.

## API

```python
from src.module_loader import (
    load_module_render_function,    # main resolver
    lazy_render,                     # one-shot helper
    preload_core_modules,
    clear_module_cache,
    get_loaded_modules_count,
    MODULE_IMPORT_MAP,
    CUSTOM_FUNCTION_NAMES,
)

# Main usage from app.py:
fn = load_module_render_function("stage1_cv")
if fn:
    fn()
```

`lazy_render(module_id)` is a convenience wrapper:
```python
def lazy_render(module_id, render_function_name=None):
    fn = load_module_render_function(module_id, render_function_name)
    if fn:
        try:
            fn()
        except Exception as e:
            st.error(f"⚠️ Error rendering {module_id}: {e}")
            import traceback
            st.code(traceback.format_exc())
```

## Adding a new module

1. Create `src/my_feature.py` with `render_my_feature_tab()`
2. Add to `MODULE_IMPORT_MAP`:
   ```python
   "my_feature": "src.my_feature",
   ```
3. (Optional) override the function name:
   ```python
   "my_feature": "my_custom_render",   # in CUSTOM_FUNCTION_NAMES
   ```
4. Register the module card in `app.py:MODULE_REGISTRY`:
   ```python
   {"id": "my_feature", "icon": "🎯", "name": "My Feature",
    "desc": "...", "render": "_lazy_load"},
   ```
5. Run `python -m tests.test_smoke` — `module_loader_resolves` should still PASS

## Tests

`tests/test_module_loader.py` covers:

- IMPORT_MAP size sanity (200 < n < 500)
- CUSTOM_FUNCTION_NAMES size sanity (100 < n < 400)
- Cache starts empty
- Unknown module returns None
- Known module resolves to callable with correct `__name__`
- Cache hit identity (`fn1 is fn2`)
- `clear_module_cache()` empties the cache
- `get_loaded_modules_count()` reflects cache size
- All IMPORT_MAP entries import without exception (the big one)
- Explicit `render_function_name` override works
- Cache key format `{id}:{fn_name}`

Run: `pytest tests/test_module_loader.py -v` → 11/11 PASS.

## Known limitations

- `load_module_render_function` is **not** thread-safe for cache writes.
  Streamlit serialises script execution per-session, so this is fine in
  practice — but a multi-threaded caller would race on the cache write.
  Adding a `threading.Lock` around `_render_function_cache[...]` is a
  one-line fix if needed.
- Reloading after a code change requires `clear_module_cache()` + a
  Streamlit rerun. The `--server.runOnSave` flag automates this in dev.
- Circular imports between modules are NOT handled — the second import
  raises and the loader returns None. Refactor the offending module
  to break the cycle.
