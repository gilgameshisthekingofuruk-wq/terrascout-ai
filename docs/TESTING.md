# Testing

## Run the harness

```bash
python -m tests.test_smoke
```

Or with pytest (more verbose):
```bash
pytest tests/test_smoke.py -v
```

## What gets tested

The harness in `tests/test_smoke.py` runs 11 independent checks:

| # | Test | What it verifies |
|---|---|---|
| 1 | `syntax_clean` | Every `src/**/*.py` parses with `ast.parse` |
| 2 | `all_modules_import` | Every src module imports without exception |
| 3 | `module_loader_resolves` | Every `MODULE_IMPORT_MAP` id has its declared render fn |
| 4 | `app_module_registry_consistent` | `app.py` MODULE_REGISTRY references match `module_loader` |
| 5 | `optional_deps_status` | Probes 28 optional dependencies, reports presence |
| 6 | `stage1_cv_pipeline` | Synthetic image → expected score/label/lines/circles |
| 7 | `user_isolation_sandbox` | Creates session, saves analysis, logs event, verifies disk layout |
| 8 | `key_swap_manager_pool` | Acquire/cooldown/recover round-trip |
| 9 | `overpass_client_no_throw` | Function is callable (no network call) |
| 10 | `module_loader_lazy_load_round_trip` | `load_module_render_function('stage1_cv')` resolves |
| 11 | `styles_css_present` | CSS file exists, has Palantir overlay + JetBrains + `.pal-frame` |

Total runtime: ~3 seconds (most time is 314-module import).

## Expected output

```
======================================================================
TerraScout AI — Smoke Test Harness
======================================================================

[PASS] syntax_clean
   fails = []

[PASS] all_modules_import
   total = 384
   fails = []

[PASS] module_loader_resolves
   total = 314
   missing = []

[PASS] app_module_registry_consistent
   total_modules = 313
   issues = []
   duplicates = []

[PASS] optional_deps_status
   matplotlib = ok
   google.cloud.bigquery = ok
   geemap = ok
   ...

[PASS] stage1_cv_pipeline
   tile_id = synth
   lines = 8
   circles = 4
   right_angles = 16
   score = 77.0
   label = STRONG_MANMADE
   backend = opencv
   error = None

[PASS] user_isolation_sandbox
   sid = test_smo
   user_dir_exists = True
   history_path_exists = True
   saved_file_exists = True
   history_entries = 2
   permission_zone_dossier = True

[PASS] key_swap_manager_pool
   acquire_ok = True
   masked = sk-fak…7890
   cooled_after_failure = True
   recovered_after_success = True

[PASS] overpass_client_no_throw
   callable = True

[PASS] module_loader_lazy_load_round_trip
   resolved = True
   name = render_stage1_cv_tab

[PASS] styles_css_present
   size_kb = 94.4
   lines = 3040
   has_palantir_overlay = True
   has_jetbrains_mono = True
   has_pal_frame = True

======================================================================
SUMMARY
======================================================================
  [PASS] syntax_clean
  [PASS] all_modules_import
  [PASS] module_loader_resolves
  [PASS] app_module_registry_consistent
  [PASS] optional_deps_status
  [PASS] stage1_cv_pipeline
  [PASS] user_isolation_sandbox
  [PASS] key_swap_manager_pool
  [PASS] overpass_client_no_throw
  [PASS] module_loader_lazy_load_round_trip
  [PASS] styles_css_present

All 11 tests OK.
```

## Adding a new test

1. Open `tests/test_smoke.py`
2. Define a function `def test_my_thing() -> dict:` that returns a dict.
   The dict should contain at least one of:
   - `error: str` — marks FAIL
   - `fails: list` (non-empty) — marks FAIL
   - `missing: list` (non-empty) — marks FAIL
   - `issues: list` (non-empty) — marks FAIL
   - `skipped: str` — marks SKIP
   Otherwise it marks PASS.
3. Add a tuple `("my_thing", test_my_thing)` to the `tests` list in `main()`
4. Run `python -m tests.test_smoke` to verify

## Network policy

The harness avoids real HTTP calls by design — it runs in CI without
internet. The `overpass_client_no_throw` test only verifies the function is
callable, not that the server responds.

To add a live integration test, gate it behind an env var:
```python
if os.environ.get("TERRASCOUT_LIVE_TEST") != "1":
    return {"skipped": "set TERRASCOUT_LIVE_TEST=1 to enable"}
```

## CI integration

GitHub Actions example (`.github/workflows/test.yml`):
```yaml
on: [push, pull_request]
jobs:
  smoke:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.13'
      - run: pip install -r requirements.txt
      - run: python -m tests.test_smoke
```

The harness exits with code 1 if any test FAILs, code 0 otherwise.

## Manual integration tests

Some flows are too heavy for CI but should be manually verified after
significant changes:

### 1. Streamlit app boots

```bash
streamlit run app.py --server.port 8501 &
sleep 12
curl -s -o /dev/null -w "HTTP %{http_code}\n" http://localhost:8501
# Expected: HTTP 200
```

### 2. Stage-1 CV with real satellite tile

1. Open http://localhost:8501
2. Navigate to "📐 Stage-1 CV Pre-Processor"
3. Upload `output/satellite_image.tif` (or any aerial PNG)
4. Click "RUN STAGE-1 ANALYSIS"
5. Verify all 4 filter tabs render and anomaly score is reasonable

### 3. Foundry Pipeline end-to-end

1. Open "⛛ Foundry Pipeline"
2. Set lat/lon to 41.9028, 12.4964 (Rome)
3. Enable all 4 stages
4. Click "RUN PIPELINE"
5. Wait 60-180s
6. Click "Download HTML report" → opens standalone Palantir-style HTML

### 4. Telegram bot live (requires token)

```bash
TELEGRAM_BOT_TOKEN=<token> python -m src.telegram_bot &
# In Telegram:
/start
/set 41.9028 12.4964
/dossier
# Expected: text reply + JSON attachment
```

## Coverage gaps (intentional)

The harness does NOT test:
- Network IO (Overpass / Open-Meteo / GDELT) — too slow + flaky
- LLM-backed paths (Anthropic / OpenAI / Gemini / Ollama) — require keys
- Heavy imagery (SAM2 segmentation) — requires GPU + slow downloads
- Streamlit UI rendering — requires headless browser

These are covered by manual integration tests above.
