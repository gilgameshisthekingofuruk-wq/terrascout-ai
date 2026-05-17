# Troubleshooting

## Streamlit won't start

### Error: `No module named 'streamlit'`

Streamlit isn't installed for the current Python:
```bash
pip install streamlit
# Or for a specific Python:
"C:/Users/.../Python313/python.exe" -m pip install streamlit
```

### Error: `Port 8501 already in use`

Another process is bound to 8501. Either:
```bash
# Kill it (Windows)
netstat -ano | findstr 8501
taskkill /PID <pid> /F

# Or use another port
streamlit run app.py --server.port 8502
```

### Error: `PROJ_LIB not set`

Causes rasterio crashes. Fix:
```bash
export PROJ_LIB="$(python -c 'import pyproj, os; print(os.path.join(os.path.dirname(pyproj.__file__), "proj_dir", "share", "proj"))')"
streamlit run app.py
```

The `start_pocket_gis.bat` launcher does this automatically.

## Module import fails

### `Failed to import src.X: No module named 'Y'`

Y is an optional dependency. Install for the right Python:
```bash
"$(where streamlit | head -1 | sed 's|Scripts.*|python.exe|')" -m pip install Y
```

Common offenders:

| Error | Fix |
|---|---|
| `No module named 'matplotlib'` | `pip install matplotlib` |
| `No module named 'cv2'` | `pip install opencv-python-headless` |
| `No module named 'google.cloud.bigquery'` | `pip install google-cloud-bigquery` |
| `No module named 'lonboard'` | `pip install lonboard` |
| `No module named 'laspy'` | `pip install 'laspy[lazrs]'` |
| `No module named 'ee'` | `pip install earthengine-api` |
| `No module named 'geemap'` | `pip install geemap` |
| `No module named 'yfinance'` | `pip install yfinance` |
| `No module named 'browser_use'` | `pip install browser-use` |
| `No module named 'samgeo'` | `pip install segment-geospatial` |

The Streamlit error message now includes a `pip install` hint.

## Multi-Python confusion

Symptom: you `pip install X` but Streamlit says `No module named X`.

Cause: `pip` uses a different Python than Streamlit:
```bash
where python      # → C:\Python314\python.exe
where streamlit   # → C:\Users\...\Python313\Scripts\streamlit.cmd
```

Fix: install for the Python Streamlit uses:
```bash
"C:/Users/Utente/AppData/Local/Programs/Python/Python313/python.exe" -m pip install X
```

## Remote Explorer crashes

### `"['cluster'] not found in axis"`

Already fixed in `src/remote_structures_db.py` and
`src/datasources/ai_structure_detector.py` by adding `errors='ignore'`
to the `.drop(columns=...)` call. If you're on an older checkout, pull
the latest. Quick local fix:

```python
dedup_gdf = dedup_gdf.drop(columns=['cluster', 'priority'], errors='ignore')
```

### `BigQuery client not installed. Falling back to tile-based access`

Install BigQuery for the Multi-Source path:
```bash
pip install google-cloud-bigquery
gcloud auth application-default login   # if you have GCP access
```

Or live with the OSM fallback (still works).

## API rate limits

### `429 Too Many Requests` from Overpass

`overpass_client.py` already has 5-server failover with exponential
backoff. If you still hit 429:
1. Wait 60-120 s
2. Reduce the radius parameter in the failing module
3. Check if you have multiple TerraScout instances running

### `403 Forbidden` from NASA APIs

NASA's `DEMO_KEY` is rate-limited to 30/hour. Get a free key:
1. https://api.nasa.gov/
2. `export NASA_API_KEY=<your_key>`
3. Restart Streamlit

## SAM/LangSAM issues

### `OOM` during segmentation

Symptom: `CUDA out of memory` or unexpected hangs.
Causes:
- GPU has <6 GB VRAM and you're using `sam2-hiera-large`
- Tile area is too large

Fixes:
- `analyzer.py` auto-falls back to CPU if `_check_gpu()` reports
  free VRAM < 1.5 GB.
- Manually downgrade to `mobile_sam` (uses `sam2-hiera-tiny`).
- Reduce tile_size in the splitter (default 1000 → 500).
- Use `analyze_batched(batch_size=10)` instead of `analyze()` for
  large areas.

### `samgeo download failed (...) — falling back to mosaic`

The samgeo tile downloader is flaky. The fallback uses pure-PIL XYZ
mosaic — works fine but limited to 12 Mpx output. To use samgeo
properly, ensure `pip install segment-geospatial>=0.12.0`.

## Telegram bot issues

### Bot doesn't respond

- Check `TELEGRAM_BOT_TOKEN` is set: `echo %TELEGRAM_BOT_TOKEN%`
- Check the bot is alive: `curl https://api.telegram.org/bot<TOKEN>/getMe`
- Check `TELEGRAM_ALLOWED_USERS` doesn't exclude your user id
- Look at stderr logs from `python -m src.telegram_bot`

### `python-telegram-bot not installed`

```bash
pip install python-telegram-bot>=21.0
```

### Bot sends only `_target.json` and stops

Symptom: `/dossier` errors silently.
Cause: heavy work blocks the asyncio loop.
Fix: ensure all heavy calls go through `await asyncio.to_thread(...)`
in `telegram_bot.py`. The current code does this — if you customise,
follow the same pattern.

## Performance is slow

### Cold dossier > 30 s

Expected when all 7 mega-fetchers run in parallel against external APIs.
To reduce:
- Pre-warm via `cache.warm_cache(...)` at boot
- Increase `@st.cache_data(ttl=...)` on slow fetchers (default 1800 s)
- Use a closer Overpass mirror (already failover-handled)

### Tile Segmenter slow

Per-tile VLM round-trip is the bottleneck. Speed levers:
- Switch to `gemini-2.0-flash` (fastest cloud)
- Use Ollama with a small vision model (`moondream`, `minicpm-v`)
- Reduce grid size (3×3 = 9 tiles, 2×2 = 4 tiles)
- Pre-filter via Stage-1 CV (only send anomalous tiles to VLM)

## Tests fail

### `test_user_isolation` failures with `FileNotFoundError`

Cause: stale `_REGISTRY` pointing to deleted dirs.
Fix: already shipped — `get_or_create_session_by_id` re-creates dirs
on cache hit. If you see this, pull the latest.

### `test_module_caching` flaky

Cause: timing precision (sub-microsecond).
Fix: already shipped — uses `time.perf_counter_ns` + best-of-3 +
threshold gate. If still flaky on your hardware, increase the gate
from `5_000` ns to `50_000` ns.

### Tests pass locally but fail in CI

Common causes:
- Missing optional dep on CI image — add to `requirements.txt`
- Path separators (Windows `\` vs Unix `/`) — use `pathlib.Path`
- Locale-sensitive datetime — use `datetime.now(timezone.utc)`

## Browser-Use Agent issues

### `browser_use` not installed → falls to OSINT pipeline

Expected. The fallback pipeline works without keys. If you want full
agent capabilities:
```bash
pip install browser-use
pip install langchain-anthropic   # or similar
export ANTHROPIC_API_KEY=sk-ant-...
```

### Agent hangs / times out

Browser-use spawns a headless Chrome. On low-RAM systems this can hang.
Fixes:
- Reduce `max_steps` (default 12) in `_call_browser_use`
- Use Ollama backend instead (single LLM call, no browser)
- Set `BROWSER_USE_ENDPOINT` to a remote browser-use server

## Logs are huge

```bash
find logs/ -name '*.log' -mtime +30 -delete
```

Or set up `logrotate`. See `docs/LOGGING.md` for retention strategy.

## Where to look first

1. **stderr / Streamlit console** — the most useful trace
2. `logs/errors_<date>.log` — all ERROR+ messages with full traceback
3. `logs/terrascout_<date>.log` — full DEBUG+ for forensics
4. `python -m tests.run_all` — verifies the codebase invariants
5. Module Catalog → `Session Sandbox` page — view per-session history

## Still stuck

- Run the full test suite: `python -m tests.run_all`
- Check `docs/PROMPT_TXT_MAPPING.md` to confirm the feature is implemented
- File a bug with: Python version, OS, exact error message, steps to
  reproduce
