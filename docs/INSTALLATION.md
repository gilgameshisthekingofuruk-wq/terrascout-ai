# Installation

## Requirements

- **Python 3.10–3.13** (3.13 recommended; 3.14 has `pyproj` issues)
- **Windows / macOS / Linux** — works on all three
- **8 GB RAM** minimum (16 GB recommended for Tile Segmenter + SAM)
- **GPU optional** — SAM2-large needs ≥6 GB VRAM, otherwise auto-falls
  back to CPU `sam2-hiera-tiny`

## Quick install

```bash
pip install -r requirements.txt
```

This installs all required dependencies. Optional ones (Telegram bot,
browser-use, LLM SDKs) are commented out — install only if needed.

## Windows launcher

The repo ships with `start_pocket_gis.bat`:
```bat
@echo off
python --version >nul 2>&1 || (echo Python not found && pause && exit /b)
if not exist "installed.flag" (
    pip install -r requirements.txt
    echo done > installed.flag
)
for /f "delims=" %%i in ('python -c "import pyproj, os; print(os.path.join(os.path.dirname(pyproj.__file__), 'proj_dir', 'share', 'proj'))"') do set PROJ_LIB=%%i
streamlit run app.py --server.port 8501 --browser.serverAddress localhost
```

Double-click → opens http://localhost:8501.

## Manual launch

```bash
# Set PROJ_LIB to avoid version mismatches with rasterio
export PROJ_LIB="$(python -c 'import pyproj, os; print(os.path.join(os.path.dirname(pyproj.__file__), "proj_dir", "share", "proj"))')"
streamlit run app.py --server.port 8501
```

## Multi-Python gotcha

Some Windows machines have *two* Python interpreters (e.g. 3.13 from
`python.org` + 3.14 from `Microsoft Store`). Streamlit picks one based on
PATH order:

```bash
where python       # might say C:\Python314\python.exe
where streamlit    # might say C:\Users\...\Python313\Scripts\streamlit.cmd
```

If they disagree, install deps explicitly into Streamlit's interpreter:
```bash
"C:/Users/Utente/AppData/Local/Programs/Python/Python313/python.exe" -m pip install matplotlib opencv-python-headless ...
```

## Optional dependencies

### LLM providers (Tile Segmenter, Browser-Use)

```bash
# Pick at least one
pip install anthropic              # Claude
pip install openai                 # GPT
pip install google-generativeai    # Gemini
# Plus environment variable
export ANTHROPIC_API_KEY=sk-ant-...
```

### Local Ollama (no cloud cost)

```bash
# Install Ollama from https://ollama.com
ollama pull llava:13b              # vision-capable
# Or for text-only chat:
ollama pull llama3.2
```

The Tile Segmenter auto-detects local Ollama via
`http://localhost:11434/api/tags` and lists vision models in the dropdown.

### Browser-Use OSINT agent

```bash
pip install browser-use
pip install langchain-anthropic    # or langchain-openai / -google-genai / -ollama
```

Without `browser-use`, the agent falls back to Wikipedia + GDELT + Overpass.
The fallback path is fully functional and key-free.

### Telegram bot

```bash
pip install python-telegram-bot>=21.0

# Get a token from @BotFather
export TELEGRAM_BOT_TOKEN=<token>
export TELEGRAM_ALLOWED_USERS=12345678  # optional allowlist

python -m src.telegram_bot
```

### Google services (advanced satellite)

```bash
pip install google-cloud-bigquery   # already in requirements.txt
pip install earthengine-api         # already in requirements.txt
pip install geemap                  # already in requirements.txt

# Authenticate (interactive)
earthengine authenticate
```

The `Open Buildings AI`, `AlphaEarth`, and parts of `Remote Explorer`
require BigQuery + Earth Engine. Without auth they fall back to OSM.

## Environment variables (full list)

```bash
# LLM providers (any one enables Foundry pipeline + chat)
ANTHROPIC_API_KEY
OPENAI_API_KEY
GOOGLE_API_KEY  /  GEMINI_API_KEY
DEEPSEEK_API_KEY  GROQ_API_KEY  MISTRAL_API_KEY
COHERE_API_KEY  OPENROUTER_API_KEY
HF_TOKEN  /  HUGGINGFACE_API_KEY

# Numbered variants for key swap
ANTHROPIC_API_KEY_2, _3, _4 ...
OPENAI_API_KEY_2, _3 ...
# etc.

# NASA (optional, raises rate limit from DEMO_KEY 30/h to 1000/h)
NASA_API_KEY

# Local services
OLLAMA_HOST                # default http://localhost:11434
BROWSER_USE_ENDPOINT       # if running browser-use as a separate server

# Telegram
TELEGRAM_BOT_TOKEN
TELEGRAM_ALLOWED_USERS=12345678,87654321

# Admin override for sandbox
TERRASCOUT_ADMIN_TOKEN

# Optional PROJ override
PROJ_LIB                   # auto-set by start_pocket_gis.bat
```

## Verify installation

```bash
python -m tests.test_smoke
```

Expected output:
```
[PASS] syntax_clean
[PASS] all_modules_import       (~314 modules import OK)
[PASS] module_loader_resolves
[PASS] app_module_registry_consistent
[PASS] optional_deps_status
[PASS] stage1_cv_pipeline       (synthetic image → STRONG_MANMADE)
[PASS] user_isolation_sandbox
[PASS] key_swap_manager_pool
[PASS] overpass_client_no_throw
[PASS] module_loader_lazy_load_round_trip
[PASS] styles_css_present       (3040 lines, JetBrains+pal-frame OK)

All 11 tests OK.
```

## Common issues

### `No module named 'matplotlib'`

Install it for the **same Python** Streamlit uses:
```bash
"$(where streamlit | head -1 | sed 's/Scripts.*/python.exe/')" -m pip install matplotlib
```

### `PROJ_LIB` warnings or rasterio crashes

The Windows launcher fixes this automatically. Manually:
```bash
export PROJ_LIB="$(python -c 'import pyproj, os; print(os.path.join(os.path.dirname(pyproj.__file__), "proj_dir", "share", "proj"))')"
```

### Port 8501 already in use

```bash
streamlit run app.py --server.port 8502
```

### Streamlit upload size

`.streamlit/config.toml` has `maxUploadSize = 200` (MB). Raise it if you
need bigger LiDAR uploads.

### `'cluster' not found in axis`

Was a bug in `remote_structures_db.py` and `ai_structure_detector.py` —
fixed by adding `errors='ignore'` to the `.drop(columns=...)` call.
If you see it on an older checkout, pull the latest.

## Disk usage

| Directory | Typical size |
|---|---|
| Python deps (site-packages) | 3-5 GB (PyTorch + SAM models) |
| `output/` | grows with usage (LiDAR + tiles can be large) |
| `output/users/<sid>/` | per-session, typically <50 MB |
| `.cache/` | API response cache (auto-pruned) |
| `logs/` | structured logs, ~10 MB/day under heavy use |
