# Security Model

## Threat model

TerraScout AI is a **single-tenant local app** by default. The threat model
assumes:

- A trusted operator runs Streamlit on `localhost`
- API keys are scoped to that operator
- Per-user "sandboxing" means logical separation between browser tabs /
  Telegram users — **not** cross-tenant security

For multi-tenant production deployments, layer in:
- OAuth or token-based authentication at the reverse proxy level
- Network isolation (VPN, Cloudflare Access, Tailscale)
- Disk quotas per session (not currently enforced)
- Egress firewall rules (the app makes outbound calls to ~35 free APIs)

## Per-session sandboxing

`src/user_isolation.py` provides:

| Mechanism | What it blocks |
|---|---|
| `output/users/<sid>/` | One session can't read another's analyses by mistake |
| `DEFAULT_PERMISSIONS` bitfield | Disables admin modules (key_swap_manager) for non-admin |
| `TERRASCOUT_ADMIN_TOKEN` query param | Only the operator can elevate to admin |
| `save_analysis()` filename sanitisation | Path traversal via `..` is constrained — file resolves inside sandbox |

Limits:
- No disk quota — a malicious session could fill the disk
- No CPU quota — a malicious session could DoS the worker pool
- File reads via session paths are **not auth-checked downstream** —
  if a module accidentally reads from a fixed path, isolation is bypassed

## API key handling

`src/key_swap_manager.py` enforces:

- **Never logged**: only `masked` form (`sk-XXX…YYY`) appears in logs
- **Never displayed**: dashboard UI shows masked form only
- **Read-once**: keys are pulled from env at startup; no API endpoint exposes them
- **JSON config opt-in**: `output/api_keys.json` exists only if the operator creates it; `.gitignore`-d by default

To rotate a compromised key:
1. Remove it from the env
2. Add the replacement (or numbered variant: `OPENAI_API_KEY_2`)
3. Restart the app, or click `🔄 Reload key pool` in the dashboard

## XSS protection

All user-controlled strings rendered in HTML are escaped via Python's
`html.escape()`. This includes:
- Event titles from GDELT/news feeds
- Place names from reverse geocoding
- Tile descriptions from VLM output
- LLM chat responses

Search the codebase for `html.escape` (or `_esc`) — every `unsafe_allow_html`
markdown call passes user data through it.

## SQL injection

The codebase uses **no SQL databases**. All data is in flat files (JSON,
JSONL, GeoTIFF, GeoJSON). The only "queries" are:
- Overpass QL — composed via f-strings BUT only with float lat/lon and
  Python-controlled tag names. There's no user-input substitution into
  the query body.
- BigQuery (Google Open Buildings) — uses parameterised query API.

## Command injection

The codebase uses **no shell invocations** of user input. Subprocesses
are spawned with explicit argv lists:
- `tests/run_all.py` uses `subprocess.run([py, "-m", ...])` — list form, no shell

The only shell-format command in the repo is `start_pocket_gis.bat` —
it's the launcher, runs no user input.

## Disk cache deserialisation

`src/advanced_cache_system.py` persists API responses to disk. The
deserialisation step is gated by a path-traversal check:

```python
resolved_cache = cache_file.resolve()
resolved_dir = self.cache_dir.resolve()
if not str(resolved_cache).startswith(str(resolved_dir)):
    raise ValueError("Cache file path traversal detected")
```

Defence: only files inside `.cache/` are loaded. A symlink attack from
the cache dir would still be exploitable on systems with symlink support;
do not run this app as root.

For maximum defence-in-depth, switch the cache backend to JSON-only by
modifying `_fetch_and_cache` and `get` in that module — the API-response
shape is JSON-serialisable so this is a one-day refactor.

## Outbound HTTP

All `requests.get/post` calls have explicit `timeout=N` (typically 5-30s).
This prevents:
- Slow Loris-style server stalls
- Hung threads consuming worker pool
- Cache-storms when one source is down

If a source is down, the fetcher catches the exception and returns `{}`
(empty dict). Downstream code always treats results as potentially empty.

## CORS / CSRF

Streamlit runs as a single-page app on `localhost:8501`. The
`config.toml` has `enableXsrfProtection = false` — Streamlit's XSRF
protection causes false negatives on file uploads and reruns. This is
safe locally; if exposing to a network, add a reverse proxy with proper
CSRF middleware.

## Telegram bot

`src/telegram_bot.py` enforces:

- `TELEGRAM_BOT_TOKEN` mandatory (from env, never argv)
- `TELEGRAM_ALLOWED_USERS` allowlist (when set, blocks all others)
- `_allowed_user(user_id)` checked at the start of every command handler
- Free-text routing to `/chat` also goes through the same check
- All file writes scoped to `output/users/tg_<user_id>/`

The token MUST be kept secret — anyone with it can impersonate the bot.
Rotate via @BotFather if leaked.

## Secrets in code

Run a sanity check:

```bash
grep -rE 'sk-[a-zA-Z0-9]{20,}|AIza[a-zA-Z0-9]{30,}' src/
```

Should return zero results. The codebase contains no hardcoded keys.

## Dependency surface

`requirements.txt` pulls in ~50 transitive deps. Audit periodically:

```bash
pip-audit
# or
safety check
```

The current pinned versions are stable as of 2026-Q2. The `transformers==4.46.3`
pin is intentional — newer versions break Hugging Face download caching.

## Network egress

The app makes outbound HTTPS calls to:
- ~35 public APIs (see `docs/DATA_SOURCES.md`)
- Optional LLM providers (Anthropic, OpenAI, Google AI Studio)
- Optional Earth Engine + BigQuery
- Optional Ollama (`http://localhost:11434` — local only)

Block lists for restricted environments:
- Tile imagery: `server.arcgisonline.com`, `mt0.google.com`
- LLMs: `api.anthropic.com`, `api.openai.com`, `generativelanguage.googleapis.com`
- News: `api.gdeltproject.org`, `eonet.gsfc.nasa.gov`
- Geo: `overpass-api.de`, `nominatim.openstreetmap.org`, `api.opentopodata.org`
- Geology: `macrostrat.org`, `webservices.volcano.si.edu`, `rest.isric.org`
- Climate: `archive-api.open-meteo.com`, `power.larc.nasa.gov`
- Disasters: `gdacs.org`, `api.reliefweb.int`, `firms.modaps.eosdis.nasa.gov`

## Disclosure

Security issues should be reported privately to the maintainer (not via
public GitHub issues). Include:
- Affected version (commit hash)
- Reproduction steps
- Impact assessment
