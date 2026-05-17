# Browser-Use Integration — Autonomous OSINT

**Files**:
- `src/browser_use_agent.py` — autonomous web research
- `src/browser_use_chat.py` — click-on-map chat assistant

## Why two files?

| File | UX pattern |
|---|---|
| `browser_use_agent.py` | "Run an agent for this zone" — one-shot OSINT briefing |
| `browser_use_chat.py` | "Click the map, then chat" — conversational follow-up |

Both depend on the same underlying `browser-use` library
([github.com/browser-use/browser-use](https://github.com/browser-use/browser-use))
plus an LLM provider, with comprehensive fallback paths.

## LLM provider detection

Both modules probe in this order:
```
1. ANTHROPIC_API_KEY → claude-sonnet-4-5
2. OPENAI_API_KEY → gpt-4o
3. GOOGLE_API_KEY / GEMINI_API_KEY → gemini-2.0-flash-exp
4. http://localhost:11434/api/tags → first Ollama model
5. Rule-based summariser (always available)
```

For Tier 5 (no LLM at all) the agent still produces useful output by
calling the fallback OSINT pipeline:
- Wikipedia REST API (`/page/summary/<query>`)
- GDELT 2.0 doc API (`articles?query=...`)
- Overpass POI fetch (historic, tourism=museum, amenity=university)

## browser_use_agent.py

### Public API

```python
from src.browser_use_agent import (
    _has_browser_use,           # bool
    _llm_provider_available,    # → (provider, model) | (None, None)
    _run_browser_use_sync,      # blocking wrapper around the async agent
    _run_fallback_research,     # OSINT-only fallback
)

payload = {"lat": 41.9, "lon": 12.5, "summary": "...", "label": "rome"}
prompt = "Concise intelligence briefing on this zone. ≤5 web searches."

if _has_browser_use():
    provider, model = _llm_provider_available()
    if provider:
        result = _run_browser_use_sync(prompt, model, provider)
    else:
        result = _run_fallback_research(payload, prompt)
else:
    result = _run_fallback_research(payload, prompt)
```

### Result schema

```json
{
  "agent": "browser-use+anthropic" | "fallback-osint",
  "query": "...",
  "timestamp": "2026-04-30T14:30:12Z",
  "wiki": {"title": "Rome", "extract": "..."},
  "news": [{"title": "...", "url": "...", "domain": "...", "date": "..."}],
  "landmarks": [{"name": "...", "kind": "historic", "lat": ..., "lon": ...}],
  "result": "<agent text output, multi-paragraph>",
  "error": null
}
```

## browser_use_chat.py

### Backend dispatcher

```python
def _backend_status() -> dict:
    return {
        "browser_use": {"available": ..., "url": BROWSER_USE_ENDPOINT},
        "ollama":      {"available": ..., "host": ..., "models": [...]},
        "fallback":    True,    # always
    }
```

### Backends in order

| Backend | When | How |
|---|---|---|
| `browser-use` HTTP server | `BROWSER_USE_ENDPOINT` env set + `/health` returns 200 | `POST <url>/run` with `{task, context, max_steps:12}` |
| Ollama | `OLLAMA_HOST/api/tags` reachable | `POST /api/chat` with system+user messages, dossier inlined |
| Rule-based | always | Builds a readable text summary from cached APIs |

### Click-on-map flow

1. User clicks a folium map → `st_folium` returns `last_clicked` coords
2. `_build_dossier(lat, lon)` runs (cached 15 min):
   - `_reverse_geocode(lat, lon)` (Nominatim, zoom 14)
   - `_wikipedia_summary(lat, lon)` (geosearch radius 10km, top 5 articles)
   - `_gdelt_local_news(lat, lon, 50km)` (timespan 7d, geo-located)
   - Plus current weather + air quality from Open-Meteo
3. The dossier is shown in a Palantir card
4. User asks a question → backend chosen → answer streamed
5. Conversation persists in `st.session_state.bu_chat_history`
   (max 60 turns, then FIFO eviction)

### Cache TTLs (per-component)

| Function | TTL | Reason |
|---|---|---|
| `_reverse_geocode` | 900 s | Coords don't move — long cache OK |
| `_wikipedia_summary` | 600 s | Articles change slowly |
| `_gdelt_local_news` | 300 s | News must stay fresh |

## Telegram parity

`/osint <prompt>` from Telegram triggers `_stage_browser_use` (the same
function the Pipeline uses). Output is:
- Wiki summary (markdown)
- Top 5 news with link previews
- Or full agent output truncated to 3500 chars (Telegram's 4096 char limit)

## Setup

### Minimal (fallback only)

No keys needed — Wikipedia + GDELT + Overpass are public.

### With browser-use server

```bash
# Run the server separately
git clone https://github.com/browser-use/browser-use
cd browser-use && pip install -e .
python -m browser_use.server --port 9999

# Tell TerraScout
export BROWSER_USE_ENDPOINT=http://localhost:9999
```

### With Ollama vision-capable model

```bash
ollama pull llava:13b
export OLLAMA_HOST=http://localhost:11434
```

### With cloud LLM

```bash
export ANTHROPIC_API_KEY=sk-ant-...
# or
export OPENAI_API_KEY=sk-...
# or
export GEMINI_API_KEY=AIza...
```

## Security

- Free OSINT tier (Wikipedia/GDELT/Overpass) needs **zero credentials**
- LLM keys are scanned only if env vars are explicitly set
- `browser-use` runs in a headless Chrome — limit to whitelisted domains
  if running on a shared host
- All HTTP responses go through `requests.get(timeout=)` — no infinite hangs
