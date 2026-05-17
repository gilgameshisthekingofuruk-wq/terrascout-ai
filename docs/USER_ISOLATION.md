# User Isolation — Per-Session Sandbox

**File**: `src/user_isolation.py` (467 lines)
**Page**: Module Catalog → "Session Sandbox" (`render_session_dashboard`)

## Purpose

Implements the *compartimento stagno* (watertight compartment) requirement of
the GeoAI-Explorer spec: every browser tab / Telegram chat / API caller gets
an isolated workspace so files, history, and analyses cannot leak across
sessions.

This is **lightweight per-tab isolation**, not authentication. Use it as a
foundation; pair with proper auth (OAuth, JWT) in production.

## Session lifecycle

1. First request — `session()` is called from any module.
2. Streamlit's `st.session_state.ts_session_id` is checked.
3. If absent, `_new_session()` creates a fresh `UserSession`:
   - `sid = uuid.uuid4().hex` (32-char random hex)
   - working dir `output/users/<sid>/`
   - sub-dirs: `analyses/`, `tiles/`, `lidar/`, `exports/`, `logs/`
   - `history.jsonl` (append-only event log)
   - `_meta.json` with timestamp + permissions
4. The session is registered in `_REGISTRY[sid]` (thread-safe via `_LOCK`)
5. `st.session_state.ts_session_id = sid` is set so subsequent requests
   from the same tab reuse the same sandbox.

## Permissions

`DEFAULT_PERMISSIONS` is a bitfield-style dict:

```python
{
    "zone_dossier": True,
    "auto_analyzer": True,
    "browser_use_agent": True,
    "global_intel_chat": True,
    "tile_segmenter": True,
    "foundry_pipeline": True,
    "key_swap_manager": False,   # admin-only by default
    "data_export": True,
}
```

Admins (set via `TERRASCOUT_ADMIN_TOKEN` env + `?admin_token=...` query param)
bypass all checks via `sess.is_admin = True`.

Modules check before rendering:
```python
sess = session()
if not sess.can("key_swap_manager"):
    st.error("Module not authorised for this session.")
    return
```

## Telegram integration

`get_or_create_session_by_id("tg_<user_id>", label="telegram")` rebinds the
sandbox to a stable Telegram user id, so reopening the bot 7 days later
still resolves to the same `output/users/tg_<id>/` directory with prior
history.

## Public API

```python
from src.user_isolation import (
    session,                       # Streamlit-aware
    get_or_create_session_by_id,   # headless (Telegram, API)
    save_analysis,                 # write JSON to analyses/
    list_analyses,                 # list saved files
    log_event,                     # append to history.jsonl
    read_history,                  # read tail of history
    session_paths,                 # dict of all sandbox paths
    render_session_dashboard,      # Streamlit UI page
)

sess = session()
save_analysis("dossier_rome", {"score": 78.5, ...}, sess=sess)
log_event("dossier_generated", {"lat": 41.9, "lon": 12.5}, sess=sess)
events = read_history(sess, limit=50)
```

## Sandbox layout

```
output/users/<sid>/
├── _meta.json                    # session metadata
├── _target.json                  # (Telegram only) locked coords
├── analyses/                     # saved JSON dossiers + HTML reports
│   └── 20260430T143012Z_smoke_test.json
├── tiles/                        # downloaded satellite tiles
├── lidar/                        # uploaded LAS/LAZ
├── exports/                      # CSV, GeoJSON
├── logs/                         # per-session run logs
└── history.jsonl                 # append-only event log
```

## history.jsonl format

One JSON event per line. Schema:

```json
{
  "ts": "2026-04-30T14:30:12.514Z",
  "event": "dossier_generated",
  "payload": {"lat": 41.9, "lon": 12.5}
}
```

Read tail with `read_history(sess, limit=N)` → returns the last N parsed
events as a list. Malformed lines are silently skipped.

## Streamlit dashboard

`render_session_dashboard()` displays:
- 4 metric tiles: Session ID (short), Role, Created, Saved Analyses count
- Permission grid (✓/✕ for each module)
- Sandbox paths
- Recent history (50 most recent events, descending)
- Saved analyses with one-click JSON download

All Palantir-style with mono typography and `pal-frame` HUD brackets.

## Smoke test

`tests/test_smoke.py::test_user_isolation_sandbox`:
1. Creates a test session via `get_or_create_session_by_id`
2. Saves an analysis JSON
3. Logs an event
4. Verifies all paths exist and history contains both
   `analysis_saved` + `smoke_event` entries.

Currently 2 events (analysis_saved is auto-logged by `save_analysis`,
plus the explicit smoke_event).

## Edge cases handled

- Headless usage (Telegram bot has no `st.session_state`):
  caller passes external state dict or omits → headless creation.
- Concurrent tab creation: `_LOCK` is a `threading.RLock` so simultaneous
  `session()` calls from two tabs can never produce duplicate sids.
- Sandbox dir already exists: `mkdir(parents=True, exist_ok=True)` prevents
  errors on re-init.
- Corrupted history line: skipped silently (best-effort log replay).
