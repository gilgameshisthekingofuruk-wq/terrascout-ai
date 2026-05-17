# Telegram Bot Bridge

**File**: `src/telegram_bot.py` (511 lines)

## Purpose

Exposes the entire Foundry stack (Zone Dossier, Auto Analyzer, Browser-Use,
Pipeline, Realtime Chat) via a Telegram chat. Each Telegram user gets an
**isolated session sandbox** matching the web UX.

## Architecture

```
Telegram cloud
   │  long-polling (allowed_updates=ALL_TYPES)
   ▼
Application (python-telegram-bot ≥ 21.0)
   │  CommandHandlers + free-text MessageHandler
   ▼
asyncio.to_thread(...)         (avoid blocking the event loop)
   │
   ▼
src.foundry_pipeline._stage_*  src.data_hub.get_hub_data
src.auto_analyzer.run_*        src.global_intel_chat
   │
   ▼
src.user_isolation.get_or_create_session_by_id(f"tg_{user_id}", ...)
   │
   ▼
output/users/tg_<user_id>/     (sandbox)
```

## Setup

```bash
pip install python-telegram-bot>=21.0

# 1. Create a bot via @BotFather on Telegram → get the token
export TELEGRAM_BOT_TOKEN=<token>

# 2. (Optional) restrict access by Telegram user id
export TELEGRAM_ALLOWED_USERS=12345678,87654321

# 3. Run as a separate process (not inside Streamlit)
python -m src.telegram_bot
```

The bot uses long polling — no public IP / webhook required.

## Commands

| Command | Description |
|---|---|
| `/start` | Register, create sandbox, show help |
| `/help` | Full command list |
| `/whoami` | Session info: SID, locked target |
| `/set <lat> <lon>` | Lock a target zone |
| `/dossier` | Generate Zone Dossier (compact text + JSON attachment) |
| `/auto` | Run Auto Analyzer (10 parallel tasks) |
| `/pipeline` | Full Foundry Pipeline → HTML + JSON attachments |
| `/osint <prompt>` | Browser-Use research (≤5 web searches) |
| `/chat <question>` | One-shot Q&A over real-time global feeds |
| `/history` | Recent events for the user |

Plus: any **free text without a leading `/`** is auto-routed to `/chat`,
so the user can just type "what's the latest news on Naples earthquake?"
and get an answer.

## Allowlist enforcement

`_allowed_user(user_id)`:
```python
raw = os.environ.get("TELEGRAM_ALLOWED_USERS", "").strip()
if not raw:
    return True                                     # no list → public
allowed = {int(x) for x in raw.split(",") if x.strip().isdigit()}
return user_id in allowed
```

Each command handler calls this **before** any work, so unauthorised users
get a `⛔ Not authorised.` reply (or silently nothing for free-text).

## Sandbox binding

```python
def _bot_session(tg_user_id: int):
    from src.user_isolation import get_or_create_session_by_id
    return get_or_create_session_by_id(f"tg_{tg_user_id}", label="telegram")
```

This rebinds the per-user sandbox to a stable id → revisits days later
still resolve to the same `output/users/tg_<user_id>/` directory with all
prior history.

## Target locking

`/set <lat> <lon>` writes the locked target to
`<sandbox>/_target.json`:
```json
{
  "lat": 41.9028,
  "lon": 12.4964,
  "set_at": "2026-04-30T14:30:12.000Z"
}
```

Subsequent commands (`/dossier`, `/auto`, `/pipeline`, `/osint`) read this
file via `_get_target()`. If absent, they reply `⚠ No target. Use /set first.`

## Output handling

### Telegram 4096-char limit

Long answers are chunked at 3500 chars and sent as multiple messages:
```python
for chunk in [answer[i:i+3500] for i in range(0, len(answer), 3500)]:
    await update.message.reply_text(chunk, parse_mode="Markdown")
```

### File attachments

`/dossier`, `/auto`, `/pipeline` save outputs to the sandbox via
`save_analysis(name, payload, sess=...)` then attach the JSON file with
`reply_document(document=fh, filename=...)`. `/pipeline` additionally builds
the standalone HTML report via `_build_html_report(payload)` and attaches
both HTML + JSON.

### Markdown formatting

All responses use `parse_mode="Markdown"` (Telegram MarkdownV1) — bold via
`*x*`, italic `_x_`, code `` `x` ``, links `[t](url)`. Inline images and
tables are not supported by Telegram.

## Async wrapping

Heavy work runs in a worker thread to keep the event loop responsive:

```python
hub = await asyncio.to_thread(get_hub_data, lat, lon)
res = await asyncio.to_thread(run_auto_analysis, lat, lon, tasks, 4, 120)
```

This is important because `data_hub.get_hub_data` makes 7+ HTTP calls and
can take 10-30 seconds.

## Logging

```python
logger.info("TerraScout Foundry Telegram bot online.")
logger.exception("dossier failed")  # full traceback on errors
```

Errors are caught at command-handler level → user gets a friendly
`❌ Error: <truncated msg>` reply, full traceback goes to stderr/logs.

## Smoke test

The bot is not part of `tests/test_smoke.py` because it requires a live
Telegram token. To smoke-test manually:

```bash
TELEGRAM_BOT_TOKEN=<token> python -m src.telegram_bot &
# In Telegram: /start → /set 41.9028 12.4964 → /dossier
```

Expected: bot replies, sandbox is created at
`output/users/tg_<your_id>/`, JSON file is attached.

## Security

- `TELEGRAM_ALLOWED_USERS` is the primary auth gate
- Token is read only from env — never hardcoded or logged
- Sandbox prevents one user from reading another's analyses
- Unauthorised users see `⛔ Not authorised.` and are silently dropped
  for free-text messages
- All file writes are scoped to the user's sandbox dir
- HTTP requests have explicit timeouts to avoid hanging the worker thread

## Known limitations

- No streaming responses (Telegram doesn't support partial messages well)
- No file uploads from user (LiDAR `.las` upload is web-only)
- No real-time push notifications (would require a separate scheduler)
- The 4096-char limit makes long pipeline reports a sequence of 5-15 messages
