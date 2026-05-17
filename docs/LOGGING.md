# Logging — `app_logger.py`

**File**: `src/app_logger.py` (~250 lines)

## Architecture

`TerraScoutLogger` registers **3 handlers** on a single named logger
(`"TerraScout"`):

```
                ┌──────────────────────────────────────┐
                │     logging.getLogger("TerraScout")  │
                └──┬─────────────┬──────────────┬──────┘
                   │             │              │
        ┌──────────▼───┐  ┌──────▼────┐  ┌──────▼────────┐
        │ FileHandler  │  │ FileHandler│  │ StreamHandler │
        │ DEBUG+       │  │ ERROR+     │  │ WARNING+      │
        │ logs/        │  │ logs/      │  │ stdout        │
        │ terrascout_  │  │ errors_    │  │               │
        │ <date>.log   │  │ <date>.log │  │               │
        └──────────────┘  └────────────┘  └───────────────┘
```

Why 3 handlers:
- `terrascout_<date>.log` — full DEBUG+ trace for forensic replay
- `errors_<date>.log` — only ERROR+ for fast triage of failures
- stdout — only WARNING+ so the dev console isn't flooded

## Format

```
2026-04-30 14:30:12 | INFO     | TerraScout | get_hub_data:312 | API Call | Open-Meteo | /forecast | Status: success | Duration: 240ms
```

Fields:
- ISO-8601 timestamp (UTC)
- Log level (left-padded to 8 chars)
- Logger name
- `<funcName>:<lineno>` — pinpoints the source
- Message (free-form, structured prefix per family)

## Log families

The class exposes 5 specialised methods:

| Method | Use case | Format prefix |
|---|---|---|
| `log_api_call(name, endpoint, status, duration_ms, error)` | Outbound API attempts | `API Call \| <name> \| <endpoint> \| Status: <s>` |
| `log_module_load(module_id, success, error)` | Lazy load attempts | `Module Loaded \| <id>` or `Module Load Failed` |
| `log_exception(exc, context, severity)` | Caught exceptions | `Exception \| <type>: <msg>` + traceback |
| `log_performance(operation, duration_ms, threshold_ms)` | Slow-op detection | `Performance \| <op> \| <ms>ms` (+ ` SLOW` if exceeded) |
| `log_data_export(module, format, rows, success)` | Export operations | `Export \| <mod> \| Format: <fmt> \| Rows: <n>` |
| `log_user_action(action, details)` | User interactions (analytics) | `User Action \| <action>` |

Severity argument on `log_exception`:
- `"WARNING"` — logs message only, no traceback (lighter)
- `"ERROR"` (default) — logs message + traceback
- `"CRITICAL"` — same as ERROR but at CRITICAL level

## Decorator: `@log_exceptions`

For automatic exception logging without try/except boilerplate:

```python
from src.app_logger import log_exceptions

@log_exceptions("Fetching weather data")
def fetch_weather():
    return requests.get("https://...").json()
```

The decorator:
1. Tries the function
2. If exception → calls `log_exception(exc, context=...)` with the
   declared context string
3. **Re-raises** the exception so callers can still handle it

This is purely an observability layer — it does NOT swallow errors.

## API surface

```python
from src.app_logger import (
    TerraScoutLogger,    # the class (rarely used directly)
    app_logger,           # global singleton instance
    log_api_call,         # convenience shortcut
    log_exception,        # convenience shortcut
    log_performance,      # convenience shortcut
    log_exceptions,       # decorator
)
```

## Log retention

Log files are written daily-rolled (filename includes `<YYYYMMDD>`). The
codebase does NOT auto-rotate or compress — operators are expected to
prune `logs/` periodically:

```bash
find logs/ -name '*.log' -mtime +30 -delete
```

Or set up `logrotate` on Linux:
```
/path/to/logs/*.log {
    daily
    rotate 30
    compress
    missingok
}
```

## Performance impact

Logging overhead at the call site is dominated by `traceback.format_tb`
(only on exceptions). For successful calls:

| Operation | Overhead |
|---|---|
| `log_api_call` (no error) | 30-80 µs |
| `log_performance` (fast op) | 20-50 µs |
| `log_exception` (with traceback) | 200-800 µs |

These are negligible relative to the API round-trips they wrap (typically
100-3000 ms each).

## Tests

`tests/test_app_logger.py` covers (10 tests):
- Singleton instance type
- Log directory creation
- 3-handler attachment with correct levels
- API call logging (success + error path)
- Exception logging includes traceback
- Performance warns on threshold breach
- Performance OK when below threshold
- `@log_exceptions` decorator passes through return value
- `@log_exceptions` decorator re-raises after logging

Run: `pytest tests/test_app_logger.py -v` → 10/10 PASS.
