# Key Swap Manager — API Resilience Layer

**File**: `src/key_swap_manager.py` (416 lines)
**Page**: Module Catalog → "Key Swap Manager" (admin-only by default)

## Purpose

Smart per-provider API key pool with cooldown queue + automatic rotation.
When one key hits a rate limit, the manager parks it in cooldown and
transparently switches to the next healthy key — guaranteeing
uninterrupted analysis for large batches.

## Core types

`KeyState` (dataclass):
```python
key: str                    # raw key (never displayed)
provider: str               # "openai", "anthropic", "gemini", ...
healthy: bool = True
cooldown_until: float = 0.0
last_used: float = 0.0
success_count: int = 0
failure_count: int = 0
consecutive_failures: int = 0
last_error: str = ""
masked: str                 # auto: "sk-XXX…YYY" for safe display
```

The `_mask` helper produces `XX…YY` for short keys, `XXXXXX…YYYY` for long
keys, ensuring no full key is ever rendered to UI or logs.

## Provider scan

`KeySwapManager._load_keys()` reads keys from two sources:

### 1. Environment variables (numbered variants)

```
OPENAI_API_KEY        OPENAI_API_KEY_2      OPENAI_API_KEY_3 ...
ANTHROPIC_API_KEY     ANTHROPIC_API_KEY_2   ...
GOOGLE_API_KEY        GEMINI_API_KEY        GEMINI_API_KEY_2 ...
DEEPSEEK_API_KEY      DEEPSEEK_API_KEY_2    ...
GROQ_API_KEY          MISTRAL_API_KEY
COHERE_API_KEY        OPENROUTER_API_KEY
HF_TOKEN              HUGGINGFACE_API_KEY
NASA_API_KEY
```

The numbered variants `_2`, `_3`, ... are scanned until the first miss.

### 2. JSON config file

`output/api_keys.json`:
```json
{
  "openai": ["sk-key-1", "sk-key-2"],
  "gemini": ["AIza-key-1"]
}
```

## Cooldown durations

`COOLDOWN_KIND` (seconds):

| Failure kind | Cooldown |
|---|---|
| `rate_limit` | 60 |
| `timeout` | 30 |
| `network` | 15 |
| `other` | 30 |
| `quota` | 3600 (1h) |
| `auth` | 86400 (24h) |

Exponential backoff: `mult = min(8, 2^(consecutive_failures - 1))`. So a key
failing twice in a row with `rate_limit` cools down 60×2 = 120s, three times
240s, ... capped at 60×8 = 480s.

After `MAX_CONSECUTIVE = 3` consecutive failures, `healthy = False` and the
key is excluded from acquisition until a manual reload.

## Acquisition policy

```python
def acquire(provider: str) -> Optional[str]:
    pool = self._pools[provider]
    n = len(pool)
    for _ in range(n):
        ks = pool[0]
        pool.rotate(-1)                    # round-robin
        if ks.cooldown_until <= now and ks.healthy:
            return ks.key
    # All cooling — return the one cooling the least (best-effort)
    best = min(pool, key=lambda k: k.cooldown_until)
    return best.key
```

Round-robin distributes load evenly across keys; if all are cooling, the
*least-cooled* is returned anyway so downstream code can still attempt
(and probably fail) — the caller decides whether to wait.

## Public API

```python
from src.key_swap_manager import get_key_manager

mgr = get_key_manager()                    # singleton

# Manual usage
key = mgr.acquire("openai")
try:
    response = openai_client(key).chat.completions.create(...)
    mgr.report_success("openai", key)
except RateLimitError:
    mgr.report_failure("openai", key, kind="rate_limit")

# Decorator-style with auto retry + rotation
result = mgr.with_retry(
    "openai",
    lambda k: openai_client(k).completions.create(...),
    max_attempts=3,
)
```

`with_retry` rotates keys on failure up to `max_attempts` times. Failure
kind classification uses `_classify_exception` heuristic on exception
message (regex on `"rate"+"limit"`, `"quota"`, `"401|403|unauthorized"`,
`"timeout"`, `"connection|network|dns"`).

## Streamlit dashboard

`render_key_swap_dashboard()` displays per-provider:
- `healthy/total` ratio metric tile
- Per-key row: masked id, ✓ success / ✕ failure / cons counter,
  `cooling Ns` countdown when applicable
- Last error message (red border-left)
- Reload button to re-scan env + JSON config

All Palantir-style. Admin-only (`DEFAULT_PERMISSIONS["key_swap_manager"]=False`).

## Stats output

```python
mgr.stats() -> {
    "providers": ["openai", "anthropic", ...],
    "totals": {"openai": 3, "anthropic": 1},
    "details": {
        "openai": [
            {"masked": "sk-XXX…YY", "healthy": true,
             "cooldown_remaining_s": 0,
             "success_count": 142, "failure_count": 3,
             "consecutive_failures": 0,
             "last_error": "",
             "last_used_iso": "2026-04-30T14:30:12Z"},
            ...
        ]
    },
    "snapshot_ts": "2026-04-30T14:31:00Z"
}
```

## Smoke test

`tests/test_smoke.py::test_key_swap_manager_pool`:
1. Adds a fake key
2. Acquires it
3. Reports `rate_limit` failure → verifies cooldown set
4. Reports success → verifies `cooldown_until` reset to 0
5. Confirms masked rendering

Result: all 4 assertions pass.

## Security notes

- Keys are masked in all UI and stats output
- Raw keys never written to logs (only `masked`)
- `output/api_keys.json` should be `.gitignore`-d (it is by convention)
- Admin token required to view the diagnostic dashboard
