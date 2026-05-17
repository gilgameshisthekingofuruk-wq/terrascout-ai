"""
Key Swap Manager — smart API key rotation with cooldown + retry.

Maintains a pool of API keys per provider (loaded from environment variables
or a JSON config file).  When a request fails with a rate-limit / quota /
auth error, the offending key is parked in a cooldown queue and the next
healthy key is used transparently.

Usage:
    mgr = get_key_manager()
    key = mgr.acquire("openai")
    try:
        response = openai_client_with_key(key).chat.completions.create(...)
        mgr.report_success("openai", key)
    except RateLimitError:
        mgr.report_failure("openai", key, kind="rate_limit")
        key = mgr.acquire("openai")  # rotates automatically
        ...

Provider environment variables scanned:
    ANTHROPIC_API_KEY, ANTHROPIC_API_KEY_2, ANTHROPIC_API_KEY_3 ...
    OPENAI_API_KEY, OPENAI_API_KEY_2, ...
    GOOGLE_API_KEY, GEMINI_API_KEY, GEMINI_API_KEY_2, ...
    DEEPSEEK_API_KEY, DEEPSEEK_API_KEY_2, ...

Optional config file:
    ./output/api_keys.json  →  {"openai": ["sk-...","sk-..."], "gemini": [...]}
"""

import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class KeyState:
    key: str
    provider: str
    healthy: bool = True
    cooldown_until: float = 0.0  # unix ts; 0 = ready
    last_used: float = 0.0
    success_count: int = 0
    failure_count: int = 0
    consecutive_failures: int = 0
    last_error: str = ""
    masked: str = field(default="")

    def __post_init__(self):
        if not self.masked:
            self.masked = self._mask(self.key)

    @staticmethod
    def _mask(k: str) -> str:
        if not k:
            return ""
        if len(k) <= 10:
            return k[:2] + "…" + k[-2:]
        return k[:6] + "…" + k[-4:]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "masked": self.masked,
            "healthy": self.healthy,
            "cooldown_until": self.cooldown_until,
            "cooldown_remaining_s": max(0, int(self.cooldown_until - time.time())),
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "consecutive_failures": self.consecutive_failures,
            "last_error": self.last_error[:200],
            "last_used_iso": (
                datetime.fromtimestamp(self.last_used, tz=timezone.utc)
                .isoformat()
                .replace("+00:00", "Z")
                if self.last_used
                else None
            ),
        }


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------
class KeySwapManager:
    """Thread-safe round-robin key pool with health tracking + cooldown."""

    # Cooldown durations per failure kind (seconds)
    COOLDOWN_KIND = {
        "rate_limit": 60,
        "quota": 3600,  # 1 hour for quota exceeded
        "auth": 86400,  # 24h for invalid key
        "timeout": 30,
        "network": 15,
        "other": 30,
    }
    MAX_CONSECUTIVE = 3  # after N consecutive failures, mark unhealthy

    # Provider env-var prefixes
    ENV_PREFIXES = {
        "openai": ["OPENAI_API_KEY"],
        "anthropic": ["ANTHROPIC_API_KEY"],
        "gemini": ["GOOGLE_API_KEY", "GEMINI_API_KEY"],
        "deepseek": ["DEEPSEEK_API_KEY"],
        "groq": ["GROQ_API_KEY"],
        "mistral": ["MISTRAL_API_KEY"],
        "cohere": ["COHERE_API_KEY"],
        "openrouter": ["OPENROUTER_API_KEY"],
        "huggingface": ["HF_TOKEN", "HUGGINGFACE_API_KEY"],
        "nasa": ["NASA_API_KEY"],
    }

    CONFIG_PATH = Path("output/api_keys.json")

    def __init__(self):
        self._lock = threading.RLock()
        self._pools: Dict[str, Deque[KeyState]] = defaultdict(deque)
        self._index: Dict[str, Dict[str, KeyState]] = defaultdict(dict)
        self._load_keys()

    # --- Loading ---------------------------------------------------------
    def _load_keys(self):
        """Scan env + optional JSON config and build per-provider pools."""
        with self._lock:
            # 1. Env scan
            for provider, prefixes in self.ENV_PREFIXES.items():
                for prefix in prefixes:
                    # main key
                    val = os.environ.get(prefix)
                    if val:
                        self._add(provider, val)
                    # numbered variants: PREFIX_2, PREFIX_3, ...
                    i = 2
                    while True:
                        v = os.environ.get(f"{prefix}_{i}")
                        if not v:
                            break
                        self._add(provider, v)
                        i += 1

            # 2. JSON config
            try:
                if self.CONFIG_PATH.exists():
                    cfg = json.loads(self.CONFIG_PATH.read_text(encoding="utf-8"))
                    if isinstance(cfg, dict):
                        for provider, keys in cfg.items():
                            if isinstance(keys, list):
                                for k in keys:
                                    if isinstance(k, str) and k.strip():
                                        self._add(provider, k.strip())
            except Exception as e:
                logger.warning("api_keys.json load failed: %s", e)

    def _add(self, provider: str, key: str):
        if not key or key in self._index[provider]:
            return
        ks = KeyState(key=key, provider=provider)
        self._pools[provider].append(ks)
        self._index[provider][key] = ks

    # --- Acquire / report ------------------------------------------------
    def acquire(self, provider: str) -> Optional[str]:
        """Get the next healthy key for the provider, or None if all are cooling."""
        with self._lock:
            pool = self._pools.get(provider, deque())
            if not pool:
                return None
            now = time.time()
            n = len(pool)
            # Skip cooling keys; rotate through pool once
            for _ in range(n):
                ks = pool[0]
                pool.rotate(-1)
                if ks.cooldown_until <= now and ks.healthy:
                    ks.last_used = now
                    return ks.key
            # All cooling — pick the one cooling the least
            best = min(pool, key=lambda k: k.cooldown_until)
            return best.key

    def report_success(self, provider: str, key: str):
        with self._lock:
            ks = self._index[provider].get(key)
            if not ks:
                return
            ks.success_count += 1
            ks.consecutive_failures = 0
            ks.healthy = True
            ks.cooldown_until = 0.0
            ks.last_error = ""

    def report_failure(
        self, provider: str, key: str, kind: str = "other", message: str = ""
    ):
        """Mark key as failed; apply cooldown."""
        with self._lock:
            ks = self._index[provider].get(key)
            if not ks:
                return
            ks.failure_count += 1
            ks.consecutive_failures += 1
            ks.last_error = (message or kind)[:240]
            base = self.COOLDOWN_KIND.get(kind, 30)
            # Exponential back-off if recurring
            mult = min(8, 2 ** (ks.consecutive_failures - 1))
            ks.cooldown_until = time.time() + base * mult
            if ks.consecutive_failures >= self.MAX_CONSECUTIVE:
                ks.healthy = False
            logger.warning(
                "Key %s/%s cooled %ds (%s, %d cons. failures)",
                provider,
                ks.masked,
                base * mult,
                kind,
                ks.consecutive_failures,
            )

    # --- Wrappers / decorators -------------------------------------------
    def with_retry(
        self,
        provider: str,
        fn: Callable[[str], Any],
        max_attempts: int = 3,
        on_error: Optional[Callable[[Exception], str]] = None,
    ) -> Any:
        """Run fn(key) with automatic key rotation on failure.

        on_error: callable returning the failure kind ('rate_limit', 'quota',
                  'auth', 'timeout', 'network', 'other') given the exception.
        """
        last_exc = None
        for attempt in range(1, max_attempts + 1):
            key = self.acquire(provider)
            if not key:
                raise RuntimeError(f"No keys available for {provider}")
            try:
                out = fn(key)
                self.report_success(provider, key)
                return out
            except Exception as exc:
                last_exc = exc
                kind = "other"
                if on_error:
                    try:
                        kind = on_error(exc) or "other"
                    except Exception:
                        kind = "other"
                else:
                    kind = self._classify_exception(exc)
                self.report_failure(provider, key, kind=kind, message=str(exc))
                logger.warning(
                    "Attempt %d/%d for %s failed (%s): %s",
                    attempt,
                    max_attempts,
                    provider,
                    kind,
                    exc,
                )
        raise RuntimeError(
            f"All {max_attempts} attempts failed for {provider}: {last_exc}"
        )

    @staticmethod
    def _classify_exception(exc: Exception) -> str:
        """Heuristic mapping from exception → cooldown kind."""
        s = str(exc).lower()
        cls = exc.__class__.__name__.lower()
        if "rate" in s and "limit" in s:
            return "rate_limit"
        if "quota" in s or "exceeded" in s or "billing" in s:
            return "quota"
        if "auth" in s or "401" in s or "403" in s or "unauthorized" in s:
            return "auth"
        if "timeout" in s or "timed out" in cls:
            return "timeout"
        if "connection" in s or "network" in s or "dns" in s:
            return "network"
        return "other"

    # --- Stats -----------------------------------------------------------
    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "providers": list(self._pools.keys()),
                "totals": {p: len(q) for p, q in self._pools.items()},
                "details": {
                    p: [ks.to_dict() for ks in q] for p, q in self._pools.items()
                },
                "snapshot_ts": datetime.now(timezone.utc)
                .isoformat()
                .replace("+00:00", "Z"),
            }


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
_singleton: Optional[KeySwapManager] = None
_singleton_lock = threading.Lock()


def get_key_manager() -> KeySwapManager:
    global _singleton
    if _singleton is None:
        with _singleton_lock:
            if _singleton is None:
                _singleton = KeySwapManager()
    return _singleton


# ---------------------------------------------------------------------------
# Streamlit dashboard
# ---------------------------------------------------------------------------
def render_key_swap_dashboard():
    """Streamlit page entry point — diagnostics for the key pool."""
    import html as html_module
    import streamlit as st

    PAL_MONO = "'JetBrains Mono','Fira Code',Consolas,monospace"
    PAL_PANEL = "#0d1118"
    PAL_LINE = "rgba(220,230,245,0.08)"
    PAL_CYAN = "#5ee0ff"
    PAL_GOLD = "#ffb86b"
    PAL_GREEN = "#4ade80"
    PAL_RED = "#ff4d5e"
    PAL_TEXT = "#e6ecf3"
    PAL_TEXT_MID = "#9aa6b8"
    PAL_TEXT_DIM = "#5d6776"

    def _esc(s):
        return html_module.escape(str(s)) if s is not None else "—"

    try:
        from src.foundry_context_bar import render_foundry_context_bar

        render_foundry_context_bar("Key Swap Manager")
    except Exception:
        pass

    st.markdown(
        '<div class="pal-frame" style="margin-bottom:14px;">'
        f'<div style="font-family:{PAL_MONO};font-size:0.65rem;color:{PAL_TEXT_DIM};'
        'letter-spacing:0.18em;text-transform:uppercase;">'
        "API Resilience Layer</div>"
        f'<div style="font-family:{PAL_MONO};font-size:1.15rem;color:{PAL_CYAN};'
        "letter-spacing:0.16em;text-transform:uppercase;font-weight:600;"
        'margin-top:2px;">Key Swap Manager</div>'
        f'<div style="font-family:{PAL_MONO};font-size:0.72rem;color:{PAL_TEXT_MID};'
        'margin-top:4px;letter-spacing:0.04em;">'
        "Monitors pool health: each key tracked with success/failure counts, "
        "rate-limit cooldown, auto-rotation. Reads keys from environment "
        "(PROVIDER_API_KEY, _2, _3 …) and optional output/api_keys.json."
        "</div></div>",
        unsafe_allow_html=True,
    )

    mgr = get_key_manager()
    if st.button("🔄 Reload key pool", key="ksw_reload"):
        global _singleton
        _singleton = None
        mgr = get_key_manager()
        st.rerun()

    stats = mgr.stats()
    if not stats["providers"]:
        st.warning(
            "No keys configured. Set PROVIDER_API_KEY env vars or "
            "create output/api_keys.json."
        )
        return

    # Providers metric row
    cs = st.columns(min(len(stats["providers"]), 6))
    for col, prov in zip(cs, stats["providers"]):
        with col:
            n = stats["totals"][prov]
            healthy = sum(1 for k in stats["details"][prov] if k["healthy"])
            st.markdown(
                f'<div style="background:{PAL_PANEL};border:1px solid {PAL_LINE};'
                f'border-left:2px solid {PAL_CYAN};padding:8px 12px;border-radius:3px;">'
                f'<div style="font-family:{PAL_MONO};font-size:0.6rem;'
                f"color:{PAL_TEXT_DIM};text-transform:uppercase;"
                f'letter-spacing:0.12em;">{_esc(prov)}</div>'
                f'<div style="font-family:{PAL_MONO};font-size:1.2rem;'
                f'color:{PAL_TEXT};font-weight:600;">{healthy}/{n}</div>'
                "</div>",
                unsafe_allow_html=True,
            )

    # Per-provider details
    for prov in stats["providers"]:
        st.markdown(
            f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_GOLD};'
            'text-transform:uppercase;letter-spacing:0.14em;margin:14px 0 6px;">'
            f"━ {_esc(prov)} ━</div>",
            unsafe_allow_html=True,
        )
        rows = stats["details"][prov]
        for k in rows:
            color = (
                PAL_GREEN
                if k["healthy"] and k["cooldown_remaining_s"] == 0
                else PAL_RED
            )
            cd = (
                f' · cooling {k["cooldown_remaining_s"]}s'
                if k["cooldown_remaining_s"]
                else ""
            )
            st.markdown(
                f'<div style="background:{PAL_PANEL};border:1px solid {PAL_LINE};'
                f"border-left:2px solid {color};padding:6px 12px;"
                "margin:3px 0;border-radius:3px;"
                f"font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_TEXT};"
                'display:flex;justify-content:space-between;">'
                f'<span><b>{_esc(k["masked"])}</b>{cd}</span>'
                f'<span style="color:{PAL_TEXT_MID};">'
                f'✓ {k["success_count"]} · ✕ {k["failure_count"]} '
                f'· cons {k["consecutive_failures"]}</span></div>',
                unsafe_allow_html=True,
            )
            if k["last_error"]:
                st.markdown(
                    f'<div style="font-family:{PAL_MONO};font-size:0.62rem;'
                    f"color:{PAL_RED};margin:-4px 0 6px 12px;"
                    f'padding-left:10px;border-left:1px solid {PAL_RED}55;">'
                    f'{_esc(k["last_error"])}</div>',
                    unsafe_allow_html=True,
                )

    with st.expander("Raw stats JSON"):
        st.json(stats, expanded=False)
