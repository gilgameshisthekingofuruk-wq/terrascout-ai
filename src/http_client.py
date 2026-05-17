"""
TerraScout AI — Centralized HTTP Client (Agent A10 design)

Provides a single pooled requests.Session with:
  * urllib3.Retry (backoff_factor=0.6, status_forcelist={408,425,429,500,502,503,504})
  * Honors `Retry-After` headers (built into urllib3.Retry)
  * Default User-Agent + 10s timeout
  * get_json / get_text / post_json — never raise; return sentinel on failure
  * Streamlit caching (@st.cache_data, ttl=900) for GETs
  * Per-API throttle hook stub (to be wired to rate_limiter later)

Migration of existing call sites is intentionally deferred.
"""
from __future__ import annotations

import logging
import threading
from typing import Any, Mapping, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    import streamlit as st
    _HAS_ST = True
except Exception:  # pragma: no cover
    _HAS_ST = False

    class _NoCache:
        def cache_data(self, *a, **kw):
            def deco(fn):
                return fn
            return deco

    st = _NoCache()  # type: ignore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_UA = "TerraScout/1.0 (+contact: ops@example.com)"
DEFAULT_TIMEOUT = 10
RETRY_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
RETRY_TOTAL = 3            # for transient HTTP statuses (5xx, 429)
RETRY_CONNECT = 1          # connect failures retry once only (avoids 20s stalls on dead hosts)
RETRY_READ = 1             # read failures retry once only
BACKOFF_FACTOR = 0.3       # halved from 0.6 to reduce stall on retry-storm
POOL_CONNECTIONS = 16
POOL_MAXSIZE = 32

# ---------------------------------------------------------------------------
# Session singleton
# ---------------------------------------------------------------------------
_SESSION: Optional[requests.Session] = None
_SESSION_LOCK = threading.Lock()


def _build_retry() -> Retry:
    """Build the urllib3 Retry policy. Honors Retry-After automatically."""
    return Retry(
        total=RETRY_TOTAL,
        connect=RETRY_CONNECT,
        read=RETRY_READ,
        status=RETRY_TOTAL,
        backoff_factor=BACKOFF_FACTOR,
        status_forcelist=tuple(RETRY_STATUS),
        allowed_methods=frozenset({"GET", "HEAD", "POST", "OPTIONS"}),
        raise_on_status=False,
        respect_retry_after_header=True,
    )


def _session_singleton() -> requests.Session:
    """Return the process-wide pooled requests.Session (lazy, thread-safe)."""
    global _SESSION
    if _SESSION is not None:
        return _SESSION
    with _SESSION_LOCK:
        if _SESSION is not None:
            return _SESSION
        s = requests.Session()
        adapter = HTTPAdapter(
            pool_connections=POOL_CONNECTIONS,
            pool_maxsize=POOL_MAXSIZE,
            max_retries=_build_retry(),
        )
        s.mount("http://", adapter)
        s.mount("https://", adapter)
        s.headers.update({"User-Agent": DEFAULT_UA, "Accept": "application/json, text/*;q=0.9, */*;q=0.5"})
        _SESSION = s
        return _SESSION


# ---------------------------------------------------------------------------
# Per-API throttle hook (stub — to be wired into rate_limiter later)
# ---------------------------------------------------------------------------
def _throttle(api: Optional[str]) -> None:
    """Placeholder for per-API rate-limit hook. Currently a no-op."""
    # TODO: integrate with src/rate_limiter.py once that module lands.
    if api:
        logger.debug("throttle hook: api=%s (no-op stub)", api)
    return None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _err(msg: str, *, status: Optional[int] = None, url: str = "") -> dict:
    """Uniform error sentinel returned by get_json / post_json on failure."""
    return {"_error": True, "_error_msg": str(msg)[:500], "_status": status, "_url": url}


def _hashable_kwargs(headers: Optional[Mapping[str, str]],
                     params: Optional[Mapping[str, Any]]) -> tuple:
    """Convert mutable mappings to hashable tuples so st.cache_data can key them."""
    h = tuple(sorted((headers or {}).items()))
    p = tuple(sorted((params or {}).items())) if params else ()
    return h, p


# ---------------------------------------------------------------------------
# Public API — GET JSON (cached)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=900, show_spinner=False)
def get_json(url: str,
             params: Optional[Mapping[str, Any]] = None,
             headers: Optional[Mapping[str, str]] = None,
             api: Optional[str] = None,
             timeout: int = DEFAULT_TIMEOUT) -> dict:
    """GET a URL and return parsed JSON (dict). Never raises — returns _error sentinel on failure."""
    _throttle(api)
    try:
        sess = _session_singleton()
        r = sess.get(url, params=dict(params) if params else None,
                     headers=dict(headers) if headers else None,
                     timeout=timeout)
        if r.status_code >= 400:
            return _err(f"HTTP {r.status_code}", status=r.status_code, url=url)
        try:
            data = r.json()
        except ValueError as e:
            return _err(f"invalid JSON: {e}", status=r.status_code, url=url)
        return data if isinstance(data, dict) else {"_data": data}
    except requests.Timeout:
        return _err("timeout", url=url)
    except requests.ConnectionError as e:
        return _err(f"connection error: {e}", url=url)
    except requests.RequestException as e:
        return _err(f"request error: {e}", url=url)
    except Exception as e:  # pragma: no cover — last-resort guard
        logger.exception("get_json unexpected error url=%s", url)
        return _err(f"unexpected: {e}", url=url)


# ---------------------------------------------------------------------------
# Public API — GET TEXT (cached)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=900, show_spinner=False)
def get_text(url: str,
             params: Optional[Mapping[str, Any]] = None,
             headers: Optional[Mapping[str, str]] = None,
             api: Optional[str] = None,
             timeout: int = DEFAULT_TIMEOUT) -> Optional[str]:
    """GET a URL and return body text. Returns None on any failure."""
    _throttle(api)
    try:
        sess = _session_singleton()
        r = sess.get(url, params=dict(params) if params else None,
                     headers=dict(headers) if headers else None,
                     timeout=timeout)
        if r.status_code >= 400:
            return None
        return r.text
    except requests.RequestException:
        return None
    except Exception:  # pragma: no cover
        logger.exception("get_text unexpected error url=%s", url)
        return None


# ---------------------------------------------------------------------------
# Public API — POST JSON (NOT cached; POSTs typically aren't idempotent)
# ---------------------------------------------------------------------------
def post_json(url: str,
              json: Optional[Mapping[str, Any]] = None,
              data: Any = None,
              headers: Optional[Mapping[str, str]] = None,
              api: Optional[str] = None,
              timeout: int = DEFAULT_TIMEOUT) -> dict:
    """POST a URL and return parsed JSON (dict). Never raises — returns _error sentinel on failure."""
    _throttle(api)
    try:
        sess = _session_singleton()
        r = sess.post(url,
                      json=dict(json) if isinstance(json, Mapping) else json,
                      data=data,
                      headers=dict(headers) if headers else None,
                      timeout=timeout)
        if r.status_code >= 400:
            return _err(f"HTTP {r.status_code}", status=r.status_code, url=url)
        try:
            payload = r.json()
        except ValueError as e:
            return _err(f"invalid JSON: {e}", status=r.status_code, url=url)
        return payload if isinstance(payload, dict) else {"_data": payload}
    except requests.Timeout:
        return _err("timeout", url=url)
    except requests.ConnectionError as e:
        return _err(f"connection error: {e}", url=url)
    except requests.RequestException as e:
        return _err(f"request error: {e}", url=url)
    except Exception as e:  # pragma: no cover
        logger.exception("post_json unexpected error url=%s", url)
        return _err(f"unexpected: {e}", url=url)


# ---------------------------------------------------------------------------
# Convenience: detect failure sentinel
# ---------------------------------------------------------------------------
def is_error(resp: Any) -> bool:
    """Return True if `resp` is the error sentinel returned by get_json/post_json."""
    return isinstance(resp, dict) and bool(resp.get("_error"))


__all__ = [
    "DEFAULT_UA",
    "DEFAULT_TIMEOUT",
    "RETRY_STATUS",
    "get_json",
    "get_text",
    "post_json",
    "is_error",
]
