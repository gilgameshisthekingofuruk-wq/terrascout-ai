"""
User Isolation — per-session sandbox for TerraScout AI.

Each user gets:
    • A unique session_id (uuid4) bound to st.session_state on first request.
    • A private working directory: output/users/<sid>/
        ├── analyses/         (saved dossiers, JSON, HTML reports)
        ├── tiles/            (downloaded satellite imagery)
        ├── lidar/            (uploaded LAS/LAZ)
        ├── exports/          (CSV, GeoJSON, etc.)
        └── history.jsonl     (append-only event log)
    • A scoped data hub key suffix so cross-user cache entries don't mix.
    • A per-session permission bitfield (modules disabled for guest accounts).

This is a lightweight abstraction — does NOT replace proper auth.  It is
intended to give every browser tab / Telegram chat / API caller a clean
"compartiment" without leaking state or files between them.

Usage:
    from src.user_isolation import session, save_analysis, log_event
    sess = session()
    sess.user_dir / "analyses" / "dossier.json"
    save_analysis(name, payload_dict)
    log_event("dossier_generated", {"lat": ..., "lon": ...})
"""

import json
import logging
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ROOT_DIR = Path("output/users")
ROOT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_PERMISSIONS = {
    "zone_dossier": True,
    "auto_analyzer": True,
    "browser_use_agent": True,
    "global_intel_chat": True,
    "tile_segmenter": True,
    "foundry_pipeline": True,
    "key_swap_manager": False,  # admin-only by default
    "data_export": True,
}


# ---------------------------------------------------------------------------
# Session model
# ---------------------------------------------------------------------------
@dataclass
class UserSession:
    sid: str
    created: float
    last_seen: float
    label: str = "anonymous"
    permissions: Dict[str, bool] = field(default_factory=dict)
    user_dir: Path = field(default_factory=lambda: Path("."))
    history_path: Path = field(default_factory=lambda: Path("."))
    is_admin: bool = False

    def __post_init__(self):
        if not self.permissions:
            self.permissions = dict(DEFAULT_PERMISSIONS)
        self.user_dir = ROOT_DIR / self.sid
        self.history_path = self.user_dir / "history.jsonl"
        for sub in ("analyses", "tiles", "lidar", "exports", "logs"):
            (self.user_dir / sub).mkdir(parents=True, exist_ok=True)
        if not self.history_path.exists():
            self.history_path.touch()

    @property
    def short_sid(self) -> str:
        return self.sid[:8]

    def can(self, module_id: str) -> bool:
        if self.is_admin:
            return True
        return self.permissions.get(module_id, False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sid": self.sid,
            "short_sid": self.short_sid,
            "label": self.label,
            "is_admin": self.is_admin,
            "created_iso": datetime.fromtimestamp(self.created, tz=timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "last_seen_iso": datetime.fromtimestamp(self.last_seen, tz=timezone.utc)
            .isoformat()
            .replace("+00:00", "Z"),
            "user_dir": str(self.user_dir),
            "permissions": self.permissions,
        }

    def touch(self):
        self.last_seen = time.time()


# ---------------------------------------------------------------------------
# Registry (in-memory cross-tab tracker)
# ---------------------------------------------------------------------------
_REGISTRY: Dict[str, UserSession] = {}
_LOCK = threading.RLock()
ADMIN_TOKEN = os.environ.get("TERRASCOUT_ADMIN_TOKEN", "")


def _new_session(label: str = "anonymous", is_admin: bool = False) -> UserSession:
    now = time.time()
    sid = uuid.uuid4().hex
    sess = UserSession(
        sid=sid, created=now, last_seen=now, label=label, is_admin=is_admin
    )
    with _LOCK:
        _REGISTRY[sid] = sess
    # Persist a metadata file so admin tools can list sessions
    try:
        (sess.user_dir / "_meta.json").write_text(
            json.dumps(sess.to_dict(), indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass
    return sess


def session(streamlit_state: Any = None, label: str = "anonymous") -> UserSession:
    """Return the per-tab Streamlit session, creating one if needed.

    If `streamlit_state` is None, falls back to st.session_state.
    """
    try:
        import streamlit as st

        state = streamlit_state or st.session_state
    except Exception:
        # Headless usage (e.g. Telegram bot) — caller should pass an external state
        if streamlit_state is None:
            return _new_session(label=label)
        state = streamlit_state

    sid = (
        getattr(state, "ts_session_id", None)
        if hasattr(state, "ts_session_id")
        else state.get("ts_session_id")
    )
    sess = None
    if sid:
        with _LOCK:
            sess = _REGISTRY.get(sid)
        if sess:
            sess.touch()
            return sess

    # New session
    is_admin = False
    admin_q = None
    try:
        admin_q = state.get("admin_token") if isinstance(state, dict) else None
    except Exception:
        pass
    if ADMIN_TOKEN and admin_q == ADMIN_TOKEN:
        is_admin = True

    sess = _new_session(label=label, is_admin=is_admin)
    try:
        if isinstance(state, dict):
            state["ts_session_id"] = sess.sid
        else:
            state.ts_session_id = sess.sid
    except Exception:
        pass
    return sess


def get_or_create_session_by_id(sid: str, label: str = "telegram") -> UserSession:
    """Headless lookup (Telegram bot, API, etc.) by an external id."""
    with _LOCK:
        if sid in _REGISTRY:
            sess = _REGISTRY[sid]
            sess.touch()
            # Re-ensure on-disk structure exists in case it was cleaned up
            # externally (tests, manual rm, CI cache eviction).
            for sub in ("analyses", "tiles", "lidar", "exports", "logs"):
                (sess.user_dir / sub).mkdir(parents=True, exist_ok=True)
            if not sess.history_path.exists():
                sess.history_path.touch()
            return sess
    sess = _new_session(label=label)
    sess.sid = sid  # rebind to the external id
    sess.user_dir = ROOT_DIR / sid
    sess.history_path = sess.user_dir / "history.jsonl"
    for sub in ("analyses", "tiles", "lidar", "exports", "logs"):
        (sess.user_dir / sub).mkdir(parents=True, exist_ok=True)
    if not sess.history_path.exists():
        sess.history_path.touch()
    with _LOCK:
        _REGISTRY[sid] = sess
    return sess


# ---------------------------------------------------------------------------
# History / persistence helpers
# ---------------------------------------------------------------------------
def log_event(
    event: str,
    payload: Optional[Dict[str, Any]] = None,
    sess: Optional[UserSession] = None,
):
    """Append a JSON line to the session history."""
    if sess is None:
        sess = session()
    line = {
        "ts": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "event": event,
        "payload": payload or {},
    }
    try:
        with sess.history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, default=str) + "\n")
    except Exception as e:
        logger.warning("History write failed: %s", e)


def read_history(
    sess: Optional[UserSession] = None, limit: int = 200
) -> List[Dict[str, Any]]:
    if sess is None:
        sess = session()
    try:
        lines = sess.history_path.read_text(encoding="utf-8").strip().splitlines()
        out = []
        for ln in lines[-limit:]:
            try:
                out.append(json.loads(ln))
            except Exception:
                pass
        return out
    except Exception:
        return []


def save_analysis(
    name: str, data: Dict[str, Any], sess: Optional[UserSession] = None
) -> Path:
    """Save an analysis dict to the session's analyses directory as JSON."""
    if sess is None:
        sess = session()
    safe = "".join(c for c in name if c.isalnum() or c in "._-")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = sess.user_dir / "analyses" / f"{ts}_{safe[:80]}.json"
    path.write_text(json.dumps(data, default=str, indent=2), encoding="utf-8")
    log_event("analysis_saved", {"path": str(path), "name": name}, sess=sess)
    return path


def list_analyses(sess: Optional[UserSession] = None) -> List[Path]:
    if sess is None:
        sess = session()
    return sorted((sess.user_dir / "analyses").glob("*.json"), reverse=True)


def session_paths(sess: Optional[UserSession] = None) -> Dict[str, Path]:
    if sess is None:
        sess = session()
    return {
        "root": sess.user_dir,
        "analyses": sess.user_dir / "analyses",
        "tiles": sess.user_dir / "tiles",
        "lidar": sess.user_dir / "lidar",
        "exports": sess.user_dir / "exports",
        "logs": sess.user_dir / "logs",
        "history": sess.history_path,
    }


# ---------------------------------------------------------------------------
# Streamlit dashboard
# ---------------------------------------------------------------------------
def render_session_dashboard():
    """Streamlit page — show current session info and history."""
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

        render_foundry_context_bar("Session Sandbox")
    except Exception:
        pass

    st.markdown(
        '<div class="pal-frame" style="margin-bottom:14px;">'
        f'<div style="font-family:{PAL_MONO};font-size:0.65rem;color:{PAL_TEXT_DIM};'
        'letter-spacing:0.18em;text-transform:uppercase;">'
        "Per-User Isolation</div>"
        f'<div style="font-family:{PAL_MONO};font-size:1.15rem;color:{PAL_CYAN};'
        "letter-spacing:0.16em;text-transform:uppercase;font-weight:600;"
        'margin-top:2px;">Session Sandbox</div>'
        f'<div style="font-family:{PAL_MONO};font-size:0.72rem;color:{PAL_TEXT_MID};'
        'margin-top:4px;letter-spacing:0.04em;">'
        "Each browser tab is bound to an isolated session ID with a private "
        "working directory and append-only history log. Analyses, tiles, "
        "and exports cannot leak across sessions."
        "</div></div>",
        unsafe_allow_html=True,
    )

    sess = session()
    info = sess.to_dict()
    paths = session_paths(sess)

    cs = st.columns(4)
    with cs[0]:
        st.markdown(
            f'<div style="background:{PAL_PANEL};border:1px solid {PAL_LINE};'
            f'border-left:2px solid {PAL_CYAN};padding:8px 12px;border-radius:3px;">'
            f'<div style="font-family:{PAL_MONO};font-size:0.6rem;color:{PAL_TEXT_DIM};'
            'letter-spacing:0.12em;text-transform:uppercase;">SESSION ID</div>'
            f'<div style="font-family:{PAL_MONO};font-size:0.9rem;color:{PAL_TEXT};'
            f'word-break:break-all;">{_esc(info["short_sid"])}…</div>'
            "</div>",
            unsafe_allow_html=True,
        )
    with cs[1]:
        col = PAL_GOLD if info["is_admin"] else PAL_TEXT_MID
        st.markdown(
            f'<div style="background:{PAL_PANEL};border:1px solid {PAL_LINE};'
            f'border-left:2px solid {col};padding:8px 12px;border-radius:3px;">'
            f'<div style="font-family:{PAL_MONO};font-size:0.6rem;color:{PAL_TEXT_DIM};'
            'letter-spacing:0.12em;text-transform:uppercase;">ROLE</div>'
            f'<div style="font-family:{PAL_MONO};font-size:0.9rem;color:{col};">'
            f'{"ADMIN" if info["is_admin"] else _esc(info["label"]).upper()}</div>'
            "</div>",
            unsafe_allow_html=True,
        )
    with cs[2]:
        st.markdown(
            f'<div style="background:{PAL_PANEL};border:1px solid {PAL_LINE};'
            f'border-left:2px solid {PAL_GREEN};padding:8px 12px;border-radius:3px;">'
            f'<div style="font-family:{PAL_MONO};font-size:0.6rem;color:{PAL_TEXT_DIM};'
            'letter-spacing:0.12em;text-transform:uppercase;">CREATED</div>'
            f'<div style="font-family:{PAL_MONO};font-size:0.78rem;color:{PAL_TEXT};">'
            f'{_esc(info["created_iso"])}</div>'
            "</div>",
            unsafe_allow_html=True,
        )
    with cs[3]:
        n_an = len(list_analyses(sess))
        st.markdown(
            f'<div style="background:{PAL_PANEL};border:1px solid {PAL_LINE};'
            f'border-left:2px solid {PAL_CYAN};padding:8px 12px;border-radius:3px;">'
            f'<div style="font-family:{PAL_MONO};font-size:0.6rem;color:{PAL_TEXT_DIM};'
            'letter-spacing:0.12em;text-transform:uppercase;">SAVED ANALYSES</div>'
            f'<div style="font-family:{PAL_MONO};font-size:1.15rem;color:{PAL_TEXT};'
            f'font-weight:600;">{n_an}</div>'
            "</div>",
            unsafe_allow_html=True,
        )

    # Permissions
    st.markdown(
        f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_GOLD};'
        'text-transform:uppercase;letter-spacing:0.14em;margin:14px 0 6px;">'
        "━ Module Permissions ━</div>",
        unsafe_allow_html=True,
    )
    pcs = st.columns(4)
    perms = list(info["permissions"].items())
    for i, (mod, allowed) in enumerate(perms):
        with pcs[i % 4]:
            color = PAL_GREEN if allowed else PAL_RED
            sym = "✓" if allowed else "✕"
            st.markdown(
                f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{color};'
                f"border:1px solid {color}55;padding:5px 10px;"
                'border-radius:2px;margin:3px 0;">'
                f"{sym} {_esc(mod)}</div>",
                unsafe_allow_html=True,
            )

    # Paths
    st.markdown(
        f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_CYAN};'
        'text-transform:uppercase;letter-spacing:0.14em;margin:14px 0 6px;">'
        "━ Sandbox Paths ━</div>",
        unsafe_allow_html=True,
    )
    for k, p in paths.items():
        st.markdown(
            f'<div style="font-family:{PAL_MONO};font-size:0.72rem;color:{PAL_TEXT};'
            f"background:{PAL_PANEL};border:1px solid {PAL_LINE};"
            "padding:5px 10px;margin:2px 0;border-radius:2px;"
            'display:flex;justify-content:space-between;">'
            f'<span style="color:{PAL_TEXT_DIM};text-transform:uppercase;'
            f'letter-spacing:0.1em;">{_esc(k)}</span>'
            f"<span>{_esc(p)}</span></div>",
            unsafe_allow_html=True,
        )

    # History
    st.markdown(
        f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_CYAN};'
        'text-transform:uppercase;letter-spacing:0.14em;margin:14px 0 6px;">'
        "━ Recent History ━</div>",
        unsafe_allow_html=True,
    )
    history = read_history(sess, limit=50)
    if not history:
        st.info("No events logged yet.")
    else:
        for ev in reversed(history[-25:]):
            st.markdown(
                f'<div style="font-family:{PAL_MONO};font-size:0.7rem;'
                f"background:{PAL_PANEL};border:1px solid {PAL_LINE};"
                f"border-left:2px solid {PAL_CYAN};padding:5px 10px;"
                f'margin:2px 0;border-radius:2px;color:{PAL_TEXT};">'
                f'<span style="color:{PAL_TEXT_DIM};">{_esc(ev.get("ts",""))[:19]}</span>  '
                f'<b style="color:{PAL_GOLD};">{_esc(ev.get("event"))}</b>  '
                f'<span style="color:{PAL_TEXT_MID};">{_esc(json.dumps(ev.get("payload",{}), default=str))[:200]}</span>'
                "</div>",
                unsafe_allow_html=True,
            )

    # Saved analyses
    st.markdown(
        f'<div style="font-family:{PAL_MONO};font-size:0.7rem;color:{PAL_CYAN};'
        'text-transform:uppercase;letter-spacing:0.14em;margin:14px 0 6px;">'
        "━ Saved Analyses ━</div>",
        unsafe_allow_html=True,
    )
    files = list_analyses(sess)
    if not files:
        st.info(
            "No saved analyses. Run a Foundry pipeline or dossier and save it to populate this list."
        )
    else:
        for fp in files[:25]:
            try:
                size_kb = fp.stat().st_size / 1024
                with open(fp, "rb") as fh:
                    data = fh.read()
                ccol1, ccol2 = st.columns([4, 1])
                with ccol1:
                    st.markdown(
                        f'<div style="font-family:{PAL_MONO};font-size:0.7rem;'
                        f"background:{PAL_PANEL};border:1px solid {PAL_LINE};"
                        f'padding:5px 10px;border-radius:2px;color:{PAL_TEXT};">'
                        f"{_esc(fp.name)}  "
                        f'<span style="color:{PAL_TEXT_DIM};">'
                        f"· {size_kb:.1f} KB</span></div>",
                        unsafe_allow_html=True,
                    )
                with ccol2:
                    st.download_button(
                        "📥",
                        data=data,
                        file_name=fp.name,
                        mime="application/json",
                        key=f"dl_{fp.name}",
                        width='stretch',
                    )
            except Exception:
                continue
