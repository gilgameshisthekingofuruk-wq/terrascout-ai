"""
Dedicated user-isolation sandbox tests.

Run: python -m pytest tests/test_user_isolation.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


@pytest.fixture(scope="module")
def isolation():
    from src import user_isolation

    return user_isolation


@pytest.fixture
def fresh_session(isolation):
    """Create a fresh test session and clean up after."""
    sid = "pytest_session_42"
    sess = isolation.get_or_create_session_by_id(sid, label="pytest")
    yield sess
    # Cleanup: remove the sandbox dir
    import shutil

    if sess.user_dir.exists():
        try:
            shutil.rmtree(sess.user_dir, ignore_errors=True)
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_session_creation(fresh_session):
    s = fresh_session
    assert s.sid == "pytest_session_42"
    assert s.user_dir.exists()
    assert s.history_path.exists()
    assert (s.user_dir / "analyses").is_dir()
    assert (s.user_dir / "tiles").is_dir()
    assert (s.user_dir / "lidar").is_dir()
    assert (s.user_dir / "exports").is_dir()


def test_short_sid(fresh_session):
    """Short sid is 8 chars from sid."""
    assert fresh_session.short_sid == fresh_session.sid[:8]


def test_default_permissions(fresh_session):
    s = fresh_session
    assert s.can("zone_dossier") is True
    assert s.can("auto_analyzer") is True
    assert s.can("foundry_pipeline") is True
    assert s.can("key_swap_manager") is False  # admin-only by default
    assert s.can("nonexistent_module") is False


def test_admin_bypass(isolation):
    """Admin sessions bypass all permission checks."""
    sess = isolation.UserSession(
        sid="admin_test",
        created=0,
        last_seen=0,
        is_admin=True,
    )
    assert sess.can("anything") is True
    assert sess.can("key_swap_manager") is True


def test_save_analysis(isolation, fresh_session):
    path = isolation.save_analysis(
        "test_analysis",
        {"score": 78.5, "label": "ok"},
        sess=fresh_session,
    )
    assert path.exists()
    assert path.suffix == ".json"
    assert path.parent.name == "analyses"

    data = json.loads(path.read_text())
    assert data["score"] == 78.5
    assert data["label"] == "ok"


def test_log_event_appends(isolation, fresh_session):
    isolation.log_event("test_event", {"x": 1}, sess=fresh_session)
    isolation.log_event("test_event_2", {"x": 2}, sess=fresh_session)

    events = isolation.read_history(fresh_session, limit=100)
    event_names = {e["event"] for e in events}
    assert "test_event" in event_names
    assert "test_event_2" in event_names


def test_save_analysis_auto_logs(isolation, fresh_session):
    """save_analysis() auto-logs an analysis_saved event."""
    isolation.save_analysis(
        "auto_log_test",
        {"data": 1},
        sess=fresh_session,
    )
    events = isolation.read_history(fresh_session, limit=100)
    saved_events = [e for e in events if e["event"] == "analysis_saved"]
    assert len(saved_events) >= 1


def test_list_analyses(isolation, fresh_session):
    isolation.save_analysis("list_test_1", {"a": 1}, sess=fresh_session)
    isolation.save_analysis("list_test_2", {"a": 2}, sess=fresh_session)
    files = isolation.list_analyses(fresh_session)
    assert len(files) >= 2


def test_session_paths(isolation, fresh_session):
    paths = isolation.session_paths(fresh_session)
    expected = {"root", "analyses", "tiles", "lidar", "exports", "logs", "history"}
    assert expected.issubset(set(paths.keys()))
    for v in paths.values():
        assert isinstance(v, Path)


def test_session_to_dict(fresh_session):
    info = fresh_session.to_dict()
    assert info["sid"] == "pytest_session_42"
    assert info["short_sid"] == "pytest_s"
    assert info["is_admin"] is False
    assert "permissions" in info
    assert info["created_iso"].endswith("Z")


def test_history_filename_safety(isolation, fresh_session):
    """save_analysis sanitises name (no path traversal)."""
    path = isolation.save_analysis(
        "../../etc/passwd",
        {"data": 1},
        sess=fresh_session,
    )
    # Output must still be inside the sandbox analyses dir
    assert path.parent == fresh_session.user_dir / "analyses"
    # No path separators in the resolved filename
    assert "/" not in path.name
    assert "\\" not in path.name
    # The resolved file must be inside the sandbox (defends path traversal)
    resolved = path.resolve()
    assert str(fresh_session.user_dir.resolve()) in str(resolved)


def test_get_or_create_idempotent(isolation):
    """Two calls with same sid → same UserSession instance."""
    s1 = isolation.get_or_create_session_by_id("idem_test")
    s2 = isolation.get_or_create_session_by_id("idem_test")
    assert s1.sid == s2.sid == "idem_test"
    # And the registry holds it
    assert "idem_test" in isolation._REGISTRY


def test_history_ordering(isolation, fresh_session):
    """read_history returns events in append order."""
    isolation.log_event("first", {"i": 1}, sess=fresh_session)
    isolation.log_event("second", {"i": 2}, sess=fresh_session)
    isolation.log_event("third", {"i": 3}, sess=fresh_session)
    events = isolation.read_history(fresh_session, limit=3)
    # Last 3 events
    names = [e["event"] for e in events]
    assert "third" in names
    assert names.index("third") > names.index("first")


def test_corrupted_history_line_skipped(isolation, fresh_session):
    """Manually appending a corrupted JSON line doesn't break read_history."""
    with fresh_session.history_path.open("a", encoding="utf-8") as fh:
        fh.write("not valid json\n")
    isolation.log_event("after_corruption", {"x": 1}, sess=fresh_session)
    events = isolation.read_history(fresh_session, limit=100)
    # The corrupted line is silently skipped
    names = [e["event"] for e in events]
    assert "after_corruption" in names
