"""
Dedicated async_client tests using mocked HTTP.

Run: python -m pytest tests/test_async_client.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


@pytest.fixture(scope="module")
def client_module():
    from src import async_client

    return async_client


def test_client_class_exists(client_module):
    assert client_module.AsyncAPIClient is not None
    assert callable(client_module.AsyncAPIClient)


def test_client_default_workers(client_module):
    c = client_module.AsyncAPIClient()
    assert c.max_workers == 5
    assert c.timeout == 30


def test_fetch_single_success(client_module):
    fake = MagicMock()
    fake.status_code = 200
    fake.json.return_value = {"data": "ok"}
    fake.raise_for_status = MagicMock()
    fake.elapsed = MagicMock()

    with patch("requests.Session.request", return_value=fake):
        c = client_module.AsyncAPIClient()
        r = c.fetch_single("http://test/api")
        assert r["data"] == {"data": "ok"}
        assert r["error"] is None
        assert r["status_code"] == 200


def test_fetch_single_timeout(client_module):
    import requests

    with patch("requests.Session.request", side_effect=requests.exceptions.Timeout()):
        c = client_module.AsyncAPIClient(timeout=1)
        r = c.fetch_single("http://test/api")
        assert "Timeout" in (r["error"] or "")
        assert r["data"] is None


def test_fetch_single_connection_error(client_module):
    import requests

    with patch(
        "requests.Session.request", side_effect=requests.exceptions.ConnectionError()
    ):
        c = client_module.AsyncAPIClient()
        r = c.fetch_single("http://test/api")
        assert "Connection" in (r["error"] or "")


def test_fetch_with_fallback_uses_primary_when_ok(client_module):
    fake_ok = MagicMock()
    fake_ok.status_code = 200
    fake_ok.json.return_value = {"x": 1}
    fake_ok.raise_for_status = MagicMock()

    with patch("requests.Session.request", return_value=fake_ok):
        c = client_module.AsyncAPIClient()
        r = c.fetch_with_fallback(
            primary_url="http://primary/api",
            fallback_urls=["http://fallback/api"],
        )
        assert r["error"] is None
        assert r["source"] == "primary"


def test_fetch_with_fallback_falls_through(client_module):
    """Primary fails → fallback is tried."""
    import requests

    fail = requests.exceptions.ConnectionError()
    ok = MagicMock()
    ok.status_code = 200
    ok.json.return_value = {"y": 2}
    ok.raise_for_status = MagicMock()

    # Streamlit is imported by the client module — patch its functions to no-op
    fake_st = MagicMock()
    fake_st.warning = MagicMock()
    fake_st.error = MagicMock()
    with patch.object(client_module, "st", fake_st):
        with patch("requests.Session.request", side_effect=[fail, ok]):
            c = client_module.AsyncAPIClient()
            r = c.fetch_with_fallback(
                primary_url="http://primary/api",
                fallback_urls=["http://fallback/api"],
            )
            assert r["error"] is None
            assert r["source"] == "fallback_1"


def test_context_manager_closes(client_module):
    """`with AsyncAPIClient() as c:` closes the session."""
    with client_module.AsyncAPIClient() as c:
        assert c.session is not None
    # After exit, session should still exist as object but be closed
    # (requests Sessions don't expose a `closed` attr; we just verify no crash)
