"""
Dedicated overpass_client tests with mocked HTTP.

Run: python -m pytest tests/test_overpass_client.py -v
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
def client():
    from src import overpass_client

    return overpass_client


def test_module_exposes_query_overpass(client):
    assert callable(client.query_overpass)


def test_servers_list_size(client):
    """5 fallback servers configured."""
    assert len(client.OVERPASS_SERVERS) == 5
    for s in client.OVERPASS_SERVERS:
        assert s.startswith("https://")
        assert "/api/interpreter" in s


def test_user_agent_present(client):
    assert client._HEADERS.get("User-Agent", "").startswith("TerraScout")


def test_query_returns_data_on_first_success(client):
    """First server responds OK → returns parsed data."""
    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = {"elements": [{"id": 1}]}
    fake_resp.raise_for_status = MagicMock()

    with patch("requests.post", return_value=fake_resp) as p:
        result = client.query_overpass("[out:json];node[name=Rome];out;")
        assert result == {"elements": [{"id": 1}]}
        p.assert_called_once()


def test_query_falls_back_on_timeout(client):
    """First server times out → second server tried."""
    import requests

    timeout_exc = requests.exceptions.Timeout()
    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.json.return_value = {"elements": []}
    ok_resp.raise_for_status = MagicMock()

    with patch("requests.post", side_effect=[timeout_exc, ok_resp]) as p:
        result = client.query_overpass("test")
        assert result == {"elements": []}
        assert p.call_count == 2


def test_query_returns_error_dict_on_full_failure(client):
    """All 5 servers fail → returns {'_error': msg} dict."""
    import requests

    with patch(
        "requests.post", side_effect=requests.exceptions.ConnectionError("boom")
    ):
        result = client.query_overpass("test")
        assert isinstance(result, dict)
        assert "_error" in result


def test_429_triggers_backoff(client):
    """HTTP 429 should trigger exponential backoff via time.sleep."""
    import requests

    fake_429 = MagicMock()
    fake_429.status_code = 429
    fake_429.raise_for_status = MagicMock(
        side_effect=requests.exceptions.HTTPError(response=fake_429)
    )

    fake_ok = MagicMock()
    fake_ok.status_code = 200
    fake_ok.json.return_value = {"elements": []}
    fake_ok.raise_for_status = MagicMock()

    with patch("requests.post", side_effect=[fake_429, fake_ok]):
        with patch("time.sleep") as ts:
            result = client.query_overpass("test")
            assert result == {"elements": []}
            assert ts.called  # backoff was triggered


def test_invalid_json_falls_through(client):
    """Server returns non-JSON → fall through to next."""
    bad_resp = MagicMock()
    bad_resp.status_code = 200
    bad_resp.json.side_effect = ValueError("invalid JSON")
    bad_resp.raise_for_status = MagicMock()

    ok_resp = MagicMock()
    ok_resp.status_code = 200
    ok_resp.json.return_value = {"elements": [42]}
    ok_resp.raise_for_status = MagicMock()

    with patch("requests.post", side_effect=[bad_resp, ok_resp]):
        result = client.query_overpass("test")
        assert result == {"elements": [42]}
