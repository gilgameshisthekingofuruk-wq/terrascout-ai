"""
Dedicated app_logger tests.

Run: python -m pytest tests/test_app_logger.py -v
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest


@pytest.fixture(scope="module")
def logger_module():
    from src import app_logger

    return app_logger


def test_logger_singleton(logger_module):
    """app_logger is a global TerraScoutLogger instance."""
    assert isinstance(logger_module.app_logger, logger_module.TerraScoutLogger)


def test_log_dir_exists(logger_module):
    """Log directory was created on import."""
    assert logger_module.app_logger.log_dir.exists()
    assert logger_module.app_logger.log_dir.is_dir()


def test_handlers_attached(logger_module):
    """The logger has 3 handlers (file, error file, console)."""
    handlers = logger_module.app_logger.logger.handlers
    assert len(handlers) >= 3
    handler_levels = [h.level for h in handlers]
    assert logging.DEBUG in handler_levels or 0 in handler_levels  # file
    assert logging.ERROR in handler_levels  # error file
    assert logging.WARNING in handler_levels  # console


def test_log_api_call_success(logger_module, caplog):
    logger_module.log_api_call("test_api", "/endpoint", "success", duration_ms=45)
    found = any(
        "API Call" in r.getMessage() and "test_api" in r.getMessage()
        for r in caplog.records
    )
    assert found


def test_log_api_call_error(logger_module, caplog):
    caplog.set_level(logging.ERROR)
    logger_module.log_api_call(
        "test_api", "/endpoint", "error", error="Connection refused"
    )
    found = any("Connection refused" in r.getMessage() for r in caplog.records)
    assert found


def test_log_exception_includes_traceback(logger_module, caplog):
    caplog.set_level(logging.ERROR)
    try:
        raise ValueError("test exception")
    except ValueError as e:
        logger_module.log_exception(e, context="unit test")
    msg = "\n".join(r.getMessage() for r in caplog.records)
    assert "ValueError" in msg
    assert "test exception" in msg
    assert "unit test" in msg


def test_log_performance_warns_on_slow(logger_module, caplog):
    """Operations exceeding threshold are logged as WARNING."""
    caplog.set_level(logging.WARNING)
    logger_module.log_performance("slow_op", duration_ms=2000.0, threshold_ms=1000.0)
    found = any("SLOW" in r.getMessage() for r in caplog.records)
    assert found


def test_log_performance_ok_when_fast(logger_module, caplog):
    caplog.set_level(logging.DEBUG)
    logger_module.log_performance("fast_op", duration_ms=100.0, threshold_ms=1000.0)
    # No SLOW marker
    msgs = "\n".join(r.getMessage() for r in caplog.records)
    assert "fast_op" in msgs
    assert "SLOW" not in msgs


def test_log_exceptions_decorator_passes_through(logger_module):
    """The @log_exceptions decorator returns the original return value."""

    @logger_module.log_exceptions("test ctx")
    def fn():
        return 42

    assert fn() == 42


def test_log_exceptions_decorator_reraises(logger_module, caplog):
    """The decorator logs and re-raises."""
    caplog.set_level(logging.ERROR)

    @logger_module.log_exceptions("decorator test")
    def fn():
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        fn()
    assert any("RuntimeError" in r.getMessage() for r in caplog.records)
