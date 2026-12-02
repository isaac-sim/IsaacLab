# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for logging utilities."""

import logging
import os
import re
import tempfile
from types import SimpleNamespace

import pytest

import isaaclab.utils.logger as logger_module
from isaaclab.utils.logger import ColoredFormatter, RateLimitFilter, configure_logging

pytestmark = pytest.mark.unit


"""
Tests for the RateLimitFilter class.
"""


def test_warning_after_interval_passes(monkeypatch):
    """Test that duplicate WARNING messages are blocked within the interval and pass after it."""
    now = [100.0]
    monkeypatch.setattr(logger_module, "time", SimpleNamespace(time=lambda: now[0]))
    message = "Rate limited warning"
    filter_short = RateLimitFilter(interval_seconds=1)

    # First warning should pass
    record1 = logging.LogRecord(
        name="test",
        level=logging.WARNING,
        pathname="test.py",
        lineno=1,
        msg=message,
        args=(),
        exc_info=None,
    )
    assert filter_short.filter(record1) is True

    # Immediate duplicate should be blocked
    record2 = logging.LogRecord(
        name="test",
        level=logging.WARNING,
        pathname="test.py",
        lineno=2,
        msg=message,
        args=(),
        exc_info=None,
    )
    assert filter_short.filter(record2) is False

    # Advance the clock past the interval
    now[0] += 1.1

    # After interval, same message should pass again
    record3 = logging.LogRecord(
        name="test",
        level=logging.WARNING,
        pathname="test.py",
        lineno=3,
        msg=message,
        args=(),
        exc_info=None,
    )
    assert filter_short.filter(record3) is True

    # non-WARNING messages always pass through, however often they repeat
    for level in (logging.DEBUG, logging.INFO, logging.ERROR):
        record = logging.LogRecord("test", level, "test.py", 1, message, (), None)
        assert filter_short.filter(record) is True
        assert filter_short.filter(record) is True

    # the default interval is 5 seconds
    assert RateLimitFilter().interval == 5


def test_formatted_message_warnings():
    """Test rate limiting with formatted WARNING messages."""
    rate_limit_filter = RateLimitFilter(interval_seconds=2)
    # Test with string formatting
    record1 = logging.LogRecord(
        name="test",
        level=logging.WARNING,
        pathname="test.py",
        lineno=1,
        msg="Warning: value=%d",
        args=(42,),
        exc_info=None,
    )
    assert rate_limit_filter.filter(record1) is True

    # Same formatted message should be blocked
    record2 = logging.LogRecord(
        name="test",
        level=logging.WARNING,
        pathname="test.py",
        lineno=2,
        msg="Warning: value=%d",
        args=(42,),
        exc_info=None,
    )
    assert rate_limit_filter.filter(record2) is False

    # Different args create different message, should pass
    record3 = logging.LogRecord(
        name="test",
        level=logging.WARNING,
        pathname="test.py",
        lineno=3,
        msg="Warning: value=%d",
        args=(99,),
        exc_info=None,
    )
    assert rate_limit_filter.filter(record3) is True


"""
Tests for the configure_logging function.
"""


@pytest.mark.parametrize("custom_dir", [True, False], ids=["custom-dir", "default-temp-dir"])
def test_configure_logging_with_file(custom_dir):
    """File logging writes to the requested (or default temp) directory at DEBUG; reconfiguring releases it."""
    with tempfile.TemporaryDirectory() as temp_dir:
        log_dir = os.path.join(temp_dir, "custom_logs") if custom_dir else None
        expected_dir = log_dir or os.path.join(tempfile.gettempdir(), "isaaclab", "logs")
        logger = configure_logging(logging_level="INFO", save_logs_to_file=True, log_dir=log_dir)
        try:
            # Root logger level matches the requested level
            assert logger is logging.getLogger()
            assert logger.level == logging.INFO

            # Should have two handlers (stream + file)
            assert len(logger.handlers) == 2
            stream_handler, file_handler = logger.handlers
            assert isinstance(stream_handler, logging.StreamHandler)
            assert stream_handler.level == logging.INFO

            # The file handler always records DEBUG, regardless of the requested console level
            assert isinstance(file_handler, logging.FileHandler)
            assert file_handler.level == logging.DEBUG

            # The directory is created and holds the log file: isaaclab_YYYY-MM-DD_HH-MM-SS.log
            assert os.path.isdir(expected_dir)
            assert os.path.dirname(file_handler.baseFilename) == expected_dir
            pattern = r"isaaclab_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.log"
            assert re.match(pattern, os.path.basename(file_handler.baseFilename))
            if custom_dir:
                assert len([f for f in os.listdir(expected_dir) if f.startswith("isaaclab_")]) == 1
        finally:
            # Reconfiguring closes the replaced file handler, so the temporary directory can be removed
            # (an open file cannot be deleted on Windows). Running it in `finally` keeps a failed assertion
            # above from leaving the file open and masking the real failure with a PermissionError.
            log_path = getattr(logger.handlers[-1], "baseFilename", None)
            configure_logging(logging_level="DEBUG", save_logs_to_file=False)
            if not custom_dir and log_path and os.path.exists(log_path):
                os.remove(log_path)
        assert file_handler.stream is None


def test_configure_logging_removes_existing_handlers():
    """Test that configure_logging removes existing handlers."""
    # Get root logger and add a dummy handler
    root_logger = logging.getLogger()
    dummy_handler = logging.StreamHandler()
    root_logger.addHandler(dummy_handler)

    initial_handler_count = len(root_logger.handlers)
    assert initial_handler_count > 0

    # Setup logger should remove existing handlers
    logger = configure_logging(logging_level="INFO", save_logs_to_file=False)

    # Should only have the new handler, wired with the colored formatter and the warning rate limiter
    assert len(logger.handlers) == 1
    assert dummy_handler not in logger.handlers
    stream_handler = logger.handlers[0]
    assert isinstance(stream_handler.formatter, ColoredFormatter)
    assert any(isinstance(log_filter, RateLimitFilter) for log_filter in stream_handler.filters)


@pytest.mark.parametrize(
    "level, color",
    [
        (logging.INFO, "\033[0m"),
        (logging.WARNING, "\033[33m"),
        (logging.ERROR, "\033[31m"),
        (logging.CRITICAL, "\033[1;31m"),
    ],
)
def test_colored_formatter_wraps_each_level_in_its_color(level, color):
    record = logging.LogRecord("custom.logger", level, "test.py", 1, "msg", (), None)
    formatted = ColoredFormatter("%(name)s - %(levelname)s - %(message)s").format(record)
    assert formatted == f"{color}custom.logger - {logging.getLevelName(level)} - msg\033[0m"


def test_configure_logging_actual_logging():
    """Test that logger actually logs messages correctly."""
    import io

    # Capture stdout
    captured_output = io.StringIO()

    # Setup logger
    logger = configure_logging(logging_level="INFO", save_logs_to_file=False)

    # Temporarily redirect handler to captured output
    stream_handler = logger.handlers[0]
    assert isinstance(stream_handler, logging.StreamHandler)
    original_stream = stream_handler.stream  # type: ignore
    stream_handler.stream = captured_output  # type: ignore

    # Log some messages
    test_logger = logging.getLogger("test_module")
    test_logger.info("Test info message")
    test_logger.warning("Test warning message")
    test_logger.debug("Test debug message")  # Should not appear (level is INFO)

    # Restore original stream
    stream_handler.stream = original_stream  # type: ignore

    # Check output
    output = captured_output.getvalue()
    assert "Test info message" in output
    assert "Test warning message" in output
    assert "Test debug message" not in output  # DEBUG < INFO
    assert "INFO" in output
    assert "WARNING" in output
