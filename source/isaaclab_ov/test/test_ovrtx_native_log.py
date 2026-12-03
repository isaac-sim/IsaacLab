# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the native OVRTX messages that Isaac Lab prints through the log callback.

A broken setup prints every message twice or not at all, and a broken hold drops errors that explain a failure.
These tests use a fake native library and a fake settings applier: no GPU, no ovrtx runtime, no renderer.
"""

import contextlib
import ctypes
import logging
import types

import pytest
from isaaclab_ov.renderers import ovrtx_native_log
from isaaclab_ov.renderers.ovrtx_native_log import NativeMessageHold, prepare_native_log

pytestmark = pytest.mark.kitless

# The carb setting that keeps native messages below fatal out of the terminal.
TERMINAL_LEVEL_SETTING = "--/log/outputStreamLevel=Fatal"

_LOG_FILE_PATH = "/tmp/isaaclab-ovrtx.log"

# Only ever forwarded to the patched applier factory, so its contents never matter.
_CONFIG = object()


class _FakeLib:
    """Native log functions that record their calls in ``events``."""

    def __init__(self, events: list, accept_callback: bool):
        self.events = events
        self._accept_callback = accept_callback

    def ovrtx_set_log_callback(self, severity, channel_filter, callback, user_data):
        # ctypes accepts only a function pointer here, also to remove the callback.
        assert isinstance(callback, ovrtx_native_log._LogCallback)
        self.events.append("install" if callback else "remove")
        return types.SimpleNamespace(status=0 if self._accept_callback or not callback else 1)

    def ovrtx_flush_log(self, timeout):
        self.events.append("flush")
        return types.SimpleNamespace(status=0)


@pytest.fixture(autouse=True)
def _no_renderer_started(monkeypatch):
    """Start each test as if no OVRTX renderer started, and keep the test callbacks out of the exit handlers."""
    monkeypatch.setattr(ovrtx_native_log, "_log_to_terminal", None)
    monkeypatch.setattr(ovrtx_native_log, "_lib", None)
    monkeypatch.setattr(ovrtx_native_log, "_held", None)
    monkeypatch.setattr(ovrtx_native_log.atexit, "register", lambda function: None)


def _install_fakes(
    monkeypatch, *, has_extension=True, has_callback=True, accept_callback=True, accept_setting=True
) -> list[str]:
    """Patch the native entry points with fakes. Return the list of their calls."""
    events = []

    def apply_setting(setting):
        events.append(setting)
        return accept_setting

    monkeypatch.setattr(
        ovrtx_native_log, "acquire_settings_applier", lambda config: apply_setting if has_extension else None
    )
    monkeypatch.setattr(
        ovrtx_native_log, "_load_log_functions", lambda: _FakeLib(events, accept_callback) if has_callback else None
    )
    return events


def _send(severity: int, text: str, channel: str = "omni.rtx") -> None:
    """Call the callback like OVRTX does, with a message struct in native memory."""
    buffers = [ctypes.create_string_buffer(value.encode()) for value in (channel, text)]
    message = ovrtx_native_log._LogMessage(
        thisSize=ctypes.sizeof(ovrtx_native_log._LogMessage),
        severity=severity,
        channel=ovrtx_native_log._OvxString(ctypes.addressof(buffers[0]), len(channel)),
        message=ovrtx_native_log._OvxString(ctypes.addressof(buffers[1]), len(text)),
    )
    ovrtx_native_log._callback(ctypes.pointer(message), None)


def _later_choice_warning(caplog, log_to_terminal: bool | None) -> str | None:
    """Prepare a later renderer and return its warning about the first renderer's choice, or None."""
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=ovrtx_native_log.__name__):
        prepare_native_log(_CONFIG, _LOG_FILE_PATH, log_to_terminal)
    return caplog.records[0].getMessage() if caplog.records else None


def test_prepare_native_log_without_a_choice_keeps_the_terminal_and_warns_no_one(monkeypatch, caplog):
    """An OVXR session has no choice. If it starts first, a later camera renderer learns that its choice has no
    effect. If it starts later, it does not warn about a choice it never made.
    """
    events = _install_fakes(monkeypatch)
    prepare_native_log(_CONFIG, _LOG_FILE_PATH, log_to_terminal=None)

    assert "first renderer chose log_to_terminal=True" in _later_choice_warning(caplog, log_to_terminal=False)
    monkeypatch.setattr(ovrtx_native_log, "_log_to_terminal", None)
    prepare_native_log(_CONFIG, _LOG_FILE_PATH, log_to_terminal=False)
    assert _later_choice_warning(caplog, log_to_terminal=None) is None
    assert events == ["install", TERMINAL_LEVEL_SETTING]


def test_prepare_native_log_installs_the_callback_before_the_terminal_level(monkeypatch, caplog):
    """Without the callback, a fatal terminal level would hide every message. The info message names the log file."""
    events = _install_fakes(monkeypatch)

    with caplog.at_level(logging.INFO, logger=ovrtx_native_log.__name__):
        prepare_native_log(_CONFIG, _LOG_FILE_PATH, log_to_terminal=False)

    assert events == ["install", TERMINAL_LEVEL_SETTING]
    (record,) = caplog.records
    assert record.levelno == logging.INFO
    assert _LOG_FILE_PATH in record.getMessage()


@pytest.mark.parametrize(
    ("runtime", "expected_events", "cause"),
    [
        ({"accept_setting": False}, ["install", TERMINAL_LEVEL_SETTING, "remove"], "rejected the terminal log level"),
        ({"accept_callback": False}, ["install"], "has no log callback"),
        ({"has_callback": False}, [], "has no log callback"),
        ({"has_extension": False}, [], "has no settings extension"),
    ],
    ids=["level-rejected", "callback-rejected", "no-callback", "no-extension"],
)
def test_prepare_native_log_leaves_the_terminal_to_ovrtx_after_a_failure(
    monkeypatch, caplog, runtime, expected_events, cause
):
    """A failed step leaves the native terminal output on and no callback installed, so each message prints once."""
    events = _install_fakes(monkeypatch, **runtime)

    with caplog.at_level(logging.INFO, logger=ovrtx_native_log.__name__):
        prepare_native_log(_CONFIG, _LOG_FILE_PATH, log_to_terminal=False)

    assert events == expected_events
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert cause in record.getMessage()
    assert _LOG_FILE_PATH in record.getMessage()
    # The process keeps the native terminal output, so a later renderer that asks for the logger gets a warning.
    assert "first renderer chose log_to_terminal=True" in _later_choice_warning(caplog, log_to_terminal=False)


@pytest.mark.parametrize(("log_file_path", "log_to_terminal"), [(_LOG_FILE_PATH, True), ("", False)])
def test_prepare_native_log_keeps_the_terminal_on_request_or_without_a_log_file(
    monkeypatch, caplog, log_file_path, log_to_terminal
):
    """OVRTX prints to the terminal itself when the configuration asks for it, or when no log file keeps the
    messages.
    """
    events = _install_fakes(monkeypatch)

    with caplog.at_level(logging.INFO, logger=ovrtx_native_log.__name__):
        prepare_native_log(_CONFIG, log_file_path, log_to_terminal)

    assert events == []
    assert not caplog.records
    assert "first renderer chose log_to_terminal=True" in _later_choice_warning(caplog, log_to_terminal=False)


@pytest.mark.parametrize("first_to_terminal", [False, True])
def test_prepare_native_log_lets_the_first_renderer_decide(monkeypatch, caplog, first_to_terminal):
    """A later renderer cannot change the terminal output, so another choice only warns, and the same one is silent."""
    events = _install_fakes(monkeypatch)
    prepare_native_log(_CONFIG, _LOG_FILE_PATH, first_to_terminal)
    events.clear()

    with caplog.at_level(logging.INFO, logger=ovrtx_native_log.__name__):
        prepare_native_log(_CONFIG, _LOG_FILE_PATH, first_to_terminal)
        prepare_native_log(_CONFIG, _LOG_FILE_PATH, not first_to_terminal)

    assert events == []
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert f"first renderer chose log_to_terminal={first_to_terminal}" in record.getMessage()


def test_exit_handler_removes_the_callback(monkeypatch):
    """The callback must not run while the interpreter shuts down, so the exit handler removes it."""
    exit_handlers = []
    monkeypatch.setattr(ovrtx_native_log.atexit, "register", exit_handlers.append)
    events = _install_fakes(monkeypatch)
    prepare_native_log(_CONFIG, _LOG_FILE_PATH, log_to_terminal=False)

    for handler in exit_handlers:
        handler()

    assert events == ["install", TERMINAL_LEVEL_SETTING, "remove"]


def test_callback_prints_warnings_and_errors_with_their_channel(monkeypatch, caplog):
    """Warnings and errors print at once outside a hold. Fatal messages print only natively, so not twice."""
    _install_fakes(monkeypatch)
    prepare_native_log(_CONFIG, _LOG_FILE_PATH, log_to_terminal=False)

    with caplog.at_level(logging.WARNING, logger=ovrtx_native_log.__name__):
        _send(1, "Failed to execute RenderGraph on device 0.")
        _send(0, "Rendering failed.", channel="rtx.hydra")
        _send(2, "Device lost.")

    assert [(record.levelno, record.getMessage()) for record in caplog.records] == [
        (logging.ERROR, "[omni.rtx] Failed to execute RenderGraph on device 0."),
        (logging.WARNING, "[rtx.hydra] Rendering failed."),
    ]


@pytest.mark.parametrize(
    ("enabled", "fails", "printed"),
    [
        (True, False, ["after"]),
        (True, True, ["before", "after"]),
        (False, False, ["before", "after"]),
    ],
    ids=["recovered", "raised", "disabled"],
)
def test_native_message_hold_drops_the_failure_messages_only_after_a_recovery(
    monkeypatch, caplog, enabled, fails, printed
):
    """A hold drops the messages up to its last failure if the block recovers. Later messages and an exception
    print them.
    """
    events = _install_fakes(monkeypatch)
    prepare_native_log(_CONFIG, _LOG_FILE_PATH, log_to_terminal=False)
    events.clear()

    with caplog.at_level(logging.WARNING, logger=ovrtx_native_log.__name__):
        with pytest.raises(RuntimeError) if fails else contextlib.nullcontext():
            with NativeMessageHold(enabled=enabled) as hold:
                _send(1, "before")
                hold.mark_failure()
                _send(1, "after")
                # A held message prints only at the end of the hold.
                assert bool(caplog.records) is not enabled
                if fails:
                    raise RuntimeError("The renderer failed to produce a frame.")

    assert [record.getMessage() for record in caplog.records] == [f"[omni.rtx] {text}" for text in printed]
    # The hold waits for messages on their way before it counts or releases them.
    assert events == (["flush", "flush"] if enabled else [])
    assert ovrtx_native_log._held is None


def test_native_message_hold_ends_after_a_failed_flush(monkeypatch):
    """A failed flush must not leave the hold on, or every later message would stay out of the terminal."""
    _install_fakes(monkeypatch)
    prepare_native_log(_CONFIG, _LOG_FILE_PATH, log_to_terminal=False)

    def interrupted_flush():
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        with NativeMessageHold():
            monkeypatch.setattr(ovrtx_native_log, "_flush", interrupted_flush)

    assert ovrtx_native_log._held is None
