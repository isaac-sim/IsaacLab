# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the terminal output of the native OVRTX messages.

A rejected setting leaves the messages in the terminal, so the message must not claim otherwise. OVRTX reads the
terminal level once, so only the first renderer of a process decides. These tests use a fake settings applier: no GPU,
no ovrtx runtime, no renderer.
"""

import logging

import pytest
from isaaclab_ov.renderers import ovrtx_native_log
from isaaclab_ov.renderers.ovrtx_native_log import prepare_native_log

pytestmark = pytest.mark.kitless

_LOG_FILE_PATH = "/tmp/isaaclab-ovrtx.log"

# The carb setting that keeps native messages below fatal out of the terminal.
_FATAL_ONLY_TERMINAL = "--/log/outputStreamLevel=Fatal"

# Only ever forwarded to the patched applier factory, so its contents never matter.
_CONFIG = object()


@pytest.fixture(autouse=True)
def _no_renderer_started(monkeypatch):
    """Start each test as if no OVRTX renderer started in this process."""
    monkeypatch.setattr(ovrtx_native_log, "_log_to_terminal", None)


def _install_applier(monkeypatch, has_extension: bool = True, accepted: bool = True) -> list[str]:
    """Patch the settings applier with a fake. Return the list of the settings it received."""
    applied = []

    def apply_setting(setting):
        applied.append(setting)
        return accepted

    monkeypatch.setattr(
        ovrtx_native_log, "acquire_settings_applier", lambda config: apply_setting if has_extension else None
    )
    return applied


def _later_choice_warning(caplog, log_to_terminal: bool | None) -> str | None:
    """Prepare a later renderer and return its warning about the first renderer's choice, or None."""
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=ovrtx_native_log.__name__):
        prepare_native_log(_CONFIG, _LOG_FILE_PATH, log_to_terminal)
    return caplog.records[0].getMessage() if caplog.records else None


@pytest.mark.parametrize(
    ("has_extension", "accepted", "level", "cause"),
    [
        (True, True, logging.INFO, None),
        (True, False, logging.WARNING, "rejected the terminal log level"),
        (False, False, logging.WARNING, "has no settings extension"),
    ],
    ids=["applied", "rejected", "no-extension"],
)
def test_prepare_native_log_names_the_log_file(monkeypatch, caplog, has_extension, accepted, level, cause):
    """Each outcome names the log file. Only an applied setting is reported as a terminal with fatal messages only.
    After a failure, the process keeps the native terminal output, so a later renderer that asks for the file only
    gets a warning.
    """
    applied = _install_applier(monkeypatch, has_extension, accepted)

    with caplog.at_level(logging.INFO, logger=ovrtx_native_log.__name__):
        prepare_native_log(_CONFIG, _LOG_FILE_PATH, log_to_terminal=False)

    assert applied == ([_FATAL_ONLY_TERMINAL] if has_extension else [])
    (record,) = caplog.records
    assert record.levelno == level
    assert _LOG_FILE_PATH in record.getMessage()
    assert ("prints only fatal messages to the terminal" in record.getMessage()) is accepted
    if cause:
        assert cause in record.getMessage()
    applied.clear()
    warning = _later_choice_warning(caplog, log_to_terminal=False)
    assert (warning is None) is accepted
    assert applied == []


@pytest.mark.parametrize(
    ("log_file_path", "log_to_terminal"), [(_LOG_FILE_PATH, True), ("", False)], ids=["requested", "no-log-file"]
)
def test_prepare_native_log_keeps_the_terminal_on_request_or_without_a_log_file(
    monkeypatch, caplog, log_file_path, log_to_terminal
):
    """The terminal keeps the messages when the configuration asks for it, or when no log file keeps them."""
    applied = _install_applier(monkeypatch)

    with caplog.at_level(logging.INFO, logger=ovrtx_native_log.__name__):
        prepare_native_log(_CONFIG, log_file_path, log_to_terminal)

    assert applied == []
    assert not caplog.records
    assert "first renderer chose log_to_terminal=True" in _later_choice_warning(caplog, log_to_terminal=False)


@pytest.mark.parametrize("first_to_terminal", [False, True])
def test_prepare_native_log_lets_the_first_renderer_decide(monkeypatch, caplog, first_to_terminal):
    """A later renderer cannot change the terminal output, so another choice only warns, and the same one is silent."""
    applied = _install_applier(monkeypatch)
    prepare_native_log(_CONFIG, _LOG_FILE_PATH, first_to_terminal)
    applied.clear()

    assert _later_choice_warning(caplog, first_to_terminal) is None
    warning = _later_choice_warning(caplog, not first_to_terminal)

    assert f"first renderer chose log_to_terminal={first_to_terminal}" in warning
    assert applied == []


def test_prepare_native_log_without_a_choice_keeps_the_terminal_and_warns_no_one(monkeypatch, caplog):
    """An OVXR session has no choice. If it starts first, a later camera renderer learns that its choice has no
    effect. If it starts later, it does not warn about a choice it never made.
    """
    applied = _install_applier(monkeypatch)
    prepare_native_log(_CONFIG, _LOG_FILE_PATH, log_to_terminal=None)

    assert "first renderer chose log_to_terminal=True" in _later_choice_warning(caplog, log_to_terminal=False)
    monkeypatch.setattr(ovrtx_native_log, "_log_to_terminal", None)
    prepare_native_log(_CONFIG, _LOG_FILE_PATH, log_to_terminal=False)
    assert _later_choice_warning(caplog, log_to_terminal=None) is None
    assert applied == [_FATAL_ONLY_TERMINAL]
