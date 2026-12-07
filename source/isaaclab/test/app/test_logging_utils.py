# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the console logging setup shared by Isaac Lab entry points and launchers."""

import contextlib
import io
import logging
import sys
import tempfile

import pytest

from isaaclab.app import logging_utils


@contextlib.contextmanager
def _isolated_root(monkeypatch: pytest.MonkeyPatch):
    """Run with a bare root logger and no ``--verbose`` / ``--info`` flags, then restore it.

    Entered inside the test body because pytest attaches its capture handlers to the root logger for
    each test phase, and those would count as another configured handler.
    """
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    monkeypatch.setattr(sys, "argv", ["prog"])
    root.handlers.clear()
    root.setLevel(logging.WARNING)
    try:
        yield root
    finally:
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)


def test_console_handlers_print_isaaclab_info_and_all_warnings(monkeypatch, capsys):
    """Isaac Lab INFO goes to stdout, other INFO is dropped, and warnings from any logger reach stderr."""
    with _isolated_root(monkeypatch) as root:
        # entry points and launch_simulation both configure logging in one process
        logging_utils.configure_console_logging()
        logging_utils.configure_console_logging()

        logging.getLogger("isaaclab.envs").info("env created")
        logging.getLogger("third_party").info("noise")
        logging.getLogger("third_party").warning("careful")

        # the root is lowered to create INFO records, but the level still comes from the flags
        assert root.level == logging.INFO
        assert logging_utils.resolve_python_logging_level() == logging.WARNING

    out, err = capsys.readouterr()
    assert out == "[INFO]: env created\n"
    assert err == "[WARNING]: careful\n"


@pytest.mark.parametrize("other_handler_first", [True, False], ids=["user_config", "kit_bridge"])
def test_other_handler_prints_warnings_once(monkeypatch, capsys, other_handler_first):
    """When another handler prints warnings, the stderr fallback is not added (or is removed) to avoid duplicates."""
    with _isolated_root(monkeypatch) as root:
        other = logging.StreamHandler(sys.stderr)
        other.setFormatter(logging.Formatter("other: %(message)s"))
        if other_handler_first:
            root.addHandler(other)
            logging_utils.configure_console_logging()
        else:
            # Kit flow: configured before Kit starts, then Kit's log bridge appears
            logging_utils.configure_console_logging()
            root.addHandler(other)
            logging_utils.apply_python_logging_level(logging.WARNING)
            logging_utils.ensure_console_handlers(logging.WARNING, fallback=False)

        logging.getLogger("isaaclab.envs").info("env created")
        logging.getLogger("third_party").warning("careful")

    out, err = capsys.readouterr()
    assert out == "[INFO]: env created\n"
    assert err == "other: careful\n"


def test_console_handlers_outlive_a_redirection(monkeypatch, capsys):
    """Handlers installed while output is redirected to a file keep printing after that file is closed."""
    with _isolated_root(monkeypatch):
        # explore.ipynb hides simulation output in a temporary file while launch_simulation installs the handlers
        with (
            tempfile.TemporaryFile(mode="w+") as logs,
            contextlib.redirect_stdout(logs),
            contextlib.redirect_stderr(logs),
        ):
            logging_utils.configure_console_logging()

        logging.getLogger("isaaclab.utils.assets").info("Loading local copy")
        logging.getLogger("third_party").warning("careful")

    out, err = capsys.readouterr()
    assert out == "[INFO]: Loading local copy\n"
    assert err == "[WARNING]: careful\n"


class _Terminal(io.StringIO):
    """A stream that reports a terminal, as stderr does in an interactive shell."""

    def isatty(self) -> bool:
        return True


@pytest.mark.parametrize("no_color", [False, True], ids=["terminal", "no_color"])
def test_warnings_and_errors_are_colored_on_a_terminal(monkeypatch, no_color):
    """On a terminal, warnings print in bold bright yellow and errors in bold bright red, unless ``NO_COLOR`` is set.

    test_console_handlers_print_isaaclab_info_and_all_warnings covers redirected output: its stderr is not a
    terminal and gets no escape codes.
    """
    terminal = _Terminal()
    monkeypatch.setattr(sys, "stderr", terminal)
    monkeypatch.setenv("TERM", "xterm-256color")
    if no_color:
        monkeypatch.setenv("NO_COLOR", "1")
    else:
        monkeypatch.delenv("NO_COLOR", raising=False)
    with _isolated_root(monkeypatch):
        logging_utils.configure_console_logging()
        logging.getLogger("third_party").warning("careful")
        logging.getLogger("third_party").error("broken")

    if no_color:
        assert terminal.getvalue() == "[WARNING]: careful\n[ERROR]: broken\n"
    else:
        assert terminal.getvalue() == "\033[1;93m[WARNING]: careful\033[0m\n\033[1;91m[ERROR]: broken\033[0m\n"
