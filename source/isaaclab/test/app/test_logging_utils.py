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
from pathlib import Path

import pytest

from isaaclab.app import logging_utils
from isaaclab.cli import utils as cli_utils
from isaaclab.utils.logger import configure_logging

pytestmark = [pytest.mark.unit, pytest.mark.kitless, pytest.mark.windows_ci]


@contextlib.contextmanager
def _isolated_root(monkeypatch: pytest.MonkeyPatch):
    """Run with a bare root logger and no ``--verbose`` / ``--info`` flags, then restore it.

    Entered inside the test body because pytest attaches its capture handlers to the root logger for
    each test phase, and those would count as another configured handler.
    """
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    monkeypatch.setattr(sys, "argv", ["prog"])
    # output that is not a terminal stays plain, unless the environment forces colors
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    root.handlers.clear()
    root.setLevel(logging.WARNING)
    try:
        yield root
    finally:
        for handler in root.handlers:
            handler.close()
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)


@pytest.mark.parametrize(("flag", "level"), [("info", logging.INFO), ("verbose", logging.DEBUG)])
def test_launcher_verbosity_limits_noisy_libraries(monkeypatch, caplog, flag, level) -> None:
    """Verbose launcher output keeps third-party diagnostics at warning level."""
    libraries = ("websockets", "matplotlib", "h5py")
    with _isolated_root(monkeypatch) as root:
        for name in libraries:
            caplog.set_level(logging.NOTSET, logger=name)
        logging_utils.configure_console_logging({flag: True})

        assert root.level == level
        for name in libraries:
            assert logging.getLogger(name).getEffectiveLevel() == logging.WARNING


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


@pytest.mark.parametrize("output", ["fallback", "configured", "cli"])
@pytest.mark.parametrize(
    ("terminal", "environment", "colored"),
    [
        pytest.param(True, {}, True, id="terminal"),
        pytest.param(False, {}, False, id="redirected"),
        pytest.param(True, {"NO_COLOR": "1"}, False, id="no-color"),
        pytest.param(True, {"TERM": "dumb"}, False, id="dumb-terminal"),
        pytest.param(False, {"FORCE_COLOR": "1"}, True, id="forced-redirected"),
        pytest.param(True, {"TERM": "dumb", "FORCE_COLOR": "1"}, True, id="forced-dumb-terminal"),
        pytest.param(False, {"NO_COLOR": "1", "FORCE_COLOR": "1"}, False, id="no-color-overrides-force"),
    ],
)
def test_console_color_policy(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    output: str,
    terminal: bool,
    environment: dict[str, str],
    colored: bool,
) -> None:
    """Console output honors terminal and environment settings while saved logs remain plain."""
    stream = io.StringIO()
    monkeypatch.setattr(stream, "isatty", lambda: terminal)
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(sys, "stderr", stream)
    with _isolated_root(monkeypatch) as root:
        monkeypatch.delenv("NO_COLOR", raising=False)
        monkeypatch.setenv("TERM", "xterm-256color")
        for name, value in environment.items():
            monkeypatch.setenv(name, value)

        if output == "cli":
            cli_utils.print_warning("careful", stream=stream)
            cli_utils.print_error("broken", stream=stream)
        else:
            if output == "fallback":
                logging_utils.configure_console_logging()
            else:
                configure_logging(log_dir=str(tmp_path))
            root.warning("careful")
            root.error("broken")

    console = stream.getvalue()
    for message in ("careful", "broken"):
        matching_lines = [line for line in console.splitlines() if message in line]
        assert len(matching_lines) == 1
        assert ("\033[" in matching_lines[0]) == colored
    if not colored:
        assert "\033[" not in console
    if output == "configured":
        banner = next(line for line in console.splitlines() if "Logging to file:" in line)
        assert ("\033[" in banner) == colored
        (log_file,) = tmp_path.glob("isaaclab_*.log")
        saved = log_file.read_text(encoding="utf-8")
        assert "careful" in saved and "broken" in saved
        assert "\033[" not in saved
