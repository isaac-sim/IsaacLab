# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the responsive console loading screen."""

import builtins
import errno
import logging
import os
import select
import subprocess
import sys
import textwrap
import time
import warnings
from io import BytesIO, StringIO, TextIOWrapper
from unittest.mock import Mock

import pytest
from rich.cells import cell_len
from rich.console import Console, RenderableType
from rich.text import Text

import isaaclab.sim as sim_utils
from isaaclab.app import loading_screen
from isaaclab.utils import assets

_ALT_SCREEN_ON = "\x1b[?1049h"
_ALT_SCREEN_OFF = "\x1b[?1049l"


@pytest.fixture(autouse=True)
def _local_greetings(monkeypatch):
    # These tests own console behavior; network and cache contracts are tested separately.
    greeting = Mock(logos=None)
    monkeypatch.setattr(loading_screen, "RemoteGreetings", lambda **kwargs: greeting)
    return greeting


def _render(display: RenderableType, width: int, color_system=None) -> str:
    stream = StringIO()
    Console(
        file=stream, width=width, color_system=color_system, force_terminal=color_system is not None, no_color=False
    ).print(display)
    return stream.getvalue()


@pytest.mark.parametrize(
    ("encoding", "columns", "drawn", "expected"),
    [
        ("cp932", 80, None, ("Isaac Lab ? train", "台車?")),
        ("utf-8", 130, 0, ("Isaac Lab · train", "台車🙂", "██")),
        ("cp1252", 100, -1, ("Isaac Lab · train", "???", "???????????????")),
        ("cp1252", 130, 0, ("Isaac Lab · train", "???", "???????")),
    ],
)
def test_redirected_summary_preserves_encodable_text(monkeypatch, encoding, columns, drawn, expected):
    with TextIOWrapper(BytesIO(), encoding=encoding, errors="strict") as stream, monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", stream)
        patch.setenv("COLUMNS", str(columns))
        patch.setattr(loading_screen.random, "choice", lambda options: options[drawn])
        screen = loading_screen.LoadingScreen(1, enabled=False, logo=drawn is not None)

        screen.summary("Isaac Lab · train", {"Task": "Isaac-Cartpole", "Description": "台車🙂"})

        output = Text.from_ansi(stream.buffer.getvalue().decode(encoding)).plain
        for text in expected:
            assert text in output
        assert "Isaac-Cartpole" in output
        assert stream.encoding == encoding
        assert stream.errors == "strict"


@pytest.mark.parametrize(
    ("terminal_width", "display_width"),
    [(4, 4), (5, 5), (79, 79), (80, 80), (129, 80), (130, 130), (150, 130)],
)
def test_display_reflows_at_responsive_boundaries(terminal_width: int, display_width: int):
    screen = loading_screen.LoadingScreen(2, enabled=True, logo=False)
    screen.summary("Run", {"Task": "Cartpole", "Description": "A long description that wraps cleanly."})
    screen.stage("Loading task")

    output = _render(screen._display, terminal_width)
    lines = output.splitlines()

    assert max(map(cell_len, lines)) <= display_width
    assert cell_len(lines[-1]) == display_width
    if terminal_width >= 79:
        assert "Loading task" in lines[-1]
        assert "cleanly." in output


def test_live_updates_refresh_after_releasing_state_lock():
    screen = loading_screen.LoadingScreen(2, enabled=True)
    lock_states: list[bool] = []

    class _RefreshProbe:
        def refresh(self) -> None:
            lock_states.append(screen._render_lock._is_owned())

    probe = _RefreshProbe()
    screen._live = probe

    screen.summary("Run", {"Task": "Cartpole"})
    screen.stage("Loading task")
    screen.set_activity("Loading assets")

    assert lock_states == [False, False, False]


class _OpenStringIO(StringIO):
    def close(self) -> None:
        pass


def _prepare_redirect(screen: loading_screen.LoadingScreen, monkeypatch: pytest.MonkeyPatch) -> _OpenStringIO:
    output = _OpenStringIO()
    monkeypatch.setenv("TERM", "xterm-256color")

    def redirect() -> None:
        screen._console = output
        screen._saved_fds = (-1, -1)

    def restore() -> str:
        screen._saved_fds = None
        return "hidden diagnostic\n"

    monkeypatch.setattr(screen, "_redirect", redirect)
    monkeypatch.setattr(screen, "_restore", restore)
    return output


def test_asset_progress_during_download_and_after_failure(monkeypatch, tmp_path):
    """A nested download keeps the active USD index visible and restores the scene activity on failure."""
    screen = loading_screen.LoadingScreen(1, enabled=True, logo=False)
    _prepare_redirect(screen, monkeypatch)

    def fail_download(url, target):
        stage, item = _render(screen._display, 80).splitlines()
        assert "Creating scene" in stage
        assert "Loading asset [1/2] object_2: green_bowl.usd" in item and "private" not in item
        raise FileNotFoundError("missing asset")

    monkeypatch.setattr(assets.tempfile, "gettempdir", lambda: str(tmp_path))
    monkeypatch.setattr(assets, "_ASSET_SOURCES", {})
    monkeypatch.setattr(assets, "_remote_copy", fail_download)
    bowl = sim_utils.UsdFileCfg(usd_path="https://example.org/props/green_bowl.usd?token=private")
    cfg = sim_utils.MultiAssetSpawnerCfg(
        assets_cfg=[bowl, sim_utils.SphereCfg(radius=0.1), bowl, bowl],
        spawn_paths=[None, "/World/Empty", "/World/Bowl1", "/World/Bowl2"],
    )
    with sim_utils.use_stage(sim_utils.create_new_stage(set_current=False)), screen:
        screen.stage("Creating environment")
        loading_screen.report_activity("Creating scene")
        with pytest.raises(FileNotFoundError, match="missing asset"):
            cfg.func("/World/object_2", cfg)
        restored = _render(screen._display, 80)
        assert "Creating scene" in restored and "Loading asset" not in restored
        screen.close()


def test_multi_usd_progress_in_plain_logs(tmp_path, caplog):
    """A large batch without a live screen logs milestones, not one line per file."""
    source = tmp_path / "cube.usda"
    source.write_text('#usda 1.0\n(defaultPrim = "Cube")\ndef Xform "Cube" {}\n')
    cfg = sim_utils.MultiUsdFileCfg(usd_path=[str(source)] * 20)
    with sim_utils.use_stage(sim_utils.create_new_stage(set_current=False)), caplog.at_level(logging.INFO):
        cfg.func("/World/asset_.*", cfg)

    updates = [message for message in caplog.messages if "Loading asset" in message]
    assert 0 < len(updates) <= 11
    assert "[1/20]" in updates[0] and "cube.usda" in updates[0]
    assert any("[10/20]" in message for message in updates)
    assert "[20/20]" in updates[-1]


def test_live_lifecycle_restores_normal_screen(monkeypatch: pytest.MonkeyPatch, _local_greetings):
    screen = loading_screen.LoadingScreen(2, enabled=True)
    screen._ascii_only = False
    output = _prepare_redirect(screen, monkeypatch)
    original_input = builtins.input

    with screen:
        screen.summary("Run", {"Task": "Cartpole"})
        screen.stage("Loading task")
        assert screen._rich_console is not None
        assert screen._rich_console.color_system == "truecolor"
        # A color continuing across artwork rows must not leak into the run summary.
        _local_greetings.logos = tuple(
            "\x1b[48;2;255;0;0m" + "\n".join([label.ljust(cols)] * 12) + "\x1b[0m"
            for label, cols in (("NARROW HOLIDAY", 24), ("WIDE HOLIDAY", 74))
        )
        for width, label in ((80, "NARROW HOLIDAY"), (130, "WIDE HOLIDAY")):
            text = Text.from_ansi(_render(screen._display, width, color_system="truecolor"))
            assert label in text.plain
            assert text.get_style_at_offset(Console(), text.plain.index("Task")).bgcolor is None
            for offset in (text.plain.index(label), text.plain.rindex(label)):
                assert text.get_style_at_offset(Console(), offset).bgcolor.get_truecolor() == (255, 0, 0)
        screen.close()

    rendered = output.getvalue()
    normal_screen = rendered.index(_ALT_SCREEN_OFF)

    assert _ALT_SCREEN_ON in rendered
    assert "Loading task" in rendered[:normal_screen]
    assert "%" in rendered[:normal_screen]
    assert rendered.rindex("Run") > normal_screen
    assert "NARROW HOLIDAY" in rendered[normal_screen:]
    assert "hidden diagnostic" not in rendered
    assert "Ready in" in rendered
    assert builtins.input is original_input


@pytest.mark.parametrize(("enabled", "logo"), [(True, False), (False, True)])
def test_hidden_greetings_do_not_start_remote_loading(monkeypatch: pytest.MonkeyPatch, enabled, logo):
    monkeypatch.setattr(
        loading_screen, "RemoteGreetings", Mock(side_effect=AssertionError("A hidden greeting started remote loading"))
    )
    screen = loading_screen.LoadingScreen(1, enabled=enabled, logo=logo)
    _prepare_redirect(screen, monkeypatch)
    with screen:
        screen.summary("Local run", {"Task": "Cartpole"})
        screen.close()


@pytest.mark.skipif(sys.platform == "win32", reason="Pseudo-terminals require POSIX.")
def test_interactive_input_shows_captured_context_before_waiting_for_answer():
    import pty

    script = textwrap.dedent("""\
        import builtins
        from isaaclab.app.loading_screen import LoadingScreen

        original_input = builtins.input
        with LoadingScreen(1, logo=False) as screen:
            screen.summary("Input QA", {"Task": "Terminal"})
            screen.stage("Launching")
            print("License context before the question.", flush=True)
            with LoadingScreen(1, enabled=False):
                answer = input("Accept terms? ")
            assert builtins.input is original_input
            print(f"Answer: {answer}", flush=True)
            screen.stage("Loading policy after answer")
            screen.summary("Post-prompt QA", {"Task": "Terminal"})
            screen.close()
        assert builtins.input is original_input
        print("Normal output restored.", flush=True)
        """)
    master, slave = pty.openpty()
    process = subprocess.Popen(
        [sys.executable, "-u", "-c", script],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env={**os.environ, "TERM": "xterm-256color"},
    )
    os.close(slave)
    output = bytearray()
    try:
        deadline = time.monotonic() + 10.0
        while b"Accept terms? " not in output and process.poll() is None and time.monotonic() < deadline:
            if select.select([master], [], [], 0.1)[0]:
                try:
                    chunk = os.read(master, 65536)
                except OSError as error:
                    if error.errno == errno.EIO:
                        break
                    raise
                output.extend(chunk)
        assert b"Accept terms? " in output, output[-1000:].decode(errors="replace")
        assert output.index(b"License context before the question.") < output.index(b"Accept terms? ")

        os.write(master, b"NO\n")
        assert process.wait(timeout=10.0) == 0
        while select.select([master], [], [], 0.1)[0]:
            try:
                chunk = os.read(master, 65536)
            except OSError as error:
                if error.errno == errno.EIO:
                    break
                raise
            if not chunk:
                break
            output.extend(chunk)
        assert b"Answer: NO" in output
        assert output.index(b"Loading policy after answer") > output.index(b"Answer: NO")
        assert output.index(b"Post-prompt QA") > output.index(b"Answer: NO")
        assert b"Normal output restored." in output
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10.0)
        os.close(master)


def test_shutdown_restores_output_when_live_rendering_fails(monkeypatch: pytest.MonkeyPatch):
    screen = loading_screen.LoadingScreen(1, enabled=True)
    _prepare_redirect(screen, monkeypatch)
    original_input = builtins.input
    restore = Mock(wraps=screen._restore)
    monkeypatch.setattr(screen, "_restore", restore)

    with pytest.raises(RuntimeError, match="render failed"):
        with screen:
            stop = screen._live.stop

            def fail_after_stop() -> None:
                stop()
                raise RuntimeError("render failed")

            monkeypatch.setattr(screen._live, "stop", fail_after_stop)
            screen.close()

    restore.assert_called_once_with()
    assert builtins.input is original_input


def test_redirect_uses_stream_swapping_on_platforms_without_descriptor_redirection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_stdout = _OpenStringIO()
    original_stderr = _OpenStringIO()
    monkeypatch.setattr(loading_screen.sys, "platform", "win32")
    monkeypatch.setattr(loading_screen.sys, "stdout", original_stdout)
    monkeypatch.setattr(loading_screen.sys, "stderr", original_stderr)
    logger = logging.getLogger("isaaclab.test_loading_screen")
    screen = loading_screen.LoadingScreen(1, enabled=True)

    screen._redirect()
    print("hidden output")
    # handlers created during startup bind the spool in place of the console streams
    out_handler = logging.StreamHandler(loading_screen.sys.stdout)
    err_handler = logging.StreamHandler(loading_screen.sys.stderr)
    logger.addHandler(out_handler)
    logger.addHandler(err_handler)
    assert screen._saved_fds is None
    assert screen._saved_streams == (original_stdout, original_stderr)

    try:
        assert screen._restore() == "hidden output\n"
        logger.warning("after startup")
    finally:
        logger.removeHandler(out_handler)
        logger.removeHandler(err_handler)
    assert screen._console is original_stdout
    assert loading_screen.sys.stdout is original_stdout
    assert loading_screen.sys.stderr is original_stderr
    assert original_stdout.getvalue() == "after startup\n"
    assert original_stderr.getvalue() == "after startup\n"


def _write_warnings_to_stderr(message, category, filename, lineno, file=None, line=None) -> None:
    """Stand in for the default hook, which pytest replaces with a recorder."""
    sys.stderr.write(f"{filename}:{lineno}: {category.__name__}: {message}\n")


def test_deprecation_warnings_survive_a_successful_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """A deprecation raised while startup output is spooled is shown through the restored hook on close."""
    console, stderr = _OpenStringIO(), _OpenStringIO()
    monkeypatch.setattr(loading_screen.sys, "stdout", console)
    monkeypatch.setattr(loading_screen.sys, "stderr", stderr)
    screen = loading_screen.LoadingScreen(1, enabled=True, logo=False)
    monkeypatch.setattr(screen, "_redirect", screen._redirect_streams)

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = _write_warnings_to_stderr
        hook = warnings.showwarning
        with screen:
            for _ in range(2):
                warnings.warn("old thing is deprecated", FutureWarning)  # repeats from one place are shown once
            warnings.warn("not a deprecation", UserWarning)
            screen.close()
        assert warnings.showwarning is hook  # restored before the block ends, which catch_warnings would mask

    assert stderr.getvalue().count("FutureWarning: old thing is deprecated") == 1
    assert "test_loading_screen.py" in stderr.getvalue()
    assert "not a deprecation" not in stderr.getvalue()
    assert "old thing is deprecated" not in console.getvalue()


def test_deprecation_warnings_survive_on_the_descriptor_redirect_path(capfd: pytest.CaptureFixture[str]) -> None:
    """The Linux path spools through file descriptors; the deprecation still reaches the console on close."""
    screen = loading_screen.LoadingScreen(1, enabled=True, logo=False)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = _write_warnings_to_stderr
        screen._redirect()
        warnings.warn("old thing is deprecated", FutureWarning)
        screen._shut_down(replay=False)

    assert "FutureWarning: old thing is deprecated" in capfd.readouterr().err


def test_failed_startup_replays_the_spool_without_a_second_deprecation_line(monkeypatch: pytest.MonkeyPatch) -> None:
    console, stderr = _OpenStringIO(), _OpenStringIO()
    monkeypatch.setattr(loading_screen.sys, "stdout", console)
    monkeypatch.setattr(loading_screen.sys, "stderr", stderr)
    screen = loading_screen.LoadingScreen(1, enabled=True, logo=False)
    monkeypatch.setattr(screen, "_redirect", screen._redirect_streams)

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = _write_warnings_to_stderr
        with pytest.raises(RuntimeError):
            with screen:
                warnings.warn("old thing is deprecated", FutureWarning)
                raise RuntimeError("startup failed")

    shown = console.getvalue() + stderr.getvalue()
    assert shown.count("old thing is deprecated") == 1  # replayed from the spool only
