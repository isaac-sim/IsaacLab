# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run one test process under a watchdog, and say why it stopped.

``tools/conftest.py`` hands :func:`run_watched` a pytest command. This module knows nothing about pytest
results; it only watches the process and returns a :class:`ProcessResult`:

* ``startup_hang``: neither Kit's ``KitLauncher initialization complete`` (stderr) nor pytest's ``collected``
  line (stdout) appeared within ``startup_deadline`` seconds.
* ``shutdown_hang``: the JUnit report appeared, but the process did not exit within :data:`SHUTDOWN_GRACE`
  seconds (Kit shutdown hangs). The report still holds the real verdicts.
* ``timeout``: the hard ``timeout`` elapsed.

Before killing a stuck process it asks for a stack of every thread (``tools/hang_dump.py``, signal ``SIGUSR1``)
and records system diagnostics, because ``SIGKILL`` leaves nothing to inspect afterwards. The whole process tree
is killed (process group on POSIX, ``taskkill /T`` on Windows), so an orphaned Kit cannot outlive its test.
"""

from __future__ import annotations

import contextlib
import os
import select
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

import hang_dump

SHUTDOWN_GRACE = 30
"""Seconds a process may keep running after its JUnit report appeared."""

HANG_DUMP_PASSES = 2
"""Stack dumps taken before a kill. Two identical dumps say the process is wedged, not slow."""

HANG_DUMP_GRACE = 3
"""Seconds allowed for each dump to be written."""

OUTPUT_BUDGET_BYTES = 5 * 1024 * 1024
"""Output above which echoing stops (and a passing run fails, see ``tools/conftest.py``)."""

OUTPUT_EXCERPT_BYTES = 64 * 1024
"""Bytes kept from each end of a stream when it is printed whole and over budget."""

_STARTED_MARKERS = (
    (1, b"collected "),  # stdout: pytest collection finished
    (1, b" workers ["),  # stdout: pytest-xdist workers finished collecting
    (2, b"KitLauncher initialization complete"),  # stderr: Kit finished booting
)

_PRINT_LOCK = threading.Lock()


@dataclass(frozen=True)
class WatchOptions:
    """How a process is watched, beyond its command and limits."""

    echo: bool = True
    """Stream output to the job log as it arrives. Off when several processes run at once; their output is then
    printed whole when each ends, so it does not interleave."""

    workers: int = 1
    """``pytest-xdist`` workers; a hang dump asks each worker for its stack too."""

    on_started: Callable[[], None] | None = None
    """Called once when the process finishes starting up."""


@dataclass
class ProcessResult:
    returncode: int
    stdout: bytes
    stderr: bytes
    kill_reason: str
    """``""`` for a normal exit, else ``startup_hang``, ``shutdown_hang`` or ``timeout``."""
    wall_time: float
    diagnostics: str
    """Hang stack dump and system tables, captured before a kill; ``""`` for a normal exit."""


def run_watched(
    cmd: list[str],
    *,
    env: dict,
    timeout: float,
    startup_deadline: float = 0,
    report_file: str = "",
    options: WatchOptions | None = None,
) -> ProcessResult:
    """Run ``cmd`` to completion or until a limit is hit, capturing all of its output."""
    options = options or WatchOptions()
    # bytearray: concatenating bytes would copy the whole buffer per read.
    out = {1: bytearray(), 2: bytearray()}
    start = time.monotonic()
    # A new session per process, so an orphaned Kit cannot SIGHUP the next test's group.
    process = subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0, start_new_session=True
    )
    pgid = None if os.name == "nt" else os.getpgid(process.pid)
    pipes = {1: process.stdout, 2: process.stderr}
    _make_non_blocking(pipes.values())

    started = startup_deadline <= 0
    shutdown_deadline = 0.0
    kill_reason = ""
    while process.poll() is None:
        echo = options.echo and len(out[1]) + len(out[2]) <= OUTPUT_BUDGET_BYTES
        _drain(pipes, out, echo)
        elapsed = time.monotonic() - start

        if not started and any(marker in out[stream] for stream, marker in _STARTED_MARKERS):
            started = True
            if options.on_started:
                options.on_started()
        if report_file and not shutdown_deadline and os.path.exists(report_file):
            shutdown_deadline = time.monotonic() + SHUTDOWN_GRACE

        if not started and elapsed > startup_deadline:
            kill_reason = "startup_hang"
        elif shutdown_deadline and time.monotonic() > shutdown_deadline:
            kill_reason = "shutdown_hang"
        elif elapsed > timeout:
            kill_reason = "timeout"
        if kill_reason:
            # System tables first: they record the process tree while the hung process is still in it.
            diagnostics = system_diagnostics()
            stacks = _dump_stacks(process, pipes, out, env, options.workers, echo)
            if stacks:
                diagnostics = f"{stacks}\n\n{diagnostics}"  # ahead of the tables, which get truncated first
            _kill_tree(process, pgid)
            _drain_to_eof(process, pipes, out, timeout=5)
            return ProcessResult(-1, bytes(out[1]), bytes(out[2]), kill_reason, time.monotonic() - start, diagnostics)

    _drain_to_eof(process, pipes, out, timeout=10)
    if pgid is not None:  # orphans (Kit, Isaac Sim) left by a test that exited
        with contextlib.suppress(OSError):
            os.killpg(pgid, signal.SIGKILL)
    return ProcessResult(process.returncode, bytes(out[1]), bytes(out[2]), "", time.monotonic() - start, "")


def print_whole(label: str, stdout: bytes, stderr: bytes) -> None:
    """Print one process's output as a single block (used when output was not echoed live)."""
    if len(stdout) + len(stderr) > OUTPUT_BUDGET_BYTES:
        stdout, stderr = _excerpt(stdout), _excerpt(stderr)
    with _PRINT_LOCK:
        sys.stdout.write(f"\n{'=' * 30} output of {label} {'=' * 30}\n")
        sys.stdout.flush()
        sys.stdout.buffer.write(stdout)
        sys.stdout.flush()
        sys.stderr.buffer.write(stderr)
        sys.stderr.flush()
        sys.stdout.write(f"{'=' * 30} end of {label} {'=' * 30}\n")
        sys.stdout.flush()


def system_diagnostics() -> str:
    """GPU, memory, cgroup, process tree and kernel log: what explains an OOM kill or a wedged driver."""
    sections = []

    def command(title: str, args: list[str], tail: int = 0) -> None:
        try:
            text = subprocess.run(args, capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception as error:  # diagnostics must never raise
            sections.append(f"--- {title} --- FAILED: {error}")
            return
        if text:
            sections.append(f"--- {title} ---\n" + ("\n".join(text.splitlines()[-tail:]) if tail else text))

    command("nvidia-smi", ["nvidia-smi"])
    keys = ("MemTotal", "MemFree", "MemAvailable", "Committed_AS", "SwapTotal", "SwapFree")
    with contextlib.suppress(OSError):
        with open("/proc/meminfo") as meminfo:
            sections.append("--- /proc/meminfo ---\n" + "".join(line for line in meminfo if line.startswith(keys)))
    cgroup = []
    for path in (
        "/sys/fs/cgroup/memory.current",
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory.events",
        "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
        "/sys/fs/cgroup/memory/memory.oom_control",
    ):
        with contextlib.suppress(OSError):
            with open(path) as handle:
                cgroup.append(f"{path}: {handle.read().strip()}")
    if cgroup:
        sections.append("--- cgroup memory ---\n" + "\n".join(cgroup))
    command("process tree (ps auxf)", ["ps", "auxf"])
    command("dmesg (last 30 lines)", ["dmesg", "-T"], tail=30)
    return "\n\n".join(sections)


# -- internals -------------------------------------------------------------------------------------------------------


def _make_non_blocking(pipes) -> None:
    if os.name == "nt":
        return  # Windows pipes are polled with PeekNamedPipe instead
    import fcntl

    for pipe in pipes:
        flags = fcntl.fcntl(pipe.fileno(), fcntl.F_GETFL)
        fcntl.fcntl(pipe.fileno(), fcntl.F_SETFL, flags | os.O_NONBLOCK)


def _drain(pipes: dict, out: dict, echo: bool, wait: float = 0.1) -> None:
    """Read what is available on the child's pipes (waiting up to ``wait`` s), echoing it if asked."""
    for stream in _readable(pipes, wait):
        with contextlib.suppress(OSError):
            chunk = pipes[stream].read(65536)
            if chunk:
                out[stream] += chunk
                if echo:
                    target = sys.stdout if stream == 1 else sys.stderr
                    target.buffer.write(chunk)
                    target.buffer.flush()


def _readable(pipes: dict, wait: float) -> list[int]:
    if os.name != "nt":
        fds = {pipe.fileno(): stream for stream, pipe in pipes.items()}
        return [fds[fd] for fd in select.select(list(fds), [], [], wait)[0]]
    # Windows cannot select() on pipes.
    deadline = time.monotonic() + wait
    while True:
        ready = [stream for stream, pipe in pipes.items() if _windows_pipe_readable(pipe.fileno())]
        if ready or time.monotonic() >= deadline:
            return ready
        time.sleep(0.01)


def _windows_pipe_readable(fd: int) -> bool:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    peek = ctypes.windll.kernel32.PeekNamedPipe
    peek.argtypes = (wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD) + (wintypes.LPDWORD,) * 3
    available = wintypes.DWORD()
    if not peek(msvcrt.get_osfhandle(fd), None, 0, None, ctypes.byref(available), None):
        return True  # broken pipe: the read returns EOF at once
    return available.value > 0


def _drain_to_eof(process, pipes: dict, out: dict, timeout: float) -> None:
    with contextlib.suppress(Exception):
        stdout, stderr = process.communicate(timeout=timeout)
        out[1] += stdout or b""
        out[2] += stderr or b""


def _kill_tree(process, pgid) -> None:
    if pgid is None:
        # Windows has no process groups; taskkill walks the tree from the test process.
        if subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True).returncode:
            with contextlib.suppress(OSError):
                process.kill()
        return
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        process.kill()


def _dump_stacks(process, pipes: dict, out: dict, env: dict, workers: int, echo: bool) -> str:
    """Ask the stuck process (and each xdist worker) for a stack of every thread; return the dumps as a section.

    The signal goes to the test process itself, not its group: a script the test launched has no handler and
    ``SIGUSR1`` would kill it. Workers are asked one at a time because they append to the same dump file.
    """
    dump_file = env.get(hang_dump.DUMP_PATH_ENV_VAR, "")
    if hang_dump.DUMP_SIGNAL is None or not dump_file:
        return ""
    targets = [process.pid] + (_child_pids(process.pid) if workers > 1 else [])
    dumps = []
    for _ in range(HANG_DUMP_PASSES):
        for pid in targets:
            start = hang_dump.size(dump_file)
            try:
                os.kill(pid, hang_dump.DUMP_SIGNAL)
            except OSError:
                continue
            deadline = time.monotonic() + HANG_DUMP_GRACE
            while time.monotonic() < deadline:  # keep draining, so a full pipe cannot block the handler
                _drain(pipes, out, echo)
            if dumped := hang_dump.read_since(dump_file, start):
                dumps.append(dumped if len(targets) == 1 else f"(pid {pid})\n{dumped}")
        if process.poll() is not None:
            break
    if not dumps:
        return ""
    body = "\n".join(f"----- dump {index} of {len(dumps)} -----\n{dump}" for index, dump in enumerate(dumps, 1))
    return f"=== HANG STACK DUMP (all threads) ===\n{body}"


def _child_pids(pid: int) -> list[int]:
    children = []
    for entry in os.listdir("/proc") if os.path.isdir("/proc") else []:
        if entry.isdigit():
            with contextlib.suppress(OSError, IndexError, ValueError):
                with open(f"/proc/{entry}/stat") as stat:
                    # The command name is parenthesized and may contain spaces; the parent PID follows it.
                    if int(stat.read().rsplit(")", 1)[1].split()[1]) == pid:
                        children.append(int(entry))
    return sorted(children)


def _excerpt(data: bytes) -> bytes:
    if len(data) <= 2 * OUTPUT_EXCERPT_BYTES:
        return data
    omitted = len(data) - 2 * OUTPUT_EXCERPT_BYTES
    return data[:OUTPUT_EXCERPT_BYTES] + f"\n... {omitted} bytes omitted ...\n".encode() + data[-OUTPUT_EXCERPT_BYTES:]
