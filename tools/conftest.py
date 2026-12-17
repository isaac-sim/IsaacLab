# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import contextlib
import logging
import os
import re
import select
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace

import psutil
import pytest
import tomllib
from junitparser import Error, Failure, JUnitXml, Skipped, TestCase, TestSuite
from prettytable import PrettyTable

from isaaclab.test.utils import resolve_test_sim_device

# Local imports
import hang_dump  # isort: skip
import ovrtx_log  # isort: skip
import test_settings as test_settings  # isort: skip
from crash_journal import JOURNAL_ENV_VAR, create_crash_report  # isort: skip
from _file_scheduler import JobContext, TestFileJob, run_test_files  # isort: skip

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def pytest_ignore_collect(collection_path, config):
    # Skip collection and run each test script individually
    return True


COLD_CACHE_BUFFER = 700
"""Extra seconds granted to the first camera-enabled test for cold shader compilation.

Only the first test using ``enable_cameras=True`` gets the extension; by the time
it finishes, the on-disk shader cache is populated and later tests are fast.
"""

STARTUP_DEADLINE = 120
"""Seconds to wait for Kit launch or pytest collection before declaring a
startup hang.

The Kit launcher prints ``[ISAACLAB] KitLauncher initialization complete`` to
``sys.__stderr__`` (never suppressed) when Kit finishes initializing, and pytest
prints ``collected N items`` to stdout after collection (``N workers [M items]``
under ``pytest-xdist``, once every worker has collected).  If none appears
within this deadline the process is treated as hung.  Kit startup can exceed
60 s on cold CI workers, so this catches real startup hangs without killing
legitimate slow launches.
"""

TEST_JOBS_ENV_VAR = "TEST_JOBS"
"""Environment variable naming how many test-file slots a run may use at once; unset or ``1`` runs files one by one.

Each file still runs in its own pytest process. A file listed in :data:`test_settings.PYTEST_WORKERS` holds
several slots and splits its tests across that many ``pytest-xdist`` workers, one in
:data:`test_settings.EXCLUSIVE_TESTS` holds them all, and any other file holds one. See
``tools/_file_scheduler.py`` for the scheduling rules.
"""

STARTUP_HANG_RETRIES = 2
"""Number of times to retry a test that hangs during startup before giving up."""

OVRTX_LOG_DIR = "tests/ovrtx-logs"
"""Where each test's renderer log and dumps are saved whole, relative to the workspace root.

Under ``tests/`` alongside the JUnit reports, because that is what CI collects as a job artifact. The
reports themselves quote only a bounded tail of the log and nothing else the renderer wrote; this is the
copy a diagnosis reads when that tail is not enough.
"""

HANG_DUMP_DIR = "tests/hang-dumps"
"""Where each test file's stack dump is written, relative to the workspace root.

Under ``tests/`` alongside the JUnit reports and the renderer logs, because that is what CI collects as a
job artifact. The reports carry the dump too, but ``_get_diagnostics`` truncates them to 10 000 characters
and a Kit process has enough threads to exceed that; this is the whole dump.
"""

TIMEOUT_RETRIES = 0
"""Number of times to retry a test that reaches its hard timeout before giving up."""

OUTPUT_BUDGET_BYTES = 5 * 1024 * 1024
"""Output above which a passing test file fails.

Test files print at most a few hundred kilobytes. Output that grows with environment or step count stalls
any reader slower than the test, such as a benchmark harness relaying it line by line.
"""

CAPTURED_OUTPUT_ENV_VAR = "ISAACLAB_TEST_CAPTURED_OUTPUT"
"""Environment variable naming the file the repo-root ``conftest.py`` appends passing tests' captured output to.

pytest prints that output only for a failing test, so it never reaches the streams this runner reads.
"""

OUTPUT_EXCERPT_BYTES = 64 * 1024
"""Bytes printed from each end of a stream when the output is over :data:`OUTPUT_BUDGET_BYTES`, keeping it out of
the job log."""

SHUTDOWN_GRACE_PERIOD = 30
"""Seconds to wait for clean exit after the JUnit XML report file appears.

When a test completes and writes its JUnit report, the subprocess may hang
during ``SimulationApp.close()`` or Kit shutdown.  Rather than wasting the
full hard timeout, we give the process a short grace period to exit, then
kill it.  The test results are taken from the report file (pass/fail), not
from the kill.
"""

HANG_DUMP_PASSES = 2
"""Number of stack dumps requested from a hung process before it is killed.

One dump says where the process is; two taken seconds apart say whether it is
moving.  Identical stacks are what distinguishes a wedged process from a slow
one, which the runner cannot tell from wall clock alone.
"""

HANG_DUMP_GRACE = 3
"""Seconds spent collecting each dump.

``faulthandler`` writes its dump from inside the signal handler, so this only
has to cover signal delivery and the write itself.  It is spent solely on runs
that are already failing.
"""

EXIT_TESTS_FAILED = 1
"""Exit code for a run that completed with at least one failing assertion."""

EXIT_CRASHED = 20
"""Exit code for a run where a test process died without writing its report."""

EXIT_TIMEOUT = 21
"""Exit code for a run where a test reached its hard timeout."""

EXIT_STARTUP_HANG = 22
"""Exit code for a run where a test never finished starting up."""

EXIT_CODE_LABELS = {
    0: "all tests passed",
    EXIT_TESTS_FAILED: "test failures",
    EXIT_CRASHED: "crashed process",
    EXIT_TIMEOUT: "timeout",
    EXIT_STARTUP_HANG: "startup hang",
}
"""Label for each exit code, printed with the result summary."""


def resolve_exit_code(num_failing: int, num_timeout: int, num_crashed: int, num_startup_hang: int) -> int:
    """Return the exit code for a finished run, based on how it failed.

    A crashed process, a hang and a failing assertion have different owners, so
    each reports its own code rather than a shared ``1``; the code alone is then
    enough to route a red job.  When a run hits more than one, the code reports
    the outcome that proved the least: a process that died never reached the
    assertion a failing test did.  ``1`` still means failing assertions, so
    callers that only check for a non-zero code are unaffected.

    Args:
        num_failing: Test files that ran and reported a failing assertion.
        num_timeout: Test files killed at their hard timeout.
        num_crashed: Test files whose process exited without writing a report.
        num_startup_hang: Test files killed before startup finished.

    Returns:
        ``0`` when nothing failed, otherwise the code for the highest-precedence
        mode present: crash, then timeout, then startup hang, then assertion.
    """
    if num_crashed:
        return EXIT_CRASHED
    if num_timeout:
        return EXIT_TIMEOUT
    if num_startup_hang:
        return EXIT_STARTUP_HANG
    if num_failing:
        return EXIT_TESTS_FAILED
    return 0


def _readable(fds, timeout):
    """Return the pipes in ``fds`` that a read would not block on, waiting up to ``timeout`` seconds for one."""
    if os.name != "nt":
        return select.select(fds, [], [], timeout)[0]
    # Windows cannot select() on pipes, so poll each one instead.
    deadline = time.monotonic() + timeout
    while not (ready := [fd for fd in fds if _pipe_readable(fd)]) and time.monotonic() < deadline:
        time.sleep(0.01)
    return ready


def _pipe_readable(fd):
    """Return whether the Windows pipe ``fd`` holds output or its writer has closed it."""
    import ctypes
    import msvcrt
    from ctypes import wintypes

    peek = ctypes.windll.kernel32.PeekNamedPipe
    peek.argtypes = (
        wintypes.HANDLE,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.LPDWORD,
        wintypes.LPDWORD,
        wintypes.LPDWORD,
    )
    available = wintypes.DWORD()
    if not peek(msvcrt.get_osfhandle(fd), None, 0, None, ctypes.byref(available), None):
        return True  # broken pipe: the read returns EOF at once
    return available.value > 0


def _kill_process_tree(process, pgid):
    """Kill the test process and every process it started (Kit, Isaac Sim)."""
    if pgid is None:
        # Windows has no process groups; taskkill walks the tree from the test process instead.
        result = subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False)
        if result.returncode != 0:
            with contextlib.suppress(OSError):
                process.kill()
        return
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        process.kill()


def _drain_ready_output(process, stdout_fd, stderr_fd, timeout=0.1, echo=True):
    """Read whatever is readable on the child's pipes, echoing it as it arrives.

    Args:
        process: The child being read from.
        stdout_fd: Read end of the child's stdout, already non-blocking.
        stderr_fd: Read end of the child's stderr, already non-blocking.
        timeout: Seconds to wait for either pipe to become readable.
        echo: Whether to echo what was read to this process's own streams.

    Returns:
        Tuple of ``(stdout_bytes, stderr_bytes)`` read in this pass.  When
        ``echo`` is set, both are echoed to this process's own streams before
        being returned, so output reaches the job log while the test is still
        running.
    """
    stdout_chunk = b""
    stderr_chunk = b""
    try:
        ready_fds = _readable([stdout_fd, stderr_fd], timeout)

        for fd in ready_fds:
            with contextlib.suppress(OSError):
                if fd == stdout_fd:
                    chunk = process.stdout.read(1024)
                    if chunk:
                        stdout_chunk += chunk
                        if echo:
                            sys.stdout.buffer.write(chunk)
                            sys.stdout.buffer.flush()
                elif fd == stderr_fd:
                    chunk = process.stderr.read(1024)
                    if chunk:
                        stderr_chunk += chunk
                        if echo:
                            sys.stderr.buffer.write(chunk)
                            sys.stderr.buffer.flush()
    except OSError:
        time.sleep(timeout)
    return stdout_chunk, stderr_chunk


@dataclass(frozen=True)
class _CaptureOptions:
    """How a test process is watched, beyond its command and limits."""

    echo: bool = True
    """Stream the process's output to the job log as it arrives. Off when files run concurrently, whose output
    would interleave; each pass's output is then printed whole once it ends."""

    workers: int = 1
    """``pytest-xdist`` workers the process splits into; a hang dump asks each of them for a stack as well."""

    on_started: Callable[[], None] | None = None
    """Called once the process has finished starting up, i.e. reached pytest collection."""

    progress_timeout: float = 0
    """If > 0, seconds the process's crash journal may go without a record before it times out."""


def _test_jobs() -> int:
    """Return the number of test-file slots :data:`TEST_JOBS_ENV_VAR` allows, at least 1."""
    try:
        return max(1, int(os.environ.get(TEST_JOBS_ENV_VAR, "") or 1))
    except ValueError:
        logger.warning(f"Ignoring non-integer {TEST_JOBS_ENV_VAR}={os.environ[TEST_JOBS_ENV_VAR]!r}")
        return 1


_OUTPUT_LOCK = threading.Lock()
"""Serializes printing whole passes' output, so concurrently finishing files do not interleave in the job log."""


def _excerpt(data: bytes) -> bytes:
    """Return ``data``, or only its two ends around an omission marker when it is longer than both."""
    if len(data) <= 2 * OUTPUT_EXCERPT_BYTES:
        return data
    omitted = len(data) - 2 * OUTPUT_EXCERPT_BYTES
    return data[:OUTPUT_EXCERPT_BYTES] + f"\n... {omitted} bytes omitted ...\n".encode() + data[-OUTPUT_EXCERPT_BYTES:]


def _describe_output_flood(output_size: int, streams: tuple[bytes, ...]) -> str:
    """Return why output of ``output_size`` bytes fails the budget, quoting its most repeated nonblank line."""
    counts = Counter()
    for data in streams:
        # Digits vary per environment and step; masking them groups one log statement under one line.
        counts.update(re.sub(rb"\d+", b"N", line) for line in data.splitlines() if line.strip())
    msg = f"printed {output_size / 2**20:.1f} MiB, over the {OUTPUT_BUDGET_BYTES / 2**20:.0f} MiB output budget"
    if counts:
        line, count = counts.most_common(1)[0]
        msg += f"; most repeated line ({count}x): {line[:300].decode('utf-8', errors='replace')}"
    return msg


def _print_captured_output(label, options, stdout_data, stderr_data):
    """Print one process's captured output in a single block, unless it was already echoed as it arrived."""
    if options.echo:
        return
    if len(stdout_data) + len(stderr_data) > OUTPUT_BUDGET_BYTES:
        stdout_data, stderr_data = _excerpt(stdout_data), _excerpt(stderr_data)
    with _OUTPUT_LOCK:
        sys.stdout.write(f"\n{'=' * 30} output of {label} {'=' * 30}\n")
        sys.stdout.flush()
        sys.stdout.buffer.write(stdout_data)
        sys.stdout.flush()
        sys.stderr.buffer.write(stderr_data)
        sys.stderr.flush()
        sys.stdout.write(f"{'=' * 30} end of {label} {'=' * 30}\n")
        sys.stdout.flush()


def _test_process_running(process: subprocess.Popen) -> bool:
    """Keep the POSIX session leader unreaped until its group has been cleaned up.

    Popen.poll() reaps the child on exit. That would let the OS reuse its ID for
    an unrelated process group before we finish collecting output.
    """
    if os.name == "nt":
        return process.poll() is None
    if hasattr(os, "waitid") and hasattr(os, "WNOWAIT"):
        return os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None
    return psutil.Process(process.pid).status() != psutil.STATUS_ZOMBIE


def _request_stack_dump(target: psutil.Process, leader: psutil.Process) -> bool:
    """Only signal the original test process and its direct workers in the test group."""
    descriptor = None
    try:
        if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
            # Pin the target before checking its identity so an exit cannot redirect the signal.
            descriptor = os.pidfd_open(target.pid)
        if target is not leader and (target.ppid() != leader.pid or os.getpgid(target.pid) != leader.pid):
            return False
        if descriptor is None:
            target.send_signal(hang_dump.DUMP_SIGNAL)
        elif target.is_running():
            signal.pidfd_send_signal(descriptor, hang_dump.DUMP_SIGNAL)
        else:
            return False
        return True
    except (psutil.Error, OSError):
        return False
    finally:
        if descriptor is not None:
            os.close(descriptor)


def _dump_hung_process_stacks(process, stdout_fd, stderr_fd, env, options):
    """Ask a hung process for a stack of every thread, and collect what it writes.

    Sends :data:`hang_dump.DUMP_SIGNAL`, which ``tools/hang_dump.py`` registers with ``faulthandler`` in the
    test process.  See that module for why the dump cannot be triggered with ``SIGTERM``, ``SIGABRT``, or a
    Python-level :mod:`signal` handler, and why it lands in a file rather than on the process's stderr.

    The signal goes to the test process itself rather than its group.  The handler is registered there, and
    a standalone script the test launched as a grandchild has no handler -- ``SIGUSR1`` would simply kill it,
    losing it from the process tree the caller has already recorded.  Under ``pytest-xdist`` the tests run in
    the worker processes, the controller's direct children, so each worker is asked in turn as well; one at
    a time, because they all append to the same dump file.

    Args:
        process: The hung child.
        stdout_fd: Read end of the child's stdout, already non-blocking.
        stderr_fd: Read end of the child's stderr, already non-blocking.
        env: Environment the child was started with, read for the dump file it was told to write.
        options: How the child is watched: its ``pytest-xdist`` worker count and whether to echo its output.

    Returns:
        Tuple of ``(dump_section, stdout_data, stderr_data)``.  *dump_section* is a report section, or
        ``""`` when the process wrote nothing -- the case when it is wedged somewhere the signal cannot be
        delivered, or died before it could answer.  The two bytearrays are whatever the child wrote to its own
        streams while being dumped, and belong in the captured output either way.
    """
    stdout_data = bytearray()
    stderr_data = bytearray()
    dumps = []

    dump_file = env.get(hang_dump.DUMP_PATH_ENV_VAR, "")
    if hang_dump.DUMP_SIGNAL is None or not dump_file:
        return "", stdout_data, stderr_data

    # Keep the original process identities across passes. psutil checks PID reuse before signaling.
    leader = psutil.Process(process.pid)
    targets = [leader]
    if options.workers > 1:
        with contextlib.suppress(psutil.Error):
            targets.extend(leader.children())

    for _ in range(HANG_DUMP_PASSES):
        for target in targets:
            # Only this request's share of the file is the dump it asked for.
            start = hang_dump.size(dump_file)
            if not _request_stack_dump(target, leader):
                continue

            # Keep draining while the handler runs, so a full pipe cannot be what stops it answering.
            deadline = time.time() + HANG_DUMP_GRACE
            while time.time() < deadline:
                stdout_chunk, stderr_chunk = _drain_ready_output(process, stdout_fd, stderr_fd, echo=options.echo)
                stdout_data += stdout_chunk
                stderr_data += stderr_chunk

            if dumped := hang_dump.read_since(dump_file, start):
                dumps.append(dumped if len(targets) == 1 else f"(pid {target.pid})\n{dumped}")
        # exit early if the process died
        if not _test_process_running(process):
            break

    if not dumps:
        return "", stdout_data, stderr_data

    body = "\n".join(f"----- dump {index} of {len(dumps)} -----\n{dump}" for index, dump in enumerate(dumps, start=1))
    return f"=== HANG STACK DUMP (all threads) ===\n{body}", stdout_data, stderr_data


def capture_test_output_with_timeout(cmd, timeout, env, startup_deadline=0, report_file="", options=None):
    """Run a command with timeout and capture all output while streaming in real-time.

    Args:
        cmd: Command to execute.
        timeout: Maximum wall-clock seconds before the process is killed.
        env: Environment variables for the subprocess.
        startup_deadline: If > 0, the process is killed early when neither
            ``KitLauncher initialization complete`` (stderr) nor ``collected``
            (stdout) appears within this many seconds.
        report_file: Path to the JUnit XML report file.  When set, the process
            is given only :data:`SHUTDOWN_GRACE_PERIOD` seconds to exit after
            the file appears on disk.
        options: How the process is watched. Defaults to :class:`_CaptureOptions`.

    Returns:
        Tuple of ``(returncode, stdout_bytes, stderr_bytes, kill_reason,
        wall_time, pre_kill_diag)``.  *kill_reason* is ``""`` for normal exits,
        ``"timeout"`` for hard timeouts, ``"startup_hang"`` when the process
        did not reach pytest collection in time, or ``"shutdown_hang"`` when
        the test completed but the process hung during shutdown.
    """
    options = options or _CaptureOptions()
    # Grown in place: concatenating immutable bytes copies the whole buffer per read, quadratic in the output.
    stdout_data = bytearray()
    stderr_data = bytearray()
    process = None

    try:
        # Each test gets its own session so orphaned Kit/Isaac Sim child
        # processes cannot send SIGHUP to the next test's process group.
        process = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            universal_newlines=False,
            start_new_session=True,
        )
        pgid = None if os.name == "nt" else os.getpgid(process.pid)

        stdout_fd = process.stdout.fileno()
        stderr_fd = process.stderr.fileno()

        try:
            import fcntl

            for fd in [stdout_fd, stderr_fd]:
                flags = fcntl.fcntl(fd, fcntl.F_GETFL)
                fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
        except ImportError:
            pass

        start_time = time.time()
        started = False
        shutdown_deadline = 0.0

        while _test_process_running(process):
            elapsed = time.time() - start_time
            # Past the budget, output is still captured but no longer echoed, also while stacks are dumped.
            echo = options.echo and len(stdout_data) + len(stderr_data) <= OUTPUT_BUDGET_BYTES

            if not started and (
                b"KitLauncher initialization complete" in stderr_data
                or b"collected " in stdout_data
                or b" workers [" in stdout_data
            ):
                started = True
                if options.on_started is not None:
                    options.on_started()
            startup_done = started or startup_deadline <= 0

            if report_file and not shutdown_deadline and os.path.exists(report_file):
                shutdown_deadline = time.time() + SHUTDOWN_GRACE_PERIOD

            kill_reason = None
            if not startup_done and elapsed > startup_deadline:
                kill_reason = "startup_hang"
            elif shutdown_deadline and time.time() > shutdown_deadline:
                kill_reason = "shutdown_hang"
            # Progress is timed from collection, the journal's first record; startup has its own deadline.
            elif elapsed > timeout or (
                options.progress_timeout
                and os.path.exists(env[JOURNAL_ENV_VAR])
                and time.time() - os.path.getmtime(env[JOURNAL_ENV_VAR]) > options.progress_timeout
            ):
                kill_reason = "timeout"

            if kill_reason:
                # Diagnostics first: they record the process tree while the hung process is still in it.
                pre_kill_diag = _capture_system_diagnostics()

                # Ask the process where it is stuck before killing it -- SIGKILL below cannot be caught,
                # so this is the only chance to get a stack out of it.
                hang_stacks, dump_stdout, dump_stderr = _dump_hung_process_stacks(
                    process, stdout_fd, stderr_fd, env, replace(options, echo=echo)
                )
                stdout_data += dump_stdout
                stderr_data += dump_stderr
                if hang_stacks:
                    # Ahead of the system tables, which _get_diagnostics truncates off the end.
                    pre_kill_diag = f"{hang_stacks}\n\n{pre_kill_diag}"

                _kill_process_tree(process, pgid)
                try:
                    remaining_stdout, remaining_stderr = process.communicate(timeout=5)
                    stdout_data += remaining_stdout
                    stderr_data += remaining_stderr
                except subprocess.TimeoutExpired:
                    pass
                wall_time = time.time() - start_time
                return -1, bytes(stdout_data), bytes(stderr_data), kill_reason, wall_time, pre_kill_diag

            stdout_chunk, stderr_chunk = _drain_ready_output(process, stdout_fd, stderr_fd, echo=echo)
            stdout_data += stdout_chunk
            stderr_data += stderr_chunk

        # The leader has exited but still reserves its group ID. Stop any remaining
        # workers before communicate() reaps it, including those holding our pipes open.
        if pgid is not None:
            _kill_process_tree(process, pgid)

        # Drain any output the process wrote before or just after exiting.
        try:
            remaining_stdout, remaining_stderr = process.communicate(timeout=10)
            stdout_data += remaining_stdout
            stderr_data += remaining_stderr
        except Exception:
            pass

        wall_time = time.time() - start_time
        return process.returncode, bytes(stdout_data), bytes(stderr_data), "", wall_time, ""

    except Exception as e:
        if process is not None and process.poll() is None:
            process.kill()
            with contextlib.suppress(Exception):
                rem_out, rem_err = process.communicate(timeout=5)
                stdout_data += rem_out
                stderr_data += rem_err
        stdout_data += f"\n[capture error: {e}]\n".encode()
        return -1, bytes(stdout_data), bytes(stderr_data), "", 0.0, ""


_SIGNAL_DESCRIPTIONS = {
    1: "SIGHUP — session leader exit or orphaned process cleanup",
    6: "SIGABRT",
    9: "SIGKILL — likely OOM killed",
    11: "SIGSEGV — segmentation fault",
    15: "SIGTERM",
}


def _signal_description(sig):
    """Return a human-readable description for a process killed by a signal."""
    base = f"Process killed by signal {sig}"
    desc = _SIGNAL_DESCRIPTIONS.get(sig)
    return f"{base} ({desc})" if desc else base


def _create_error_report(prefix, file_name, message, details):
    """Create a JUnit XML error report for a test that failed to produce its own.

    Returns a :class:`JUnitXml` object ready to be written to disk.
    """
    suite_name = os.path.splitext(file_name)[0]
    suite = TestSuite(name=f"{prefix}_{suite_name}")
    case = TestCase(name="test_execution", classname=suite_name)
    error = Error(message=message)
    error.text = details
    case.result = error
    suite.add_testcase(case)
    report = JUnitXml()
    report.add_testsuite(suite)
    return report


def _make_crash_pass_result(
    journal_file,
    prefix,
    pass_file_label,
    message,
    details,
    report_file,
    result,
    wall_time,
    fallback_time_elapsed=0.0,
):
    """Persist and return the pass result for a run that produced no JUnit report.

    Prefers a report rebuilt from the crash journal so the real per-test verdicts survive, and
    falls back to the single-entry :func:`_create_error_report` only when the run died before
    journaling anything (a true startup hang, or an old image without the journaling conftest).
    """
    rebuilt = create_crash_report(journal_file, os.path.splitext(pass_file_label)[0], message, details)
    if rebuilt is None:
        report = _create_error_report(prefix, pass_file_label, message, details)
        counters = {"errors": 1, "failures": 0, "skipped": 0, "tests": 1, "time_elapsed": fallback_time_elapsed}
        culprit = None
        logger.warning(f"🔎 {pass_file_label}: no crash journal, reporting a single {prefix} entry")
    else:
        report, counters, culprit = rebuilt
        logger.info(
            f"🔎 {pass_file_label}: recovered {counters['tests']} test result(s) from the crash journal"
            f" ({counters['failures']} failed, {counters['skipped']} not run);"
            f" blamed {culprit or 'session shutdown (all tests completed teardown)'}"
        )

    # The blamed test died before the fixture that saves its renderer output could run, leaving the one
    # test in the run whose output is worth reading as the one missing from the artifact. Named after the
    # test alone, as the fixture names its own, so the two sit together. Saved whole because the per-test
    # offsets went with the process, and suppressed because a report matters more than an artifact.
    blamed = culprit.rpartition("::")[2] if culprit else pass_file_label
    with contextlib.suppress(OSError):
        ovrtx_log.save_output(os.path.abspath(OVRTX_LOG_DIR), blamed)

    report.write(report_file)
    return (
        report,
        {
            "errors": counters["errors"],
            "failures": counters["failures"],
            "skipped": counters["skipped"],
            "tests": counters["tests"],
            "result": result,
            "time_elapsed": counters["time_elapsed"],
            "wall_time": wall_time,
        },
        True,
    )


def _make_missing_report_result(
    *,
    journal_file,
    prefix,
    pass_file_label,
    log_label,
    report_file,
    returncode,
    kill_reason,
    stdout_data,
    stderr_data,
    wall_time,
    pre_kill_diag="",
):
    """Build the ``CRASHED`` pass result for a run that exited without writing a JUnit report.

    Shared by the initial invocation and the fresh-process retries: a retry that dies before
    ``pytest_sessionfinish`` has no report of its own, and reusing the previous attempt's results
    would report the run as merely failed and lose the test that took the process down.

    ``pre_kill_diag`` carries the hang stack dump when the process was killed rather than crashed,
    which is the case for a fresh-process retry that hung instead of dying.
    """
    if kill_reason:
        reason = f"Process killed ({kill_reason}) before it produced a report"
    elif returncode < 0:
        reason = _signal_description(-returncode)
    else:
        reason = f"Process exited with code {returncode} but produced no report"
    diag = _get_diagnostics(pre_kill_diag)
    logger.warning(f"⚠️  {log_label}: {reason}")
    logger.info(diag)

    details = f"{reason}\n\n=== SYSTEM DIAGNOSTICS ===\n{diag}\n\n"
    if stdout_data:
        details += "=== STDOUT (last 2000 chars) ===\n"
        details += stdout_data.decode("utf-8", errors="replace")[-2000:] + "\n"
    if stderr_data:
        details += "=== STDERR (last 2000 chars) ===\n"
        details += stderr_data.decode("utf-8", errors="replace")[-2000:] + "\n"
    # The process died before it could replay anything, so this tail is the only renderer output.
    details += ovrtx_log.format_log_section(ovrtx_log.LOG_PATH, pass_file_label)

    return _make_crash_pass_result(
        journal_file,
        prefix,
        pass_file_label,
        reason,
        details,
        report_file,
        "CRASHED",
        wall_time,
    )


def _get_diagnostics(pre_kill_diag=""):
    """Return system diagnostics, truncated to 10 000 chars."""
    diag = pre_kill_diag or _capture_system_diagnostics()
    if len(diag) > 10000:
        diag = diag[:10000] + "\n... (truncated)"
    return diag


def _capture_system_diagnostics():
    """Capture system diagnostics (GPU, memory, processes) for crash investigation.

    All errors are caught and reported inline so this never raises.
    """
    sections = []

    try:
        r = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10)
        if r.stdout:
            sections.append(f"--- nvidia-smi ---\n{r.stdout.strip()}")
    except Exception as e:
        sections.append(f"--- nvidia-smi --- FAILED: {e}")

    try:
        with open("/proc/meminfo") as f:
            lines = f.readlines()
        keys = ("MemTotal", "MemFree", "MemAvailable", "Committed_AS", "SwapTotal", "SwapFree")
        relevant = [line.strip() for line in lines if any(line.startswith(k) for k in keys)]
        if relevant:
            sections.append("--- /proc/meminfo ---\n" + "\n".join(relevant))
    except Exception as e:
        sections.append(f"--- /proc/meminfo --- FAILED: {e}")

    cgroup_lines = []
    for path in (
        "/sys/fs/cgroup/memory.current",
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory.events",
        "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
        "/sys/fs/cgroup/memory/memory.oom_control",
    ):
        try:
            with open(path) as f:
                cgroup_lines.append(f"{path}: {f.read().strip()}")
        except FileNotFoundError:
            pass
        except Exception as e:
            cgroup_lines.append(f"{path}: FAILED ({e})")
    if cgroup_lines:
        sections.append("--- cgroup memory ---\n" + "\n".join(cgroup_lines))

    try:
        r = subprocess.run(["ps", "auxf"], capture_output=True, text=True, timeout=5)
        if r.stdout:
            sections.append(f"--- process tree (ps auxf) ---\n{r.stdout.strip()}")
    except Exception as e:
        sections.append(f"--- process tree --- FAILED: {e}")

    try:
        r = subprocess.run(["dmesg", "-T"], capture_output=True, text=True, timeout=5)
        if r.stdout:
            lines = r.stdout.strip().split("\n")
            sections.append("--- dmesg (last 30 lines) ---\n" + "\n".join(lines[-30:]))
    except Exception:
        pass

    return "\n\n".join(sections)


def _slugify_test_path(test_path):
    """Encode a test path as a flat queue entry name.

    The queue uses one file per pending test. Slashes are not legal inside a
    filename, so we encode the relative path by replacing ``/`` with ``__``.
    The decoder is :func:`_unslugify_queue_entry`.
    """
    return test_path.replace("/", "__")


def _unslugify_queue_entry(entry_name):
    """Reverse of :func:`_slugify_test_path`."""
    return entry_name.replace("__", "/")


def _queue_shard():
    """Name of this shard's ``inflight/`` and ``done/`` subdirs in the work queue.

    ``ISAACLAB_TEST_QUEUE_SHARD`` when set, so two shards testing the same device index on
    different physical GPUs report separately; otherwise the shard's device, e.g. ``cuda-1``.
    """
    return os.environ.get("ISAACLAB_TEST_QUEUE_SHARD") or resolve_test_sim_device().replace(":", "-")


def _claim_queued_file(queue_dir):
    """Atomically claim one pending test from the work-queue directory.

    The queue is a directory of files (one per pending test); the shard claims
    one by renaming it from ``queue/`` into its private ``inflight/cuda-N/``.
    POSIX rename is atomic on the same filesystem, so two shards racing on the
    same source file are serialized by the kernel: exactly one rename succeeds,
    the other gets ``FileNotFoundError`` and tries the next entry.

    On success, the test's queue entry is now sitting in ``inflight/cuda-N/``;
    the caller is expected to move it to ``done/cuda-N/`` after the per-test
    pytest invocation exits with a clean result, leaving anything still in
    ``inflight/`` at job-end as recoverable evidence of a crashed test.

    Args:
        queue_dir: Path to the shared work-queue root. Must contain a
            ``queue/`` subdir (pending entries) and an ``inflight/<shard>/``
            subdir for this shard (claim destination).

    Returns:
        The decoded test path for the claimed file, or ``None`` when the
        queue is empty.
    """
    shard = _queue_shard()
    pending_dir = os.path.join(queue_dir, "queue")
    inflight_dir = os.path.join(queue_dir, "inflight", shard)
    os.makedirs(inflight_dir, exist_ok=True)

    # Listdir is intentionally not cached: another shard may have just removed
    # an entry we'd otherwise try. We pay one listdir per claim attempt; with
    # N≤20 entries this is microseconds.
    try:
        entries = sorted(os.listdir(pending_dir))
    except FileNotFoundError:
        return None

    for entry in entries:
        src = os.path.join(pending_dir, entry)
        dst = os.path.join(inflight_dir, entry)
        try:
            os.rename(src, dst)
        except FileNotFoundError:
            # Lost the race for this entry; another shard claimed it first.
            # Continue to the next entry in our (potentially stale) listing.
            continue
        except OSError:
            # Any other rename failure (e.g. permission) is a hard error.
            raise
        return _unslugify_queue_entry(entry)

    return None


def _mark_queued_file_done(queue_dir, test_path):
    """Move a successfully-completed claim from ``inflight/cuda-N/`` to ``done/cuda-N/``.

    Called by the test runner after a per-file pytest invocation exits cleanly.
    The inflight residual is what the post-run reconciler uses to detect
    crashed shards: anything still in ``inflight/`` at job-end is an orphan.
    """
    shard = _queue_shard()
    entry = _slugify_test_path(test_path)
    src = os.path.join(queue_dir, "inflight", shard, entry)
    dst_dir = os.path.join(queue_dir, "done", shard)
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, entry)
    # Suppress: already moved (idempotent) or the runner crashed before we
    # could mark done — the reconciler catches the second case.
    with contextlib.suppress(FileNotFoundError):
        os.rename(src, dst)


def _queued_files(queue_dir):
    """Yield files claimed from the shared work queue until it is empty."""
    while True:
        claimed = _claim_queued_file(queue_dir)
        if claimed is None:
            return
        yield claimed


def _case_result_status(case):
    """Return the summary status for a JUnit test case."""
    case_results = list(case.result) if case.result else []
    if not case_results:
        return "passed"
    if any(isinstance(r, Failure) for r in case_results):
        return "FAILED"
    if any(isinstance(r, Error) for r in case_results):
        return "ERROR"
    if any(isinstance(r, Skipped) for r in case_results):
        return "skipped"
    return "passed"


def _collect_case_results(report):
    """Return per-test-case name, classname, time, and status for every case in ``report``."""
    return [
        {
            "name": case.name or "",
            "classname": case.classname or "",
            "time": float(case.time or 0.0),
            "result": _case_result_status(case),
        }
        for suite in report
        for case in suite
    ]


def _read_test_report(report_file, file_name):
    """Read a pytest JUnit report and return its summary fields."""
    report = JUnitXml.fromfile(report_file)
    for suite in report:
        if suite.name == "pytest":
            suite.name = os.path.splitext(file_name)[0]
    report.write(report_file)

    errors = int(report.errors) if report.errors is not None else 0
    failures = int(report.failures) if report.failures is not None else 0
    skipped = int(report.skipped) if report.skipped is not None else 0
    tests = int(report.tests) if report.tests is not None else 0
    time_elapsed = float(report.time) if report.time is not None else 0.0
    return report, errors, failures, skipped, tests, time_elapsed


@dataclass
class _PassContext:
    """Inputs shared across all pytest invocations for a single test file.

    Attributes:
        test_file: Absolute path to the test file being driven.
        file_name: Basename of ``test_file`` (used for JUnit naming).
        workspace_root: Repository root; passed to pytest's ``--config-file``.
        ci_marker: Optional pytest marker expression. When set, adds the
            ``-m <ci_marker>`` selector (e.g. ``isaacsim_ci``, ``windows_ci``,
            ``arm_ci``); when falsy, no marker filter is applied.
        timeout: Per-pass hard timeout in seconds.
        startup_deadline: Per-pass startup-hang deadline in seconds.
        env: Environment passed to the pytest subprocess.
        inject_shard_select: Whether to load the multi-GPU ``mgpu_shard_select``
            plugin in the pytest subprocess; true only on a non-default-GPU shard.
        pytest_targets: Test file or node IDs passed to the pytest subprocess.
        capture: How each pytest subprocess is watched, including its ``pytest-xdist`` worker count.
    """

    test_file: str
    file_name: str
    workspace_root: str
    ci_marker: str | None
    timeout: int
    startup_deadline: int
    env: dict
    inject_shard_select: bool
    pytest_targets: list[str]
    capture: _CaptureOptions


_RESULT_PRIORITY = {
    "STARTUP_HANG": 5,
    "CRASHED": 4,
    "TIMEOUT": 3,
    "FAILED": 2,
    "passed (shutdown hanged)": 1,
    "passed (module skipped)": 0,
    "passed (no tests selected)": 0,
    "passed": 0,
}


def _merge_pass_status(prev: dict | None, new: dict) -> dict:
    """Merge per-pass status dicts into a single per-file entry.

    Counters (``errors``, ``failures``, ``skipped``, ``tests``,
    ``time_elapsed``, ``wall_time``) are summed. ``result`` becomes the more
    severe of the two via :data:`_RESULT_PRIORITY`.
    """
    if prev is None:
        return new
    return {
        "errors": prev["errors"] + new["errors"],
        "failures": prev["failures"] + new["failures"],
        "skipped": prev["skipped"] + new["skipped"],
        "tests": prev["tests"] + new["tests"],
        "time_elapsed": prev["time_elapsed"] + new["time_elapsed"],
        "wall_time": prev["wall_time"] + new["wall_time"],
        "cases": prev.get("cases", []) + new.get("cases", []),
        "result": prev["result"]
        if _RESULT_PRIORITY.get(prev["result"], 0) >= _RESULT_PRIORITY.get(new["result"], 0)
        else new["result"],
    }


def _make_failed_pass_result(
    prefix: str,
    pass_file_label: str,
    message: str,
    report_file: str,
    stdout_data: bytes,
    stderr_data: bytes,
    time_elapsed: float,
    wall_time: float,
    report: JUnitXml | None = None,
    tests: int = 0,
    skipped: int = 0,
) -> tuple[JUnitXml, dict, bool]:
    """Append and persist a synthetic failure without discarding existing results."""
    details = message + "\n\n"
    if stdout_data:
        details += "=== STDOUT (last 5000 chars) ===\n"
        details += stdout_data.decode("utf-8", errors="replace")[-5000:] + "\n"
    if stderr_data:
        details += "=== STDERR (last 5000 chars) ===\n"
        details += stderr_data.decode("utf-8", errors="replace")[-5000:] + "\n"
    if report is None:
        report = JUnitXml()
    report += _create_error_report(prefix, pass_file_label, message, details)
    report.write(report_file)
    return (
        report,
        {
            "errors": 1,
            "failures": 0,
            "skipped": skipped,
            "tests": tests + 1,
            "result": "FAILED",
            "time_elapsed": time_elapsed,
            "wall_time": wall_time,
        },
        True,
    )


def _run_one_pass(
    ctx: _PassContext,
    k_expr: str | None,
    suffix: str,
) -> tuple[JUnitXml | None, dict, bool]:
    """Drive one pytest subprocess for ``ctx.test_file`` and return its results.

    Args:
        ctx: Static per-file context (paths, timeouts, env).
        k_expr: Optional ``-k`` selector. ``None`` means no selector (default
            single-pass invocation).
        suffix: Suffix appended to the JUnit report filename, e.g. ``"-cpu"``
            or ``""`` for the unsplit default.

    Returns:
        A 3-tuple ``(xml_report, status_dict, was_failure)``:
            * ``xml_report``: parsed JUnit XML, or ``None`` if the pass produced
              no report (e.g. startup hang).
            * ``status_dict``: per-pass counters compatible with the entries
              currently appended to ``test_status``.
            * ``was_failure``: whether the pass should add ``ctx.test_file`` to
              the ``failed_tests`` list.
    """
    pass_file_label = f"{ctx.file_name}{suffix}"
    # Slug the full test path (not just the basename) into the report filename so
    # two concurrent shards running same-basename files (e.g.
    # ``isaaclab_newton/.../test_articulation.py`` vs
    # ``isaaclab_isaacsim/.../test_articulation.py``) don't write to the same path
    # inside the shared ``/workspace/isaaclab`` mount and trigger false
    # shutdown_hang detections in sibling shards via the report-file existence check.
    # A Windows drive colon would name an alternate data stream instead of a file.
    report_slug = str(ctx.test_file).replace("/", "__").replace("\\", "__").replace(":", "")
    report_file = f"tests/test-reports-{report_slug}{suffix}.xml"
    # Crash-durable progress log. pytest writes its JUnit XML only at session end, so this is
    # the only record of what passed, failed, and was in flight when a run dies before that.
    #
    # Absolute, because the repo-root conftest reopens this path from inside the test process on
    # every journal write. A test that changes directory (``monkeypatch.chdir``, or any fixture
    # that does the same) would otherwise send its verdicts to a journal under the temporary cwd
    # and, once teardown restored the cwd, resume writing to this one — so the rebuilt report
    # would show a test that ran and passed as never having been reached.
    journal_file = os.path.abspath(f"tests/test-journal-{report_slug}{suffix}.jsonl")
    # pytest creates the report directory in ``pytest_sessionfinish``, which a crashed run never
    # reaches; without this the journal's first write fails and ``_journal_write`` swallows it.
    os.makedirs(os.path.dirname(journal_file), exist_ok=True)
    # Absolute for the same reason, and a file rather than the process's stderr because pytest captures
    # at the fd level: a dump written to fd 2 is discarded with the rest of the captured output when the
    # process is killed, which is the only case it is ever written in.
    hang_dump_file = os.path.abspath(os.path.join(HANG_DUMP_DIR, f"test-hangdump-{report_slug}{suffix}.log"))
    # The child opens this path directly, so the directory has to exist before it starts.
    os.makedirs(os.path.dirname(hang_dump_file), exist_ok=True)
    # Outside tests/, which CI uploads: it holds every passing test's output, and is removed once read.
    captured_output_file = os.path.join(tempfile.gettempdir(), f"isaaclab-captured-output-{report_slug}{suffix}.log")
    pass_env = {
        **ctx.env,
        JOURNAL_ENV_VAR: journal_file,
        hang_dump.DUMP_PATH_ENV_VAR: hang_dump_file,
        CAPTURED_OUTPUT_ENV_VAR: captured_output_file,
        # Absolute for the same reason as the journal: the test process saves its renderer log from
        # inside a fixture, so a test that changed directory would leave the artifact under the
        # temporary cwd.
        ovrtx_log.LOG_DIR_ENV_VAR: os.path.abspath(OVRTX_LOG_DIR),
    }

    cmd = [
        sys.executable,
        "-m",
        "pytest",
        # Keep pytest capture enabled so Kit startup logs are only shown for failed tests.
        "-v",  # per-test names in the log: if a file hangs, the last name pinpoints the culprit
        "--no-header",
        "--show-capture=all",
        f"--config-file={ctx.workspace_root}/pyproject.toml",
        f"--junitxml={report_file}",
        "--tb=short",
    ]
    if ctx.inject_shard_select:
        # multi-GPU lane test-selection plugin (importable via the PYTHONPATH set in
        # run_individual_tests); deselects out-of-scope device variants on a shard.
        cmd += ["-p", "mgpu_shard_select"]
    if ctx.ci_marker:
        cmd += ["-m", ctx.ci_marker]
    if ctx.capture.workers > 1:
        cmd += ["-n", str(ctx.capture.workers)]
    if k_expr is not None:
        cmd += ["-k", k_expr]
    cmd += ctx.pytest_targets

    # -- Run with retry on startup hang or hard timeout -----------------
    returncode, stdout_data, stderr_data, kill_reason = -1, b"", b"", ""
    wall_time, pre_kill_diag = 0.0, ""
    total_wall_time = 0.0
    startup_hang_attempts = 0
    timeout_attempts = 0
    while True:
        # Clear the renderer log too: read after the subprocess dies, it is the only renderer output a
        # crash, hang, or timeout reports, and a leftover would be attributed to the wrong run.
        for stale_file in (report_file, journal_file, hang_dump_file, captured_output_file, ovrtx_log.LOG_PATH):
            with contextlib.suppress(FileNotFoundError):
                os.remove(stale_file)

        returncode, stdout_data, stderr_data, kill_reason, wall_time, pre_kill_diag = capture_test_output_with_timeout(
            cmd,
            ctx.timeout,
            pass_env,
            startup_deadline=ctx.startup_deadline,
            report_file=report_file,
            options=ctx.capture,
        )
        _print_captured_output(pass_file_label, ctx.capture, stdout_data, stderr_data)
        total_wall_time += wall_time
        # Output of passing tests, which pytest captured and never printed to the streams above.
        captured_data = b""
        with contextlib.suppress(FileNotFoundError):
            with open(captured_output_file, "rb") as file:
                captured_data = file.read()
            os.remove(captured_output_file)

        has_report = os.path.exists(report_file)

        if kill_reason == "startup_hang" and startup_hang_attempts < STARTUP_HANG_RETRIES:
            startup_hang_attempts += 1
            logger.warning(
                f"⚠️  {ctx.test_file}{suffix}: startup hang detected after {ctx.startup_deadline}s"
                f" (attempt {startup_hang_attempts}/{STARTUP_HANG_RETRIES + 1}), retrying..."
            )
            if stderr_data:
                logger.info(
                    f"=== STDERR (last 5000 chars) ===\n{stderr_data.decode('utf-8', errors='replace')[-5000:]}"
                )
            diag = pre_kill_diag or _capture_system_diagnostics()
            if len(diag) > 10000:
                diag = diag[:10000] + "\n... (truncated)"
            logger.info(diag)
            continue

        if kill_reason == "timeout" and not has_report and timeout_attempts < TIMEOUT_RETRIES:
            timeout_attempts += 1
            logger.warning(
                f"⚠️  {ctx.test_file}{suffix}: timeout detected after {ctx.timeout}s"
                f" (attempt {timeout_attempts}/{TIMEOUT_RETRIES + 1}), retrying..."
            )
            if stdout_data:
                logger.info(
                    f"=== STDOUT (last 5000 chars) ===\n{stdout_data.decode('utf-8', errors='replace')[-5000:]}"
                )
            if stderr_data:
                logger.info(
                    f"=== STDERR (last 5000 chars) ===\n{stderr_data.decode('utf-8', errors='replace')[-5000:]}"
                )
            diag = pre_kill_diag or _capture_system_diagnostics()
            if len(diag) > 10000:
                diag = diag[:10000] + "\n... (truncated)"
            logger.info(diag)
            continue
        break

    wall_time = total_wall_time

    # -- Resolve result from kill_reason and report file ----------------
    has_report = os.path.exists(report_file)

    if kill_reason == "startup_hang":
        diag = _get_diagnostics(pre_kill_diag)
        logger.warning(f"⚠️  {ctx.test_file}{suffix}: startup hang after {STARTUP_HANG_RETRIES + 1} attempt(s)")
        logger.info(diag)
        ovrtx_log_section = ovrtx_log.format_log_section(ovrtx_log.LOG_PATH, pass_file_label)

        msg = f"Startup hang after {ctx.startup_deadline}s (retried {STARTUP_HANG_RETRIES} time(s))"
        details = f"{msg}\n\n=== SYSTEM DIAGNOSTICS ===\n{diag}\n\n"
        if stderr_data:
            details += "=== STDERR (last 5000 chars) ===\n"
            details += stderr_data.decode("utf-8", errors="replace")[-5000:] + "\n"
        if stdout_data:
            details += "=== STDOUT (last 2000 chars) ===\n"
            details += stdout_data.decode("utf-8", errors="replace")[-2000:] + "\n"
        details += ovrtx_log_section

        return _make_crash_pass_result(
            journal_file,
            "startup_hang",
            pass_file_label,
            msg,
            details,
            report_file,
            "STARTUP_HANG",
            wall_time,
        )

    if kill_reason == "timeout" and not has_report:
        diag = _get_diagnostics(pre_kill_diag)
        logger.warning(f"Test {ctx.test_file}{suffix} timed out after {wall_time:.1f} seconds...")
        logger.info(diag)
        ovrtx_log_section = ovrtx_log.format_log_section(ovrtx_log.LOG_PATH, pass_file_label)

        msg = f"Timeout after {wall_time:.1f} seconds (file budget {ctx.timeout}s; retried {timeout_attempts} time(s))"
        details = f"{msg}\n\n=== SYSTEM DIAGNOSTICS ===\n{diag}\n\n"
        if stdout_data:
            details += "=== STDOUT (last 5000 chars) ===\n"
            details += stdout_data.decode("utf-8", errors="replace")[-5000:] + "\n"
        if stderr_data:
            details += "=== STDERR (last 5000 chars) ===\n"
            details += stderr_data.decode("utf-8", errors="replace")[-5000:] + "\n"
        details += ovrtx_log_section

        return _make_crash_pass_result(
            journal_file,
            "timeout",
            pass_file_label,
            msg,
            details,
            report_file,
            "TIMEOUT",
            wall_time,
            fallback_time_elapsed=ctx.timeout,
        )

    if not has_report:
        return _make_missing_report_result(
            journal_file=journal_file,
            prefix="crash",
            pass_file_label=pass_file_label,
            log_label=f"{ctx.test_file}{suffix}",
            report_file=report_file,
            returncode=returncode,
            kill_reason=kill_reason,
            stdout_data=stdout_data,
            stderr_data=stderr_data,
            wall_time=wall_time,
            pre_kill_diag=pre_kill_diag,
        )

    # -- Report file exists: parse actual test results -----------------
    if kill_reason in ("shutdown_hang", "timeout"):
        logger.warning(
            f"⚠️  {ctx.test_file}{suffix}: shutdown hanged (killed after {wall_time:.0f}s, test had completed)"
        )

    try:
        report, errors, failures, skipped, tests, time_elapsed = _read_test_report(report_file, pass_file_label)
    except Exception as e:
        logger.error(f"Error reading test report {report_file}: {e}")
        return (
            None,
            {
                "errors": 1,
                "failures": 0,
                "skipped": 0,
                "tests": 0,
                "result": "FAILED",
                "time_elapsed": 0.0,
                "wall_time": wall_time,
            },
            True,
        )

    exact_node_selection = any("::" in target for target in ctx.pytest_targets)
    if exact_node_selection and tests == 0:
        msg = f"Configured test node IDs selected zero tests: {', '.join(ctx.pytest_targets)}"
        logger.error(msg)
        return _make_failed_pass_result(
            "selection",
            pass_file_label,
            msg,
            report_file,
            stdout_data,
            stderr_data,
            time_elapsed,
            wall_time,
            report=report,
            tests=tests,
            skipped=skipped,
        )

    has_test_failures = errors > 0 or failures > 0

    output_size = len(stdout_data) + len(stderr_data) + len(captured_data)
    if output_size > OUTPUT_BUDGET_BYTES:
        msg = _describe_output_flood(output_size, (stdout_data, stderr_data, captured_data))
        logger.error(f"{ctx.test_file}{suffix}: {msg}")
        if not has_test_failures:
            return _make_failed_pass_result(
                "output_budget",
                pass_file_label,
                msg,
                report_file,
                stdout_data,
                stderr_data,
                time_elapsed,
                wall_time,
                report=report,
                tests=tests,
                skipped=skipped,
            )

    shutdown_hanged = kill_reason in ("shutdown_hang", "timeout") and not has_test_failures
    no_tests_collected = returncode == pytest.ExitCode.NO_TESTS_COLLECTED
    expected_empty_selection = k_expr is not None or ctx.ci_marker or skipped > 0
    if no_tests_collected and expected_empty_selection:
        result = "passed (module skipped)" if skipped else "passed (no tests selected)"
        logger.warning(f"⚠️  {ctx.test_file}{suffix}: no tests collected — {result}")
        return (
            report,
            {
                "errors": errors,
                "failures": failures,
                "skipped": skipped,
                "tests": tests,
                "result": result,
                "time_elapsed": time_elapsed,
                "wall_time": wall_time,
            },
            False,
        )

    if returncode != 0 and not shutdown_hanged and not has_test_failures:
        msg = f"pytest exited with code {returncode} without reporting a test failure"
        logger.error(f"{ctx.test_file}{suffix}: {msg}")
        return _make_failed_pass_result(
            "pytest_exit",
            pass_file_label,
            msg,
            report_file,
            stdout_data,
            stderr_data,
            time_elapsed,
            wall_time,
            report=report,
            tests=tests,
            skipped=skipped,
        )

    was_failure = has_test_failures or (returncode != 0 and not shutdown_hanged)

    if shutdown_hanged:
        result = "passed (shutdown hanged)"
    elif has_test_failures:
        result = "FAILED"
    else:
        result = "passed"

    return (
        report,
        {
            "errors": errors,
            "failures": failures,
            "skipped": skipped,
            "tests": tests,
            "result": result,
            "time_elapsed": time_elapsed,
            "wall_time": wall_time,
            "cases": _collect_case_results(report),
        },
        was_failure,
    )


def _starts_renderer(test_content: str) -> bool:
    """Return whether a test file's source starts an RTX renderer: Kit's, by enabling cameras, or OVRTX.

    The direct scene runner selects a renderer from its case matrix.
    """
    return (
        "enable_cameras=True" in test_content
        or "ovrtx" in test_content.lower()
        or "from rendering_runner import" in test_content
    )


def _test_file_job(test_file: str, max_slots: int) -> TestFileJob:
    """Describe a test file to the scheduler: how many slots it holds and whether it starts a renderer."""
    try:
        with open(test_file) as fh:
            test_content = fh.read()
    except OSError:
        test_content = ""
    file_name = os.path.basename(test_file)
    slots = max_slots if file_name in test_settings.EXCLUSIVE_TESTS else _pytest_workers(file_name)
    return TestFileJob(path=test_file, slots=slots, renders=_starts_renderer(test_content))


def _pytest_workers(file_name: str) -> int:
    """Return how many ``pytest-xdist`` workers a test file is split across, 1 when it is not split."""
    return test_settings.PYTEST_WORKERS.get(file_name, 1)


@dataclass
class _FileResult:
    """Outcome of every pass of one test file."""

    reports: list[JUnitXml]
    status: dict
    failed: bool


def run_individual_tests(test_files, workspace_root, ci_marker, test_node_ids_by_file=None):
    """Run each test file in its own pytest process, up to :data:`TEST_JOBS_ENV_VAR` slots at a time.

    When ``ISAACLAB_TEST_QUEUE`` names a shared work-queue file, files are claimed
    from it (work-stealing across sibling shard containers) instead of iterating
    ``test_files``; each file still runs once, on this container's pinned GPU.
    """
    test_node_ids_by_file = test_node_ids_by_file or {}
    global_k_expr = os.environ.get("TEST_K_EXPR", "").strip() or None
    if global_k_expr is not None:
        logger.info(f"Applying global pytest -k expression to every test file: '{global_k_expr}'")

    max_slots = _test_jobs()
    queue_path = os.environ.get("ISAACLAB_TEST_QUEUE", "")
    if queue_path:
        jobs = (_test_file_job(test_file, max_slots) for test_file in _queued_files(queue_path))
    else:
        # Wide files first: split ones are the long poles, and wide ones can only start once enough slots are free.
        jobs = sorted((_test_file_job(test_file, max_slots) for test_file in test_files), key=lambda job: -job.slots)
    if max_slots > 1:
        logger.info(f"Running test files {max_slots} slots at a time; each file's output is printed when it ends")

    def run(job: TestFileJob, context: JobContext) -> _FileResult:
        result = _run_test_file(
            job,
            context,
            workspace_root=workspace_root,
            ci_marker=ci_marker,
            pytest_targets=test_node_ids_by_file.get(os.path.normpath(job.path), [str(job.path)]),
            global_k_expr=global_k_expr,
            workers=min(_pytest_workers(os.path.basename(job.path)), max_slots),
            echo=max_slots == 1,
        )
        # When running under the directory-based work queue (option 2), move the
        # claim entry from inflight/<shard>/ to done/<shard>/ so the post-run
        # reconciler can distinguish "ran to completion" from "claimed but
        # crashed mid-test". A claim that stays in inflight at job-end is a
        # silent drop signal.
        if queue_path:
            _mark_queued_file_done(queue_path, job.path)
        return result

    results = run_test_files(jobs, run, max_slots=max_slots)

    logger.info("~~~~~~~~~~~~ Finished running all tests")

    failed_tests = [test_file for test_file, result in results.items() if result.failed]
    test_status = {test_file: result.status for test_file, result in results.items()}
    xml_reports = [report for result in results.values() for report in result.reports]
    return failed_tests, test_status, xml_reports


def _run_test_file(
    job: TestFileJob,
    context: JobContext,
    *,
    workspace_root: str,
    ci_marker: str | None,
    pytest_targets: list[str],
    global_k_expr: str | None,
    workers: int,
    echo: bool,
) -> _FileResult:
    """Run every pass of one test file and merge their results."""
    test_file = job.path
    logger.info(f"\n\n🚀 Running {test_file} independently...\n")
    file_name = os.path.basename(test_file)
    env = os.environ.copy()
    env["PYTHONFAULTHANDLER"] = "1"

    # Multi-GPU lane only: make the device-selection plugin importable in this
    # per-file subprocess (injected via ``-p`` in _run_one_pass, not as a
    # repo-root conftest). Detect a shard by the runtime device mask excluding cpu
    # (position 0) and cuda:0 (position 1) -- the same ISAACLAB_TEST_DEVICES the
    # plugin and test_devices() read. The plugin re-checks this; the cheap
    # prefix test here leaves single-GPU CI's command (mask unset or "11...")
    # unchanged.
    _mask = os.environ.get("ISAACLAB_TEST_DEVICES", "")
    _inject_shard_select = _mask[:2] == "00"
    if _inject_shard_select:
        _plugin_dir = os.path.join(workspace_root, ".github", "actions", "multi-gpu")
        env["PYTHONPATH"] = _plugin_dir + os.pathsep + env.get("PYTHONPATH", "")

    timeout = test_settings.PER_TEST_TIMEOUTS.get(file_name, test_settings.DEFAULT_TIMEOUT)

    # The first renderer in a fresh container compiles shaders (~600 s).
    # Give it extra time so that doesn't look like a test timeout.
    is_cold_cache_test = context.renderer_cold
    if is_cold_cache_test:
        timeout += COLD_CACHE_BUFFER
        logger.info(f"⏱️  Adding {COLD_CACHE_BUFFER}s cold-cache buffer (timeout now {timeout}s)")

    startup_deadline = _resolve_startup_deadline(file_name, timeout, is_cold_cache_test)

    ctx = _PassContext(
        test_file=test_file,
        file_name=file_name,
        workspace_root=workspace_root,
        ci_marker=ci_marker,
        timeout=timeout,
        startup_deadline=startup_deadline,
        env=env,
        inject_shard_select=_inject_shard_select,
        pytest_targets=pytest_targets,
        capture=_CaptureOptions(
            echo=echo,
            workers=workers,
            on_started=context.mark_started,
            progress_timeout=test_settings.PER_TEST_PROGRESS_TIMEOUTS.get(file_name, 0),
        ),
    )

    passes = [("", None)]

    reports = []
    failed = False
    merged_status: dict | None = None
    for suffix, k_expr in passes:
        if global_k_expr is not None:
            k_expr = f"({k_expr}) and ({global_k_expr})" if k_expr else global_k_expr
        report, status, was_failure = _run_one_pass(ctx, k_expr=k_expr, suffix=suffix)
        if report is not None:
            reports.append(report)
        failed = failed or was_failure
        merged_status = _merge_pass_status(merged_status, status)

    assert merged_status is not None  # the pass list is never empty
    return _FileResult(reports=reports, status=merged_status, failed=failed)


def _resolve_startup_deadline(file_name: str, timeout: int, is_cold_cache_test: bool) -> int:
    """Resolve the startup deadline for one independently launched test file."""
    base_deadline = test_settings.PER_TEST_STARTUP_TIMEOUTS.get(file_name, STARTUP_DEADLINE)
    cold_cache_extra = COLD_CACHE_BUFFER if is_cold_cache_test else 0
    return min(timeout, base_deadline + cold_cache_extra)


def _collect_test_files(
    source_dirs,
    filter_pattern,
    exclude_pattern,
    include_files,
    quarantined_only,
    curobo_only,
):
    """Collect test files from source directories, applying all active filters."""
    include_patterns = [pattern.strip() for pattern in filter_pattern.split(",") if pattern.strip()]
    test_files = []
    for source_dir in source_dirs:
        if not os.path.exists(source_dir):
            logger.error(f"Error: source directory not found at {source_dir}")
            pytest.exit("Source directory not found", returncode=1)

        for root, _, files in os.walk(source_dir):
            # source/isaaclab/test/install_ci/ has its own pytest config and conftest.
            # It is run via tools/run_install_ci.py, never via this collector,
            # so skip the whole subtree to keep install_ci tests out of build.yaml jobs.
            if "install_ci" in root.replace("\\", "/").split("/"):
                continue

            for file in files:
                if not (file.startswith("test_") and file.endswith(".py")):
                    continue

                # Mode-exclusive filters (each bypasses TESTS_TO_SKIP)
                if quarantined_only:
                    if file not in test_settings.QUARANTINED_TESTS:
                        continue
                elif curobo_only:
                    if file not in test_settings.CUROBO_TESTS:
                        continue
                else:
                    # An explicit include_files entry overrides TESTS_TO_SKIP, allowing
                    # dedicated jobs (e.g. test-environments-training) to run tests that
                    # are otherwise excluded from general CI runs.
                    if file in test_settings.TESTS_TO_SKIP and file not in include_files:
                        logger.debug(f"Skipping {file} as it's in the skip list")
                        continue

                full_path = os.path.join(root, file)

                if include_patterns and not any(pattern in full_path for pattern in include_patterns):
                    logger.debug(f"Skipping {full_path} (does not match include pattern: {filter_pattern})")
                    continue
                if exclude_pattern and any(p.strip() in full_path for p in exclude_pattern.split(",")):
                    logger.debug(f"Skipping {full_path} (matches exclude pattern: {exclude_pattern})")
                    continue
                if include_files and file not in include_files:
                    logger.debug(f"Skipping {full_path} (not in include files list)")
                    continue

                test_files.append(full_path)

    # Sort test files deterministically to ensure consistent test ordering.
    test_files.sort()

    # Apply file-level sharding: select every Nth file from the deterministic order.
    # Skip when include_files is set — in that case the test's own conftest handles
    # sharding at the test-item level (e.g. parametrized test cases).
    shard_index = os.environ.get("TEST_SHARD_INDEX", "")
    shard_count = os.environ.get("TEST_SHARD_COUNT", "")
    if shard_index and shard_count and not include_files:
        shard_index = int(shard_index)
        shard_count = int(shard_count)
        test_files = [f for i, f in enumerate(test_files) if i % shard_count == shard_index]
        logger.info(f"Shard {shard_index}/{shard_count}: selected {len(test_files)} test files")

    return test_files


def _load_test_node_ids_from_toml(workspace_root: str) -> list[str]:
    """Load exact pytest node IDs from a TOML file configured in the environment."""
    node_ids_file = os.environ.get("TEST_NODE_IDS_FILE")
    node_ids_key = os.environ.get("TEST_NODE_IDS_KEY")
    if not (node_ids_file or node_ids_key):
        return []
    if not (node_ids_file and node_ids_key):
        pytest.exit("Both TEST_NODE_IDS_FILE and TEST_NODE_IDS_KEY must be set together", returncode=1)

    path = node_ids_file if os.path.isabs(node_ids_file) else os.path.join(workspace_root, node_ids_file)

    try:
        with open(os.path.normpath(path), "rb") as stream:
            node_ids = tomllib.load(stream).get(node_ids_key)
    except OSError as exc:
        pytest.exit(f"Could not read TEST_NODE_IDS_FILE {node_ids_file!r}: {exc}", returncode=1)
    except tomllib.TOMLDecodeError as exc:
        pytest.exit(f"{node_ids_file}: invalid TOML: {exc}", returncode=1)

    if not node_ids:
        pytest.exit(f"{node_ids_key!r} not found or empty in {node_ids_file}", returncode=1)
    if not isinstance(node_ids, list) or not all(isinstance(node_id, str) for node_id in node_ids):
        pytest.exit(f"{node_ids_key!r} must be a TOML array of strings in {node_ids_file}", returncode=1)

    return node_ids


def _collect_test_node_ids_by_file(workspace_root: str) -> dict[str, list[str]]:
    """Group exact pytest node IDs by absolute test file path."""
    node_ids = [line.strip() for line in os.environ.get("TEST_NODE_IDS", "").splitlines() if line.strip()]
    node_ids.extend(_load_test_node_ids_from_toml(workspace_root))
    if len(node_ids) != len(set(node_ids)):
        pytest.exit("Configured test node IDs contain duplicates", returncode=1)

    grouped: dict[str, list[str]] = {}
    for node_id in node_ids:
        normalized_node_id = node_id.replace("\\", "/")
        if "::" not in normalized_node_id:
            pytest.exit(f"Configured test node ID must include '::': {node_id}", returncode=1)

        file_part, test_part = normalized_node_id.split("::", 1)
        if os.path.isabs(file_part):
            abs_file = os.path.normpath(file_part)
        else:
            abs_file = os.path.normpath(os.path.join(workspace_root, file_part))

        if not os.path.exists(abs_file):
            pytest.exit(f"Configured test node ID file does not exist: {node_id}", returncode=1)

        grouped.setdefault(abs_file, []).append(f"{normalized_node_id.split('::', 1)[0]}::{test_part}")

    return grouped


def _write_empty_report():
    """Write an empty JUnit XML report so downstream CI steps find a valid file."""
    os.makedirs("tests", exist_ok=True)
    result_file = os.environ.get("TEST_RESULT_FILE", "full_report.xml")
    report = JUnitXml()
    report.write(f"tests/{result_file}")
    logger.info(f"Wrote empty report to tests/{result_file}")


def _format_test_file_results(test_files: list[str], test_status: dict[str, dict], run_device: str) -> str:
    """Format all per-file test results as a table."""
    summary = "\n\n=====================\n"
    summary += "All Test File Results\n"
    summary += "=====================\n"

    table = PrettyTable(field_names=["Test Path", "GPU", "Result", "Test (s)", "Wall (s)", "# Tests"])
    table.align["Test Path"] = "l"
    table.align["Test (s)"] = "r"
    table.align["Wall (s)"] = "r"
    sorted_test_files = sorted(test_files, key=lambda path: test_status[path]["wall_time"], reverse=True)
    for test_path in sorted_test_files:
        status = test_status[test_path]
        num_tests_passed = status["tests"] - status["failures"] - status["errors"] - status["skipped"]
        table.add_row(
            [
                test_path,
                run_device,
                status["result"],
                f"{status['time_elapsed']:0.2f}",
                f"{status['wall_time']:0.2f}",
                f"{num_tests_passed}/{status['tests']}",
            ]
        )
        for case in status.get("cases", []):
            case_label = f"{case['classname']}::{case['name']}" if case["classname"] else case["name"]
            table.add_row([f"    \u21b3 {case_label}", "", case["result"], f"{case['time']:0.2f}", "", ""])

    return summary + table.get_string()


def pytest_sessionstart(session):
    """Intercept pytest startup to execute tests in the correct order."""
    # Get the workspace root directory (one level up from tools)
    workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    source_dirs = [
        os.path.join(workspace_root, "scripts"),
        os.path.join(workspace_root, "source"),
    ]

    # Get filter pattern from environment variable or command line
    filter_pattern = os.environ.get("TEST_FILTER_PATTERN", "")
    exclude_pattern = os.environ.get("TEST_EXCLUDE_PATTERN", "")
    include_files_str = os.environ.get("TEST_INCLUDE_FILES", "")
    quarantined_only = os.environ.get("TEST_QUARANTINED_ONLY", "false") == "true"
    curobo_only = os.environ.get("TEST_CUROBO_ONLY", "false") == "true"

    isaacsim_ci = os.environ.get("ISAACSIM_CI_SHORT", "false") == "true"

    # CI_MARKER env var is a separate, parallel mechanism for cross-platform
    # jobs (arm-ci, windows-ci, ...) to reuse this orchestrator with their own
    # markers. Deliberately NOT aliased to ISAACSIM_CI_SHORT: the isaacsim_ci
    # filter is owned by Isaac Sim's external CI pipeline; the CI_MARKER path
    # leaves that contract untouched.
    ci_marker = os.environ.get("CI_MARKER", "")
    test_node_ids_by_file = _collect_test_node_ids_by_file(workspace_root)

    # Parse include files list (comma-separated paths)
    include_files = set()
    if include_files_str:
        for f in include_files_str.split(","):
            f = f.strip()
            if f:
                include_files.add(os.path.basename(f))
    include_files.update(os.path.basename(path) for path in test_node_ids_by_file)

    # Also try to get from pytest config
    if hasattr(session.config, "option") and hasattr(session.config.option, "filter_pattern"):
        filter_pattern = filter_pattern or getattr(session.config.option, "filter_pattern", "")
    if hasattr(session.config, "option") and hasattr(session.config.option, "exclude_pattern"):
        exclude_pattern = exclude_pattern or getattr(session.config.option, "exclude_pattern", "")

    logger.debug("=" * 50)
    logger.debug("CONFTEST.PY DEBUG INFO")
    logger.debug("=" * 50)
    logger.debug(f"Filter pattern: '{filter_pattern}'")
    logger.debug(f"Exclude pattern: '{exclude_pattern}'")
    logger.debug(f"Include files: {include_files if include_files else 'none'}")
    logger.debug(f"Test node IDs: {sum(len(node_ids) for node_ids in test_node_ids_by_file.values())}")
    logger.debug(f"Quarantined-only mode: {quarantined_only}")
    logger.debug(f"Curobo-only mode: {curobo_only}")
    logger.debug(f"TEST_FILTER_PATTERN env var: '{os.environ.get('TEST_FILTER_PATTERN', 'NOT_SET')}'")
    logger.debug(f"TEST_EXCLUDE_PATTERN env var: '{os.environ.get('TEST_EXCLUDE_PATTERN', 'NOT_SET')}'")
    logger.debug(f"TEST_INCLUDE_FILES env var: '{os.environ.get('TEST_INCLUDE_FILES', 'NOT_SET')}'")
    logger.debug(f"TEST_NODE_IDS env var: '{'SET' if os.environ.get('TEST_NODE_IDS') else 'NOT_SET'}'")
    logger.debug(f"TEST_NODE_IDS_FILE env var: '{os.environ.get('TEST_NODE_IDS_FILE', 'NOT_SET')}'")
    logger.debug(f"TEST_NODE_IDS_KEY env var: '{os.environ.get('TEST_NODE_IDS_KEY', 'NOT_SET')}'")
    logger.debug(f"TEST_QUARANTINED_ONLY env var: '{os.environ.get('TEST_QUARANTINED_ONLY', 'NOT_SET')}'")
    logger.debug(f"TEST_CUROBO_ONLY env var: '{os.environ.get('TEST_CUROBO_ONLY', 'NOT_SET')}'")
    logger.debug("=" * 50)

    # Get all test files in the source directories
    test_files = _collect_test_files(
        source_dirs,
        filter_pattern,
        exclude_pattern,
        include_files,
        quarantined_only,
        curobo_only,
    )

    if isaacsim_ci:
        new_test_files = []
        for test_file in test_files:
            with open(test_file) as f:
                if "@pytest.mark.isaacsim_ci" in f.read():
                    new_test_files.append(test_file)
        test_files = new_test_files

    if ci_marker:
        # Match both `@pytest.mark.<marker>` (per-function) and
        # `pytestmark = pytest.mark.<marker>` / `pytestmark = [..., pytest.mark.<marker>, ...]`
        # (module-level) by looking for the common `pytest.mark.<marker>` substring.
        marker_token = f"pytest.mark.{ci_marker}"
        new_test_files = []
        for test_file in test_files:
            try:
                with open(test_file) as f:
                    if marker_token in f.read():
                        new_test_files.append(test_file)
            except OSError as exc:
                raise RuntimeError(
                    f"ci_marker post-scan could not read {test_file}; refusing to"
                    f" silently drop a potentially marker-tagged file"
                ) from exc
        test_files = new_test_files

    if test_node_ids_by_file:
        configured_files = set(test_node_ids_by_file)
        test_files = [test_file for test_file in test_files if os.path.normpath(test_file) in configured_files]
        missing_files = sorted(configured_files - {os.path.normpath(test_file) for test_file in test_files})
        if missing_files:
            pytest.exit(f"Configured test node ID files were not collected: {missing_files}", returncode=1)

    if not test_files:
        if quarantined_only:
            logger.info("No quarantined tests configured — nothing to run.")
            _write_empty_report()
            pytest.exit("No quarantined tests configured", returncode=0)
        if filter_pattern:
            logger.info(f"No test files found matching filter pattern '{filter_pattern}' — nothing to run.")
            _write_empty_report()
            pytest.exit("No test files found for filter", returncode=0)
        logger.warning("No test files found in source directory")
        pytest.exit("No test files found", returncode=1)

    logger.info(f"Found {len(test_files)} test files after filtering")
    for test_file in test_files:
        node_ids = test_node_ids_by_file.get(os.path.normpath(test_file), []) if test_node_ids_by_file else []
        suffix = f" ({', '.join(node_ids)})" if node_ids else ""
        logger.info(f"  - {test_file}{suffix}")

    # Run all tests individually. CI_MARKER takes precedence when both env
    # vars are set; falls back to "isaacsim_ci" when only ISAACSIM_CI_SHORT
    # is set. The pytest -m flag only accepts one expression.
    effective_marker = ci_marker or ("isaacsim_ci" if isaacsim_ci else "")
    failed_tests, test_status, xml_reports = run_individual_tests(
        test_files, workspace_root, effective_marker, test_node_ids_by_file
    )

    # In work-queue mode this container ran only the files it claimed; report on those.
    if os.environ.get("ISAACLAB_TEST_QUEUE"):
        test_files = list(test_status)

    logger.info(f"failed tests: {failed_tests}")

    # Collect reports
    logger.info("~~~~~~~~~ Collecting final report...")

    # Merge in-memory report objects collected during the test run.  Reading the
    # on-disk files again risks losing <failure> elements if the junitparser
    # read/write round-trip does not preserve them faithfully.
    full_report = JUnitXml()
    for xml_report in xml_reports:
        logger.debug(xml_report)
        full_report += xml_report
    logger.info("~~~~~~~~~~~~ Writing final report...")
    # write content to full report
    result_file = os.environ.get("TEST_RESULT_FILE", "full_report.xml")
    full_report_path = f"tests/{result_file}"
    # Ensure the directory exists even when this shard claimed zero files
    # from the work queue (per-test JUnit XMLs are what normally create
    # ``tests/``; with no tests run there is nothing to create it).
    os.makedirs("tests", exist_ok=True)
    logger.info(f"Using result file: {result_file}")
    full_report.write(full_report_path)
    logger.info(f"~~~~~~~~~~~~ Report written to {full_report_path}")

    # print test status in a nice table
    # Calculate the number and percentage of passing tests
    num_tests = len(test_status)
    num_passing = len([p for p in test_files if test_status[p]["result"].startswith("passed")])
    num_failing = len([p for p in test_files if test_status[p]["result"] == "FAILED"])
    num_timeout = len([p for p in test_files if test_status[p]["result"] == "TIMEOUT"])
    num_crashed = len([p for p in test_files if test_status[p]["result"] == "CRASHED"])
    num_startup_hang = len([p for p in test_files if test_status[p]["result"] == "STARTUP_HANG"])

    if num_tests == 0:
        passing_percentage = 100
    else:
        passing_percentage = num_passing / num_tests * 100

    # Print summaries of test results
    summary_str = "\n\n"
    summary_str += "===================\n"
    summary_str += "Test Result Summary\n"
    summary_str += "===================\n"

    summary_str += f"Total: {num_tests}\n"
    summary_str += f"Passing: {num_passing}\n"
    summary_str += f"Failing: {num_failing}\n"
    summary_str += f"Crashed: {num_crashed}\n"
    summary_str += f"Startup Hang: {num_startup_hang}\n"
    summary_str += f"Timeout: {num_timeout}\n"
    summary_str += f"Passing Percentage: {passing_percentage:.2f}%\n"

    exit_code = resolve_exit_code(num_failing, num_timeout, num_crashed, num_startup_hang)
    summary_str += f"Exit Code: {exit_code} ({EXIT_CODE_LABELS[exit_code]})\n"

    total_wall = sum(test_status[test_path]["wall_time"] for test_path in test_files)
    total_test = sum(test_status[test_path]["time_elapsed"] for test_path in test_files)

    summary_str += f"Total Wall Time: {total_wall // 3600:.0f}h{total_wall // 60 % 60:.0f}m{total_wall % 60:.2f}s\n"
    summary_str += f"Total Test Time: {total_test // 3600:.0f}h{total_test // 60 % 60:.0f}m{total_test % 60:.2f}s"

    # GPU this run used (the shard's boot device); ``cuda:0`` when the runtime
    # device mask is unset.
    run_device = resolve_test_sim_device()

    summary_str += _format_test_file_results(test_files, test_status, run_device)

    # Print summary to console and log file
    logger.info(summary_str)

    # Exit pytest after custom execution to prevent normal pytest from overwriting our report
    pytest.exit("Custom test execution completed", returncode=exit_code)
