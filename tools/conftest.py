# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The CI test orchestrator, entered with ``pytest tools``.

It replaces pytest's own session: every selected test file runs in its own pytest process, so one segfault,
hang or leaked Kit state costs one file instead of the job. The flow is:

1. ``tools/_selection.py`` picks the files from environment variables (filters, marker expression, node IDs,
   duration-balanced shards that may run only some chunks of a long file, or a work queue shared with sibling
   shards).
2. ``tools/_file_scheduler.py`` runs up to ``TEST_JOBS`` slots of them at once.
3. :func:`run_job` runs one file (or one :data:`test_settings.PROCESS_GROUPS` group) under the watchdog in
   ``tools/_process.py`` and turns the outcome into a :class:`JobResult` with a JUnit report. A process that
   dies before pytest writes its report gets one rebuilt from the crash journal (``tools/crash_journal.py``),
   which keeps every verdict already reached and blames the test that was running.
4. All reports are merged into ``tests/$TEST_RESULT_FILE`` and the exit code names the worst outcome:
   ``20`` crash, ``21`` timeout, ``22`` startup hang, ``1`` test failure, ``0`` success. A run that selects zero
   tests fails too (a green job that tested nothing hides a broken filter), unless the job sets
   ``TEST_ALLOW_EMPTY_SELECTION=1``.

Per-file timeouts, worker counts and skip lists live in ``tools/test_settings.py``.
"""

import contextlib
import json
import logging
import os
import re
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field

import pytest
from junitparser import Error, Failure, JUnitXml, Skipped, TestCase, TestSuite
from prettytable import PrettyTable

from isaaclab.test.utils import resolve_test_sim_device

import hang_dump  # isort: skip
import ovrtx_log  # isort: skip
import test_settings  # isort: skip
from _file_scheduler import JobContext, TestFileJob, run_test_files  # isort: skip
from _process import OUTPUT_BUDGET_BYTES, ProcessResult, WatchOptions, print_whole, run_watched, system_diagnostics  # isort: skip
from _selection import CHUNKS_ENV_VAR, Selection, SelectionError, mark_queued_file_done, queued_files, select_from_env  # isort: skip
from crash_journal import JOURNAL_ENV_VAR, create_crash_report  # isort: skip

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

REPORTS_DIR = "tests"
"""Where reports, renderer logs and stack dumps go, relative to the workspace root; CI uploads this tree."""

OVRTX_LOG_DIR = f"{REPORTS_DIR}/ovrtx-logs"
HANG_DUMP_DIR = f"{REPORTS_DIR}/hang-dumps"

CAPTURED_OUTPUT_ENV_VAR = "ISAACLAB_TEST_CAPTURED_OUTPUT"
"""File the repo-root ``conftest.py`` appends passing tests' captured output to, so it counts against the budget."""

COLD_CACHE_BUFFER = 700
"""Extra seconds for the first renderer job of a run: it compiles the shader cache the later ones reuse."""

STARTUP_HANG_RETRIES = 1
"""Fresh-process retries after a startup hang."""

EXIT_TESTS_FAILED, EXIT_CRASHED, EXIT_TIMEOUT, EXIT_STARTUP_HANG = 1, 20, 21, 22
EXIT_CODE_LABELS = {
    0: "all tests passed",
    EXIT_TESTS_FAILED: "test failures",
    EXIT_CRASHED: "crashed process",
    EXIT_TIMEOUT: "timeout",
    EXIT_STARTUP_HANG: "startup hang",
}
_EXIT_CODE_BY_STATUS = {"CRASHED": EXIT_CRASHED, "TIMEOUT": EXIT_TIMEOUT, "STARTUP_HANG": EXIT_STARTUP_HANG}
"""A crash proved the least, then a timeout, then a startup hang; each has a different owner."""


def pytest_ignore_collect(collection_path, config):
    return True  # this session collects nothing itself; pytest_sessionstart runs everything


def resolve_exit_code(statuses: list[str]) -> int:
    """Return the exit code for a run whose jobs ended with ``statuses``."""
    for status in ("CRASHED", "TIMEOUT", "STARTUP_HANG"):
        if status in statuses:
            return _EXIT_CODE_BY_STATUS[status]
    return EXIT_TESTS_FAILED if "FAILED" in statuses else 0


# -- one job: a file, or a group of files sharing one process ----------------------------------------------------------


@dataclass
class JobResult:
    status: str
    """``passed``, ``passed (...)`` with a note, or one of ``FAILED``, ``CRASHED``, ``TIMEOUT``, ``STARTUP_HANG``."""
    report: JUnitXml | None
    wall_time: float
    tests: int = 0
    failures: int = 0
    errors: int = 0
    skipped: int = 0
    test_time: float = 0.0
    cases: list[tuple[str, str, float]] = field(default_factory=list)
    """``(name, status, seconds)`` per test case, for the summary table."""

    @property
    def failed(self) -> bool:
        return not self.status.startswith("passed")


@dataclass
class JobSpec:
    """Everything :func:`run_job` needs besides the scheduler context."""

    label: str
    """The file path, or the group name; names the report files."""
    targets: list[str]
    """Paths or node IDs handed to pytest."""
    workspace_root: str
    timeout: float
    startup_deadline: float
    marker: str = ""
    k_expr: str = ""
    env: dict = field(default_factory=dict)
    watch: WatchOptions = field(default_factory=WatchOptions)


@dataclass
class _Paths:
    """Per-job files. Absolute: the test process reopens them, and a test may ``chdir``."""

    report: str
    journal: str
    hang_dump: str
    captured_output: str

    @classmethod
    def for_label(cls, label: str) -> "_Paths":
        # The full path, not the basename: concurrent shards run same-named files from different packages.
        slug = label.replace("/", "__").replace("\\", "__").replace(":", "")
        paths = cls(
            report=os.path.abspath(f"{REPORTS_DIR}/test-reports-{slug}.xml"),
            journal=os.path.abspath(f"{REPORTS_DIR}/test-journal-{slug}.jsonl"),
            hang_dump=os.path.abspath(f"{HANG_DUMP_DIR}/test-hangdump-{slug}.log"),
            # Outside tests/: it holds every passing test's output and is deleted once read.
            captured_output=os.path.join(tempfile.gettempdir(), f"isaaclab-captured-output-{slug}.log"),
        )
        # The child writes the journal and opens the dump file before pytest creates any directory.
        os.makedirs(os.path.dirname(paths.journal), exist_ok=True)
        os.makedirs(os.path.dirname(paths.hang_dump), exist_ok=True)
        return paths


def run_job(spec: JobSpec) -> JobResult:
    """Run one pytest process for ``spec`` (retrying a startup hang) and classify how it ended."""
    paths = _Paths.for_label(spec.label)
    env = {
        **spec.env,
        JOURNAL_ENV_VAR: paths.journal,
        hang_dump.DUMP_PATH_ENV_VAR: paths.hang_dump,
        CAPTURED_OUTPUT_ENV_VAR: paths.captured_output,
        ovrtx_log.LOG_DIR_ENV_VAR: os.path.abspath(OVRTX_LOG_DIR),
    }
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-v",  # the last printed name pinpoints a hang
        "--no-header",
        "--show-capture=all",
        "--tb=short",
        f"--config-file={spec.workspace_root}/pyproject.toml",
        f"--junitxml={paths.report}",
    ]
    if spec.env.get("ISAACLAB_TEST_DEVICES", "")[:2] == "00":
        cmd += ["-p", "mgpu_shard_select"]  # non-default-GPU shard of the multi-GPU lane
    if spec.marker:
        cmd += ["-m", spec.marker]
    if spec.watch.workers > 1:
        cmd += ["-n", str(spec.watch.workers)]
    if spec.k_expr:
        cmd += ["-k", spec.k_expr]
    cmd += spec.targets

    wall_time = 0.0
    for attempt in range(STARTUP_HANG_RETRIES + 1):
        # A leftover renderer log would be blamed on this run.
        for stale in (paths.report, paths.journal, paths.hang_dump, paths.captured_output, ovrtx_log.LOG_PATH):
            with contextlib.suppress(FileNotFoundError):
                os.remove(stale)
        run = capture_test_output_with_timeout(
            cmd, spec.timeout, env, startup_deadline=spec.startup_deadline, report_file=paths.report, options=spec.watch
        )
        wall_time += run.wall_time
        if not spec.watch.echo:
            print_whole(spec.label, run.stdout, run.stderr)
        if run.kill_reason != "startup_hang" or attempt == STARTUP_HANG_RETRIES:
            break
        logger.warning(f"{spec.label}: startup hang after {spec.startup_deadline}s, retrying in a fresh process")
        logger.info(_truncate(run.diagnostics))

    captured = b""
    with contextlib.suppress(FileNotFoundError):
        with open(paths.captured_output, "rb") as file:
            captured = file.read()
        os.remove(paths.captured_output)
    return _classify(spec, paths, run, wall_time, captured)


# The name tests patch to fake a process; see tools/test_orchestrator.py.
def capture_test_output_with_timeout(cmd, timeout, env, *, startup_deadline, report_file, options) -> ProcessResult:
    return run_watched(
        cmd, env=env, timeout=timeout, startup_deadline=startup_deadline, report_file=report_file, options=options
    )


def _classify(spec: JobSpec, paths: _Paths, run: ProcessResult, wall_time: float, captured: bytes) -> JobResult:
    has_report = os.path.exists(paths.report)
    if run.kill_reason == "startup_hang":
        return _rebuilt_result(
            spec, paths, run, wall_time, "STARTUP_HANG", f"Startup hang after {spec.startup_deadline}s"
        )
    if not has_report:
        if run.kill_reason == "timeout":
            return _rebuilt_result(spec, paths, run, wall_time, "TIMEOUT", f"Timeout after {spec.timeout} seconds")
        if run.kill_reason:
            reason = f"Process killed ({run.kill_reason}) before it produced a report"
        elif run.returncode < 0:
            reason = _signal_description(-run.returncode)
        else:
            reason = f"Process exited with code {run.returncode} but produced no report"
        return _rebuilt_result(spec, paths, run, wall_time, "CRASHED", reason)

    try:
        report = JUnitXml.fromfile(paths.report)
    except Exception as error:
        logger.error(f"{spec.label}: unreadable report {paths.report}: {error}")
        return JobResult("FAILED", None, wall_time, errors=1)
    for suite in report:
        if suite.name == "pytest":
            suite.name = os.path.splitext(os.path.basename(spec.label))[0]
    result = _result_from_report(report, wall_time)

    # Each check appends one synthetic error and keeps the real cases.
    if any("::" in target for target in spec.targets) and result.tests == 0:
        return _append_error(
            result,
            spec,
            paths,
            run,
            "selection",
            f"Configured test node IDs selected zero tests: {', '.join(spec.targets)}",
        )
    output_size = len(run.stdout) + len(run.stderr) + len(captured)
    if output_size > OUTPUT_BUDGET_BYTES:
        message = _describe_output_flood(output_size, (run.stdout, run.stderr, captured))
        logger.error(f"{spec.label}: {message}")
        if not result.failed:
            return _append_error(result, spec, paths, run, "output_budget", message)

    killed_after_report = run.kill_reason in ("shutdown_hang", "timeout")
    if run.returncode == pytest.ExitCode.NO_TESTS_COLLECTED and (spec.k_expr or spec.marker or result.skipped):
        result.status = "passed (module skipped)" if result.skipped else "passed (no tests selected)"
    elif result.failed:
        pass  # failures or errors in the report
    elif killed_after_report:
        logger.warning(f"{spec.label}: killed after its report was written (shutdown hang); tests count as run")
        result.status = "passed (shutdown hanged)"
    elif run.returncode != 0:
        message = f"pytest exited with code {run.returncode} without reporting a test failure"
        return _append_error(result, spec, paths, run, "pytest_exit", message)
    report.write(paths.report)
    return result


def _result_from_report(report: JUnitXml, wall_time: float) -> JobResult:
    cases = [
        (
            f"{case.classname}::{case.name}" if case.classname else case.name or "",
            _case_status(case),
            float(case.time or 0),
        )
        for suite in report
        for case in suite
    ]
    errors, failures = int(report.errors or 0), int(report.failures or 0)
    return JobResult(
        status="FAILED" if errors or failures else "passed",
        report=report,
        wall_time=wall_time,
        tests=int(report.tests or 0),
        failures=failures,
        errors=errors,
        skipped=int(report.skipped or 0),
        test_time=float(report.time or 0),
        cases=cases,
    )


def _case_status(case) -> str:
    results = list(case.result or [])
    for kind, status in ((Failure, "FAILED"), (Error, "ERROR"), (Skipped, "skipped")):
        if any(isinstance(result, kind) for result in results):
            return status
    return "passed"


def _append_error(
    result: JobResult, spec: JobSpec, paths: _Paths, run: ProcessResult, kind: str, message: str
) -> JobResult:
    logger.error(f"{spec.label}: {message}")
    details = f"{message}\n\n" + _output_tails(run, 5000)
    result.report += _error_report(kind, spec.label, message, details)
    result.report.write(paths.report)
    result.status, result.errors, result.tests = "FAILED", 1, result.tests + 1
    return result


def _rebuilt_result(
    spec: JobSpec, paths: _Paths, run: ProcessResult, wall_time: float, status: str, message: str
) -> JobResult:
    """Result for a process that never wrote its report: rebuilt from the crash journal when there is one."""
    diagnostics = _truncate(run.diagnostics or _system_diagnostics())
    logger.warning(f"{spec.label}: {message}")
    logger.info(diagnostics)
    details = (
        f"{message}\n\n=== SYSTEM DIAGNOSTICS ===\n{diagnostics}\n\n"
        + _output_tails(run, 5000)
        # The process died before replaying its renderer log, so this tail is the only renderer output.
        + ovrtx_log.format_log_section(ovrtx_log.LOG_PATH, spec.label)
    )
    suite_name = os.path.splitext(os.path.basename(spec.label))[0]
    rebuilt = create_crash_report(paths.journal, suite_name, message, details)
    if rebuilt is None:
        logger.warning(f"{spec.label}: no crash journal, reporting a single {status} entry")
        report = _error_report(status.lower(), spec.label, message, details)
        result = JobResult(
            status, report, wall_time, tests=1, errors=1, test_time=spec.timeout if status == "TIMEOUT" else 0
        )
        culprit = None
    else:
        report, counters, culprit = rebuilt
        logger.info(
            f"{spec.label}: recovered {counters['tests']} result(s) from the crash journal;"
            f" blamed {culprit or 'session shutdown'}"
        )
        result = JobResult(
            status,
            report,
            wall_time,
            **{key: counters[key] for key in ("tests", "failures", "errors", "skipped")},
            test_time=counters["time_elapsed"],
        )
    # The blamed test never reached the fixture that saves its renderer log; save it here, named like the fixture does.
    with contextlib.suppress(OSError):
        ovrtx_log.save_output(os.path.abspath(OVRTX_LOG_DIR), culprit.rpartition("::")[2] if culprit else spec.label)
    report.write(paths.report)
    return result


def _error_report(kind: str, label: str, message: str, details: str) -> JUnitXml:
    name = os.path.splitext(os.path.basename(label))[0]
    error = Error(message=message)
    error.text = details
    case = TestCase(name="test_execution", classname=name)
    case.result = [error]
    suite = TestSuite(name=f"{kind}_{name}")
    suite.add_testcase(case)
    report = JUnitXml()
    report.add_testsuite(suite)
    return report


def _output_tails(run: ProcessResult, limit: int) -> str:
    text = ""
    for name, data in (("STDOUT", run.stdout), ("STDERR", run.stderr)):
        if data:
            text += f"=== {name} (last {limit} chars) ===\n{data.decode('utf-8', errors='replace')[-limit:]}\n"
    return text


def _describe_output_flood(size: int, streams: tuple[bytes, ...]) -> str:
    """Why ``size`` bytes of output fail the budget, quoting the most repeated line (digits masked)."""
    counts = Counter(re.sub(rb"\d+", b"N", line) for data in streams for line in data.splitlines() if line.strip())
    message = f"printed {size / 2**20:.1f} MiB, over the {OUTPUT_BUDGET_BYTES / 2**20:.0f} MiB output budget"
    if counts:
        line, count = counts.most_common(1)[0]
        message += f"; most repeated line ({count}x): {line[:300].decode('utf-8', errors='replace')}"
    return message


def _signal_description(signum: int) -> str:
    known = {
        1: "SIGHUP",
        6: "SIGABRT",
        9: "SIGKILL, likely the OOM killer",
        11: "SIGSEGV, segmentation fault",
        15: "SIGTERM",
    }
    return f"Process killed by signal {signum}" + (f" ({known[signum]})" if signum in known else "")


def _system_diagnostics() -> str:
    return system_diagnostics()


def _truncate(text: str, limit: int = 10000) -> str:
    return text if len(text) <= limit else text[:limit] + "\n... (truncated)"


# -- the whole run ----------------------------------------------------------------------------------------------------


def _test_jobs() -> int:
    try:
        return max(1, int(os.environ.get("TEST_JOBS") or 1))
    except ValueError:
        logger.warning(f"Ignoring non-integer TEST_JOBS={os.environ['TEST_JOBS']!r}")
        return 1


def _starts_renderer(paths: list[str]) -> bool:
    """Whether a job starts an RTX renderer (Kit cameras, OVRTX, or the rendering scene runner)."""
    for path in paths:
        with contextlib.suppress(OSError), open(path) as handle:
            text = handle.read()
            if "enable_cameras=True" in text or "ovrtx" in text.lower() or "from rendering_runner import" in text:
                return True
    return False


def _setting(table: dict, files: list[str], default, combine=max):
    return combine(table.get(os.path.basename(path), default) for path in files)


def _plan_jobs(files: list[str], max_slots: int) -> tuple[list[TestFileJob], dict[str, list[str]]]:
    """Turn files into scheduler jobs, merging the members of each selected :data:`test_settings.PROCESS_GROUPS`."""
    members: dict[str, list[str]] = {}
    group_of = {name: group for group, names in test_settings.PROCESS_GROUPS.items() for name in names}
    for path in files:
        group = group_of.get(os.path.basename(path))
        members.setdefault(group or path, []).append(path)
    jobs = []
    for label, paths in members.items():
        exclusive = any(os.path.basename(path) in test_settings.EXCLUSIVE_TESTS for path in paths)
        slots = max_slots if exclusive else _setting(test_settings.PYTEST_WORKERS, paths, 1)
        jobs.append(TestFileJob(path=label, slots=slots, renders=_starts_renderer(paths)))
    # Wide jobs first: they are the long poles, and can only start once enough slots are free.
    return sorted(jobs, key=lambda job: -job.slots), members


def run_selection(selection: Selection, workspace_root: str) -> dict[str, JobResult]:
    """Run every selected file (or every file claimed from ``ISAACLAB_TEST_QUEUE``) and return results by label."""
    max_slots = _test_jobs()
    queue = os.environ.get("ISAACLAB_TEST_QUEUE", "")
    if queue:
        members: dict[str, list[str]] = {}
        jobs = (_queued_job(path, max_slots, members) for path in queued_files(queue))
    else:
        jobs, members = _plan_jobs(selection.files, max_slots)
    if max_slots > 1:
        logger.info(f"Running {max_slots} slots at a time; each job's output is printed when it ends")

    def run(job: TestFileJob, context: JobContext) -> JobResult:
        paths = members[job.path]
        logger.info(f"\n\n🚀 Running {job.path}\n")
        timeout = _setting(test_settings.PER_TEST_TIMEOUTS, paths, test_settings.DEFAULT_TIMEOUT, sum)
        startup = _setting(test_settings.PER_TEST_STARTUP_TIMEOUTS, paths, test_settings.DEFAULT_STARTUP_TIMEOUT)
        if context.renderer_cold:
            timeout, startup = timeout + COLD_CACHE_BUFFER, startup + COLD_CACHE_BUFFER
            logger.info(f"Adding {COLD_CACHE_BUFFER}s for cold shader compilation (timeout now {timeout}s)")
        env = {**os.environ, "PYTHONFAULTHANDLER": "1"}
        env.pop(CHUNKS_ENV_VAR, None)
        if len(paths) == 1 and (chunks := selection.chunks.get(paths[0])):
            env[CHUNKS_ENV_VAR] = chunks  # this shard runs only some of the file's tests
        if env.get("ISAACLAB_TEST_DEVICES", "")[:2] == "00":
            plugin_dir = os.path.join(workspace_root, ".github", "actions", "multi-gpu")
            env["PYTHONPATH"] = plugin_dir + os.pathsep + env.get("PYTHONPATH", "")
        workers = min(_setting(test_settings.PYTEST_WORKERS, paths, 1), max_slots) if len(paths) == 1 else 1
        spec = JobSpec(
            label=job.path,
            targets=[target for path in paths for target in selection.node_ids.get(os.path.normpath(path), [path])],
            workspace_root=workspace_root,
            timeout=timeout,
            startup_deadline=min(timeout, startup),
            marker=selection.marker,
            k_expr=selection.k_expr,
            env=env,
            watch=WatchOptions(echo=max_slots == 1, workers=workers, on_started=context.mark_started),
        )
        result = run_job(spec)
        if queue:
            mark_queued_file_done(queue, job.path)
        return result

    return run_test_files(jobs, run, max_slots=max_slots)


def _queued_job(path: str, max_slots: int, members: dict[str, list[str]]) -> TestFileJob:
    members[path] = [path]
    slots = (
        max_slots
        if os.path.basename(path) in test_settings.EXCLUSIVE_TESTS
        else _setting(test_settings.PYTEST_WORKERS, [path], 1)
    )
    return TestFileJob(path=path, slots=slots, renders=_starts_renderer([path]))


def format_results(results: dict[str, JobResult], device: str) -> str:
    """Summary counts and a table of every job (slowest first) with its test cases."""
    statuses = [result.status for result in results.values()]
    passing = sum(not result.failed for result in results.values())
    exit_code = resolve_exit_code(statuses)
    wall = sum(result.wall_time for result in results.values())
    test_time = sum(result.test_time for result in results.values())
    lines = [
        "",
        "===================",
        "Test Result Summary",
        "===================",
        f"Total: {len(results)}",
        f"Passing: {passing}",
        f"Failing: {statuses.count('FAILED')}",
        f"Crashed: {statuses.count('CRASHED')}",
        f"Startup Hang: {statuses.count('STARTUP_HANG')}",
        f"Timeout: {statuses.count('TIMEOUT')}",
        f"Passing Percentage: {100 * passing / len(results) if results else 100:.2f}%",
        f"Exit Code: {exit_code} ({EXIT_CODE_LABELS[exit_code]})",
        f"Total Wall Time: {_hms(wall)}",
        f"Total Test Time: {_hms(test_time)}",
        "",
        "All Test File Results",
    ]
    table = PrettyTable(field_names=["Test Path", "GPU", "Result", "Test (s)", "Wall (s)", "# Tests"])
    table.align["Test Path"] = "l"
    for label, result in sorted(results.items(), key=lambda item: -item[1].wall_time):
        passed = result.tests - result.failures - result.errors - result.skipped
        table.add_row(
            [
                label,
                device,
                result.status,
                f"{result.test_time:0.2f}",
                f"{result.wall_time:0.2f}",
                f"{passed}/{result.tests}",
            ]
        )
        for name, status, seconds in result.cases:
            table.add_row([f"    ↳ {name}", "", status, f"{seconds:0.2f}", "", ""])
    return "\n".join(lines) + "\n" + table.get_string()


def _hms(seconds: float) -> str:
    return f"{seconds // 3600:.0f}h{seconds // 60 % 60:.0f}m{seconds % 60:.2f}s"


ALLOW_EMPTY_ENV_VAR = "TEST_ALLOW_EMPTY_SELECTION"
EMPTY_SELECTION_MESSAGE = (
    f"This job's selection ran zero tests; a job that is allowed to select nothing must set {ALLOW_EMPTY_ENV_VAR}=1"
)


def allows_empty_selection() -> bool:
    """Whether this job opted in to selecting zero tests (e.g. a package with no tests in the nightly tier)."""
    return os.environ.get(ALLOW_EMPTY_ENV_VAR, "").strip().lower() in ("1", "true", "yes")


def _empty_selection_report(selection: Selection) -> JUnitXml:
    details = f"marker: {selection.marker or '-'}, -k: {selection.k_expr or '-'}, files: {len(selection.files)}"
    return _error_report("selection", "empty_selection", EMPTY_SELECTION_MESSAGE, details)


DURATIONS_FILE = f"{REPORTS_DIR}/test-durations.json"
"""Measured cost of each job of this run, which ``tools/update_test_durations.py`` folds into the shard plan."""


def _write_durations(results: dict[str, JobResult], selection: Selection, workspace_root: str) -> None:
    durations = {
        os.path.relpath(label, workspace_root).replace(os.sep, "/"): {
            "seconds": round(result.wall_time, 1),
            "tests": result.tests,
            "chunks": selection.chunks.get(label, ""),
        }
        for label, result in results.items()
        # A crash, hang or timeout says nothing about how long the file takes; a group has no file to plan.
        if os.path.isfile(label) and result.status not in _EXIT_CODE_BY_STATUS
    }
    with contextlib.suppress(OSError), open(DURATIONS_FILE, "w", encoding="utf-8") as handle:
        json.dump({"marker": selection.marker, "files": durations}, handle, indent=1, sort_keys=True)


def pytest_sessionstart(session):
    workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    result_path = os.path.join(REPORTS_DIR, os.environ.get("TEST_RESULT_FILE", "full_report.xml"))
    os.makedirs(REPORTS_DIR, exist_ok=True)
    try:
        selection = select_from_env(workspace_root)
    except SelectionError as error:
        pytest.exit(str(error), returncode=1)

    queued = bool(os.environ.get("ISAACLAB_TEST_QUEUE"))
    if not selection.files and not queued:
        filtered = any(os.environ.get(name) for name in ("TEST_FILTER_PATTERN", "TEST_INCLUDE_FILES", "CI_MARKER"))
        if not filtered:
            pytest.exit("No test files found", returncode=1)
        if not allows_empty_selection():
            _empty_selection_report(selection).write(result_path)
            pytest.exit(EMPTY_SELECTION_MESSAGE, returncode=EXIT_TESTS_FAILED)
        JUnitXml().write(result_path)
        pytest.exit("No test files match this job's selection", returncode=0)

    logger.info(
        f"Found {len(selection.files)} test files (marker: {selection.marker or '-'}, -k: {selection.k_expr or '-'})"
    )
    for path in selection.files:
        logger.info(f"  - {path}")

    results = run_selection(selection, workspace_root)

    full_report = JUnitXml()
    for result in results.values():
        if result.report is not None:
            full_report += result.report
    if not queued and not allows_empty_selection() and sum(result.tests for result in results.values()) == 0:
        logger.error(EMPTY_SELECTION_MESSAGE)
        full_report += _empty_selection_report(selection)
        results["selection"] = JobResult("FAILED", None, 0.0, tests=1, errors=1)
    full_report.write(result_path)
    logger.info(f"Report written to {result_path}")
    _write_durations(results, selection, workspace_root)
    logger.info(format_results(results, resolve_test_sim_device()))
    pytest.exit("Custom test execution completed", returncode=resolve_exit_code([r.status for r in results.values()]))
