# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Repo-root pytest configuration shared by every ``source/`` and ``scripts/`` test.

Collects the markers applied to each test and records them in the JUnit XML report so that CI
can carry them into the uploaded test artifact.

Also maintains a crash journal (see :data:`JOURNAL_ENV_VAR`). pytest writes its JUnit XML once,
at the end of the session, so a run killed before then - a Kit shutdown crash, an OOM kill, a
hard timeout - loses every verdict it had already printed. The journal records collection,
per-test start/finish, and per-test outcomes as they happen, letting ``tools/conftest.py``
rebuild a real report instead of a single synthetic ``test_execution`` entry.

Also hands ``tools/conftest.py`` the output pytest captured from passing tests (see :data:`CAPTURED_OUTPUT_ENV_VAR`).
pytest prints it only for a failing test, so the runner's output budget would otherwise never see it.

Level markers (``unit`` / ``integration`` / ``benchmark``) are applied per file via a module-level ``pytestmark``
and registered in the repo-root ``pyproject.toml``. Select them with the standard ``-m`` syntax,
e.g. ``pytest -m unit source/isaaclab/test`` or ``pytest -m "not unit" source/isaaclab/test``.

Also loads ``tools/ovrtx_log.py``, which replays the OVRTX renderer log per test, so every suite that
builds a renderer reports what it logged the same way, and ``tools/hang_dump.py``, which lets the CI
runner ask this process for a stack dump before it kills it for hanging.

PR-gate support (``pytest -m pr`` over the whole repo in one process, see ``.github/workflows/pr-gate.yaml``):

* A run whose ``-m`` expression requires ``pr`` never imports a test module that contains no ``pytest.mark.pr``,
  nor a directory without one. ``-m`` deselects only after import, and many modules launch a simulator at import.
* A test marked ``gpu`` needs a CUDA device. Rows parametrized over a ``cuda`` device are marked ``gpu``
  automatically. Without CUDA these tests skip; the PR gate deselects them on its CPU job instead
  (``-m "pr and not gpu"``) and runs them on its GPU job (``-m "pr and gpu"``).
* ``--fail-on-skip`` turns any skipped test into a session failure, so a test that silently skips in the PR gate
  (and therefore runs nowhere) cannot hide; ``--collected-nodeids`` writes what a run selected, for the same check.
"""

from __future__ import annotations

import functools
import json
import os
import re
from pathlib import Path

import pytest

try:
    import warp as wp
except ModuleNotFoundError as exc:
    if exc.name != "warp":
        raise
else:
    wp.config.enable_backward = False

pytest_plugins = ["tools.ovrtx_log", "tools.hang_dump"]

JOURNAL_ENV_VAR = "ISAACLAB_TEST_JOURNAL"
"""Environment variable naming the crash-journal file. Unset (the default) disables journaling."""

CAPTURED_OUTPUT_ENV_VAR = "ISAACLAB_TEST_CAPTURED_OUTPUT"
"""Environment variable naming the file unprinted captured output is appended to. Unset (the default) disables it."""

_MAX_LONGREPR_CHARS = 4000
"""Maximum characters of a failure representation stored on a single journal record."""


def _journal_write(record: dict) -> None:
    """Append one JSON record to the crash journal, when one is configured.

    The per-record flush is the whole point: it puts the data in the OS page cache before the
    next test starts, so a process killed by a signal cannot take down verdicts it had already
    reported. Journaling failures are swallowed — losing debug context must never fail a run.

    Under ``pytest-xdist`` the controller receives every worker's start, report and finish, so only
    it journals those; each worker journaling too would record every event twice and leave a
    worker crash that xdist recovered from looking like an in-flight test. The controller never
    collects, so the ``collected`` record comes from the first worker instead (every worker
    collects the same items).
    """
    path = os.environ.get(JOURNAL_ENV_VAR)
    if not path:
        return
    worker = os.environ.get("PYTEST_XDIST_WORKER")
    if worker and (record["event"] != "collected" or worker != "gw0"):
        return
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
            handle.flush()
    except (OSError, TypeError, ValueError):
        pass


def _marker_value(item, registered: set[str]) -> str:
    """Return an item's registered markers as the comma-separated ``markers`` property value."""
    return ",".join(sorted(mark.name for mark in item.iter_markers() if mark.name in registered))


def _registered_markers(config) -> set[str]:
    """Return the marker names registered in the repo-root ``pyproject.toml``."""
    return {entry.split(":", 1)[0].strip() for entry in config.getini("markers")}


def pytest_collection_modifyitems(config, items):
    """Record each collected test's registered markers for the JUnit report.

    Each item's marker set (taken from its ``@pytest.mark`` annotations) is recorded
    as a ``user_properties`` entry so it is emitted into the JUnit XML report as
    ``<property name="markers" value="...">``. CI's ``upload-omni-github-test-results``
    action reads that property and carries the markers into the uploaded test artifact.

    Only markers registered in the repo-root ``pyproject.toml`` (e.g. ``unit``,
    ``integration``, ``benchmark``, ``rendering``) are recorded; pytest's built-in structural marks
    (``parametrize``, ``skip``, ``usefixtures``, ...) are excluded so they do not leak
    into the artifact's ``test_type`` field.
    """
    _apply_gpu_marks(items)
    registered = _registered_markers(config)
    for item in items:
        item.user_properties.append(("markers", _marker_value(item, registered)))


CHUNKS_ENV_VAR = "ISAACLAB_TEST_CHUNKS"
"""Set by ``tools/conftest.py`` when a CI shard runs only some chunks of a long file (see ``tools/_selection.py``)."""


class _ChunkFilter:
    """Keep only this process's chunks of the file (``ISAACLAB_TEST_CHUNKS``), registered when the variable is set.

    A plugin of its own rather than another hook in this module, so that its wrapper runs after every other
    ``pytest_collection_modifyitems`` -- ``-m``/``-k`` deselection included -- and the chunks of a file partition
    exactly the tests the tier selects.
    """

    def __init__(self, value: str):
        picked, _, count = value.partition("/")
        self.keep = {int(index) for index in picked.split(",")}
        self.count = int(count)

    @pytest.hookimpl(hookwrapper=True)
    def pytest_collection_modifyitems(self, config, items):
        yield
        selected, dropped = [], []
        for position, item in enumerate(items):
            (selected if position % self.count in self.keep else dropped).append(item)
        if dropped:
            config.hook.pytest_deselected(items=dropped)
            items[:] = selected


def pytest_collection_finish(session):
    """Journal the node IDs that will actually run, with their markers.

    Journaling from :func:`pytest_collection_modifyitems` would record tests that are about to be
    dropped: pytest's own mark plugin applies ``-k`` / ``-m`` deselection from a ``trylast`` hook,
    which runs after this file's. Since ``tools/conftest.py`` splits a run into passes selected by
    marker and device, a rebuilt crash report would then emit every other pass's tests as "not run"
    skips, inflating the counts and duplicating node IDs whose real verdicts came from the sibling
    pass. ``session.items`` is post-deselection, so it holds exactly the tests this pass runs.

    The markers are journaled alongside the node IDs so a crash-rebuilt report can reproduce the
    ``markers`` property, keeping ``test_type`` consistent with a clean run.
    """
    if path := session.config.getoption("collected_nodeids", None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text("".join(f"{item.nodeid}\n" for item in session.items), encoding="utf-8")
    registered = _registered_markers(session.config)
    markers = {}
    for item in session.items:
        value = _marker_value(item, registered)
        if value:
            markers[item.nodeid] = value
    _journal_write(
        {
            "event": "collected",
            "node_ids": [item.nodeid for item in session.items],
            "markers": markers,
        }
    )


def pytest_runtest_logstart(nodeid, location):
    """Journal that a test is about to run, so a crash can be attributed to it."""
    _journal_write({"event": "start", "node_id": nodeid})


def _keep_unprinted_output(report) -> None:
    """Append the output a passing or skipped test phase captured, which no report prints."""
    path = os.environ.get(CAPTURED_OUTPUT_ENV_VAR)
    # Under pytest-xdist the controller receives every worker's reports, so it alone records them.
    if not path or report.failed or os.environ.get("PYTEST_XDIST_WORKER"):
        return
    # A report also carries the sections of the phases before it; only this phase's are new.
    names = (f"Captured stdout {report.when}", f"Captured stderr {report.when}")
    if texts := [text for name, text in report.sections if name in names]:
        with open(path, "a", encoding="utf-8", errors="replace") as file:
            file.writelines(texts)


def pytest_runtest_logreport(report):
    """Journal a test phase's outcome as soon as pytest resolves it, and keep the output no report prints.

    Passing setup and teardown phases are skipped to keep the journal small; everything that
    decides a test's reported outcome (the call phase, plus any non-passing phase) is kept.
    """
    _keep_unprinted_output(report)
    if report.skipped and not hasattr(report, "wasxfail"):
        _SKIPPED.append(f"{report.nodeid}: {_skip_reason(report)}")
    if report.when != "call" and report.outcome == "passed":
        return
    _journal_write(
        {
            "event": "result",
            "node_id": report.nodeid,
            "when": report.when,
            "outcome": report.outcome,
            "duration": getattr(report, "duration", 0.0),
            "longrepr": str(report.longrepr)[-_MAX_LONGREPR_CHARS:] if report.longrepr else "",
        }
    )


def pytest_runtest_logfinish(nodeid, location):
    """Journal that a test completed teardown.

    A node with a ``start`` and no ``finish`` is the one that was in flight when the process
    died. When every started node also finished, the crash happened during session shutdown
    and must not be blamed on the last test that ran.
    """
    _journal_write({"event": "finish", "node_id": nodeid})


# -- PR gate: tier pruning, GPU partition, fail-on-skip -------------------------------------------------------------

_PR_MARK = re.compile(rb"pytest\.mark\.pr\b")
"""Source text that marks a test (or a whole module) for the PR tier."""

_CUDA_UNAVAILABLE = "needs a CUDA device (marked gpu)"


def pytest_addoption(parser):
    parser.addoption(
        "--fail-on-skip",
        action="store_true",
        help="Fail the session if any test is skipped. The PR gate uses it so no selected test can silently not run.",
    )
    parser.addoption(
        "--collected-nodeids",
        metavar="PATH",
        help="Write the node IDs selected to run (after -m/-k) to PATH, one per line. The PR gate diffs these.",
    )


def pytest_configure(config):
    if value := os.environ.get(CHUNKS_ENV_VAR):
        config.pluginmanager.register(_ChunkFilter(value), "isaaclab-test-chunks")


def _requires_pr_mark(config) -> bool:
    """Return whether the ``-m`` expression can only select tests marked ``pr``.

    Evaluated with every other marker present and with every other marker absent; when both are false
    the expression needs ``pr``. That holds for the gate's ``pr``, ``pr and gpu`` and ``pr and not gpu``.
    """
    markexpr = config.getoption("markexpr", "")
    if not markexpr:
        return False
    from _pytest.mark.expression import Expression

    expression = Expression.compile(markexpr)
    return not any(
        expression.evaluate(lambda name, other=other, **_: name != "pr" and other) for other in (True, False)
    )


@functools.cache
def _has_pr_mark(path: Path) -> bool:
    """Return whether ``path`` (a test file, or any test file below a directory) mentions ``pytest.mark.pr``."""
    if path.is_file():
        try:
            return bool(_PR_MARK.search(path.read_bytes()))
        except OSError:
            return True  # unreadable: let pytest report it
    return any(_has_pr_mark(child) for child in path.rglob("test_*.py"))


def pytest_ignore_collect(collection_path, config):
    """Skip importing modules and directories that hold no PR-tier test when the run selects only that tier."""
    if not _requires_pr_mark(config):
        return None
    path = Path(collection_path)
    if path.is_dir() or (path.name.startswith("test_") and path.suffix == ".py"):
        return True if not _has_pr_mark(path) else None
    return None


def _cuda_available() -> bool:
    import torch

    return torch.cuda.is_available()


def _marks_cuda_row(item) -> bool:
    """Return whether a parametrized item runs on a CUDA device, e.g. a ``test_devices()`` row ``cuda:0``.

    Also true for the placeholder row pytest makes when a device list is empty: without CUDA, a
    ``test_devices("01")``-style list has no rows, and the test belongs to the GPU job, not to a CPU skip.
    """
    callspec = getattr(item, "callspec", None)
    if callspec is None:
        return False
    if any(isinstance(value, str) and value.startswith("cuda") for value in callspec.params.values()):
        return True
    skip = item.get_closest_marker("skip")
    return skip is not None and str(skip.kwargs.get("reason", "")).startswith("got empty parameter set")


def _apply_gpu_marks(items) -> None:
    """Mark CUDA rows ``gpu`` and skip ``gpu`` tests on a host without CUDA (pytest deselects ``-m`` after this)."""
    gpu_items = []
    for item in items:
        if _marks_cuda_row(item) and not item.get_closest_marker("gpu"):
            item.add_marker(pytest.mark.gpu)
        if item.get_closest_marker("gpu"):
            gpu_items.append(item)
    if gpu_items and not _cuda_available():
        for item in gpu_items:
            item.add_marker(pytest.mark.skip(reason=_CUDA_UNAVAILABLE))


_SKIPPED: list[str] = []
"""Node IDs (with reasons) skipped in this session, collected for ``--fail-on-skip``."""


def pytest_collectreport(report):
    if report.skipped:
        _SKIPPED.append(f"{report.nodeid}: {_skip_reason(report)}")


def _skip_reason(report) -> str:
    longrepr = report.longrepr
    return longrepr[2] if isinstance(longrepr, tuple) and len(longrepr) == 3 else str(longrepr)


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    if config.getoption("fail_on_skip", False) and _SKIPPED:
        terminalreporter.section("--fail-on-skip: these tests were selected but did not run", sep="=", red=True)
        for line in _SKIPPED:
            terminalreporter.line(line)


def pytest_sessionfinish(session, exitstatus):
    if session.config.getoption("fail_on_skip", False) and _SKIPPED and exitstatus == 0:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED
