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

Also checks ``pytest.mark.ov`` on executed ``source/`` tests outside ``source/isaaclab_ov/test``: tests that newly
load an Omniverse runtime wheel (:data:`_OV_LIBRARIES`) must carry ``pytest.mark.ov``, and files whose ``ov`` mark
comes from a shared helper must still contain the literal ``pytest.mark.ov`` token so CI file selection discovers
them. Cached imports from earlier tests in the same process are not re-detected.

Also loads ``tools/ovrtx_log.py``, which replays the OVRTX renderer log per test, so every suite that
builds a renderer reports what it logged the same way, and ``tools/hang_dump.py``, which lets the CI
runner ask this process for a stack dump before it kills it for hanging.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import types
from dataclasses import dataclass, field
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

_OV_LIBRARIES = ("ovphysx", "ovrtx", "ovstage", "ovstage_usd", "ovfoundation")
"""Omniverse runtime wheels whose import requires ``pytest.mark.ov``."""

_OV_MARKER = "ov"
"""Pytest marker name for tests that import or run :data:`_OV_LIBRARIES`."""

_OV_MARKER_TOKEN = "pytest.mark.ov"
"""Source token CI test planners search for when selecting OV test files."""

_OV_PACKAGE_TESTS = Path("source/isaaclab_ov/test")
"""``isaaclab_ov`` test directory, whose files CI selects as a whole without per-file ``ov`` marks."""


def _loaded_ov_libraries() -> set[str]:
    """Return installed Omniverse runtime libraries currently loaded in ``sys.modules``.

    Unit tests that stub ``sys.modules`` with ``MagicMock``, ``SimpleNamespace``, or loader-less
    ``ModuleSpec`` doubles have no module loader and do not count as importing an OV wheel.
    """
    loaded: set[str] = set()
    for name in _OV_LIBRARIES:
        module = sys.modules.get(name)
        spec = getattr(module, "__spec__", None) if isinstance(module, types.ModuleType) else None
        if spec is not None and spec.loader is not None:
            loaded.add(name)
    return loaded


@dataclass
class _OvMarkerState:
    """Per-session state for :data:`_OV_MARKER` checks."""

    checked_paths: dict[Path, bool] = field(default_factory=dict)
    seen_libraries: set[str] = field(default_factory=_loaded_ov_libraries)
    collection_loads: dict[Path, set[str]] = field(default_factory=dict)
    unmarked_collection_modules: dict[Path, set[str]] = field(default_factory=dict)
    file_has_token: dict[Path, bool] = field(default_factory=dict)


def _ov_state(config) -> _OvMarkerState:
    """Return the per-config :class:`_OvMarkerState`, creating it on first access."""
    state = getattr(config, "_isaaclab_ov_marker_state", None)
    if state is None:
        state = _OvMarkerState()
        config._isaaclab_ov_marker_state = state
    return state


def _requires_ov_marker_guard(config, path: Path) -> bool:
    """Return whether ``path`` is a ``source/`` test file outside ``source/isaaclab_ov/test``.

    Results are cached on first observation (during collection or setup) so later test phases do
    not call :meth:`Path.resolve` while a test has monkeypatched :func:`os.path.realpath`.
    """
    state = _ov_state(config)
    cached = state.checked_paths.get(path)
    if cached is None:
        try:
            rel = path.resolve().relative_to(Path(config.rootpath).resolve())
        except ValueError:
            cached = False
        else:
            cached = len(rel.parts) >= 2 and rel.parts[0] == "source" and not rel.is_relative_to(_OV_PACKAGE_TESTS)
        state.checked_paths[path] = cached
    return cached


def _file_mentions_ov_marker(state: _OvMarkerState, path: Path) -> bool:
    """Return whether ``path`` names :data:`_OV_MARKER_TOKEN` in its source text."""
    cached = state.file_has_token.get(path)
    if cached is None:
        cached = _OV_MARKER_TOKEN in path.read_text(encoding="utf-8")
        state.file_has_token[path] = cached
    return cached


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


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    """Record checked test modules whose top-level import newly loads an Omniverse runtime library."""
    if not isinstance(collector, pytest.Module) or not _requires_ov_marker_guard(collector.config, collector.path):
        return (yield)
    state = _ov_state(collector.config)
    before = _loaded_ov_libraries()
    state.seen_libraries.update(before)
    try:
        return (yield)
    finally:
        current = _loaded_ov_libraries()
        if newly_loaded := (current - before - state.seen_libraries):
            state.collection_loads.setdefault(collector.path, set()).update(newly_loaded)
        state.seen_libraries.update(current)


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
    registered = _registered_markers(config)
    for item in items:
        item.user_properties.append(("markers", _marker_value(item, registered)))

    state = _ov_state(config)
    if state.collection_loads:
        marked_paths = {item.path for item in items if item.get_closest_marker(_OV_MARKER) is not None}
        for path, libraries in state.collection_loads.items():
            if path not in marked_paths:
                state.unmarked_collection_modules[path] = libraries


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


def _fail_if_unmarked_ov_phase(item, state: _OvMarkerState, before: set[str]) -> None:
    """Fail ``item`` when the preceding test phase newly loaded an OV wheel without ``pytest.mark.ov``."""
    current = _loaded_ov_libraries()
    newly_loaded = current - before - state.seen_libraries
    state.seen_libraries.update(current)
    if not newly_loaded or item.get_closest_marker(_OV_MARKER) is not None:
        return
    libraries = ", ".join(sorted(newly_loaded))
    pytest.fail(
        f"{item.nodeid} imported OV library ({libraries}) without @{_OV_MARKER_TOKEN}. "
        f"Mark the qualifying test, parameter, or module with {_OV_MARKER_TOKEN}.",
        pytrace=False,
    )


@contextlib.contextmanager
def _guard_ov_phase(item):
    """Fail ``item`` if the wrapped test phase newly loads an OV wheel without ``pytest.mark.ov``."""
    if not _requires_ov_marker_guard(item.config, item.path):
        yield
        return
    state = _ov_state(item.config)
    before = _loaded_ov_libraries()
    state.seen_libraries.update(before)
    try:
        yield
    except pytest.skip.Exception:
        _fail_if_unmarked_ov_phase(item, state, before)
        raise
    _fail_if_unmarked_ov_phase(item, state, before)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    """Enforce ``pytest.mark.ov`` on collection-time, helper-applied, and fixture-setup OV usage."""
    if _requires_ov_marker_guard(item.config, item.path):
        state = _ov_state(item.config)
        if collection_loaded := state.unmarked_collection_modules.get(item.path):
            libraries = ", ".join(sorted(collection_loaded))
            pytest.fail(
                f"{item.nodeid} comes from {item.path.name}, which imported OV library ({libraries}) during "
                f"collection without {_OV_MARKER_TOKEN}. Mark the module or its OV tests with {_OV_MARKER_TOKEN}.",
                pytrace=False,
            )
        if item.get_closest_marker(_OV_MARKER) is not None and not _file_mentions_ov_marker(state, item.path):
            pytest.fail(
                f"{item.nodeid} carries the '{_OV_MARKER}' marker from a helper, but {item.path.name} does not "
                f"contain '{_OV_MARKER_TOKEN}'. Name {_OV_MARKER_TOKEN} in the test file so CI file selection "
                "finds it.",
                pytrace=False,
            )
    with _guard_ov_phase(item):
        return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    """Enforce ``pytest.mark.ov`` on test-body OV library imports."""
    with _guard_ov_phase(item):
        return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item):
    """Enforce ``pytest.mark.ov`` on fixture-teardown OV library imports."""
    with _guard_ov_phase(item):
        return (yield)
