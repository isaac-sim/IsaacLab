# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Decide which test files a ``pytest tools`` run executes.

Every input comes from the environment (set by ``.github/actions/run-tests`` or a workflow):

=========================  ==========================================================================================
``TEST_FILTER_PATTERN``    comma-separated substrings; a file is kept when its path contains any of them
``TEST_EXCLUDE_PATTERN``   comma-separated substrings; a file is dropped when its path contains any of them
``TEST_INCLUDE_FILES``     comma-separated basenames; only these run, even if ``test_settings.TESTS_TO_SKIP`` lists them
``TEST_NODE_IDS``          newline-separated node IDs (``path::test``) to run instead of whole files
``TEST_NODE_IDS_FILE/KEY`` the same, read from an array in a TOML file
``CI_MARKER``              pytest ``-m`` expression, e.g. one of :data:`TIER_MARKERS` or ``windows_ci``
``ISAACSIM_CI_SHORT``      ``true`` selects ``-m isaacsim_ci`` (owned by Isaac Sim's external pipeline)
``TEST_SHARD_INDEX/COUNT`` run shard INDEX of COUNT duration-balanced shards (see :func:`plan_shards`)
``ISAACLAB_TEST_QUEUE``    claim files from a directory shared with sibling shards instead (multi-GPU lane)
=========================  ==========================================================================================

Shards are balanced by the per-file seconds in ``tools/test_durations.json`` (refreshed with
``tools/update_test_durations.py``), and a file longer than :data:`SPLIT_SECONDS` is split into chunks of its tests
spread over several shards, so no shard waits on one long file. Every shard computes the same plan.

A marker expression is also applied to the files statically (:func:`may_select`): a file whose tests can never
match is not started at all. That matters because ``-m`` deselects only after import, and most Kit tests boot
the simulator when their module is imported.
"""

from __future__ import annotations

import ast
import contextlib
import heapq
import json
import math
import os
from dataclasses import dataclass, field

import test_settings
import tomllib
from _pytest.mark.expression import Expression

from isaaclab.test.utils import resolve_test_sim_device

TIER_MARKERS = {
    "pr": "not nightly and not postmerge and not pr",
    "postmerge": "postmerge and not nightly",
    "nightly": "nightly",
}
"""The marker expression of each CI tier, as ``build.yaml`` passes it in ``CI_MARKER``.

``pr`` runs on every pull request and in the merge queue (tests marked ``pr`` run in the one-process PR Gate
instead, so they are left out here), ``postmerge`` on every push to a protected branch, and ``nightly`` on the
nightly schedule. Unmarked tests are in the ``pr`` tier.
"""

DURATIONS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_durations.json")
"""Measured seconds per test file and tier; see ``tools/update_test_durations.py``."""

DEFAULT_FILE_SECONDS = 20.0
"""Assumed cost of a file missing from :data:`DURATIONS_FILE`: about one simulator start plus a few tests."""

SPLIT_SECONDS = 120.0
"""A file measured longer than this is split into chunks of its tests, each about this long."""

CHUNKS_ENV_VAR = "ISAACLAB_TEST_CHUNKS"
"""Set on a test process to ``"<i>[,<j>...]/<n>"``: run only the tests whose collection index modulo ``n`` is listed.

Applied by the repo-root ``conftest.py`` after marker deselection, so the chunks of a file partition its tests.
"""


class SelectionError(Exception):
    """The run's selection settings are inconsistent; the run must fail rather than test the wrong thing."""


@dataclass
class Selection:
    files: list[str]
    """Absolute test file paths, sorted."""
    node_ids: dict[str, list[str]] = field(default_factory=dict)
    """Exact node IDs to pass instead of the file, keyed by file."""
    marker: str = ""
    """``-m`` expression for every pytest process."""
    k_expr: str = ""
    """``-k`` expression for every pytest process."""
    chunks: dict[str, str] = field(default_factory=dict)
    """:data:`CHUNKS_ENV_VAR` value for files of which this shard runs only some chunks, keyed by file."""


def _csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def select_from_env(workspace_root: str) -> Selection:
    """Build the run's :class:`Selection` from the environment variables listed in the module docstring."""
    env = os.environ
    node_ids = _node_ids_by_file(workspace_root)
    include_files = set(_csv(env.get("TEST_INCLUDE_FILES", ""))) | {os.path.basename(path) for path in node_ids}
    marker = env.get("CI_MARKER", "") or ("isaacsim_ci" if env.get("ISAACSIM_CI_SHORT") == "true" else "")
    files = collect_test_files(
        [os.path.join(workspace_root, "scripts"), os.path.join(workspace_root, "source")],
        include=_csv(env.get("TEST_FILTER_PATTERN", "")),
        exclude=_csv(env.get("TEST_EXCLUDE_PATTERN", "")),
        include_files={os.path.basename(name) for name in include_files},
    )
    if marker:
        files = [path for path in files if may_select(path, marker)]
    if node_ids:
        missing = sorted(set(node_ids) - {os.path.normpath(path) for path in files})
        if missing:
            raise SelectionError(f"Configured test node ID files were not collected: {missing}")
        files = [path for path in files if os.path.normpath(path) in node_ids]
    chunks: dict[str, str] = {}
    index, count = env.get("TEST_SHARD_INDEX", ""), env.get("TEST_SHARD_COUNT", "")
    if index and count:
        if not 0 <= int(index) < int(count):
            raise SelectionError(f"TEST_SHARD_INDEX={index} is outside 0..{int(count) - 1}")
        # Node IDs pin exact tests, so splitting their files further would run a subset of a subset.
        durations = {} if node_ids else load_durations(marker, workspace_root)
        chunks = plan_shards(files, int(count), durations)[int(index)]
        files = sorted(chunks)
        chunks = {path: value for path, value in chunks.items() if value}
    return Selection(
        files=files, node_ids=node_ids, marker=marker, k_expr=env.get("TEST_K_EXPR", "").strip(), chunks=chunks
    )


def load_durations(marker: str, workspace_root: str) -> dict[str, tuple[float, int]]:
    """Return ``{absolute path: (seconds, tests)}`` measured for the tier whose marker is ``marker``.

    Files of a marker that is no tier, or of a tier not measured yet, are not listed; they cost
    :data:`DEFAULT_FILE_SECONDS` and are never split.
    """
    tier = next((name for name, expression in TIER_MARKERS.items() if expression == marker), None)
    try:
        with open(DURATIONS_FILE, encoding="utf-8") as handle:
            table = json.load(handle).get(tier, {}) if tier else {}
    except (OSError, ValueError) as error:
        raise SelectionError(f"Could not read {DURATIONS_FILE}: {error}") from error
    return {
        os.path.normpath(os.path.join(workspace_root, path)): (float(seconds), int(tests))
        for path, (seconds, tests) in table.items()
    }


def plan_shards(files: list[str], count: int, durations: dict[str, tuple[float, int]]) -> list[dict[str, str]]:
    """Split ``files`` into ``count`` shards of about equal measured time.

    A file longer than :data:`SPLIT_SECONDS` becomes up to one chunk per test, each chunk a unit of its own.
    Units are dealt longest first to the least loaded shard, which is deterministic, so every shard computes the
    same plan without talking to the others.

    Returns:
        Per shard, ``{file: chunks}`` where ``chunks`` is the :data:`CHUNKS_ENV_VAR` value for the chunks of the
        file this shard runs, or ``""`` when it runs the whole file.
    """
    units = []
    for path in files:
        seconds, tests = durations.get(os.path.normpath(path), (DEFAULT_FILE_SECONDS, 1))
        parts = max(1, min(tests, math.ceil(seconds / SPLIT_SECONDS)))
        units += [(seconds / parts, path, part, parts) for part in range(parts)]
    units.sort(key=lambda unit: (-unit[0], unit[1], unit[2]))
    loads = [(0.0, shard) for shard in range(count)]
    taken: list[dict[str, list[int]]] = [{} for _ in range(count)]
    parts_of = {}
    for seconds, path, part, parts in units:
        load, shard = heapq.heappop(loads)
        taken[shard].setdefault(path, []).append(part)
        parts_of[path] = parts
        heapq.heappush(loads, (load + seconds, shard))
    return [
        {
            path: "" if len(parts) == parts_of[path] else f"{','.join(map(str, sorted(parts)))}/{parts_of[path]}"
            for path, parts in shard.items()
        }
        for shard in taken
    ]


def collect_test_files(
    source_dirs: list[str], include: list[str], exclude: list[str], include_files: set[str]
) -> list[str]:
    """Walk ``source_dirs`` for ``test_*.py`` files that pass every filter.

    ``install_ci/`` is skipped: it has its own pytest config and runs through ``tools/run_install_ci.py``.
    """
    files = []
    for source_dir in source_dirs:
        if not os.path.isdir(source_dir):
            raise SelectionError(f"source directory not found: {source_dir}")
        for root, _, names in os.walk(source_dir):
            if "install_ci" in root.replace("\\", "/").split("/"):
                continue
            for name in names:
                path = os.path.join(root, name)
                if not (name.startswith("test_") and name.endswith(".py")):
                    continue
                if include_files and name not in include_files:
                    continue
                if not include_files and name in test_settings.TESTS_TO_SKIP:
                    continue
                if include and not any(pattern in path for pattern in include):
                    continue
                if any(pattern in path for pattern in exclude):
                    continue
                files.append(path)
    files.sort()
    return files


def may_select(path: str, marker_expression: str) -> bool:
    """Return whether any test in ``path`` can match ``marker_expression``, judged from its source alone.

    Each test function is evaluated with its module, class and decorator marks, both with and without the marks
    of its ``pytest.param`` rows. Unknown cases (unparsable source, no visible test function) answer ``True``.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            tree = ast.parse(handle.read(), filename=path)
    except (OSError, SyntaxError, ValueError):
        return True
    expression = Expression.compile(marker_expression)
    module_marks = _pytestmark(tree.body)
    # Marks in module-level helpers, e.g. ``DEVICES = ["cuda", pytest.param("cpu", marks=pytest.mark.nightly)]``
    # used by a decorator, may reach any test's rows.
    helper_marks = set().union(
        *(_mark_names(node) for node in tree.body if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)))
    )
    tests_seen = False
    for node, inherited in _test_functions(tree.body, module_marks):
        tests_seen = True
        direct, rows = _decorator_marks(node.decorator_list)
        for marks in (inherited | direct, inherited | direct | rows | helper_marks):
            if expression.evaluate(lambda name, **_: name in marks):
                return True
    return not tests_seen


def _mark_names(node: ast.AST) -> set[str]:
    """Names ``X`` of every ``pytest.mark.X`` / ``mark.X`` attribute below ``node``."""
    names = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Attribute):
            owner = child.value
            owner_name = owner.attr if isinstance(owner, ast.Attribute) else getattr(owner, "id", None)
            if owner_name == "mark":
                names.add(child.attr)
    return names


def _pytestmark(body: list[ast.stmt]) -> set[str]:
    marks = set()
    for statement in body:
        targets = statement.targets if isinstance(statement, ast.Assign) else [getattr(statement, "target", None)]
        if any(isinstance(target, ast.Name) and target.id == "pytestmark" for target in targets):
            marks |= _mark_names(statement.value)
    return marks


def _decorator_marks(decorators: list[ast.expr]) -> tuple[set[str], set[str]]:
    """Split decorator marks into the decorators' own names and the marks nested in their arguments."""
    direct, nested = set(), set()
    for decorator in decorators:
        head = decorator.func if isinstance(decorator, ast.Call) else decorator
        direct |= _mark_names(head)
        if isinstance(decorator, ast.Call):
            for argument in [*decorator.args, *(keyword.value for keyword in decorator.keywords)]:
                nested |= _mark_names(argument)
    return direct, nested


def _test_functions(body: list[ast.stmt], inherited: set[str]):
    for node in body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            yield node, inherited
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            class_marks = inherited | _decorator_marks(node.decorator_list)[0] | _pytestmark(node.body)
            yield from _test_functions(node.body, class_marks)


def _node_ids_by_file(workspace_root: str) -> dict[str, list[str]]:
    """Group the node IDs of ``TEST_NODE_IDS`` and ``TEST_NODE_IDS_FILE``/``_KEY`` by absolute file path."""
    node_ids = [line.strip() for line in os.environ.get("TEST_NODE_IDS", "").splitlines() if line.strip()]
    node_ids += _node_ids_from_toml(workspace_root)
    if len(node_ids) != len(set(node_ids)):
        raise SelectionError("Configured test node IDs contain duplicates")
    grouped: dict[str, list[str]] = {}
    for node_id in node_ids:
        node_id = node_id.replace("\\", "/")
        if "::" not in node_id:
            raise SelectionError(f"Configured test node ID must include '::': {node_id}")
        file_part = node_id.split("::", 1)[0]
        path = os.path.normpath(os.path.join(workspace_root, file_part))  # join keeps an absolute file_part
        if not os.path.exists(path):
            raise SelectionError(f"Configured test node ID file does not exist: {node_id}")
        grouped.setdefault(path, []).append(node_id)
    return grouped


def _node_ids_from_toml(workspace_root: str) -> list[str]:
    file, key = os.environ.get("TEST_NODE_IDS_FILE", ""), os.environ.get("TEST_NODE_IDS_KEY", "")
    if not (file or key):
        return []
    if not (file and key):
        raise SelectionError("Both TEST_NODE_IDS_FILE and TEST_NODE_IDS_KEY must be set together")
    try:
        with open(os.path.join(workspace_root, file), "rb") as stream:
            node_ids = tomllib.load(stream).get(key)
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise SelectionError(f"Could not read TEST_NODE_IDS_FILE {file!r}: {error}") from error
    if not node_ids or not isinstance(node_ids, list) or not all(isinstance(entry, str) for entry in node_ids):
        raise SelectionError(f"{key!r} must be a non-empty TOML array of strings in {file}")
    return node_ids


# -- shared work queue (multi-GPU lane) ------------------------------------------------------------------------------
#
# ``queue/`` holds one empty file per pending test path (``/`` encoded as ``__``). A shard claims one by renaming it
# into ``inflight/<shard>/`` -- rename is atomic, so two shards racing for an entry cannot both win -- and moves it to
# ``done/<shard>/`` when the file finished. Anything left in ``inflight/`` at job end is a crashed claim, which
# ``.github/actions/multi-gpu`` reconciles.


def _queue_shard() -> str:
    return os.environ.get("ISAACLAB_TEST_QUEUE_SHARD") or resolve_test_sim_device().replace(":", "-")


def queued_files(queue_dir: str):
    """Yield test paths claimed from the shared queue until it is empty."""
    pending = os.path.join(queue_dir, "queue")
    inflight = os.path.join(queue_dir, "inflight", _queue_shard())
    os.makedirs(inflight, exist_ok=True)
    while True:
        try:
            entries = sorted(os.listdir(pending))
        except FileNotFoundError:
            return
        for entry in entries:
            try:
                os.rename(os.path.join(pending, entry), os.path.join(inflight, entry))
            except FileNotFoundError:
                continue  # another shard claimed it first
            yield entry.replace("__", "/")
            break
        else:
            return


def mark_queued_file_done(queue_dir: str, test_path: str) -> None:
    entry = test_path.replace("/", "__")
    done = os.path.join(queue_dir, "done", _queue_shard())
    os.makedirs(done, exist_ok=True)
    with contextlib.suppress(FileNotFoundError):
        os.rename(os.path.join(queue_dir, "inflight", _queue_shard(), entry), os.path.join(done, entry))
