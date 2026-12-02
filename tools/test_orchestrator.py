# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the ``pytest tools`` orchestrator: selection, result classification and the process watchdog.

Run as ``tools-tests.yml`` does: ``PYTHONPATH=tools:source/isaaclab pytest --noconftest tools/test_orchestrator.py``.
Most tests fake the test process by patching ``capture_test_output_with_timeout``; the watchdog tests start real
processes and take a few seconds of wall clock each.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import shutil
import signal
import sys
from pathlib import Path
from types import ModuleType

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import _process  # noqa: E402
import _selection  # noqa: E402

posix_only = pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="process groups and SIGUSR1 are POSIX-only")


@pytest.fixture
def orchestrator(monkeypatch, tmp_path) -> ModuleType:
    """``tools/conftest.py`` loaded as a plain module, run from an empty workspace."""
    spec = importlib.util.spec_from_file_location("isaaclab_test_orchestrator", TOOLS_DIR / "conftest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(module.ovrtx_log, "LOG_PATH", str(tmp_path / "ovrtx_renderer.log"))
    monkeypatch.setattr(module, "_system_diagnostics", lambda: "")
    return module


def _spec(orchestrator, tmp_path, targets=None, **overrides):
    test_file = tmp_path / "test_sample.py"
    test_file.write_text("def test_present():\n    pass\n", encoding="utf-8")
    values = dict(
        label=str(test_file),
        targets=targets or [str(test_file)],
        workspace_root=str(tmp_path),
        timeout=10,
        startup_deadline=1,
    )
    values.update(overrides)
    return orchestrator.JobSpec(**values)


def _fake_process(monkeypatch, orchestrator, returncode=0, kill_reason="", report=None, on_run=None):
    """Replace the test process: optionally write ``report`` XML, then end as described."""
    calls = []

    def capture(cmd, timeout, env, *, startup_deadline, report_file, options):
        calls.append({"cmd": cmd, "env": env, "report_file": report_file})
        if report is not None:
            Path(report_file).parent.mkdir(parents=True, exist_ok=True)
            Path(report_file).write_text(
                f'<?xml version="1.0" encoding="utf-8"?><testsuites>{report}</testsuites>', encoding="utf-8"
            )
        if on_run:
            on_run(env)
        return _process.ProcessResult(returncode, b"", b"", kill_reason, 12.0, "")

    monkeypatch.setattr(orchestrator, "capture_test_output_with_timeout", capture)
    return calls


PASS_AND_SKIP = (
    '<testsuite tests="2" skipped="1"><testcase classname="test_sample" name="test_present"/>'
    '<testcase classname="test_sample" name="test_skipped"><skipped message="unsupported"/></testcase></testsuite>'
)
EMPTY = '<testsuite tests="0"/>'
MODULE_SKIPPED = (
    '<testsuite tests="1" skipped="1"><testcase name=""><skipped message="collection skipped"/></testcase></testsuite>'
)


# -- result classification ----------------------------------------------------------------------------------------


def test_exact_node_ids_selecting_zero_tests_fail(orchestrator, monkeypatch, tmp_path):
    """A stale node ID must fail the job, whatever pytest's exit code says."""
    node_id = f"{tmp_path / 'test_sample.py'}::test_missing"
    calls = _fake_process(monkeypatch, orchestrator, returncode=0, report=EMPTY)

    result = orchestrator.run_job(_spec(orchestrator, tmp_path, targets=[node_id]))

    assert (result.status, result.errors, result.tests) == ("FAILED", 1, 1)
    assert node_id in Path(calls[0]["report_file"]).read_text(encoding="utf-8")


def test_nonzero_pytest_exit_keeps_reported_tests_and_fails(orchestrator, monkeypatch, tmp_path):
    calls = _fake_process(monkeypatch, orchestrator, returncode=2, report=PASS_AND_SKIP)

    result = orchestrator.run_job(_spec(orchestrator, tmp_path))

    assert (result.status, result.errors, result.skipped, result.tests) == ("FAILED", 1, 1, 3)
    xml = Path(calls[0]["report_file"]).read_text(encoding="utf-8")
    assert "test_present" in xml and "test_skipped" in xml and "pytest exited with code 2" in xml


@pytest.mark.parametrize(
    ("report", "k_expr", "expected"),
    [(EMPTY, "ovphysx", "passed (no tests selected)"), (MODULE_SKIPPED, "", "passed (module skipped)")],
)
def test_empty_selection_or_module_skip_is_not_a_failure(orchestrator, monkeypatch, tmp_path, report, k_expr, expected):
    _fake_process(monkeypatch, orchestrator, returncode=5, report=report)

    result = orchestrator.run_job(_spec(orchestrator, tmp_path, k_expr=k_expr))

    assert result.status == expected
    assert not result.failed


@pytest.mark.parametrize("files", [[], ["test_a.py"]], ids=["no_files", "no_tests"])
@pytest.mark.parametrize("allow", ["", "1"], ids=["required", "allowed"])
def test_run_selecting_zero_tests_fails_unless_the_job_allows_it(orchestrator, monkeypatch, tmp_path, files, allow):
    """A filtered job that ran nothing must not go green by accident (e.g. a -k expression matching no row)."""
    selection = _selection.Selection(files=[str(tmp_path / name) for name in files], marker="not nightly")
    monkeypatch.setattr(orchestrator, "select_from_env", lambda root: selection)
    monkeypatch.setattr(
        orchestrator,
        "run_selection",
        lambda sel, root: {path: orchestrator.JobResult("passed (no tests selected)", None, 0.0) for path in sel.files},
    )
    monkeypatch.setattr(orchestrator, "resolve_test_sim_device", lambda: "cpu")
    monkeypatch.setenv("CI_MARKER", "not nightly")
    monkeypatch.setenv("TEST_ALLOW_EMPTY_SELECTION", allow)
    monkeypatch.delenv("ISAACLAB_TEST_QUEUE", raising=False)

    with pytest.raises(pytest.exit.Exception) as exit_info:
        orchestrator.pytest_sessionstart(None)

    report = (tmp_path / "tests" / "full_report.xml").read_text(encoding="utf-8")
    if allow:
        assert exit_info.value.returncode == 0 and "empty_selection" not in report
    else:
        assert exit_info.value.returncode == orchestrator.EXIT_TESTS_FAILED
        assert 'errors="1"' in report and "TEST_ALLOW_EMPTY_SELECTION" in report


def test_queue_shard_claiming_nothing_is_not_an_empty_selection(orchestrator, monkeypatch, tmp_path):
    """A multi-GPU queue shard may find every file already claimed by its siblings."""
    monkeypatch.setattr(orchestrator, "select_from_env", lambda root: _selection.Selection(files=[]))
    monkeypatch.setattr(orchestrator, "run_selection", lambda sel, root: {})
    monkeypatch.setattr(orchestrator, "resolve_test_sim_device", lambda: "cpu")
    monkeypatch.setenv("ISAACLAB_TEST_QUEUE", str(tmp_path / "queue"))
    monkeypatch.delenv("TEST_ALLOW_EMPTY_SELECTION", raising=False)

    with pytest.raises(pytest.exit.Exception) as exit_info:
        orchestrator.pytest_sessionstart(None)

    assert exit_info.value.returncode == 0


def test_shutdown_hang_after_report_is_not_a_failure(orchestrator, monkeypatch, tmp_path):
    _fake_process(monkeypatch, orchestrator, returncode=-1, kill_reason="shutdown_hang", report=PASS_AND_SKIP)

    result = orchestrator.run_job(_spec(orchestrator, tmp_path))

    assert result.status == "passed (shutdown hanged)"
    assert not result.failed


def test_startup_hang_is_retried_once_and_wall_time_sums_attempts(orchestrator, monkeypatch, tmp_path):
    attempts = []

    def capture(cmd, timeout, env, *, startup_deadline, report_file, options):
        attempts.append(1)
        if len(attempts) == 1:
            return _process.ProcessResult(-1, b"", b"", "startup_hang", 8.0, "")
        Path(report_file).write_text(f"<testsuites>{PASS_AND_SKIP}</testsuites>", encoding="utf-8")
        return _process.ProcessResult(0, b"", b"", "", 2.0, "")

    monkeypatch.setattr(orchestrator, "capture_test_output_with_timeout", capture)

    result = orchestrator.run_job(_spec(orchestrator, tmp_path))

    assert len(attempts) == 2
    assert result.wall_time == 10.0
    assert not result.failed


@pytest.mark.parametrize(("returncode", "kill_reason", "status"), [(-11, "", "CRASHED"), (-9, "timeout", "TIMEOUT")])
def test_dead_process_is_rebuilt_from_journal_and_quotes_renderer_log(
    orchestrator, monkeypatch, tmp_path, returncode, kill_reason, status
):
    """A crash or hang keeps the verdicts already journaled, blames the in-flight test, quotes a bounded renderer
    log tail in the report, and saves the whole log under the blamed test's name (its own fixture never ran)."""
    alpha, beta = f"{tmp_path}/test_sample.py::test_alpha", f"{tmp_path}/test_sample.py::test_beta"
    filler = orchestrator.ovrtx_log.LOG_LIMIT_BYTES // len("filler\n") + 1
    log_text = "head-line\n" + "filler\n" * filler + "tail-line\n"

    def journal(env):
        Path(orchestrator.ovrtx_log.LOG_PATH).write_text(log_text, encoding="utf-8")
        with open(env[orchestrator.JOURNAL_ENV_VAR], "a", encoding="utf-8") as handle:
            for record in (
                {"event": "collected", "node_ids": [alpha, beta]},
                {"event": "start", "node_id": alpha},
                {"event": "result", "node_id": alpha, "when": "call", "outcome": "passed"},
                {"event": "finish", "node_id": alpha},
                {"event": "start", "node_id": beta},  # dies here
            ):
                handle.write(json.dumps(record) + "\n")

    calls = _fake_process(monkeypatch, orchestrator, returncode=returncode, kill_reason=kill_reason, on_run=journal)

    result = orchestrator.run_job(_spec(orchestrator, tmp_path))

    assert result.status == status and result.failed
    xml = Path(calls[0]["report_file"]).read_text(encoding="utf-8")
    assert "test_alpha" in xml and "test_beta" in xml
    assert f"last {orchestrator.ovrtx_log.LOG_LIMIT_BYTES} bytes follow" in xml
    assert "tail-line" in xml and "head-line" not in xml
    saved = tmp_path / orchestrator.OVRTX_LOG_DIR / "test_beta.0" / "ovrtx_renderer.log"
    assert saved.read_text(encoding="utf-8") == log_text


def test_artifact_paths_handed_to_the_process_are_absolute_and_exist(orchestrator, monkeypatch, tmp_path):
    """The test process reopens these paths after tests may have ``chdir``-ed; relative ones would scatter them."""
    calls = _fake_process(monkeypatch, orchestrator, report=PASS_AND_SKIP)

    orchestrator.run_job(_spec(orchestrator, tmp_path))

    env = calls[0]["env"]
    journal = Path(env[orchestrator.JOURNAL_ENV_VAR])
    dump = Path(env[orchestrator.hang_dump.DUMP_PATH_ENV_VAR])
    assert journal.is_absolute() and journal.parent.is_dir()
    assert dump.is_absolute() and dump.parent == tmp_path / orchestrator.HANG_DUMP_DIR and dump.parent.is_dir()
    assert Path(env[orchestrator.ovrtx_log.LOG_DIR_ENV_VAR]) == tmp_path / orchestrator.OVRTX_LOG_DIR


def test_passing_test_over_output_budget_fails_and_names_the_repeated_line(orchestrator, tmp_path):
    """Real pytest child: the repo-root conftest hands back captured output pytest never prints for a pass."""
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    shutil.copy(TOOLS_DIR.parent / "conftest.py", tmp_path / "conftest.py")
    (tmp_path / "tools").symlink_to(TOOLS_DIR)
    test_file = tmp_path / "test_flood.py"
    test_file.write_text(
        "import os\n\ndef test_present():\n    for i in range(100_000):\n"
        "        os.write(1, b'[Warning] attr /World/envs/env_%d/material has no valid data\\n' % i)\n",
        encoding="utf-8",
    )
    spec = orchestrator.JobSpec(
        label=str(test_file),
        targets=[str(test_file)],
        workspace_root=str(tmp_path),
        timeout=120,
        startup_deadline=0,
        # Not PYTEST_XDIST_WORKER: the repo-root conftest leaves captured output to the xdist controller.
        env={**{k: v for k, v in os.environ.items() if k != "PYTEST_XDIST_WORKER"}, "PYTHONPATH": str(tmp_path)},
        watch=_process.WatchOptions(echo=False),
    )

    result = orchestrator.run_job(spec)

    assert result.status == "FAILED"
    xml = next((tmp_path / "tests").glob("test-reports-*.xml")).read_text(encoding="utf-8")
    assert "test_present" in xml and "output budget" in xml
    assert "(100000x): [Warning] attr /World/envs/env_N/material has no valid data" in xml


def test_summary_lists_every_job_and_names_the_worst_exit_code(orchestrator):
    results = {
        "fast_failure.py": orchestrator.JobResult("FAILED", None, 0.1, tests=1, failures=1),
        **{f"slow_{i:02d}.py": orchestrator.JobResult("passed", None, float(i + 1), tests=1) for i in range(30)},
        "crash.py": orchestrator.JobResult("CRASHED", None, 1.0, tests=1, errors=1),
    }

    summary = orchestrator.format_results(results, "cuda:0")

    assert all(label in summary for label in results)
    assert "Exit Code: 20 (crashed process)" in summary
    assert orchestrator.resolve_exit_code(["passed", "FAILED", "STARTUP_HANG"]) == 22
    assert orchestrator.resolve_exit_code(["passed", "passed (shutdown hanged)"]) == 0


def test_timing_files_reserve_every_slot_without_xdist(orchestrator, monkeypatch, tmp_path):
    files = [str(tmp_path / name) for name in ("test_kit_startup_performance.py", "test_regular.py")]
    observed = {}

    def run(spec):
        observed[Path(spec.label).name] = spec.watch.workers
        return orchestrator.JobResult("passed", None, 0.0)

    jobs, _ = orchestrator._plan_jobs(files, max_slots=4)
    assert {Path(job.path).name: job.slots for job in jobs} == {
        "test_kit_startup_performance.py": 4,
        "test_regular.py": 1,
    }
    monkeypatch.setenv("TEST_JOBS", "4")
    monkeypatch.delenv("ISAACLAB_TEST_QUEUE", raising=False)
    monkeypatch.setattr(orchestrator, "run_job", run)
    orchestrator.run_selection(_selection.Selection(files=files), str(tmp_path))
    assert observed == {"test_kit_startup_performance.py": 1, "test_regular.py": 1}


def test_process_group_runs_its_selected_members_in_one_job(orchestrator, monkeypatch, tmp_path):
    files = [str(tmp_path / name) for name in ("test_a.py", "test_b.py", "test_c.py")]
    monkeypatch.setattr(orchestrator.test_settings, "PROCESS_GROUPS", {"ab": ["test_a.py", "test_b.py"]})
    monkeypatch.setattr(orchestrator.test_settings, "PER_TEST_TIMEOUTS", {"test_a.py": 50, "test_b.py": 70})
    specs = []
    monkeypatch.setattr(
        orchestrator, "run_job", lambda spec: specs.append(spec) or orchestrator.JobResult("passed", None, 0)
    )
    monkeypatch.delenv("ISAACLAB_TEST_QUEUE", raising=False)

    results = orchestrator.run_selection(_selection.Selection(files=files), str(tmp_path))

    assert set(results) == {"ab", files[2]}
    group = next(spec for spec in specs if spec.label == "ab")
    assert group.targets == files[:2]
    assert group.timeout == 120  # the members' timeouts add up


# -- selection ----------------------------------------------------------------------------------------------------


@pytest.fixture
def tree(tmp_path, monkeypatch):
    for path in ("alpha/test_a.py", "alpha/test_b.py", "beta/test_c.py", "gamma/test_d.py", "x/install_ci/test_e.py"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TEST_SHARD_INDEX", raising=False)
    monkeypatch.delenv("TEST_SHARD_COUNT", raising=False)
    return tmp_path


def _relative(paths):
    return {Path(path).as_posix().removeprefix("./") for path in paths}


@pytest.mark.parametrize(
    ("include", "exclude", "expected"),
    [
        (["alpha"], [], {"alpha/test_a.py", "alpha/test_b.py"}),
        (["alpha", "beta", "alpha"], ["test_b"], {"alpha/test_a.py", "beta/test_c.py"}),
        ([], [], {"alpha/test_a.py", "alpha/test_b.py", "beta/test_c.py", "gamma/test_d.py"}),
    ],
)
def test_file_filters_never_duplicate_and_skip_install_ci(tree, include, exclude, expected):
    selected = _selection.collect_test_files(["."], include, exclude, set())
    assert _relative(selected) == expected and len(selected) == len(expected)


def test_shards_partition_files_and_chunks_by_measured_time():
    """Every chunk of every file lands in exactly one shard, and a long file is spread instead of pinning a shard."""
    durations = {"long.py": (600.0, 50), "mid.py": (100.0, 3), "short.py": (5.0, 1), "few.py": (900.0, 2)}
    files = [*durations, "unmeasured.py"]
    plan = _selection.plan_shards(files, 4, durations)
    seen = {}
    for shard in plan:
        for path, chunks in shard.items():
            picked, _, count = chunks.partition("/")
            for part in picked.split(",") if chunks else ["whole"]:
                key = (path, part, count)
                assert key not in seen, f"{key} planned twice"
                seen[key] = True
    assert {path for path, _, _ in seen} == set(files)
    # 600 s splits into 5 chunks of 120 s; a file with only 2 tests splits no further than 2 chunks.
    assert {part for path, part, _ in seen if path == "long.py"} == {"0", "1", "2", "3", "4"}
    assert {part for path, part, _ in seen if path == "few.py"} == {"0", "1"}
    assert plan == _selection.plan_shards(files, 4, durations), "every shard must compute the same plan"


SOURCE_ALL_NIGHTLY = "import pytest\npytestmark = pytest.mark.nightly\ndef test_a(): pass\n"
SOURCE_ONE_PR_ROW = (
    "import pytest\n@pytest.mark.parametrize('x', [1, pytest.param(2, marks=pytest.mark.pr)])\ndef test_a(x): pass\n"
)
SOURCE_ROWS_IN_HELPER = (
    "import pytest\nROWS = ['cuda', pytest.param('cpu', marks=pytest.mark.nightly)]\n"
    "@pytest.mark.parametrize('device', ROWS)\ndef test_a(device): pass\n"
)
SOURCE_CLASS_MARK = (
    "import pytest\n@pytest.mark.nightly\nclass TestA:\n    def test_a(self): pass\ndef test_b(): pass\n"
)


@pytest.mark.parametrize(
    ("source", "expression", "expected"),
    [
        (SOURCE_ALL_NIGHTLY, "not nightly", False),
        (SOURCE_ALL_NIGHTLY, "nightly", True),
        (SOURCE_ONE_PR_ROW, "pr", True),
        (SOURCE_ONE_PR_ROW, "not nightly", True),
        (SOURCE_CLASS_MARK, "nightly and not pr", True),
        (SOURCE_CLASS_MARK, "windows_ci", False),
        (SOURCE_ROWS_IN_HELPER, "nightly", True),
        ("def helper(): pass\n", "pr", True),  # no visible test: do not guess
        ("def broken(:\n", "pr", True),
    ],
)
def test_static_marker_prefilter(tmp_path, source, expression, expected):
    """Files no test of which can match are never started: ``-m`` deselects only after a Kit-booting import."""
    path = tmp_path / "test_x.py"
    path.write_text(source, encoding="utf-8")
    assert _selection.may_select(str(path), expression) is expected


# -- the watchdog (real processes) -------------------------------------------------------------------------------


@posix_only
def test_capture_keeps_up_with_flooding_output(tmp_path):
    """Tens of megabytes must be read in seconds; a slow reader stalls the test on a full pipe."""
    script = tmp_path / "floods.py"
    script.write_text(
        "import sys\nsys.stdout.write('collected 1 item\\n')\nsys.stdout.flush()\n"
        "sys.stdout.buffer.write((b'x' * 99 + b'\\n') * 200_000)\n",
        encoding="utf-8",
    )
    run = _process.run_watched(
        [sys.executable, str(script)], env=os.environ.copy(), timeout=60, options=_process.WatchOptions(echo=False)
    )
    assert (run.returncode, run.kill_reason) == (0, "")
    assert len(run.stdout) == len("collected 1 item\n") + 20_000_000
    assert run.wall_time < 10


@posix_only
def test_hung_process_report_names_where_it_is_stuck(monkeypatch, tmp_path):
    """Before the kill, two stack dumps name the wedged call; they sit ahead of the (truncated) system tables."""
    monkeypatch.setattr(_process, "system_diagnostics", lambda: "=== SYSTEM DIAGNOSTICS BODY ===")
    monkeypatch.setattr(_process, "HANG_DUMP_GRACE", 1)
    # A real pytest child: pytest captures fd 2, so only a dump written to a file survives the kill.
    test_file = tmp_path / "test_wedges.py"
    test_file.write_text(
        "import threading\n\ndef test_wedges():\n    wedged_call()\n\n"
        "def wedged_call():\n    threading.Event().wait()\n",
        encoding="utf-8",
    )
    env = {**os.environ, "PYTHONPATH": str(TOOLS_DIR), "ISAACLAB_HANG_DUMP": str(tmp_path / "hangdump.log")}
    cmd = [sys.executable, "-m", "pytest", "-p", "hang_dump", "-p", "no:cacheprovider", str(test_file)]

    run = _process.run_watched(cmd, env=env, timeout=8)

    assert run.kill_reason == "timeout"
    assert "wedged_call" in run.diagnostics
    assert run.diagnostics.count("----- dump ") > 1
    assert run.diagnostics.index("HANG STACK DUMP") < run.diagnostics.index("SYSTEM DIAGNOSTICS BODY")


def test_hang_dump_plugin_is_inert_without_signal_support(monkeypatch):
    import hang_dump

    monkeypatch.setattr(hang_dump, "DUMP_SIGNAL", None)
    assert hang_dump.is_supported() is False
    assert hang_dump.register() is False
    hang_dump.pytest_configure(config=None)


@pytest.mark.skipif(sys.platform != "win32", reason="pipe polling and taskkill replace POSIX on Windows")
def test_windows_timeout_keeps_output_and_kills_the_process_tree(tmp_path):
    import psutil

    script = tmp_path / "hangs_with_a_child.py"
    script.write_text(
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "print(child.pid, flush=True)\ntime.sleep(60)\n",
        encoding="utf-8",
    )
    run = _process.run_watched([sys.executable, str(script)], env=os.environ.copy(), timeout=3)
    assert run.kill_reason == "timeout"
    assert run.stdout.strip()
    with contextlib.suppress(psutil.NoSuchProcess):
        _gone, alive = psutil.wait_procs([psutil.Process(int(run.stdout))], timeout=5)
        assert not alive
