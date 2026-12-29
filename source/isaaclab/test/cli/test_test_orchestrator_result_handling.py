# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for per-file pytest result handling in the test orchestrator."""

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

import psutil
import pytest

TOOLS_DIR = Path(__file__).resolve().parents[4] / "tools"
"""Repo ``tools/`` directory, holding the orchestrator and the stack-dump plugin it signals."""

posix_only = pytest.mark.skipif(
    not hasattr(signal, "SIGUSR1"),
    reason="the orchestrator's process handling and the stack-dump signal are both POSIX-only",
)
"""Skip on platforms where ``capture_test_output_with_timeout`` cannot run.

It needs ``select`` on pipes, ``os.killpg``, and ``start_new_session``, and the dump needs ``SIGUSR1``.
"""


def _load_orchestrator_module() -> ModuleType:
    """Load ``tools/conftest.py`` without registering it as a pytest plugin."""
    module_path = TOOLS_DIR / "conftest.py"
    module_name = "isaaclab_test_orchestrator"
    tools_dir = str(module_path.parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _write_empty_junit_report(report_file: str) -> None:
    """Write a valid JUnit report containing no test cases."""
    path = Path(report_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '<?xml version="1.0" encoding="utf-8"?><testsuites><testsuite tests="0"/></testsuites>',
        encoding="utf-8",
    )


def _write_partial_junit_report(report_file: str) -> None:
    """Write a valid JUnit report containing passing and skipped test cases."""
    path = Path(report_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        (
            '<?xml version="1.0" encoding="utf-8"?><testsuites>'
            '<testsuite tests="2" skipped="1"><testcase classname="test_sample" name="test_present"/>'
            '<testcase classname="test_sample" name="test_skipped">'
            '<skipped message="Known unsupported case."/></testcase>'
            "</testsuite></testsuites>"
        ),
        encoding="utf-8",
    )


def _write_module_skipped_junit_report(report_file: str) -> None:
    """Write the JUnit shape produced by a module-level ``pytest.importorskip``."""
    path = Path(report_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        (
            '<?xml version="1.0" encoding="utf-8"?><testsuites>'
            '<testsuite tests="1" skipped="1"><testcase name="">'
            '<skipped message="collection skipped"/></testcase>'
            "</testsuite></testsuites>"
        ),
        encoding="utf-8",
    )


def _write_failing_junit_report(report_file: str, name: str) -> None:
    """Write a valid JUnit report containing one failing test case."""
    path = Path(report_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        (
            '<?xml version="1.0" encoding="utf-8"?><testsuites>'
            f'<testsuite tests="1" failures="1"><testcase classname="test_sample" name="{name}">'
            '<failure message="assert 0 == 1">assert 0 == 1</failure></testcase>'
            "</testsuite></testsuites>"
        ),
        encoding="utf-8",
    )


def _append_journal(journal_file: str, records: list[dict]) -> None:
    """Append crash-journal records the way the repo-root ``conftest.py`` does from the test process."""
    with open(journal_file, "a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def _journaled_test(node_id: str, outcome: str) -> list[dict]:
    """Return the journal records one test that ran to completion writes."""
    return [
        {"event": "start", "node_id": node_id},
        {"event": "result", "node_id": node_id, "when": "call", "outcome": outcome},
        {"event": "finish", "node_id": node_id},
    ]


def test_exact_node_ids_selecting_zero_tests_fail(monkeypatch, tmp_path: Path) -> None:
    """Stale exact node IDs must fail independently of the subprocess exit code."""
    orchestrator = _load_orchestrator_module()
    test_file = tmp_path / "test_sample.py"
    test_file.write_text("def test_present():\n    pass\n", encoding="utf-8")
    report_paths: list[Path] = []

    def _capture(*_args, report_file: str, **_kwargs):
        report_paths.append(Path(report_file))
        _write_empty_junit_report(report_file)
        return 0, b"no tests selected", b"", "", 0.1, ""

    monkeypatch.setattr(orchestrator, "capture_test_output_with_timeout", _capture)
    monkeypatch.chdir(tmp_path)
    missing_node_id = f"{test_file}::test_missing"
    context = orchestrator._PassContext(
        test_file=str(test_file),
        file_name=test_file.name,
        workspace_root=str(tmp_path),
        ci_marker=None,
        timeout=10,
        startup_deadline=1,
        env={},
        inject_shard_select=False,
        pytest_targets=[missing_node_id],
        capture=orchestrator._CaptureOptions(),
    )

    report, status, was_failure = orchestrator._run_one_pass(context, k_expr=None, temp_dir=str(tmp_path))

    assert report is not None
    assert status["result"] == "FAILED"
    assert status["errors"] == 1
    assert status["tests"] == 1
    assert was_failure
    assert missing_node_id in report_paths[0].read_text(encoding="utf-8")


def test_nonzero_pytest_exit_preserves_reported_tests(monkeypatch, tmp_path: Path) -> None:
    """A synthetic exit error should be appended without discarding real test cases."""
    orchestrator = _load_orchestrator_module()
    test_file = tmp_path / "test_sample.py"
    test_file.write_text("def test_present():\n    pass\n", encoding="utf-8")
    report_paths: list[Path] = []

    def _capture(*_args, report_file: str, **_kwargs):
        report_paths.append(Path(report_file))
        _write_partial_junit_report(report_file)
        return 2, b"interrupted after test completion", b"", "", 0.1, ""

    monkeypatch.setattr(orchestrator, "capture_test_output_with_timeout", _capture)
    monkeypatch.chdir(tmp_path)
    context = orchestrator._PassContext(
        test_file=str(test_file),
        file_name=test_file.name,
        workspace_root=str(tmp_path),
        ci_marker=None,
        timeout=10,
        startup_deadline=1,
        env={},
        inject_shard_select=False,
        pytest_targets=[str(test_file)],
        capture=orchestrator._CaptureOptions(),
    )

    report, status, was_failure = orchestrator._run_one_pass(context, k_expr=None, temp_dir=str(tmp_path))

    assert report is not None
    assert status["result"] == "FAILED"
    assert status["errors"] == 1
    assert status["skipped"] == 1
    assert status["tests"] == 3
    assert was_failure
    xml = report_paths[0].read_text(encoding="utf-8")
    assert "test_present" in xml
    assert "test_skipped" in xml
    assert "pytest exited with code 2" in xml


def test_passing_test_over_output_budget_fails_and_names_the_repeated_line(monkeypatch, tmp_path: Path) -> None:
    """A passing test that floods its output must fail its file, although pytest prints none of that output."""
    orchestrator = _load_orchestrator_module()
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    # The repo-root conftest.py is what hands the runner the output pytest captured.
    shutil.copy(TOOLS_DIR.parent / "conftest.py", tmp_path / "conftest.py")
    test_file = tmp_path / "test_sample.py"
    test_file.write_text(
        "import os\n\n"
        "def test_present():\n"
        "    for i in range(100_000):\n"
        "        os.write(1, b'[Warning] attr /World/envs/env_%d/material has no valid data\\n' % i)\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    context = orchestrator._PassContext(
        test_file=str(test_file),
        file_name=test_file.name,
        workspace_root=str(tmp_path),
        ci_marker=None,
        timeout=60,
        startup_deadline=0,
        env={**os.environ, "PYTHONPATH": str(TOOLS_DIR.parent)},
        inject_shard_select=False,
        pytest_targets=[str(test_file)],
        capture=orchestrator._CaptureOptions(echo=False),
    )

    report, status, was_failure = orchestrator._run_one_pass(context, k_expr=None, temp_dir=str(tmp_path))

    assert status["result"] == "FAILED"
    assert was_failure
    xml = next((tmp_path / "tests").glob("test-reports-*.xml")).read_text(encoding="utf-8")
    assert "test_present" in xml
    assert "output budget" in xml
    assert "(100000x): [Warning] attr /World/envs/env_N/material has no valid data" in xml


@posix_only
def test_capture_keeps_up_with_flooding_output(tmp_path: Path) -> None:
    """Capturing tens of megabytes must take seconds; a reader slower than the test stalls it on a full pipe."""
    orchestrator = _load_orchestrator_module()
    script = tmp_path / "floods.py"
    script.write_text(
        "import sys\n"
        "sys.stdout.write('collected 1 item\\n')\n"
        "sys.stdout.flush()\n"
        "sys.stdout.buffer.write((b'x' * 99 + b'\\n') * 200_000)\n",
        encoding="utf-8",
    )

    returncode, stdout, _stderr, kill_reason, wall_time, _diag = orchestrator.capture_test_output_with_timeout(
        [sys.executable, str(script)],
        timeout=60,
        env=os.environ.copy(),
        options=orchestrator._CaptureOptions(echo=False),
    )

    assert (returncode, kill_reason) == (0, "")
    assert len(stdout) == len("collected 1 item\n") + 20_000_000
    assert wall_time < 10


def test_filter_deselecting_all_tests_is_not_a_failure(monkeypatch, tmp_path: Path) -> None:
    """A global filter selecting nothing should be a visible non-failing outcome."""
    orchestrator = _load_orchestrator_module()
    test_file = tmp_path / "test_sample.py"
    test_file.write_text("def test_present():\n    pass\n", encoding="utf-8")

    def _capture(*_args, report_file: str, **_kwargs):
        _write_empty_junit_report(report_file)
        return 5, b"no tests ran", b"", "", 0.1, ""

    monkeypatch.setattr(orchestrator, "capture_test_output_with_timeout", _capture)
    monkeypatch.chdir(tmp_path)
    context = orchestrator._PassContext(
        test_file=str(test_file),
        file_name=test_file.name,
        workspace_root=str(tmp_path),
        ci_marker=None,
        timeout=10,
        startup_deadline=1,
        env={},
        inject_shard_select=False,
        pytest_targets=[str(test_file)],
        capture=orchestrator._CaptureOptions(),
    )

    report, status, was_failure = orchestrator._run_one_pass(context, k_expr="ovphysx", temp_dir=str(tmp_path))

    assert report is not None
    assert status["result"] == "passed (no tests selected)"
    assert status["errors"] == 0
    assert status["tests"] == 0
    assert not was_failure


def test_module_importorskip_is_not_a_failure(monkeypatch, tmp_path: Path) -> None:
    """A module-level collection skip should remain non-failing without filters."""
    orchestrator = _load_orchestrator_module()
    test_file = tmp_path / "test_sample.py"
    test_file.write_text("def test_present():\n    pass\n", encoding="utf-8")

    def _capture(*_args, report_file: str, **_kwargs):
        _write_module_skipped_junit_report(report_file)
        return 5, b"collected 0 items / 1 skipped", b"", "", 0.1, ""

    monkeypatch.setattr(orchestrator, "capture_test_output_with_timeout", _capture)
    monkeypatch.chdir(tmp_path)
    context = orchestrator._PassContext(
        test_file=str(test_file),
        file_name=test_file.name,
        workspace_root=str(tmp_path),
        ci_marker=None,
        timeout=10,
        startup_deadline=1,
        env={},
        inject_shard_select=False,
        pytest_targets=[str(test_file)],
        capture=orchestrator._CaptureOptions(),
    )

    report, status, was_failure = orchestrator._run_one_pass(context, k_expr=None, temp_dir=str(tmp_path))

    assert report is not None
    assert status["result"] == "passed (module skipped)"
    assert status["errors"] == 0
    assert status["skipped"] == 1
    assert status["tests"] == 1
    assert not was_failure


@pytest.mark.parametrize(
    ("returncode", "kill_reason", "expected_result"),
    [(-11, "", "CRASHED"), (-9, "timeout", "TIMEOUT")],
)
@pytest.mark.parametrize("workers", [1, 2])
def test_abnormal_termination_report_quotes_bounded_renderer_log(
    monkeypatch, tmp_path: Path, caplog, returncode: int, kill_reason: str, expected_result: str, workers: int
) -> None:
    """A process that dies or hangs cannot replay its own renderer log, so the runner quotes it here.

    The per-test replay in ``tools/ovrtx_log.py`` runs inside the process under test, which rules it out for
    exactly the failures the renderer log explains best: a segfault, an abort, an OOM kill, or a SIGKILL
    from this runner. Only a bounded tail is quoted, so a verbose log cannot flood the report, and it is
    quoted there only: a failure that builds a report does not also spend that quota on the job log.
    """
    orchestrator = _load_orchestrator_module()
    test_file = tmp_path / "test_sample.py"
    test_file.write_text("def test_present():\n    pass\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    report_paths: list[Path] = []

    # Enough filler to overrun the quota, counted from the quota itself so that raising it does not
    # quietly turn this into a test of a log that fits inside it.
    filler_lines = orchestrator.ovrtx_log.LOG_LIMIT_BYTES // len("filler-line\n") + 1

    def _capture(cmd, timeout, env, *, startup_deadline, report_file, options):
        # Render verbosely, then die without writing a report.
        directories = [arg.split("TMPDIR=")[1] for arg in cmd if "TMPDIR=" in arg] or [env["TMPDIR"]]
        assert len(set(directories)) == workers
        for directory in directories:
            (Path(directory) / "ovrtx_renderer.log").write_text(
                "head-line\n" + "filler-line\n" * filler_lines + "tail-line\n", encoding="utf-8"
            )
        report_paths.append(Path(report_file))
        return returncode, b"", b"", kill_reason, 12.0, ""

    monkeypatch.setattr(orchestrator, "capture_test_output_with_timeout", _capture)
    monkeypatch.setattr(orchestrator, "_capture_system_diagnostics", lambda: "")
    monkeypatch.chdir(tmp_path)
    context = orchestrator._PassContext(
        test_file=str(test_file),
        file_name=test_file.name,
        workspace_root=str(tmp_path),
        ci_marker=None,
        timeout=10,
        startup_deadline=1,
        env={},
        inject_shard_select=False,
        pytest_targets=[str(test_file)],
        capture=orchestrator._CaptureOptions(workers=workers),
    )

    with caplog.at_level("INFO"):
        report, status, was_failure = orchestrator._run_one_pass(context, k_expr=None, temp_dir=str(tmp_path))

    assert report is not None
    assert status["result"] == expected_result
    assert was_failure
    details = report_paths[0].read_text(encoding="utf-8")
    assert "OVRTX renderer log" in details
    assert details.count(f"last {orchestrator.ovrtx_log.LOG_LIMIT_BYTES // workers} bytes follow") == workers
    assert "tail-line" in details
    assert "head-line" not in details
    assert "OVRTX renderer log" not in caplog.text


@pytest.mark.parametrize(
    ("returncode", "kill_reason", "expected_result"),
    [(-11, "", "CRASHED"), (-9, "timeout", "TIMEOUT")],
)
def test_abnormal_termination_saves_the_renderer_log_of_the_blamed_test(
    monkeypatch, tmp_path: Path, returncode: int, kill_reason: str, expected_result: str
) -> None:
    """The test a crash or a hang killed is the one test whose renderer output nothing else saves.

    ``tools/ovrtx_log.py`` saves from a fixture, so every test that reaches teardown leaves its output in
    the directory CI uploads -- and the test that took the process down, the only one anybody is going to
    read, leaves nothing. Both reports quote a bounded tail of the log instead, which is not the same
    thing: a hang that logs nothing after the render is diagnosed by what came before it, and that is the
    part a cap counted back from the end of the file drops first.
    """
    orchestrator = _load_orchestrator_module()
    test_file = tmp_path / "test_sample.py"
    test_file.write_text("def test_alpha():\n    pass\n\n\ndef test_beta():\n    pass\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    alpha, beta = f"{test_file}::test_alpha", f"{test_file}::test_beta"

    def _capture(_cmd, _timeout, env, *, report_file: str, **_kwargs):
        (Path(env["TMPDIR"]) / "ovrtx_renderer.log").write_text("alpha-line\nbeta-line\n", encoding="utf-8")
        journal_file = env[orchestrator.JOURNAL_ENV_VAR]
        _append_journal(journal_file, [{"event": "collected", "node_ids": [alpha, beta]}])
        _append_journal(journal_file, _journaled_test(alpha, "passed"))
        # Dies inside test_beta, so the teardown that would have saved its output never runs.
        _append_journal(journal_file, [{"event": "start", "node_id": beta}])
        return returncode, b"", b"", kill_reason, 12.0, ""

    monkeypatch.setattr(orchestrator, "capture_test_output_with_timeout", _capture)
    monkeypatch.setattr(orchestrator, "_capture_system_diagnostics", lambda: "")
    monkeypatch.chdir(tmp_path)
    context = orchestrator._PassContext(
        test_file=str(test_file),
        file_name=test_file.name,
        workspace_root=str(tmp_path),
        ci_marker=None,
        timeout=10,
        startup_deadline=1,
        env={},
        inject_shard_select=False,
        pytest_targets=[str(test_file)],
        capture=orchestrator._CaptureOptions(),
    )

    _report, status, _was_failure = orchestrator._run_one_pass(context, k_expr=None, temp_dir=str(tmp_path))

    assert status["result"] == expected_result
    # Named after the test alone, as the fixture names the directories of the tests that saved their own,
    # so the run that died is read beside the tests that survived it rather than somewhere else.
    saved = tmp_path / orchestrator.OVRTX_LOG_DIR / "test_beta.0" / "ovrtx_renderer.log"
    assert saved.read_text(encoding="utf-8") == "alpha-line\nbeta-line\n"


def test_shutdown_hang_after_report_is_not_a_failure(monkeypatch, tmp_path: Path) -> None:
    """A process SIGKILLed for hanging in shutdown had already written its report, so its tests still count.

    The kill says nothing about the tests: they ran, passed, and replayed their own share of the renderer
    log into a report this runner only has to read back.
    """
    orchestrator = _load_orchestrator_module()
    test_file = tmp_path / "test_sample.py"
    test_file.write_text("def test_present():\n    pass\n", encoding="utf-8")

    def _capture(cmd, timeout, env, *, startup_deadline, report_file, options):
        _write_partial_junit_report(report_file)
        return -1, b"", b"", "shutdown_hang", 30.0, ""

    monkeypatch.setattr(orchestrator, "capture_test_output_with_timeout", _capture)
    monkeypatch.chdir(tmp_path)
    context = orchestrator._PassContext(
        test_file=str(test_file),
        file_name=test_file.name,
        workspace_root=str(tmp_path),
        ci_marker=None,
        timeout=10,
        startup_deadline=1,
        env={},
        inject_shard_select=False,
        pytest_targets=[str(test_file)],
        capture=orchestrator._CaptureOptions(),
    )

    _report, status, was_failure = orchestrator._run_one_pass(context, k_expr=None, temp_dir=str(tmp_path))

    assert status["result"] == "passed (shutdown hanged)"
    assert not was_failure


def test_startup_retry_wall_time_includes_every_attempt(monkeypatch, tmp_path: Path) -> None:
    """The reported wall time must include startup attempts discarded by a successful retry."""
    orchestrator = _load_orchestrator_module()
    test_file = tmp_path / "test_sample.py"
    test_file.write_text("def test_present():\n    pass\n", encoding="utf-8")
    attempts = 0

    def _capture(*_args, report_file: str, **_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return -1, b"", b"", "startup_hang", 8.0, ""
        _write_partial_junit_report(report_file)
        return 0, b"", b"", "", 2.0, ""

    monkeypatch.setattr(orchestrator, "capture_test_output_with_timeout", _capture)
    monkeypatch.setattr(orchestrator, "_capture_system_diagnostics", lambda: "")
    monkeypatch.chdir(tmp_path)
    context = orchestrator._PassContext(
        test_file=str(test_file),
        file_name=test_file.name,
        workspace_root=str(tmp_path),
        ci_marker=None,
        timeout=10,
        startup_deadline=1,
        env={},
        inject_shard_select=False,
        pytest_targets=[str(test_file)],
        capture=orchestrator._CaptureOptions(),
    )

    _report, status, was_failure = orchestrator._run_one_pass(context, k_expr=None, temp_dir=str(tmp_path))

    assert attempts == 2
    assert status["wall_time"] == 10.0
    assert not was_failure


def test_artifact_paths_handed_to_the_subprocess_are_uploadable(monkeypatch, tmp_path: Path) -> None:
    """Each pass must tell the test process where to save renderer logs and stack dumps.

    ``tools/ovrtx_log.py`` saves a renderer log only when its variable names a directory, and
    ``tools/hang_dump.py`` writes no dump unless its own names a file. The reports quote only a bounded
    amount of either, so a path outside the tree CI collects leaves nothing to read past that cap. Both
    are absolute for the journal's reason: the log is saved from a fixture and the dump file is opened
    at plugin load, so a test using ``monkeypatch.chdir`` would otherwise leave either under the
    temporary directory.

    The repo-root ``conftest.py`` likewise reopens the crash journal path on every journal write, from
    inside the test process, so a relative journal path would send a chdir-ing test's later verdicts to
    another file and leave a test that ran and passed looking like it was never reached.
    """
    orchestrator = _load_orchestrator_module()
    test_file = tmp_path / "test_sample.py"
    test_file.write_text("def test_present():\n    pass\n", encoding="utf-8")
    journal_paths: list[str] = []
    log_dirs: list[str] = []
    dump_paths: list[str] = []

    def _capture(_cmd, _timeout, env, *, report_file: str, **_kwargs):
        journal_paths.append(env[orchestrator.JOURNAL_ENV_VAR])
        log_dirs.append(env[orchestrator.ovrtx_log.LOG_DIR_ENV_VAR])
        dump_paths.append(env[orchestrator.hang_dump.DUMP_PATH_ENV_VAR])
        _write_partial_junit_report(report_file)
        return 0, b"", b"", "", 0.1, ""

    monkeypatch.setattr(orchestrator, "capture_test_output_with_timeout", _capture)
    monkeypatch.chdir(tmp_path)
    context = orchestrator._PassContext(
        test_file=str(test_file),
        file_name=test_file.name,
        workspace_root=str(tmp_path),
        ci_marker=None,
        timeout=10,
        startup_deadline=1,
        env={},
        inject_shard_select=False,
        pytest_targets=[str(test_file)],
        capture=orchestrator._CaptureOptions(),
    )

    orchestrator._run_one_pass(context, k_expr=None, temp_dir=str(tmp_path))

    assert len(journal_paths) == 1
    journal_path = Path(journal_paths[0])
    assert journal_path.is_absolute()
    # pytest only creates the report directory in ``pytest_sessionfinish``, which a crashed run
    # never reaches, so the directory has to exist before the subprocess starts journaling.
    assert journal_path.parent.is_dir()

    assert len(log_dirs) == 1
    log_dir = Path(log_dirs[0])
    assert log_dir.is_absolute()
    # Under the reports directory, since that is the tree CI collects as a job artifact.
    assert log_dir == tmp_path / orchestrator.OVRTX_LOG_DIR

    assert len(dump_paths) == 1
    dump_path = Path(dump_paths[0])
    assert dump_path.is_absolute()
    assert dump_path.parent == tmp_path / orchestrator.HANG_DUMP_DIR
    # hang_dump.register() opens this path as the child starts, so it cannot be created later.
    assert dump_path.parent.is_dir()


def test_result_summary_includes_fast_failure_after_thirty_slower_files():
    """The summary must print failures even when at least 30 files ran longer."""
    orchestrator = _load_orchestrator_module()
    test_files = ["fast_failure.py", *(f"slow_pass_{index:02d}.py" for index in range(30))]
    test_status = {
        test_path: {
            "result": "FAILED" if test_path == "fast_failure.py" else "passed",
            "time_elapsed": 0.1 if test_path == "fast_failure.py" else float(index + 1),
            "wall_time": 0.1 if test_path == "fast_failure.py" else float(index + 1),
            "tests": 1,
            "failures": int(test_path == "fast_failure.py"),
            "errors": 0,
            "skipped": 0,
        }
        for index, test_path in enumerate(test_files)
    }

    summary = orchestrator._format_test_file_results(test_files, test_status, "cuda:0")

    assert "All Test File Results" in summary
    assert "Slowest 30 Test Files" not in summary
    assert "fast_failure.py" in summary
    assert all(test_path in summary for test_path in test_files)


@posix_only
def test_hung_process_report_names_where_it_is_stuck(monkeypatch, tmp_path: Path) -> None:
    """A hang must report the stack it is stuck in, not just that it stopped.

    Without a dump the runner escalates straight to ``SIGKILL``, which cannot be caught, and the report
    carries only system tables -- nothing that points at the hung code. Every property of the dump is
    asserted against a single hung child: each one costs a real timeout to reproduce, and they are all
    facets of the same ``pre_kill_diag``.
    """
    orchestrator = _load_orchestrator_module()
    # A marker rather than "" so the ordering assertion below has something to find.
    monkeypatch.setattr(orchestrator, "_capture_system_diagnostics", lambda: "=== SYSTEM DIAGNOSTICS BODY ===")
    # raising=False so a build without the dump still reaches the assertions below, and fails on the
    # missing stack rather than on the missing constant.
    monkeypatch.setattr(orchestrator, "HANG_DUMP_GRACE", 1, raising=False)

    # The child has to be pytest, not a bare script. pytest captures at the file-descriptor level, so it has
    # already redirected fd 2 by the time a test runs; a dump written there is discarded when the process is
    # killed. A bare script has no such capture and would pass whether or not the dump reaches a file.
    test_file = tmp_path / "test_wedges.py"
    test_file.write_text(
        "import threading\n\n\ndef test_wedges():\n    wedged_call()\n\n\ndef wedged_call():\n"
        "    threading.Event().wait()\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    # `-p hang_dump` needs tools/ importable; the orchestrator gets this from the repo-root conftest.
    env["PYTHONPATH"] = str(TOOLS_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    env["ISAACLAB_HANG_DUMP"] = str(tmp_path / "hangdump.log")
    cmd = [sys.executable, "-m", "pytest", "-p", "hang_dump", "-p", "no:cacheprovider", str(test_file)]

    # The timeout is wall clock the test has to sit through, so it is only as long as the child needs to
    # reach the wedge -- measured at ~2.6 s spawning eight of these at once, against ~1.4 s idle.
    _returncode, _stdout, _stderr, kill_reason, _wall_time, pre_kill_diag = (
        orchestrator.capture_test_output_with_timeout(cmd, timeout=8, env=env)
    )

    assert kill_reason == "timeout"
    assert "HANG STACK DUMP" in pre_kill_diag
    assert "wedged_call" in pre_kill_diag, "the dump must name the hung call, not just that a hang happened"
    assert pre_kill_diag.count("----- dump ") > 1, "repeated dumps are what tell a wedged process from a slow one"
    # The stack must sit ahead of the system tables, which ``_get_diagnostics`` truncates off the end.
    assert pre_kill_diag.index("HANG STACK DUMP") < pre_kill_diag.index("SYSTEM DIAGNOSTICS BODY")


@posix_only
@pytest.mark.parametrize("journals", [True, False])
def test_progress_deadline_tracks_journal_not_console(monkeypatch, tmp_path: Path, journals: bool):
    """Only journal records count as progress, so a process that keeps printing can still time out."""
    orchestrator = _load_orchestrator_module()
    monkeypatch.setattr(orchestrator, "_capture_system_diagnostics", lambda: "system diagnostics")
    monkeypatch.setattr(orchestrator, "HANG_DUMP_GRACE", 1, raising=False)
    child = tmp_path / "child.py"
    child.write_text(
        "import os, time\n"
        "for i in range(12):\n"
        f"    if i == 0 or {journals}:\n"
        "        with open(os.environ['ISAACLAB_TEST_JOURNAL'], 'a') as f: f.write('{}\\n')\n"
        "    print('still noisy', flush=True)\n"
        "    time.sleep(0.2)\n"
    )
    env = dict(os.environ, ISAACLAB_TEST_JOURNAL=str(tmp_path / "journal.jsonl"))
    _, stdout, _, kill_reason, wall_time, _ = orchestrator.capture_test_output_with_timeout(
        [sys.executable, str(child)], timeout=10, env=env, options=orchestrator._CaptureOptions(progress_timeout=1)
    )
    assert kill_reason == ("" if journals else "timeout")
    assert wall_time < 10
    assert b"still noisy" in stdout


def test_hang_dump_plugin_is_inert_without_signal_support(monkeypatch) -> None:
    """The plugin loads on every platform, so it must no-op where the signal does not exist."""
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    import hang_dump

    monkeypatch.setattr(hang_dump, "DUMP_SIGNAL", None)

    assert hang_dump.is_supported() is False
    assert hang_dump.register() is False
    hang_dump.pytest_configure(config=None)  # must not raise


@pytest.mark.skipif(
    sys.platform != "win32", reason="covers the pipe polling and taskkill that replace POSIX on Windows"
)
def test_windows_timeout_keeps_output_and_kills_the_process_tree(monkeypatch, tmp_path: Path) -> None:
    """A timeout on Windows must keep what the test printed before it hung and kill what it started.

    Windows has no process groups, so ``taskkill /T`` is the only thing that reaches a process the test
    launched, such as Kit.
    """
    orchestrator = _load_orchestrator_module()
    monkeypatch.setattr(orchestrator, "_capture_system_diagnostics", lambda: "")
    script = tmp_path / "hangs_with_a_child.py"
    script.write_text(
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "print(child.pid, flush=True)\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )

    _returncode, stdout, _stderr, kill_reason, _wall_time, _diag = orchestrator.capture_test_output_with_timeout(
        [sys.executable, str(script)], timeout=3, env=os.environ.copy()
    )

    assert kill_reason == "timeout"
    assert stdout.strip(), "the output written before the hang must be captured"
    with contextlib.suppress(psutil.NoSuchProcess):
        _gone, alive = psutil.wait_procs([psutil.Process(int(stdout))], timeout=5)
        assert not alive, "the timeout must kill the processes the test started, not only the test"


def test_performance_files_reserve_the_runner_without_xdist(monkeypatch, tmp_path):
    """Reserving every slot for timing tests must not split their measurements across pytest workers."""
    orchestrator = _load_orchestrator_module()
    performance_files = ["test_exclusive_a.py", "test_exclusive_b.py"]
    files = [str(tmp_path / name) for name in (*performance_files, "test_regular.py")]
    for file in files:
        Path(file).touch()
    observed = {}

    def run(job, context, *, workers, **kwargs):
        observed[Path(job.path).name] = (job.slots, workers)
        return orchestrator._FileResult(report=None, status={}, failed=False)

    monkeypatch.setattr(orchestrator.test_settings, "EXCLUSIVE_TESTS", performance_files)
    monkeypatch.setenv("TEST_JOBS", "4")
    monkeypatch.delenv("ISAACLAB_TEST_QUEUE", raising=False)
    monkeypatch.setattr(orchestrator, "_run_test_file", run)
    orchestrator.run_individual_tests(files, str(tmp_path), ci_marker=None)

    assert all(observed[name] == (4, 1) for name in performance_files)
    assert observed["test_regular.py"] == (1, 1)


def test_external_git_asset_tests_receive_extended_startup_deadline():
    """Environment discovery must allow a cold external Git asset clone to complete."""
    orchestrator = _load_orchestrator_module()

    startup_deadline = orchestrator._resolve_startup_deadline(
        "test_environments_newton.py", timeout=10000, is_cold_cache_test=False
    )

    assert startup_deadline == orchestrator.test_settings.GIT_ASSET_STARTUP_TIMEOUT
    assert orchestrator._resolve_startup_deadline("test_sample.py", timeout=10000, is_cold_cache_test=False) == 120
