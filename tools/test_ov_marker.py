# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for ``pytest.mark.ov`` enforcement in the repo-root ``conftest.py``."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _prepare_workspace(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    """Create a minimal workspace rooted at ``tmp_path`` that loads the repo-root ``conftest.py``."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    shutil.copyfile(_REPO_ROOT / "conftest.py", workspace / "conftest.py")
    (workspace / "pyproject.toml").write_text(
        textwrap.dedent(
            """\
            [tool.pytest.ini_options]
            addopts = ["--strict-markers"]
            markers = [
                "ov: tests using Omniverse runtime libraries",
            ]
            """
        ),
        encoding="utf-8",
    )

    fake_wheels = tmp_path / "wheels"
    fake_wheels.mkdir()
    for name in ("ovphysx", "ovrtx", "ovstage"):
        (fake_wheels / f"{name}.py").write_text("LOADED = True\n", encoding="utf-8")

    env = os.environ.copy()
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    existing = env.get("PYTHONPATH", "")
    paths = [str(fake_wheels), str(_REPO_ROOT)]
    if existing:
        paths.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return workspace, env


def _write_module(workspace: Path, rel_path: str, source: str) -> Path:
    """Write ``source`` under ``workspace / rel_path`` and return its path."""
    path = workspace / rel_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    return path


def _run_pytest(workspace: Path, env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    """Execute ``pytest`` inside ``workspace`` with warnings promoted to errors."""
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-W", "error", *args],
        cwd=workspace,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("phase", ["setup", "call", "teardown", "call_then_skip"])
def test_runtime_ov_import_requires_ov_marker_across_phases(tmp_path: Path, phase: str) -> None:
    """Unmarked tests importing an OV wheel in setup, call, teardown, or before skipping fail."""
    workspace, env = _prepare_workspace(tmp_path)
    bodies = {
        "setup": """\
            import pytest

            @pytest.fixture
            def ov_fixture():
                import ovstage
                return ovstage.LOADED

            def test_unmarked(ov_fixture):
                assert ov_fixture
        """,
        "call": """\
            def test_unmarked():
                import ovstage
                assert ovstage.LOADED
        """,
        "teardown": """\
            import pytest

            @pytest.fixture
            def ov_fixture():
                yield
                import ovstage
                assert ovstage.LOADED

            def test_unmarked(ov_fixture):
                pass
        """,
        "call_then_skip": """\
            import pytest

            def test_unmarked():
                import ovstage
                pytest.skip("skipped after importing ovstage")
        """,
    }
    _write_module(workspace, "source/pkg/test/test_phase.py", bodies[phase])

    result = _run_pytest(workspace, env, "source/pkg/test/test_phase.py")
    assert result.returncode != 0
    assert "imported OV library (ovstage) without @pytest.mark.ov" in result.stdout


def test_marked_and_subsequent_non_ov_tests_preserve_real_outcomes(tmp_path: Path) -> None:
    """Marked OV tests pass, later non-OV tests are not blamed, and real test failures are not masked."""
    workspace, env = _prepare_workspace(tmp_path)
    _write_module(
        workspace,
        "source/pkg/test/test_mixed.py",
        """\
        import pytest

        @pytest.mark.ov
        def test_marked_imports_ovrtx():
            import ovrtx
            assert ovrtx.LOADED

        def test_plain_follow_up():
            assert 1 + 1 == 2
        """,
    )
    passing = _run_pytest(workspace, env, "source/pkg/test/test_mixed.py")
    assert passing.returncode == 0, passing.stdout + passing.stderr

    _write_module(
        workspace,
        "source/pkg/test/test_real_assertion.py",
        """\
        def test_assertion_failure_is_preserved():
            import ovstage
            assert ovstage.LOADED is False, "expected product assertion"
        """,
    )
    failing = _run_pytest(workspace, env, "source/pkg/test/test_real_assertion.py")
    assert failing.returncode != 0
    assert "expected product assertion" in failing.stdout
    assert "without @pytest.mark.ov" not in failing.stdout


def test_collection_time_ov_import_requires_at_least_one_marked_item(tmp_path: Path) -> None:
    """Top-level OV imports fail unmarked modules while multi-backend modules keep `-k` filtering."""
    workspace, env = _prepare_workspace(tmp_path)
    _write_module(
        workspace,
        "source/pkg/test/test_unmarked_top_level.py",
        """\
        import ovphysx

        def test_missing_mark():
            assert ovphysx.LOADED
        """,
    )
    unmarked = _run_pytest(workspace, env, "source/pkg/test/test_unmarked_top_level.py")
    assert unmarked.returncode != 0
    assert "imported OV library (ovphysx) during collection without pytest.mark.ov" in unmarked.stdout

    _write_module(
        workspace,
        "source/pkg/test/test_multibackend.py",
        """\
        import ovphysx
        import pytest

        @pytest.mark.parametrize(
            "backend",
            [
                "physx",
                pytest.param("ovphysx", marks=pytest.mark.ov),
            ],
        )
        def test_contract(backend):
            assert backend in ("physx", "ovphysx") and ovphysx.LOADED
        """,
    )
    full = _run_pytest(workspace, env, "source/pkg/test/test_multibackend.py")
    assert full.returncode == 0, full.stdout + full.stderr

    filtered = _run_pytest(workspace, env, "source/pkg/test/test_multibackend.py", "-k", "physx and not ovphysx")
    assert filtered.returncode == 0, filtered.stdout + filtered.stderr


def test_helper_applied_ov_marker_requires_literal_token_in_test_file(tmp_path: Path) -> None:
    """A shared helper's ``pytest.mark.ov`` still requires ``pytest.mark.ov`` in the test file text."""
    workspace, env = _prepare_workspace(tmp_path)
    _write_module(workspace, "source/pkg/test/__init__.py", "")
    _write_module(
        workspace,
        "source/pkg/test/helpers.py",
        """\
        import pytest

        CASES = [pytest.param("ovphysx", marks=[pytest.mark.ov])]
        """,
    )
    _write_module(
        workspace,
        "source/pkg/test/test_missing_token.py",
        """\
        import pytest
        from .helpers import CASES

        @pytest.mark.parametrize("backend", CASES)
        def test_via_helper(backend):
            import ovphysx
            assert backend == "ovphysx" and ovphysx.LOADED
        """,
    )
    missing = _run_pytest(workspace, env, "source/pkg/test/test_missing_token.py")
    assert missing.returncode != 0
    assert "does not contain 'pytest.mark.ov'" in missing.stdout

    _write_module(
        workspace,
        "source/pkg/test/test_documented_token.py",
        """\
        import pytest
        from .helpers import CASES

        # CI selects files containing pytest.mark.ov.
        @pytest.mark.parametrize("backend", CASES)
        def test_via_helper(backend):
            import ovphysx
            assert backend == "ovphysx" and ovphysx.LOADED
        """,
    )
    documented = _run_pytest(workspace, env, "source/pkg/test/test_documented_token.py")
    assert documented.returncode == 0, documented.stdout + documented.stderr


def test_stubs_and_exempt_paths_do_not_require_ov_marker(tmp_path: Path) -> None:
    """Unit-test ``sys.modules`` doubles and ``source/isaaclab_ov/test`` stay exempt."""
    workspace, env = _prepare_workspace(tmp_path)
    _write_module(
        workspace,
        "source/pkg/test/test_stubs.py",
        """\
        import sys
        from importlib.machinery import ModuleSpec
        from types import ModuleType, SimpleNamespace

        def test_simple_namespace_stub(monkeypatch):
            monkeypatch.setitem(sys.modules, "ovrtx", SimpleNamespace(Renderer=object))
            assert "ovrtx" in sys.modules

        def test_loaderless_spec_stub(monkeypatch):
            stub = ModuleType("ovphysx")
            stub.__spec__ = ModuleSpec("ovphysx", loader=None, is_package=True)
            monkeypatch.setitem(sys.modules, "ovphysx", stub)
            assert sys.modules["ovphysx"] is stub
        """,
    )
    _write_module(
        workspace,
        "source/isaaclab_ov/test/test_ov_package_exempt.py",
        """\
        def test_ov_package_test_runs_without_explicit_marker():
            import ovstage
            assert ovstage.LOADED
        """,
    )
    _write_module(
        workspace,
        "tools/test_non_source_exempt.py",
        """\
        def test_tools_test_runs_without_explicit_marker():
            import ovstage
            assert ovstage.LOADED
        """,
    )
    result = _run_pytest(
        workspace,
        env,
        "source/pkg/test/test_stubs.py",
        "source/isaaclab_ov/test/test_ov_package_exempt.py",
        "tools/test_non_source_exempt.py",
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_teardown_handles_monkeypatched_realpath_and_restored_ov_modules(tmp_path: Path) -> None:
    """Teardown neither calls ``realpath`` under active monkeypatches nor misflags restored OV modules."""
    workspace, env = _prepare_workspace(tmp_path)
    _write_module(
        workspace,
        "source/pkg/test/test_teardown_edges.py",
        """\
        import os
        import sys
        import pytest

        @pytest.mark.ov
        def test_marked_loads_ovphysx():
            import ovphysx
            assert ovphysx.LOADED

        def test_unmarked_hides_ovphysx_temporarily(monkeypatch):
            monkeypatch.setitem(sys.modules, "ovphysx", None)
            assert sys.modules["ovphysx"] is None

        def test_monkeypatched_realpath_without_strict(monkeypatch):
            monkeypatch.setattr(os.path, "realpath", lambda path: path)
            assert os.path.realpath("demo") == "demo"

        def test_follow_up_tmp_path_remains_clean(tmp_path):
            assert tmp_path.is_dir()
        """,
    )
    result = _run_pytest(workspace, env, "source/pkg/test/test_teardown_edges.py")
    assert result.returncode == 0, result.stdout + result.stderr


def test_repo_pyproject_enables_strict_markers_and_rejects_kitless(tmp_path: Path) -> None:
    """The repository ``pyproject.toml`` enforces ``--strict-markers`` so removed ``kitless`` marks fail."""
    workspace, env = _prepare_workspace(tmp_path)
    shutil.copyfile(_REPO_ROOT / "pyproject.toml", workspace / "pyproject.toml")
    _write_module(
        workspace,
        "source/pkg/test/test_removed_kitless.py",
        """\
        import pytest

        @pytest.mark.kitless
        def test_stale_marker():
            pass
        """,
    )
    result = _run_pytest(workspace, env, "source/pkg/test/test_removed_kitless.py")
    assert result.returncode != 0
    assert "'kitless' not found in `markers` configuration option" in (result.stdout + result.stderr)
