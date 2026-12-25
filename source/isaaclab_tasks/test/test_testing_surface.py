# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the installed ``isaaclab_tasks.testing`` helper surface."""

from __future__ import annotations

import builtins
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import setuptools
import tomllib
import torch

import isaaclab_tasks.testing as testing
from isaaclab_tasks.testing import (
    SINGLE_ENVIRONMENT_TASKS,
    SKIP_TASKS,
    check_random_actions,
    check_valid_tensor,
    run_environments,
    setup_environment,
)
from isaaclab_tasks.testing.env_test_utils import (
    _check_random_actions,
    _check_valid_tensor,
    _fire_all_interval_events_once,
    _run_environments,
)

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]


def test_installed_package_includes_testing_and_excludes_test_suite():
    """``isaaclab_tasks.testing`` is packaged while ``source/isaaclab_tasks/test`` stays unshipped."""
    pyproject = tomllib.loads((_PACKAGE_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    find_cfg = pyproject["tool"]["setuptools"]["packages"]["find"]

    discovered: set[str] = set()
    for where in find_cfg.get("where", ["."]):
        discovered.update(
            setuptools.find_packages(
                where=str(_PACKAGE_ROOT / where),
                include=find_cfg.get("include", ["*"]),
                exclude=find_cfg.get("exclude", ()),
            )
        )

    assert "isaaclab_tasks.testing" in discovered
    assert not any(pkg == "test" or pkg.startswith("test.") for pkg in discovered)


def test_public_and_legacy_exports():
    """Public helper names and backward-compatible private aliases resolve to the same callables."""
    assert isinstance(SINGLE_ENVIRONMENT_TASKS, tuple)
    assert isinstance(SKIP_TASKS, dict)
    assert _run_environments is run_environments
    assert _check_random_actions is check_random_actions
    assert _check_valid_tensor is check_valid_tensor
    for name in testing.__all__:
        assert hasattr(testing, name)


def test_import_does_not_require_pytest():
    """Importing ``isaaclab_tasks.testing`` does not require ``pytest`` at import time."""
    script = """
import importlib.abc
import sys

class _BlockPytest(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "pytest" or fullname.startswith("pytest."):
            raise ModuleNotFoundError("No module named 'pytest'")
        return None

sys.meta_path.insert(0, _BlockPytest())
sys.modules.pop("pytest", None)

import isaaclab_tasks.testing as testing
assert callable(testing.setup_environment)
assert callable(testing.run_environments)
assert "pytest" not in sys.modules
"""
    env = os.environ.copy()
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"


def test_setup_environment_filters_and_skip_wrapping(monkeypatch):
    """``setup_environment`` filters by prefix, tier, agent multiplicity, exclusions, and wraps ``SKIP_TASKS``."""
    skip_task_id = next(iter(SKIP_TASKS))
    fake_registry = {
        "CartPole-v1": SimpleNamespace(id="CartPole-v1", kwargs={"env_cfg_entry_point": "gym:Cfg"}),
        "Isaac-Core-Single": SimpleNamespace(
            id="Isaac-Core-Single",
            kwargs={"env_cfg_entry_point": "isaaclab_tasks.core.foo:SingleCfg"},
        ),
        "Isaac-Core-Multi": SimpleNamespace(
            id="Isaac-Core-Multi",
            kwargs={"env_cfg_entry_point": "isaaclab_tasks.core.foo:MultiCfg"},
        ),
        "Isaac-Contrib-Single": SimpleNamespace(
            id="Isaac-Contrib-Single",
            kwargs={"env_cfg_entry_point": "isaaclab_tasks.contrib.bar:ContribCfg"},
        ),
        skip_task_id: SimpleNamespace(
            id=skip_task_id,
            kwargs={"env_cfg_entry_point": "isaaclab_tasks.core.soft:SoftCfg"},
        ),
    }

    def _fake_parse_env_cfg(task_id: str):
        if task_id == "Isaac-Core-Multi":
            return SimpleNamespace(possible_agents=["a", "b"])
        return SimpleNamespace()

    monkeypatch.setattr("isaaclab_tasks.testing.env_test_utils.gym.registry", fake_registry)
    monkeypatch.setattr("isaaclab_tasks.testing.env_test_utils.parse_env_cfg", _fake_parse_env_cfg)

    core_single = setup_environment(multi_agent=False, tier="core")
    assert os.environ.get("WANDB_DISABLED") == "true"
    assert len(core_single) == 2

    plain = [item for item in core_single if isinstance(item, str)]
    wrapped = [item for item in core_single if not isinstance(item, str)]
    assert plain == ["Isaac-Core-Single"]
    assert len(wrapped) == 1
    assert wrapped[0].values == (skip_task_id,)
    assert wrapped[0].marks[0].name == "skip"
    assert wrapped[0].marks[0].kwargs["reason"] == SKIP_TASKS[skip_task_id]

    assert setup_environment(multi_agent=True, tier="core") == ["Isaac-Core-Multi"]
    assert setup_environment(multi_agent=False, tier="contrib") == ["Isaac-Contrib-Single"]
    assert setup_environment(multi_agent=False, tier="core", exclude_task_names=(skip_task_id,)) == [
        "Isaac-Core-Single"
    ]


def test_setup_environment_without_skip_tasks_does_not_import_pytest(monkeypatch):
    """When no returned task is in ``SKIP_TASKS``, ``setup_environment`` does not import ``pytest``."""
    fake_registry = {
        "Isaac-Core-Single": SimpleNamespace(
            id="Isaac-Core-Single",
            kwargs={"env_cfg_entry_point": "isaaclab_tasks.core.foo:SingleCfg"},
        ),
    }
    monkeypatch.setattr("isaaclab_tasks.testing.env_test_utils.gym.registry", fake_registry)

    real_import = builtins.__import__

    def _forbid_pytest(name, *args, **kwargs):
        if name == "pytest" or name.startswith("pytest."):
            raise AssertionError("pytest should not be imported when no SKIP_TASKS match")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _forbid_pytest)
    assert setup_environment(tier="core") == ["Isaac-Core-Single"]


def test_check_valid_tensor_contract():
    """``check_valid_tensor`` validates tensors and nested containers and rejects unsupported types."""
    assert check_valid_tensor(torch.zeros(2, 3))
    assert check_valid_tensor({"a": [torch.ones(1), (torch.zeros(2),)]})
    assert not check_valid_tensor(torch.tensor([1.0, float("nan")]))
    assert not check_valid_tensor({"ok": torch.zeros(1), "bad": [torch.tensor(float("nan"))]})

    with pytest.raises(ValueError, match="invalid type"):
        check_valid_tensor(42)  # type: ignore[arg-type]


def test_fire_all_interval_events_once():
    """``_fire_all_interval_events_once`` triggers interval events once and ignores envs without them."""
    calls: list[tuple[str, float]] = []

    class _FakeEventManager:
        def __init__(self, modes: list[str]):
            self.available_modes = modes

        def apply(self, mode: str, dt: float):
            calls.append((mode, dt))

    env_with_interval = SimpleNamespace(
        unwrapped=SimpleNamespace(event_manager=_FakeEventManager(["reset", "interval"]))
    )
    _fire_all_interval_events_once(env_with_interval)
    assert calls == [("interval", 1e9)]

    calls.clear()
    env_without_interval = SimpleNamespace(unwrapped=SimpleNamespace(event_manager=_FakeEventManager(["reset"])))
    _fire_all_interval_events_once(env_without_interval)
    assert calls == []

    env_no_manager = SimpleNamespace(unwrapped=SimpleNamespace())
    _fire_all_interval_events_once(env_no_manager)
    assert calls == []
