# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for :mod:`isaaclab_teleop.entrypoints`."""

import importlib
import importlib.metadata
import subprocess
import sys
from contextlib import contextmanager
from unittest import mock

import pytest
import torch

from isaaclab.utils.datasets import EpisodeData, HDF5DatasetFileHandler

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("entrypoint", "task"),
    [
        ("record_demos", "IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-RmpFlow"),
        ("teleop_se3_agent", "IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-RmpFlow"),
    ],
)
def test_surface_gripper_workflows_keep_the_task_cpu_device(monkeypatch, tmp_path, entrypoint, task):
    """Without ``--device``, the simulation and the teleop input both keep the task's CPU device."""
    module = importlib.import_module(f"isaaclab_teleop.entrypoints.{entrypoint}")
    devices = []

    @contextmanager
    def launch(cfg, args):
        devices.append(cfg.sim.device)
        yield

    def run(cfg, *args, **kwargs):
        devices.append(cfg.isaac_teleop.sim_device)

    monkeypatch.setattr(module, "launch_simulation", launch)
    monkeypatch.setattr(module, "record_demos" if entrypoint == "record_demos" else "run_teleoperation", run)
    options = ["--task", task, "--viz", "none", "--teleop_device", "spacemouse"]
    options += ["--dataset_file", str(tmp_path / "demos.hdf5")] if entrypoint == "record_demos" else []
    monkeypatch.setattr(sys, "argv", ["teleop"])
    module._parse_args(options)
    module.main()
    assert devices == ["cpu", "cpu"]


def test_replay_resolves_mimic_task_from_recording(tmp_path) -> None:
    """Replay can launch a Mimic recording without an explicit task or a prior registration import."""
    pytest.importorskip("isaaclab_mimic")

    task = "Isaac-Stack-Cube-Franka-IK-Rel-Mimic-v0"
    path = str(tmp_path / "recording.hdf5")
    dataset = HDF5DatasetFileHandler()
    dataset.create(path, env_name=task)
    episode = EpisodeData()
    episode.data = {"actions": torch.zeros(1, 7)}
    dataset.write_episode(episode)
    dataset.close()

    # Recording imports Mimic registrations, so exercise replay in a clean interpreter.
    script = """
import sys
from contextlib import nullcontext
from unittest import mock

import pytest
from isaaclab_teleop.entrypoints import replay_demos

path, task = sys.argv[1:]
assert task not in replay_demos.gym.registry
with (
    mock.patch.object(replay_demos, "launch_simulation", return_value=nullcontext()),
    mock.patch.object(replay_demos.gym, "make", side_effect=RuntimeError("stop before simulation")) as make,
    pytest.raises(RuntimeError, match="stop before simulation"),
):
    replay_demos.run_replay_demos_cli(["--dataset_file", path])
assert make.call_args.args == (task,)
"""
    subprocess.run([sys.executable, "-c", script, path, task], check=True, timeout=300)


def test_live_entrypoint_preserves_resolved_camera_selection(monkeypatch):
    """The public workflow carries its resolved PiP selection into the selected runtime."""
    from isaaclab_teleop.entrypoints import teleop_se3_agent as workflow

    config, teleop_config = object(), object()
    selected_cameras = (object(),)
    resolved = (config, teleop_config, True, selected_cameras)
    monkeypatch.setattr(workflow, "_resolve_env_cfg", lambda: resolved)
    calls = []

    @contextmanager
    def launch(env_config, args):
        assert env_config is config and args.using_ovxr
        calls.append("launch")
        yield
        calls.append("close")

    monkeypatch.setattr(workflow, "launch_simulation", launch)

    def run(env_config, teleop_config, *, use_isaac_teleop, selected_cameras):
        calls.append((env_config, teleop_config, use_isaac_teleop, selected_cameras))

    monkeypatch.setattr(workflow, "run_teleoperation", run)
    monkeypatch.setattr(sys, "argv", ["caller"])
    assert workflow.run_teleop_se3_agent_cli(["--ovxr", "--ovxr_camera_feed", "robot_pov_cam"]) == 0
    assert calls == ["launch", resolved, "close"]
    assert sys.argv == ["caller"]


@pytest.mark.parametrize(
    ("module_name", "cli_name"),
    [
        ("isaaclab_teleop.entrypoints.teleop_se3_agent", "run_teleop_se3_agent_cli"),
        ("isaaclab_teleop.entrypoints.record_demos", "run_record_demos_cli"),
        ("isaaclab_teleop.entrypoints.replay_demos", "run_replay_demos_cli"),
        ("isaaclab_teleop.entrypoints.teleop_replay_agent", "run_teleop_replay_agent_cli"),
    ],
)
def test_entrypoints_load_out_of_tree_tasks_before_parsing(monkeypatch, module_name, cli_name):
    """Tasks registered through ``isaaclab.tasks`` load before parsing; ``sys.argv`` and the exit code survive."""
    module = importlib.import_module(module_name)
    calls = []
    task_entry_point = mock.Mock()
    task_entry_point.load.side_effect = lambda: calls.append("load tasks")

    def parse_args(argv):
        calls.append("parse")
        sys.argv = [sys.argv[0], "hydra.override=1"]

    monkeypatch.setattr(sys, "argv", ["caller", "--caller-flag"])
    monkeypatch.setattr(module, "_parse_args", parse_args)
    monkeypatch.setattr(module, "main", lambda: calls.append("main") or 3)
    with mock.patch.object(importlib.metadata, "entry_points", return_value=[task_entry_point]) as entry_points:
        status = getattr(module, cli_name)(["--task", "Out-Of-Tree-Task"])

    entry_points.assert_called_once_with(group="isaaclab.tasks")
    assert calls == ["load tasks", "parse", "main"]
    assert sys.argv == ["caller", "--caller-flag"]
    # only the session replay agent reports an outcome; the other workflows always exit 0
    assert status == (3 if cli_name == "run_teleop_replay_agent_cli" else 0)


@pytest.mark.parametrize("module", ["teleop_se3_agent", "teleop_replay_agent"])
def test_entrypoint_import_leaves_device_modules_to_launch(module):
    """Importing an entrypoint must not load the XR anchor modules, which import ``omni`` before Kit bootstraps."""
    script = (
        "import sys, warp\n"
        f"import isaaclab_teleop.entrypoints.{module}\n"
        "assert 'isaaclab_teleop.xr_anchor_utils' not in sys.modules\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.parametrize(
    "script", ["scripts/environments/teleoperation/teleop_se3_agent.py", "scripts/tools/record_demos.py"]
)
def test_live_and_recording_script_help_lists_ovxr(script):
    """The live teleoperation and recording scripts offer the kitless OVXR presentation."""
    import re
    from pathlib import Path

    # Repository root: this file lives at source/isaaclab_teleop/test/<file>.py
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, str(root / script), "--help"], cwd=root, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert re.search(r"^\s+--ovxr(?:\s|$)", result.stdout, re.MULTILINE)
    assert "--ovxr_camera_feed" in result.stdout
