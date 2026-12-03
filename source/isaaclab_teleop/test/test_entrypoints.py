# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for :mod:`isaaclab_teleop.entrypoints`."""

import importlib
import importlib.metadata
import os
import subprocess
import sys
from contextlib import contextmanager
from unittest import mock

import gymnasium as gym
import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("entrypoint", "task"),
    [
        ("record_demos", "IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-RmpFlow"),
        ("teleop_se3_agent", "IsaacContrib-Stack-Cube-UR10-Long-Suction-IK-Rel"),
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
    import subprocess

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
    import subprocess
    from pathlib import Path

    # Repository root: this file lives at source/isaaclab_teleop/test/<file>.py
    root = Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [sys.executable, str(root / script), "--help"], cwd=root, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert re.search(r"^\s+--ovxr(?:\s|$)", result.stdout, re.MULTILINE)
    assert "--ovxr_camera_feed" in result.stdout


@pytest.mark.parametrize("module_name", ["teleop_se3_agent", "record_demos", "replay_demos"])
def test_task_registration_preserves_remaining_overrides(monkeypatch, module_name):
    """Callbacks may consume the task argument without losing launcher options or preset aliases."""
    module = importlib.import_module(f"isaaclab_teleop.entrypoints.{module_name}")
    task_name = "Isaac-TeleopRegistration-Test"
    selections = ["--physics", "newton_mjwarp", "--renderer", "newton_warp", "--viz", "none", "env.seed=3"]
    argv = ["--task", task_name, "--device", "cpu", "--callback_option=42", *selections]
    observed_argv = []

    def register_task():
        observed_argv.append(sys.argv[1:])
        return [*selections, "env.scene.num_envs=2"]

    gym.register(id=task_name, entry_point="unused:Env", kwargs={"task_registration_callback": register_task})
    monkeypatch.setattr(sys, "argv", ["caller.py"])
    try:
        args = module._parse_args(argv)
    finally:
        gym.registry.pop(task_name, None)

    assert args.task == task_name
    assert args.device == "cpu"
    assert observed_argv == [argv]
    assert sorted(sys.argv[1:]) == [
        "env.scene.num_envs=2",
        "env.seed=3",
        "physics=newton_mjwarp",
        "renderer=newton_warp",
        "visualizer=none",
    ]


@pytest.mark.parametrize(
    ("workflow", "explicit_callback"),
    [
        (["teleop", "run"], False),
        (["teleop", "record"], True),
        (["teleop", "replay"], False),
    ],
    ids=["teleop-run", "teleop-record", "teleop-replay"],
)
def test_workflow_registers_task_before_preset_help(tmp_path, workflow, explicit_callback):
    """Task help must see the config supplied by registration, including explicit overrides."""
    (tmp_path / "registration_plugin.py").write_text(
        """
import argparse
import sys
import gymnasium as gym

task = "Isaac-WorkflowRegistration-Test"

def environment_config():
    return {}

def register_task():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--callback_option")
    args, remaining = parser.parse_known_args()
    assert args.callback_option == "example"
    gym.registry.pop(task, None)
    gym.register(task, entry_point="unused:Env", kwargs={"env_cfg_entry_point": environment_config})
    print("WORKFLOW_TASK_REGISTERED", flush=True)
    return remaining

if "--external_callback" not in sys.argv:
    gym.register(task, entry_point="unused:Env", kwargs={"task_registration_callback": register_task})
""",
        encoding="utf-8",
    )
    dist_info = tmp_path / "registration_plugin-0.1.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text("Name: registration-plugin\nVersion: 0.1\n", encoding="utf-8")
    (dist_info / "entry_points.txt").write_text(
        "[isaaclab.tasks]\nregistration_test = registration_plugin\n", encoding="utf-8"
    )
    args = [*workflow, "--task", "Isaac-WorkflowRegistration-Test", "--callback_option", "example", "--help"]
    if explicit_callback:
        args.extend(["--external_callback", "registration_plugin.register_task"])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(tmp_path), env.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-m", "isaaclab", *args], env=env, capture_output=True, text=True, check=False, timeout=120
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.count("WORKFLOW_TASK_REGISTERED") == 1
    assert "preset selection:" in result.stdout
    assert "Available: (none)" in " ".join(result.stdout.split())
