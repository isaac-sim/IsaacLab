# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Workflow contracts for task-owned registration, using an installed downstream plugin."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


@pytest.fixture
def run_workflow(tmp_path):
    (tmp_path / "registration_plugin.py").write_text(
        """
import argparse
import sys
import gymnasium as gym

calls, observed_argv = 0, None
task = "Isaac-WorkflowRegistration-Test"

def environment_config():
    return {}

def register_task():
    global calls, observed_argv
    calls += 1
    observed_argv = sys.argv[1:]
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--task")
    parser.add_argument("--device")
    parser.add_argument("--callback_option")
    args, remaining = parser.parse_known_args()
    assert args.callback_option == "example"
    gym.registry.pop(task, None)
    gym.register(task, entry_point="unused:Env", kwargs={
        "env_cfg_entry_point": environment_config, "rsl_rl_cfg_entry_point": "unused:AgentCfg"})
    print("WORKFLOW_TASK_REGISTERED", flush=True)
    return [arg for arg in remaining if arg != "object.mass.enabled=true"] + ["env.scene.num_envs=2"]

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
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(tmp_path), env.get("PYTHONPATH")]))

    def run(command):
        result = subprocess.run(
            [sys.executable, *command], env=env, capture_output=True, text=True, check=False, timeout=120
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stdout.count("WORKFLOW_TASK_REGISTERED") == 1
        return result.stdout

    return run


@pytest.mark.parametrize(
    ("workflow", "explicit"),
    [
        ("train --rl_library rsl_rl", False),
        ("play --rl_library rsl_rl", True),
        ("teleop run", False),
        ("teleop record", True),
        ("teleop replay", False),
    ],
)
def test_registration_precedes_preset_help(run_workflow, workflow, explicit):
    command = [
        "-m",
        "isaaclab",
        *workflow.split(),
        "--task",
        "Isaac-WorkflowRegistration-Test",
        "--callback_option",
        "example",
        "--help",
    ]
    if explicit:
        command.extend(["--external_callback", "registration_plugin.register_task"])
    output = run_workflow(command)
    assert "preset selection:" in output
    assert "Available: (none)" in " ".join(output.split())


@pytest.mark.parametrize(
    "module",
    [
        "isaaclab_rl.entrypoints.backends.train_rsl_rl",
        "isaaclab_rl.entrypoints.backends.play_rsl_rl",
        "isaaclab_teleop.entrypoints.teleop_se3_agent",
        "isaaclab_teleop.entrypoints.record_demos",
        "isaaclab_teleop.entrypoints.replay_demos",
    ],
)
def test_callback_filtering_preserves_workflow_options_and_presets(run_workflow, module):
    probe = """
import importlib
import sys
from isaaclab.cli import load_external_tasks
load_external_tasks()
module, argv = sys.argv[1], sys.argv[2:]
args = importlib.import_module(module)._parse_args(argv)
import registration_plugin as plugin
assert plugin.calls == 1 and plugin.observed_argv == argv
assert args.task == plugin.task and args.device == "cpu"
expected = ["agent.seed=3", "env.seed=3", "physics=newton_mjwarp", "renderer=newton_warp", "visualizer=none"]
if module.startswith("isaaclab_teleop"):
    expected.append("env.scene.num_envs=2")
assert sorted(sys.argv[1:]) == sorted(expected)
"""
    run_workflow(
        [
            "-c",
            probe,
            module,
            "--task",
            "Isaac-WorkflowRegistration-Test",
            "--device",
            "cpu",
            "--callback_option",
            "example",
            "--physics",
            "newton_mjwarp",
            "--renderer",
            "newton_warp",
            "--viz",
            "none",
            "env.seed=3",
            "agent.seed=3",
        ]
    )


@pytest.mark.parametrize("script", ["annotate_demos.py", "generate_dataset.py"])
def test_mimic_filters_environment_arguments_before_hydra(run_workflow, script):
    path = Path(__file__).resolve().parents[4] / "scripts/imitation_learning/isaaclab_mimic" / script
    probe = """
import runpy
import sys
sys.argv = sys.argv[1:]
workflow = runpy.run_path(sys.argv[0], run_name="registration_test")
import registration_plugin as plugin
args = workflow["args_cli"]
assert plugin.calls == 1
assert args.task == plugin.task and args.device == "cpu"
assert args.input_file == "source.hdf5" and args.output_file == "output.hdf5"
assert workflow["hydra_overrides"] == ["env.seed=17"]
if sys.argv[0].endswith("annotate_demos.py"):
    assert args.auto
else:
    assert args.num_envs == 3 and args.generation_num_trials == 2
"""
    args = [
        str(path),
        "--task",
        "Isaac-WorkflowRegistration-Test",
        "--device",
        "cpu",
        "--input_file",
        "source.hdf5",
        "--output_file",
        "output.hdf5",
        "--callback_option",
        "example",
        "object.mass.enabled=true",
        "env.seed=17",
    ]
    args.extend(["--auto"] if script == "annotate_demos.py" else ["--num_envs", "3", "--generation_num_trials", "2"])
    run_workflow(["-c", probe, *args])
