# Copyright (c) 2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Discover downstream environments through the Mimic script entry points."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("script", ["annotate_demos.py", "generate_dataset.py"])
def test_mimic_discovers_task_and_consumes_environment_arguments(tmp_path, script):
    """Registration consumes environment options while preserving workflow arguments and Hydra overrides."""
    (tmp_path / "mimic_registration_plugin.py").write_text(
        """
import argparse
import gymnasium as gym

calls = 0
task = "Isaac-MimicRegistration-Test"

def register_task():
    global calls
    calls += 1
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--callback_option")
    args, remaining = parser.parse_known_args()
    assert args.callback_option == "example"
    gym.registry.pop(task, None)
    gym.register(task, entry_point="unused:Env", kwargs={"env_cfg_entry_point": {}})
    return [arg for arg in remaining if arg != "object.mass.enabled=true"]

gym.register(task, entry_point="unused:Env", kwargs={"task_registration_callback": register_task})
""",
        encoding="utf-8",
    )
    dist_info = tmp_path / "mimic_registration_plugin-0.1.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text("Name: mimic-registration-plugin\nVersion: 0.1\n", encoding="utf-8")
    (dist_info / "entry_points.txt").write_text(
        "[isaaclab.tasks]\nmimic_registration_test = mimic_registration_plugin\n", encoding="utf-8"
    )
    path = Path(__file__).resolve().parents[3] / "scripts/imitation_learning/isaaclab_mimic" / script
    args = [
        str(path),
        "--task",
        "Isaac-MimicRegistration-Test",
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
    if script == "annotate_demos.py":
        args.append("--auto")
    else:
        args.extend(["--num_envs", "3", "--generation_num_trials", "2"])
    probe = """
import runpy
import sys

sys.argv = sys.argv[1:]
workflow = runpy.run_path(sys.argv[0], run_name="mimic_registration_test")
import mimic_registration_plugin as plugin
assert plugin.calls == 1
args = workflow["args_cli"]
assert args.task == plugin.task
assert args.device == "cpu"
assert args.input_file == "source.hdf5"
assert args.output_file == "output.hdf5"
assert workflow["hydra_overrides"] == ["env.seed=17"]
if sys.argv[0].endswith("annotate_demos.py"):
    assert args.auto
else:
    assert args.num_envs == 3
    assert args.generation_num_trials == 2
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(tmp_path), env.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-c", probe, *args], env=env, capture_output=True, text=True, check=False, timeout=120
    )
    assert result.returncode == 0, result.stdout + result.stderr
