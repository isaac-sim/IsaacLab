# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The training entry point runs MDP2 tasks whose config gives a simulator instead of a scene."""

import os
import subprocess
import sys

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="training runs on the GPU")
def test_train_cli_runs_point_mass(tmp_path):
    isaaclab = os.path.join(os.path.dirname(sys.executable), "isaaclab")
    cmd = [
        isaaclab,
        "train",
        "--task",
        "Isaac-PointMass-Simulator-MDP2",
        "--num_envs",
        "64",
        "--max_iterations",
        "2",
        "--rl_library",
        "rsl_rl",
    ]
    out = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stdout[-4000:] + out.stderr[-4000:]
    assert "Learning iteration 1/2" in out.stdout or "iteration 1" in out.stdout.lower(), out.stdout[-2000:]
