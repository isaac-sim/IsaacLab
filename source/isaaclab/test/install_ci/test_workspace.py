# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The committed uv workspace installs and launches its supported runtimes."""

from collections.abc import Callable
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow


def test_workspace_install(
    workspace: tuple[str, Path, dict[str, str]], checkout: Path, run: Callable[..., str]
) -> None:
    runtime, _, env = workspace
    probe = "import isaaclab, isaaclab_tasks; from isaaclab.sim import SimulationContext"
    if runtime == "isaacsim":
        probe += "; from isaaclab_isaacsim.app import KitLauncher"
    else:
        probe += (
            "; import importlib.metadata as m; "
            "assert not any(d.metadata['Name'] == 'isaacsim' for d in m.distributions())"
        )
    run("uv", "run", "--no-sync", "python", "-c", probe, cwd=checkout, env=env)
    output = run("uv", "run", "--no-sync", "isaaclab", "--help", cwd=checkout, env=env)
    assert "train" in output


@pytest.mark.gpu
@pytest.mark.parametrize("workspace", ["base"], indirect=True)
def test_workspace_trains(workspace: tuple[str, Path, dict[str, str]], checkout: Path, run: Callable[..., str]) -> None:
    _, _, env = workspace
    output = run(
        "uv",
        "run",
        "--no-sync",
        "isaaclab",
        "train",
        "--rl_library",
        "rsl_rl",
        "--task",
        "Isaac-Cartpole-Direct",
        "--num_envs",
        "16",
        "--max_iterations",
        "5",
        "physics=newton_mjwarp",
        cwd=checkout,
        env=env,
        timeout=900,
    )
    assert "Training time:" in output
    assert "Traceback (most recent call last):" not in output
