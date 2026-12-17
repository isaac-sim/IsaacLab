# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Demo mode: ANYmal-D on rough terrain with head-mounted RGB and depth cameras in the Newton visualizer.

The env steps with small random actions until the window closes or the iteration cap is reached; no policy is loaded.
Both cameras appear as separate entries in the visualizer's Camera section.

.. code-block:: bash

    uv run --extra ovrtx python examples/newton_head_cameras_demo.py \
        --num_envs 128 presets=newton_mjwarp visualizer=newton_rtx
"""

from __future__ import annotations

import argparse
import sys

import gymnasium as gym
import torch

import isaaclab.sim as sim_utils
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sensors import CameraCfg

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

parser = argparse.ArgumentParser(description="ANYmal-D with head cameras in the Newton visualizer.")
parser.add_argument("--num_envs", type=int, default=128, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default="Isaac-Velocity-Rough-AnymalD", help="Name of the task.")
parser.add_argument("--iterations", type=int, default=9999999, help="Number of steps before the demo stops.")
add_launcher_args(parser)
args_cli, hydra_args = setup_preset_cli(parser)
sys.argv = [sys.argv[0]] + hydra_args

# (name, data types) of the cameras mounted on each robot's base, looking ahead
HEAD_CAMERAS = (("head_rgb_camera", ["rgb"]), ("head_depth_camera", ["distance_to_image_plane"]))


def main():
    """Add the head cameras to the task and step it with random actions."""
    env_cfg, _ = resolve_task_config(args_cli.task, "")
    visualizers = env_cfg.sim.visualizer_cfgs
    backend = (visualizers[0] if isinstance(visualizers, list) else visualizers).backend
    backend = backend[0] if isinstance(backend, list) else backend
    if not hasattr(backend, "rtx_renderer_cfg"):
        raise SystemExit(
            "This demo needs the Newton visualizer: launch with presets=newton_mjwarp visualizer=newton_rtx"
        )
    # The visualizer discovers scene cameras by itself and lists each with the channel it provides.
    for name, data_types in HEAD_CAMERAS:
        setattr(
            env_cfg.scene,
            name,
            CameraCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/base/{name}",
                update_period=0.0,
                width=128,
                height=128,
                data_types=data_types,
                renderer_cfg=backend.rtx_renderer_cfg,
                spawn=sim_utils.PinholeCameraCfg(focal_length=12.0, clipping_range=(0.05, 20.0)),
                offset=CameraCfg.OffsetCfg(pos=(0.45, 0.0, 0.1), rot=(0.0, 0.1305, 0.0, 0.9914), convention="world"),
            ),
        )

    with launch_simulation(env_cfg, args_cli):
        env_cfg.scene.num_envs = args_cli.num_envs
        env = gym.make(args_cli.task, cfg=env_cfg)
        env.reset()
        iteration = 0
        while env.unwrapped.sim.is_running() and iteration < args_cli.iterations:
            with torch.inference_mode():
                env.step(0.5 * torch.randn(env.action_space.shape, device=env.unwrapped.device))
            iteration += 1
        env.close()


if __name__ == "__main__":
    main()
