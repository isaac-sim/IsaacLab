# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Dig, carry and dump soil with a bucket drum rover on a streaming MPM pool.

The rover of ``IsaacContrib-Excavation-MPM-BucketDrumRover`` runs one scripted cycle: it drives to the dig
site, lowers its two drums and turns them in opposite directions, lifts them with the soil inside, drives on,
empties the drums by turning them the other way, and drives back over its own ruts. Only the soil around the
rover is simulated; the tile cache keeps the ruts, the trench and the dumped soil.

.. code-block:: bash

    uv run isaaclab -p examples/mpm/bucket_drum_rover_excavation.py

Requires the companion Newton runtime with particle streaming.
"""

from __future__ import annotations

import argparse
import math

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_tasks.utils import setup_preset_cli

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--cut", type=float, default=0.06, help="Depth the drums cut into the soil [m].")
parser.add_argument("--drum_speed", type=float, default=2.0, help="Angular speed of the drums while digging [rad/s].")
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton_gl"])
args_cli, overrides = setup_preset_cli(parser)

TASK = "IsaacContrib-Excavation-MPM-BucketDrumRover"
DRIVE_SPEED = 0.3
"""Driving speed between the sites [m/s]."""
DIG_SPEED = 0.05
"""Driving speed while digging [m/s]."""
RAISED_ARM_ANGLE = -math.radians(35.0)
"""Arm angle that holds the drums clear of the soil [rad]."""
ARM_RATE = 0.5
"""Fastest change of the arm angle [rad/s]."""


def main() -> None:
    """Build the environment and run one excavation cycle."""
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.contrib.mpm.config.bucket_drum_rover.env_cfg.scene_cfg import ROVER, SOIL_DEPTH
    from isaaclab_tasks.utils import resolve_task_config

    # (name, duration [s], driving speed [m/s], height of the drums' lowest point over the ground [m] or None
    # for raised drums, drum speed [rad/s])
    phases = [
        ("settle", 1.0, 0.0, None, 0.0),
        ("drive to the dig site", 5.0, DRIVE_SPEED, None, 0.0),
        ("dig", 15.0, DIG_SPEED, SOIL_DEPTH - args_cli.cut, args_cli.drum_speed),
        ("lift", 2.0, 0.0, None, 0.3),
        ("carry", 8.0, DRIVE_SPEED, None, 0.0),
        ("dump", 8.0, 0.0, None, -args_cli.drum_speed),
        ("drive back", 14.0, -DRIVE_SPEED, None, 0.0),
    ]
    env_cfg, _ = resolve_task_config(TASK, None, overrides=overrides)
    with launch_simulation(env_cfg, args_cli):
        import gymnasium as gym
        import torch

        env = gym.make(TASK, cfg=env_cfg)
        base = env.unwrapped
        robot = base.scene["robot"]
        env.reset()
        dt = base.step_dt
        action = torch.zeros(base.num_envs, base.action_manager.total_action_dim, device=base.device)
        arm_angle = RAISED_ARM_ANGLE
        for name, duration, speed, drum_height, drum_speed in phases:
            print(f"[INFO] {name}")
            for _ in range(round(duration / dt)):
                if not base.sim.is_running():
                    break
                position = robot.data.root_pos_w.torch[0]
                target = RAISED_ARM_ANGLE
                if drum_height is not None:
                    # the arm angle that puts the drums' lowest point at the wanted height
                    drop = float(position[2]) + ROVER.arm_height - (drum_height + ROVER.drum_radius)
                    target = math.asin(max(-1.0, min(1.0, drop / ROVER.arm_length)))
                arm_angle += max(-ARM_RATE * dt, min(ARM_RATE * dt, target - arm_angle))
                action[:, 0:4] = speed / ROVER.wheel_radius
                action[:, 4:6] = arm_angle
                action[:, 6:8] = drum_speed
                with torch.inference_mode():
                    env.step(action)
                x = float(position[0])
                base.sim.set_camera_view(eye=(x + 0.4, -3.2, 1.6), target=(x, 0.0, 0.2))
        base.scene["soil"].streaming_pool.check_status()
        print(f"[INFO] The rover ends at x = {float(robot.data.root_pos_w.torch[0, 0]):.2f} m.")
        env.close()


if __name__ == "__main__":
    main()
