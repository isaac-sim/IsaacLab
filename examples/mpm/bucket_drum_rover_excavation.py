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

    uv run --no-sync isaaclab -p examples/mpm/bucket_drum_rover_excavation.py

Requires the companion Newton runtime with particle streaming.
"""

from __future__ import annotations

import argparse
import math

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_tasks.utils import setup_preset_cli

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--max_steps", type=int, default=-1, help="Limit control steps. Negative runs the full cycle.")
parser.add_argument("--cut", type=float, default=0.08, help="Depth the drums cut into the soil [m].")
parser.add_argument("--drum_speed", type=float, default=2.0, help="Angular speed of the drums while digging [rad/s].")
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton"])
args_cli, overrides = setup_preset_cli(parser)

TASK = "IsaacContrib-Excavation-MPM-BucketDrumRover"
DRIVE_SPEED = 0.3
"""Driving speed between the sites [m/s]."""
DIG_SPEED = 0.15
"""Speed of the wheel rims while digging [m/s]. The wheels slip against the drums' drag, and the rover advances
at about a third of it."""
RAISED_ARM_ANGLE = -math.radians(35.0)
"""Arm angle that holds the drums clear of the soil [rad]."""
ARM_RATE = 0.5
"""Fastest change of the arm angle while the drums are off the soil [rad/s]."""
CUT_RATE = 0.1
"""Fastest change of the arm angle while the drums are lowered into the soil [rad/s]."""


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
        ("dig", 18.0, DIG_SPEED, SOIL_DEPTH - args_cli.cut, args_cli.drum_speed),
        ("lift", 2.0, 0.0, None, 0.3),
        ("carry", 8.0, DRIVE_SPEED, None, 0.0),
        ("dump", 8.0, 0.0, None, -args_cli.drum_speed),
        ("drive back", 14.0, -DRIVE_SPEED, None, 0.0),
    ]

    def arm_angle_for(ride_height: float, lowest: float) -> float:
        """Return the arm angle [rad] that puts the drums' lowest point at a height over the ground [m]."""
        drop = ride_height + ROVER.arm_height - (lowest + ROVER.drum_radius)
        return math.asin(max(-1.0, min(1.0, drop / ROVER.arm_length)))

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
        steps = 0
        for name, duration, speed, drum_height, drum_speed in phases:
            if not base.sim.is_running() or steps == args_cli.max_steps:
                break
            print(f"[INFO] {name}")
            for _ in range(round(duration / dt)):
                if not base.sim.is_running() or steps == args_cli.max_steps:
                    break
                position = robot.data.root_pos_w.torch[0]
                if drum_height is None:
                    target, rate = RAISED_ARM_ANGLE, ARM_RATE
                    # the height the rover rides at, taken while its drums are off the soil
                    ride_height = float(position[2])
                else:
                    # quickly down to the soil, then slowly into it, at the rate the drums cut
                    target = arm_angle_for(ride_height, drum_height)
                    rate = ARM_RATE if arm_angle < arm_angle_for(ride_height, SOIL_DEPTH) else CUT_RATE
                arm_angle += max(-rate * dt, min(rate * dt, target - arm_angle))
                action[:, 0:4] = speed / ROVER.wheel_radius
                action[:, 4:6] = arm_angle
                action[:, 6:8] = drum_speed
                with torch.inference_mode():
                    env.step(action)
                steps += 1
                x = float(position[0])
                base.sim.set_camera_view(eye=(x + 0.4, -3.2, 1.6), target=(x, 0.0, 0.2))
        print(f"[INFO] The rover ends at x = {float(robot.data.root_pos_w.torch[0, 0]):.2f} m.")
        env.close()


if __name__ == "__main__":
    main()
