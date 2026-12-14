# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Move the arm of the Franka Reach task between two poses from a separate process.

Start ``franka_reach_mdp2.py`` first. This program imports only NumPy and the client module of ``isaaclab_teleop``.
"""

from __future__ import annotations

import argparse

import numpy as np
from isaaclab_teleop.agent_client import DEFAULT_PORT, AgentClient

POSES = (np.array([0.6, -0.4, 0.4, 0.6, 0.0, 0.4, 0.0]), np.array([-0.6, 0.4, -0.4, -0.6, 0.0, -0.4, 0.0]))
"""Arm actions; the task adds half of each to the default joint positions [rad]."""


def main() -> None:
    """Drive the episodes that the arguments ask for."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1", help="Address that the task listens on.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port that the task listens on.")
    parser.add_argument("--episodes", type=int, default=2, help="Number of episodes to drive.")
    parser.add_argument("--stop", action="store_true", help="End the program that steps the task afterwards.")
    args = parser.parse_args()

    with AgentClient(args.host, args.port) as agent:
        print(agent.describe()["action"]["description"])
        for _ in range(args.episodes):
            for action in POSES:
                # The reply comes once the steps ran, with the observations after them.
                reply = agent.act(action, steps=60, observe=True)
                offset = reply["observations"]["joint_pos"] - reply["observations"]["default_joint_pos"]
                print(f"step {reply['step']}: arm at default + {np.round(offset[:7], 2)}")
            episode = agent.reset()["last_episode"]
            print(f"episode {episode['index']}: {episode['length']} steps")
        if args.stop:
            agent.stop()


if __name__ == "__main__":
    main()
