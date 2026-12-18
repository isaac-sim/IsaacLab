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

OFFSETS = (np.array([0.3, -0.2, 0.2, 0.3, 0.0, 0.2, 0.0]), np.array([-0.3, 0.2, -0.2, -0.2, 0.0, -0.2, 0.0]))
"""Where the arm goes, as offsets of its seven joints from their default positions [rad], within their limits."""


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
        default = agent.observe(["default_joint_pos"])["default_joint_pos"][:7]
        for _ in range(args.episodes):
            for offset in OFFSETS:
                # The reply comes once the steps ran, with the observations after them.
                reply = agent.act(default + offset, steps=60, observe=True)
                if reply["stopped"]:
                    print(f"The task stopped after {reply['applied_steps']} steps of the command.")
                    return
                reached = reply["observations"]["joint_pos"][:7] - default
                print(f"step {reply['step']}: arm at default + {np.round(reached, 2)}")
            reply = agent.reset()
            if reply["stopped"]:
                print("The task stopped before its episode ended.")
                return
            episode = reply["last_episode"]
            print(f"episode {episode['index']}: {episode['length']} steps")
        if args.stop:
            agent.stop()


if __name__ == "__main__":
    main()
