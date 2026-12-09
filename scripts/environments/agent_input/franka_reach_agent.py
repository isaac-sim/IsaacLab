# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Drive the Franka Reach example to its commanded pose from a separate process.

Start playback with ``presets=diffik_abs,agent`` first; see the how-to guide
"Adding teleoperation to an RL environment".
"""

from __future__ import annotations

import argparse

from isaaclab_teleop.agent_client import DEFAULT_PORT, AgentClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1", help="Address of the agent source.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Port of the agent source.")
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes to drive.")
    parser.add_argument("--stop", action="store_true", help="End playback after the last episode.")
    args = parser.parse_args()

    with AgentClient(args.host, args.port) as agent:
        print(agent.describe()["action"]["description"])
        observations = agent.observe()
        start = finished = agent.status()["episodes"]
        while finished - start < args.episodes:
            reply = agent.act(observations["agent/target_pose"], steps=5, observe=True)
            observations = reply["observations"]
            # The task's own success and time-out terms end the episode, possibly between two commands.
            if reply["episodes"] > finished:
                finished = reply["episodes"]
                episode = reply["last_episode"]
                print(f"episode {episode['index']}: {episode['length']} steps, terms {episode['terms']}")
            if reply["stopped"]:
                # Playback ended on its own, for example at its demonstration count.
                return
        if args.stop:
            agent.stop()


if __name__ == "__main__":
    main()
