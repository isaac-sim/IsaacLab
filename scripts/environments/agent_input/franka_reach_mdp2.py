# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Let an agent in another process give the arm action of the MDP2 Franka Reach task.

The task is ``Isaac-Reach-Franka-MDP2`` with one more action, which serves the agent over a socket and waits for
its commands. The zero-action agent steps it; start ``franka_reach_agent.py`` next to it:

.. code-block:: bash

    uv run --extra teleop python scripts/environments/agent_input/franka_reach_mdp2.py --viz newton
    uv run --extra teleop python scripts/environments/agent_input/franka_reach_agent.py --stop
"""

# Warp captures ``enable_backward`` when a module is created, which happens at import
# time, so it has to be set before importing anything that defines Warp kernels.
# Isaac Lab does not use Warp autodiff; skipping adjoint codegen roughly halves the
# time spent building kernels on a cold kernel cache.
import warp as wp

wp.config.enable_backward = False

import sys  # noqa: E402

import gymnasium as gym  # noqa: E402
from isaaclab_experimental import mdp2  # noqa: E402
from isaaclab_tasks_experimental.mdp2.reach.config.franka.franka_reach_env_cfg import (  # noqa: E402
    TASK,
    FrankaReachEnvCfg,
)
from isaaclab_tasks_experimental.mdp2.reach.reach_env_cfg import robot  # noqa: E402
from isaaclab_teleop import agent_action  # noqa: E402

from isaaclab.utils import configclass, replace  # noqa: E402

from isaaclab_rl.entrypoints import run_zero_agent_cli  # noqa: E402

TASK_ID = "Isaac-Reach-Franka-Agent-MDP2"


@configclass
class FrankaReachAgentEnvCfg(FrankaReachEnvCfg):
    """Franka Reach, its arm action given by an agent, which reads the joints and the commanded hand pose."""

    task: mdp2.TaskCfg = replace(
        TASK,
        actions={
            **TASK.actions,
            "agent": agent_action(
                {"arm": mdp2.actions.arm_action},
                7,
                inputs={
                    "joint_pos": robot.joint_pos,
                    "default_joint_pos": robot.default_joint_pos,
                    "target_pose": mdp2.commands.ee_pose,
                    "position_error": mdp2.quantities.position_error,
                },
                action_description="Targets of the seven arm joints [rad], as 2 * (target - default_joint_pos).",
            ),
        },
    )


def main(argv: list[str] | None = None) -> int:
    """Register the task and step it with the zero-action agent, whose arm action the agent replaces."""
    gym.register(
        id=TASK_ID,
        entry_point="isaaclab_experimental.envs:MDP2RLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}:FrankaReachAgentEnvCfg"},
    )
    return run_zero_agent_cli(["--task", TASK_ID, "--num_envs", "1", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())
