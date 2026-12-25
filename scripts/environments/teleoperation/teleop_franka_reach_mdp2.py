# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Move the hand of the MDP2 Franka Reach task from the keyboard.

The task is ``Isaac-Reach-Franka-MDP2`` with one more action, through which the operator gives its arm action, and
without its time limit, so that an episode lasts until the operator resets it or the hand reaches the commanded
pose. The zero-action agent steps it; the keyboard needs a visualizer window:

.. code-block:: bash

    uv run --extra teleop python scripts/environments/teleoperation/teleop_franka_reach_mdp2.py --viz newton
"""

# Warp captures ``enable_backward`` when a module is created, which happens at import
# time, so it has to be set before importing anything that defines Warp kernels.
# Isaac Lab does not use Warp autodiff; skipping adjoint codegen roughly halves the
# time spent building kernels on a cold kernel cache.
import warp as wp

wp.config.enable_backward = False

import sys  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab_experimental import mdp2  # noqa: E402
from isaaclab_tasks_experimental.mdp2.reach.config.franka.franka_reach_env_cfg import (  # noqa: E402
    TASK,
    FrankaReachEnvCfg,
)
from isaaclab_tasks_experimental.mdp2.reach.reach_env_cfg import robot  # noqa: E402
from isaaclab_teleop import se3_keyboard_teleop_cfg, teleop_action  # noqa: E402

from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.utils import configclass, replace  # noqa: E402

from isaaclab_rl.entrypoints import run_zero_agent_cli  # noqa: E402

TASK_ID = "Isaac-Reach-Franka-Keyboard-MDP2"
DAMPING = 0.05  # Of the least-squares step, which keeps the joints slow near a singular pose


def arm_action(
    delta: torch.Tensor,
    robot: Articulation,
    joint_ids: torch.Tensor,
    body_ids: torch.Tensor,
    episode_length: torch.Tensor,
) -> torch.Tensor:
    """Return the task's arm action that moves the hand by the keyboard's pose change.

    The task's action is a joint position, so the change of the hand's pose [m, rad], in the world frame, becomes a
    change of the joint targets by damped least squares. The targets start from the measured joints in an episode's
    first step and from the last targets after it, so that the arm holds its pose while no key is held, and stay
    within the joints' limits, so that a key held against a limit does not have to be undone.
    """
    hand = body_ids[0] - 1  # The Jacobian has no row for the fixed base
    jacobian = robot.data.body_link_jacobian_w.torch[:, hand][:, :, joint_ids]
    gram = jacobian @ jacobian.mT + DAMPING**2 * torch.eye(6, device=delta.device)
    step = (jacobian.mT @ torch.linalg.solve(gram, delta.expand(len(gram), 6).unsqueeze(-1))).squeeze(-1)
    started = episode_length[:, None] == 0
    last = torch.where(
        started, robot.data.joint_pos.torch[:, joint_ids], robot.data.joint_pos_target.torch[:, joint_ids]
    )
    limits = robot.data.joint_pos_limits.torch[:, joint_ids]
    target = torch.clamp(last + step, limits[..., 0], limits[..., 1])
    return (target - robot.data.default_joint_pos.torch[:, joint_ids]) / TASK.actions["arm_action"].scale


@configclass
class FrankaReachKeyboardEnvCfg(FrankaReachEnvCfg):
    """Franka Reach, its arm action given from the keyboard: 5 mm and 0.02 rad per step while a key is held."""

    task: mdp2.TaskCfg = replace(
        TASK,
        actions={
            **TASK.actions,
            "teleop": teleop_action(
                se3_keyboard_teleop_cfg(pos_sensitivity=0.005, rot_sensitivity=0.02, gripper_term=False),
                {"arm": mdp2.actions.arm_action},
                inputs={
                    "robot": robot,
                    "joint_ids": robot.joints("panda_joint.*"),
                    "body_ids": robot.bodies("panda_hand"),
                    "episode_length": mdp2.episode_length,
                },
                retarget=arm_action,
            ),
        },
        terminations={**TASK.terminations, "time_out": None},  # The operator takes the time that the reach needs
    )


def main(argv: list[str] | None = None) -> int:
    """Register the task and step it with the zero-action agent, whose arm action the operator replaces."""
    gym.register(
        id=TASK_ID,
        entry_point="isaaclab_experimental.envs:MDP2RLEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}:FrankaReachKeyboardEnvCfg"},
    )
    return run_zero_agent_cli(["--task", TASK_ID, "--num_envs", "1", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())
