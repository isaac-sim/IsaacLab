# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Move the hand of the MDP2 Franka Reach task with a headset's right controller.

The task is ``Isaac-Reach-Franka-MDP2`` with one more action, through which the operator gives its arm action, and
without its time limit. A headset presents the task: the operator connects with the CloudXR web client, starts
from the headset, and the robot's hand follows the right controller. The zero-action agent steps the task:

.. code-block:: bash

    uv run --extra ovxr python scripts/environments/teleoperation/teleop_franka_reach_xr_mdp2.py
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
from isaaclab_teleop import CLOUDXR_JS_ENV, IsaacTeleopCfg, OvLibrariesXrCfg, XrCfg, teleop_action  # noqa: E402

from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.utils import configclass, replace  # noqa: E402
from isaaclab.utils import math as math_utils  # noqa: E402

from isaaclab_rl.entrypoints import run_zero_agent_cli  # noqa: E402

TASK_ID = "Isaac-Reach-Franka-XR-MDP2"
DAMPING = 0.05  # Of the least-squares step, which keeps the joints slow near a singular pose
UNTRACKED = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
"""What the pipeline gives until the controller is tracked, at its start and after every reset: no pose, which
is not the pose of a tracked controller, whose orientation the pipeline turns by a quarter."""


def controller_pose_pipeline():
    """Return the Isaac Capture pipeline that gives the pose of the right controller in the world, as the pose
    that the robot's hand is to take: position [m], then orientation quaternion (x, y, z, w)."""
    from isaacteleop.retargeters import Se3AbsRetargeter, Se3RetargeterConfig
    from isaacteleop.retargeting_engine.deviceio_source_nodes import ControllersSource
    from isaacteleop.retargeting_engine.interface import OutputCombiner, ValueInput
    from isaacteleop.retargeting_engine.tensor_types import TransformMatrix

    controllers = ControllersSource(name="controllers")
    # The device gives the transform from the headset's anchor to the world, so that the pose is one of the world.
    world_T_anchor = ValueInput("world_T_anchor", TransformMatrix())
    in_world = controllers.transformed(world_T_anchor.output(ValueInput.VALUE))
    pose = Se3AbsRetargeter(
        Se3RetargeterConfig(
            input_device=ControllersSource.RIGHT,
            zero_out_xy_rotation=False,
            use_wrist_rotation=False,
            use_wrist_position=False,
            target_offset_roll=90.0,
        ),
        name="ee_pose",
    ).connect({ControllersSource.RIGHT: in_world.output(ControllersSource.RIGHT)})
    return OutputCombiner({"action": pose.output("ee_pose")})


def arm_action(
    pose: torch.Tensor, robot: Articulation, joint_ids: torch.Tensor, body_ids: torch.Tensor
) -> torch.Tensor | None:
    """Return the task's arm action that moves the hand towards the pose of the controller, or None, which makes
    the step wait, while the controller has not been tracked since the start or the last reset.

    The task's action is a joint position, so the difference between the pose [m, xyzw] and the hand's, in the world
    frame, becomes a change of the joint positions by one damped least-squares step, within the joints' limits.
    """
    if pose.tolist() == list(UNTRACKED):
        return None  # Not a pose to reach for: it is the origin of the world, far from where the hand is
    hand = robot.data.body_link_pose_w.torch[:, body_ids[0]]
    target = pose.expand(len(hand), 7)
    error = torch.cat(math_utils.compute_pose_error(hand[:, :3], hand[:, 3:7], target[:, :3], target[:, 3:7]), dim=-1)
    # The Jacobian has no row for the fixed base.
    jacobian = robot.data.body_link_jacobian_w.torch[:, body_ids[0] - 1][:, :, joint_ids]
    gram = jacobian @ jacobian.mT + DAMPING**2 * torch.eye(6, device=pose.device)
    step = (jacobian.mT @ torch.linalg.solve(gram, error.unsqueeze(-1))).squeeze(-1)
    limits = robot.data.joint_pos_limits.torch[:, joint_ids]
    target = torch.clamp(robot.data.joint_pos.torch[:, joint_ids] + step, limits[..., 0], limits[..., 1])
    return (target - robot.data.default_joint_pos.torch[:, joint_ids]) / TASK.actions["arm_action"].scale


@configclass
class FrankaReachXrEnvCfg(FrankaReachEnvCfg):
    """Franka Reach, its arm action given by the right controller of a headset that presents the task."""

    task: mdp2.TaskCfg = replace(
        TASK,
        actions={
            **TASK.actions,
            "teleop": teleop_action(
                # The operator stands behind the robot, on the floor that the table stands on.
                IsaacTeleopCfg(
                    pipeline_builder=controller_pose_pipeline,
                    xr_cfg=XrCfg(anchor_pos=(-0.1, -0.5, -1.05), anchor_rot=(0.0, 0.0, -0.5, 0.866)),
                ),
                {"arm": mdp2.actions.arm_action},
                inputs={
                    "robot": robot,
                    "joint_ids": robot.joints("panda_joint.*"),
                    "body_ids": robot.bodies("panda_hand"),
                },
                retarget=arm_action,
                xr=OvLibrariesXrCfg(cloudxr_env_file=CLOUDXR_JS_ENV),
            ),
        },
        terminations={**TASK.terminations, "time_out": None},  # The operator takes the time that the reach needs
    )


def main(argv: list[str] | None = None) -> int:
    """Register the task with the environment that prepares the headset session, and step it with the zero-action
    agent, whose arm action the operator replaces."""
    gym.register(
        id=TASK_ID,
        entry_point="isaaclab_teleop:MDP2XrEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}:FrankaReachXrEnvCfg"},
    )
    return run_zero_agent_cli(["--task", TASK_ID, "--num_envs", "1", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())
