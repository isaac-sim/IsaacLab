# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Franka reach environment."""

import math
import warnings
from typing import TYPE_CHECKING

import torch
from isaaclab_neural.physics import NeRDSolverCfg
from isaaclab_newton.controllers.ik.newton_ik_objectives_cfg import (
    NewtonIKJointLimitObjectiveCfg,
    NewtonIKPoseObjectiveCfg,
)
from isaaclab_newton.controllers.ik.newton_ik_solver_cfg import NewtonIKSolverCfg
from isaaclab_newton.envs.mdp.actions.newton_ik_actions_cfg import NewtonInverseKinematicsActionCfg
from isaaclab_newton.physics import NewtonCfg
from isaaclab_newton.sim.schemas import MujocoRigidBodyCfg
from isaaclab_ov.sim.schemas import PhysxRigidBodyCfg

import isaaclab.envs.mdp as mdp
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.devices import DevicesCfg
from isaaclab.devices.gamepad import Se3GamepadCfg
from isaaclab.devices.keyboard import Se3KeyboardCfg
from isaaclab.devices.spacemouse import Se3SpaceMouseCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.managers import ObservationTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils import math as math_utils

from isaaclab_tasks.utils import PresetCfg, preset, variant_presets

##
# Pre-defined configs
##
from isaaclab_assets import (  # isort: skip
    FRANKA_MINIMAL_CFG,
    FRANKA_PANDA_ARM_DRIVE_STIFFNESS,
    FRANKA_PANDA_CFG,
    FRANKA_PANDA_SOLVER_VARIANTS,
)

from ...reach_env_cfg import REACH_SIM_CFG, ReachEnvCfg, RewardsCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

##
# Environment configuration
##


FRANKA_REACH_ROBOT_CFG = replace(FRANKA_PANDA_CFG, prim_path="{ENV_REGEX_NS}/Robot")
"""Robot configuration shared by the scene and articulation-specific physics declarations."""


@configclass
class FrankaArmActionCfg(PresetCfg):
    """Arm-controller presets for Franka Reach."""

    joint_pos: mdp.JointPositionActionCfg = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=["panda_joint.*"], scale=0.5, use_default_offset=True
    )
    diffik: DifferentialInverseKinematicsActionCfg = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        body_name="panda_hand",
        controller=DifferentialIKControllerCfg(
            command_type="pose",
            use_relative_mode=True,
            ik_method="dls",
            ik_params={"lambda_val": 0.01},
        ),
        scale=(0.05, 0.05, 0.05, 0.5, 0.5, 0.5),
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=[0.0, 0.0, 0.107]),
    )
    diffik_abs: DifferentialInverseKinematicsActionCfg = replace(
        diffik,
        controller=replace(diffik.controller, use_relative_mode=False, ik_params={"lambda_val": 0.45}),
        body_offset=None,
        # Normalize position actions around the center and half-spans of the commanded workspace.
        scale=(0.15, 0.2, 0.175, 1.0, 1.0, 1.0, 1.0),
        offset=(0.5, 0.0, 0.325, 0.0, 0.0, 0.0, 0.0),
    )
    newton_ik: NewtonInverseKinematicsActionCfg = NewtonInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=["panda_joint.*"],
        controller=NewtonIKSolverCfg(optimizer="lm", jacobian_mode="analytic", iterations=4),
        objectives=[
            NewtonIKPoseObjectiveCfg(
                body_name="panda_hand",
                body_offset_pos=(0.0, 0.0, 0.107),
                command_type="pose",
                use_relative_mode=True,
                scale=(0.05, 0.05, 0.05, 0.25, 0.25, 0.25),
                rotation_weight=2.0,
            ),
            NewtonIKJointLimitObjectiveCfg(weight=0.1),
        ],
    )
    default: mdp.JointPositionActionCfg = joint_pos


@configclass
class FrankaReachRewardsCfg(RewardsCfg):
    """Legacy continuous Franka pose-tracking rewards.

    .. deprecated::
        Use :class:`~isaaclab_tasks.core.reach.reach_env_cfg.RewardsCfg` for shared Reach
        rewards. Add ``end_effector_position_tracking_fine_grained`` explicitly if needed.
    """

    end_effector_position_tracking_fine_grained = RewardTermCfg(
        func=mdp.position_command_error_tanh,
        weight=0.1,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="panda_hand"), "std": 0.1, "command_name": "ee_pose"},
    )
    success: RewardTermCfg | None = None

    def __post_init__(self):
        warnings.warn(
            "FrankaReachRewardsCfg is deprecated. Use the shared Reach RewardsCfg and add"
            " end_effector_position_tracking_fine_grained explicitly if needed.",
            FutureWarning,
            stacklevel=2,
        )


@configclass
class FrankaReachEnvCfg(ReachEnvCfg):
    """Franka Reach configuration with selectable arm and physics presets.

    The ``hold`` preset keeps one goal throughout the episode and rewards pose success
    without resetting on arrival. It adds six pose-error observations for 38-input
    joint-position policies, trained in the separate ``reach_franka_hold`` experiment.
    Train and play with the same preset and physics backend; default 32-input Reach
    checkpoints cannot be loaded with ``hold``. Holding requires the Torch frontend;
    train a policy or supply a local holding checkpoint until pretrained policies are published.

    Newton holding uses softer arm stiffness; PhysX holding retains authored stiffness
    and increases command-change penalties. These profiles modify only the task config.
    """

    sim: SimulationCfg = replace(
        REACH_SIM_CFG,
        physics=replace(
            REACH_SIM_CFG.physics,
            newton_nerd=replace(
                REACH_SIM_CFG.physics.newton_nerd,
                solver_cfg=NeRDSolverCfg(
                    checkpoint="logs/neural/reach_franka/flashnerd.pt", articulation=FRANKA_REACH_ROBOT_CFG.prim_path
                ),
            ),
        ),
    )

    def validate_config(self) -> None:
        """Validate the selected controller and physics backend."""
        if self.observations.policy.ee_target_error is not None and not isinstance(
            self.actions.arm_action, mdp.JointPositionActionCfg
        ):
            raise ValueError("The 'hold' preset requires the Franka joint-position action.")
        if isinstance(self.actions.arm_action, NewtonInverseKinematicsActionCfg) and not isinstance(
            self.sim.physics, NewtonCfg
        ):
            raise ValueError("The 'newton_ik' action preset requires a Newton physics preset.")
        if isinstance(self.sim.physics, NewtonCfg) and isinstance(self.sim.physics.solver_cfg, NeRDSolverCfg):
            if not isinstance(self.actions.arm_action, mdp.JointPositionActionCfg):
                raise ValueError("The 'newton_nerd' physics preset requires the Franka joint-position action.")
            if self.observations.policy.ee_target_error is not None:
                raise ValueError("The 'newton_nerd' physics preset does not support the 'hold' preset.")

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = replace(FRANKA_REACH_ROBOT_CFG)
        # Joint inertia varies substantially along the arm; damp each drive accordingly.
        self.scene.robot.actuators["panda_arm"].damping = {
            "panda_joint1": 40.0,
            "panda_joint2": 60.0,
            "panda_joint3": 35.0,
            "panda_joint4": 60.0,
            "panda_joint[5-6]": 15.0,
            "panda_joint7": 12.0,
        }
        self.scene.robot.spawn.variants.update(
            variant_presets(
                FRANKA_PANDA_SOLVER_VARIANTS,
                default="mujoco",
                ovphysx="physx",
                newton_steel="physx_newton",
            )
        )
        # Steel reads the joint drives, which the Newton payload stiffens for standalone use; keep the shared gains.
        self.scene.robot.actuators["panda_arm"].stiffness = preset(
            default=None, newton_steel=dict(FRANKA_PANDA_ARM_DRIVE_STIFFNESS)
        )
        steel_solver = self.sim.physics.newton_steel.solver_cfg
        steel_solver.iterations = 4
        steel_solver.update_mass_matrix_interval = 4
        steel_solver.articulation_constraint_max = 16
        steel_solver.enable_joint_velocity_limits = False
        self.scene.robot.spawn.variants["Colliders"] = preset(
            default=FRANKA_PANDA_CFG.spawn.variants["Colliders"],
            minimal=FRANKA_MINIMAL_CFG.spawn.variants["Colliders"],
        )
        # IK targets need backend-native gravity control to hold steady between commands.
        self.scene.robot.spawn.rigid_props = [
            PhysxRigidBodyCfg(
                disable_gravity=preset(default=False, diffik=True, diffik_abs=True, newton_ik=True),
                max_depenetration_velocity=5.0,
            ),
            MujocoRigidBodyCfg(gravcomp=preset(default=None, diffik=1.0, diffik_abs=1.0, newton_ik=1.0)),
        ]
        # Bound arm offsets away from joint limits and initialize both mimic fingers together.
        self.events.reset_robot_joints = replace(
            self.events.reset_robot_joints,
            func=mdp.reset_joints_by_offset,
            params={
                "position_range": (-0.1, 0.1),
                "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names="panda_joint.*"),
            },
        )
        self.events.reset_robot_fingers = replace(
            self.events.reset_robot_joints,
            params={
                "position_range": (0.0, 0.0),
                "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names="panda_finger_joint.*"),
            },
        )
        # override rewards
        self.rewards.end_effector_position_tracking.params["asset_cfg"].body_names = ["panda_hand"]
        self.rewards.end_effector_orientation_tracking.params["asset_cfg"].body_names = ["panda_hand"]
        self.rewards.joint_vel.params["asset_cfg"].joint_names = ["panda_joint.*"]
        self.rewards.action_magnitude.weight = preset(
            default=self.rewards.action_magnitude.weight,
            diffik_abs=0.0,
        )

        # override actions
        self.actions.arm_action = FrankaArmActionCfg()

        # Native SE(3) devices match the 6D relative differential and Newton IK actions. Sensitivities
        # offset each action's scale so full device input commands 0.025 m and 0.025 rad per step.
        def relative_ik_teleop_devices(rot_sensitivity: float) -> DevicesCfg:
            device_cfgs = {"keyboard": Se3KeyboardCfg, "gamepad": Se3GamepadCfg, "spacemouse": Se3SpaceMouseCfg}
            return DevicesCfg(
                devices={
                    name: device_cfg(
                        gripper_term=False,
                        pos_sensitivity=0.5,
                        rot_sensitivity=rot_sensitivity,
                        sim_device=self.sim.device,
                    )
                    for name, device_cfg in device_cfgs.items()
                }
            )

        self.teleop_devices = preset(
            default=DevicesCfg(),
            diffik=relative_ik_teleop_devices(rot_sensitivity=0.05),
            newton_ik=relative_ik_teleop_devices(rot_sensitivity=0.1),
        )
        # override command generator body
        # end-effector is along z-direction
        self.commands.ee_pose.body_name = "panda_hand"
        self.commands.ee_pose.ranges.pitch = (math.pi, math.pi)

        # Train continued pose tracking with a fixed episode goal and explicit pose feedback.
        self.observations.policy.ee_target_error = preset(
            default=None,
            hold=ObservationTermCfg(func=_pose_command_error, params={"command_name": "ee_pose"}),
        )
        # A finite interval beyond the episode prevents resampling; torch.uniform_ rejects infinity.
        self.commands.ee_pose.resampling_time_range = preset(
            default=self.commands.ee_pose.resampling_time_range, hold=(1.0e9, 1.0e9)
        )
        self.terminations.success = preset(default=self.terminations.success, hold=None)
        self.rewards.success = preset(
            default=self.rewards.success,
            hold=RewardTermCfg(func=mdp.pose_command_success, weight=10.0, params={"command_name": "ee_pose"}),
        )
        # Keep each backend's stiffness and command-change costs together for every backend alias.
        newton_hold_profile = {
            "stiffness": {"panda_joint[1-2]": 100.0, "panda_joint[3-4]": 75.0, "panda_joint[5-7]": 30.0},
            "action_rate": self.rewards.action_rate.weight,
            "curriculum_action_rate": self.curriculum.action_rate.params["weight"],
        }
        physx_hold_profile = {"stiffness": None, "action_rate": -0.01, "curriculum_action_rate": -0.5}
        hold_profiles = {
            "default": newton_hold_profile,
            "physx": physx_hold_profile,
            "ovphysx": physx_hold_profile,
        }
        self.scene.robot.actuators["panda_arm"].stiffness = preset(
            default=None,
            hold=preset(**{backend: profile["stiffness"] for backend, profile in hold_profiles.items()}),
        )
        self.rewards.action_rate.weight = preset(
            default=self.rewards.action_rate.weight,
            hold=preset(**{backend: profile["action_rate"] for backend, profile in hold_profiles.items()}),
        )
        self.curriculum.action_rate.params["weight"] = preset(
            default=self.curriculum.action_rate.params["weight"],
            hold=preset(**{backend: profile["curriculum_action_rate"] for backend, profile in hold_profiles.items()}),
        )


def _pose_command_error(env: "ManagerBasedRLEnv", command_name: str) -> torch.Tensor:
    """Return target-minus-current pose errors in the robot root frame.

    Returns:
        Tensor of shape (num_envs, 6), with position errors in meters followed by
        axis-angle rotation errors in radians.
    """
    command = env.command_manager.get_term(command_name)
    data = command.robot.data
    position_b, orientation_b = math_utils.subtract_frame_transforms(
        data.root_pos_w.torch,
        data.root_quat_w.torch,
        data.body_pos_w.torch[:, command.body_idx],
        data.body_quat_w.torch[:, command.body_idx],
    )
    position_error, rotation_error = math_utils.compute_pose_error(
        position_b,
        orientation_b,
        command.command[:, :3],
        command.command[:, 3:],
        rot_error_type="axis_angle",
    )
    return torch.cat((position_error, rotation_error), dim=-1)
