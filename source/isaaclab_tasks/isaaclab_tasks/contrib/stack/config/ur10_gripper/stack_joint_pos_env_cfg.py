# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

from isaaclab_ov.sim.schemas import PhysxRigidBodyCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg, SurfaceGripperCfg
from isaaclab.envs.mdp.actions.actions_cfg import SurfaceGripperBinaryActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.utils import clone, configclass, replace

from isaaclab_tasks.contrib.stack import mdp
from isaaclab_tasks.contrib.stack.mdp import franka_stack_events
from isaaclab_tasks.contrib.stack.stack_env_cfg import PhysicsCfg, StackEnvCfg

from isaaclab_assets.robots.universal_robots import (  # isort: skip
    UR10_LONG_SUCTION_CFG,
    UR10_SHORT_SUCTION_CFG,
)

##
# Pre-defined configs
##
from isaaclab.markers.config import FRAME_MARKER_CFG  # isort: skip

SUCTION_TOOL_ROTATION = (0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5))
"""Rotation (x, y, z, w) that turns the suction pads' +Z axis onto the ``ee_link`` +X axis."""


def _cube_spawn_cfg(color: tuple[float, float, float], rigid_props: list[PhysxRigidBodyCfg]) -> sim_utils.CuboidCfg:
    """Return the spawn config of a 4.7 cm, 20 g stacking cube."""
    return sim_utils.CuboidCfg(
        size=(0.047, 0.047, 0.047),
        rigid_props=rigid_props,
        mass_props=sim_utils.MassPropertiesCfg(mass=0.02),
        collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=1.0),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
    )


@configclass
class EventCfgLongSuction:
    """Configuration for events."""

    # FIXME: Let's not do that and initialize the arm pose correctly in the environment constructor instead.
    init_franka_arm_pose = EventTerm(
        func=franka_stack_events.set_default_joint_pose,
        mode="reset",
        params={
            "default_pose": [0.0, -1.5707, 1.5707, -1.5707, -1.5707, 0.0],
        },
    )

    randomize_franka_joint_state = EventTerm(
        func=franka_stack_events.randomize_joint_by_gaussian_offset,
        mode="reset",
        params={
            "mean": 0.0,
            "std": 0.02,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    randomize_cube_positions = EventTerm(
        func=franka_stack_events.randomize_object_pose,
        mode="reset",
        params={
            "pose_range": {"x": (0.4, 0.6), "y": (-0.10, 0.10), "z": (0.0203, 0.0203), "yaw": (-1.0, 1.0, 0)},
            "min_separation": 0.1,
            "asset_cfgs": [SceneEntityCfg("cube_1"), SceneEntityCfg("cube_2"), SceneEntityCfg("cube_3")],
        },
    )


@configclass
class UR10CubeStackEnvCfg(StackEnvCfg):
    # Rigid body properties of each cube
    cube_properties = [
        PhysxRigidBodyCfg(
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            max_angular_velocity=1000.0,
            max_linear_velocity=1000.0,
            max_depenetration_velocity=5.0,
            disable_gravity=False,
        )
    ]
    # Listens to the required transforms
    marker_cfg = clone(FRAME_MARKER_CFG)
    marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
    marker_cfg.prim_path = "/Visuals/FrameTransformer"

    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # The surface gripper runs on Newton.
        self.sim.physics = replace(PhysicsCfg().newton_mjwarp, num_substeps=4)

        # Set events
        self.events = EventCfgLongSuction()

        # Set actions for the specific robot type (ur10)
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=[".*_joint"], scale=0.5, use_default_offset=True
        )
        # Set surface gripper action
        self.actions.gripper_action = SurfaceGripperBinaryActionCfg(
            asset_name="surface_gripper",
            open_command=-1.0,
            close_command=1.0,
        )

        # Set each stacking cube deterministically. The cubes are plain boxes rather than the block USDs, whose
        # bounding-cube colliders Newton fits as a rotated box, so a block rests tilted and cannot be stacked.
        self.scene.cube_1 = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Cube_1",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.4, 0.0, 0.0203], rot=[0, 0, 0, 1]),
            spawn=_cube_spawn_cfg((0.0, 0.0, 1.0), self.cube_properties),
        )
        self.scene.cube_2 = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Cube_2",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.55, 0.05, 0.0203], rot=[0, 0, 0, 1]),
            spawn=_cube_spawn_cfg((1.0, 0.0, 0.0), self.cube_properties),
        )
        self.scene.cube_3 = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Cube_3",
            init_state=RigidObjectCfg.InitialStateCfg(pos=[0.60, -0.1, 0.0203], rot=[0, 0, 0, 1]),
            spawn=_cube_spawn_cfg((0.0, 1.0, 0.0), self.cube_properties),
        )

        self.decimation = 5
        self.episode_length_s = 30.0
        # simulation settings
        self.sim.dt = 0.01  # 100Hz
        self.sim.render_interval = 5


@configclass
class UR10LongSuctionCubeStackEnvCfg(UR10CubeStackEnvCfg):
    """Configuration for the UR10 Long Suction Cube Stack Environment."""

    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Set events
        self.events = EventCfgLongSuction()

        # Set UR10 as robot
        self.scene.robot = replace(UR10_LONG_SUCTION_CFG, prim_path="{ENV_REGEX_NS}/Robot")

        # Set surface gripper: pads at the tip of the suction cup
        self.scene.surface_gripper = SurfaceGripperCfg(
            prim_path="{ENV_REGEX_NS}/Robot/ee_link",
            target_prim_path="{ENV_REGEX_NS}/Cube_.*",
            tool_offset=(0.22, 0.0, 0.0),
            tool_rotation=SUCTION_TOOL_ROTATION,
        )

        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base_link",
            debug_vis=True,
            visualizer_cfg=self.marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/ee_link",
                    name="end_effector",
                    offset=OffsetCfg(
                        pos=[0.22, 0.0, 0.0],
                    ),
                ),
            ],
        )


@configclass
class UR10ShortSuctionCubeStackEnvCfg(UR10CubeStackEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # Set UR10 as robot
        self.scene.robot = replace(UR10_SHORT_SUCTION_CFG, prim_path="{ENV_REGEX_NS}/Robot")

        # Set surface gripper: pads at the tip of the suction cup
        self.scene.surface_gripper = SurfaceGripperCfg(
            prim_path="{ENV_REGEX_NS}/Robot/ee_link",
            target_prim_path="{ENV_REGEX_NS}/Cube_.*",
            tool_offset=(0.1585, 0.0, 0.0),
            tool_rotation=SUCTION_TOOL_ROTATION,
        )

        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/base_link",
            debug_vis=True,
            visualizer_cfg=self.marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/ee_link",
                    name="end_effector",
                    offset=OffsetCfg(
                        pos=[0.1585, 0.0, 0.0],
                    ),
                ),
            ],
        )
