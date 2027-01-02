# Copyright (c) 2022-2027, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab_ov.physics import OvPhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import RigidBodyMaterialBaseCfg, SimulationCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from isaaclab_tasks.contrib.factory.factory_env_cfg import FACTORY_FRANKA_CFG

from .assembly_tasks_cfg import Insertion

OBS_DIM_CFG = {
    "joint_pos": 7,
    "fingertip_pos": 3,
    "fingertip_quat": 4,
    "fingertip_goal_pos": 3,
    "fingertip_goal_quat": 4,
    "delta_pos": 3,
}

STATE_DIM_CFG = {
    "joint_pos": 7,
    "joint_vel": 7,
    "fingertip_pos": 3,
    "fingertip_quat": 4,
    "ee_linvel": 3,
    "ee_angvel": 3,
    "fingertip_goal_pos": 3,
    "fingertip_goal_quat": 4,
    "held_pos": 3,
    "held_quat": 4,
    "delta_pos": 3,
}


@configclass
class ObsRandCfg:
    fixed_asset_pos = [0.001, 0.001, 0.001]


@configclass
class CtrlCfg:
    ema_factor = 0.2

    pos_action_bounds = [0.1, 0.1, 0.1]
    rot_action_bounds = [0.01, 0.01, 0.01]

    pos_action_threshold = [0.1, 0.1, 0.1]
    rot_action_threshold = [0.01, 0.01, 0.01]

    reset_joints = [0.0, 0.0, 0.0, -1.870, 0.0, 1.8675, 0.785398]
    reset_task_prop_gains = [1000, 1000, 1000, 50, 50, 50]
    # reset_rot_deriv_scale = 1.0
    # default_task_prop_gains = [1000, 1000, 1000, 50, 50, 50]
    # reset_task_prop_gains = [300, 300, 300, 20, 20, 20]
    reset_rot_deriv_scale = 10.0
    default_task_prop_gains = [100, 100, 100, 30, 30, 30]

    # Null space parameters.
    default_dof_pos_tensor = [0.0, 0.0, 0.0, -1.870, 0.0, 1.8675, 0.785398]
    kp_null = 10.0
    kd_null = 6.3246


@configclass
class AssemblySceneCfg(InteractiveSceneCfg):
    """AutoMate assembly assets constructed and cloned through one scene plan."""

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.4)),
    )
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd"),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.55, 0.0, 0.0), rot=(0.0, 0.0, 0.70711, 0.70711)),
    )
    robot = FACTORY_FRANKA_CFG.replace(
        spawn=FACTORY_FRANKA_CFG.spawn.replace(activate_contact_sensors=False),
    )
    fixed_asset: ArticulationCfg | None = None
    held_asset: RigidObjectCfg | None = None
    light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
    )


@configclass
class AssemblyEnvCfg(DirectRLEnvCfg):
    decimation = 8
    action_space = 6
    # num_*: will be overwritten to correspond to obs_order, state_order.
    observation_space = 24
    state_space = 44
    obs_order: list = [
        "joint_pos",
        "fingertip_pos",
        "fingertip_quat",
        "fingertip_goal_pos",
        "fingertip_goal_quat",
        "delta_pos",
    ]
    state_order: list = [
        "joint_pos",
        "joint_vel",
        "fingertip_pos",
        "fingertip_quat",
        "ee_linvel",
        "ee_angvel",
        "fingertip_goal_pos",
        "fingertip_goal_quat",
        "held_pos",
        "held_quat",
        "delta_pos",
    ]

    task_name: str = "insertion"
    tasks: dict = {"insertion": Insertion()}
    obs_rand: ObsRandCfg = ObsRandCfg()
    ctrl: CtrlCfg = CtrlCfg()

    # episode_length_s = 10.0  # Probably need to override.
    episode_length_s = 5.0
    sim: SimulationCfg = SimulationCfg(
        device="cuda:0",
        dt=1 / 120,
        gravity=(0.0, 0.0, -9.81),
        physics=OvPhysxCfg(
            solver_type=1,
            max_position_iteration_count=192,  # Important to avoid interpenetration.
            max_velocity_iteration_count=1,
            bounce_threshold_velocity=0.2,
            friction_offset_threshold=0.01,
            friction_correlation_distance=0.00625,
            gpu_max_rigid_contact_count=2**23,
            gpu_max_rigid_patch_count=2**23,
            gpu_collision_stack_size=2**27,
            gpu_max_num_partitions=1,  # Important for stable simulation.
        ),
        physics_material=RigidBodyMaterialBaseCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )

    scene: AssemblySceneCfg = AssemblySceneCfg(num_envs=128, env_spacing=2.0)
    # contact_sensor: ContactSensorCfg = ContactSensorCfg(
    #     prim_path="{ENV_REGEX_NS}/Robot/[^/]*", update_period=0.0, history_length=1, debug_vis=True
    # )
