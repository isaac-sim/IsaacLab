# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

# Adapted from HybridRobotics/whole_body_tracking (MIT).
# See docs/licenses/dependencies/motion-tracking-license.txt.

"""BeyondMimic whole-body motion tracking on the Unitree G1."""

import numpy as np
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import DomeLightCfg, PhysxRigidBodyMaterialCfg, SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import ISAACLAB_NUCLEUS_DIR, retrieve_file_path

from isaaclab_tasks.utils import PresetCfg

from isaaclab_assets import G1_CFG

from . import mdp as tracking

G1_ACTION_SCALE = {
    name: 0.25 * actuator.joint_effort_limit / actuator.stiffness
    for actuator in G1_CFG.actuators.values()
    for name in actuator.joint_names_expr
}
ANCHOR_BODY = "torso_link"
TRACKED_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "torso_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
COLLIDING_BODIES = "(pelvis|torso_link|.*_knee_link|.*_ankle_roll_link|.*_wrist_yaw_link)"
EE_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link")

robot = mdp2.Entity("robot")
self_collision = mdp2.Entity("self_collision")
scene = mdp2.Entity("scene")
joints = robot.joints(".*")
bodies = robot.bodies(".*")
torso = robot.bodies("torso_link")
anchor = robot.bodies(ANCHOR_BODY)
tracked_bodies = robot.bodies(*TRACKED_BODIES)
clip = tracking.clip_fields

ROOT_STATE = {"root_link_pose_w": robot.root_link_pose_w, "root_com_vel_w": robot.root_com_vel_w}
FRAME_PROGRESS = {"start": clip["start"], "steps": mdp2.term_state("quantities.episode_steps", "steps")}
TRACKED = {"motion_frame": mdp2.quantities.motion_frame, "body_link_pose_w": robot.body_link_pose_w}
OBSERVED = {"motion_frame": mdp2.quantities.next_motion_frame, "body_link_pose_w": robot.body_link_pose_w}
ANCHOR_POS = {"env_origins": scene.env_origins, "clip_body_pos": clip["clip_body_pos"], "anchor_ids": anchor}
ANCHOR_ORI = {"clip_body_quat": clip["clip_body_quat"], "anchor_ids": anchor}
ROBOT_BODIES = {"body_link_pose_w": robot.body_link_pose_w, "anchor_ids": anchor, "body_ids": tracked_bodies}
SELF_CONTACTS = {
    "force_matrix_w_history": self_collision.force_matrix_w_history,
    "body_ids": self_collision.bodies(".*"),
}
REFERENCE_JOINTS = {
    "motion_frame": mdp2.quantities.next_motion_frame,
    "clip_joint_pos": clip["clip_joint_pos"],
    "clip_joint_vel": clip["clip_joint_vel"],
    "joint_ids": joints,
}


@configclass
class G1SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        # Stay below every robot sample while respecting MuJoCo's positive friction floor.
        physics_material=PhysxRigidBodyMaterialCfg(static_friction=1.0e-4, dynamic_friction=1.0e-4),
    )
    robot: ArticulationCfg = replace(G1_CFG, prim_path="{ENV_REGEX_NS}/Robot")
    # The other bodies have no colliders, so they never report a contact.
    self_collision = ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{COLLIDING_BODIES}",
        filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/Robot/{COLLIDING_BODIES}"],
        history_length=4,
    )
    light = AssetBaseCfg(prim_path="/World/light", spawn=DomeLightCfg(intensity=1000.0))


@configclass
class BeyondMimicPhysicsCfg(PresetCfg):
    newton_mjwarp: NewtonCfg = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=256, nconmax=64, cone="pyramidal", integrator="implicitfast", use_mujoco_contacts=True
        ),
        num_substeps=1,
    )
    default: NewtonCfg = newton_mjwarp


@configclass
class ActionsCfg:
    joint_pos = mdp2.Action(
        tracking.joint_position,
        inputs={"default_joint_pos": robot.default_joint_pos, "joint_ids": joints},
        outputs={"joint_pos_target": robot.joint_pos_target},
        params={"scale": G1_ACTION_SCALE},
    )


@configclass
class QuantitiesCfg:
    episode_steps = mdp2.Quantity(tracking.episode_steps)
    motion_frame = mdp2.Quantity(tracking.motion_frame, inputs=FRAME_PROGRESS, params={"ahead": 0})
    next_motion_frame = mdp2.Quantity(tracking.motion_frame, inputs=FRAME_PROGRESS, params={"ahead": 1})


@configclass
class PolicyCfg:
    command = mdp2.Observation(tracking.motion_command, inputs=REFERENCE_JOINTS)
    motion_anchor_ori_b = mdp2.Observation(
        tracking.motion_anchor_ori_b, inputs={**OBSERVED, **ANCHOR_ORI}, noise=mdp2.UniformNoise(-0.05, 0.05)
    )
    base_ang_vel = mdp2.Observation(mdp.base_ang_vel, inputs=ROOT_STATE, noise=mdp2.UniformNoise(-0.2, 0.2))
    joint_pos = mdp.joint_pos_rel(joints, noise=mdp2.UniformNoise(-0.01, 0.01))
    joint_vel = mdp.joint_vel_rel(joints, noise=mdp2.UniformNoise(-1.5, 1.5))
    actions = mdp2.Observation(mdp.last_action, inputs={"actions": mdp2.last_action})


@configclass
class CriticCfg:
    command = mdp2.Observation(tracking.motion_command, inputs=REFERENCE_JOINTS)
    motion_anchor_pos_b = mdp2.Observation(tracking.motion_anchor_pos_b, inputs={**OBSERVED, **ANCHOR_POS})
    motion_anchor_ori_b = mdp2.Observation(tracking.motion_anchor_ori_b, inputs={**OBSERVED, **ANCHOR_ORI})
    base_lin_vel = mdp2.Observation(mdp.base_lin_vel, inputs=ROOT_STATE)
    base_ang_vel = mdp2.Observation(mdp.base_ang_vel, inputs=ROOT_STATE)
    joint_pos = mdp.joint_pos_rel(joints)
    joint_vel = mdp.joint_vel_rel(joints)
    actions = mdp2.Observation(mdp.last_action, inputs={"actions": mdp2.last_action})
    body_pos = mdp2.Observation(tracking.robot_body_pos_b, inputs=ROBOT_BODIES)
    body_ori = mdp2.Observation(tracking.robot_body_ori_b, inputs=ROBOT_BODIES)


@configclass
class ObservationsCfg:
    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    motion_global_anchor_pos = mdp2.Reward(
        tracking.motion_global_anchor_position_error_exp,
        inputs={**TRACKED, **ANCHOR_POS},
        params={"std": 0.3},
        weight=0.5,
    )
    motion_global_anchor_ori = mdp2.Reward(
        tracking.motion_global_anchor_orientation_error_exp,
        inputs={**TRACKED, **ANCHOR_ORI},
        params={"std": 0.4},
        weight=0.5,
    )
    motion_body_pos = mdp2.Reward(
        tracking.motion_relative_body_position_error_exp,
        inputs={**TRACKED, **ANCHOR_POS, **ANCHOR_ORI, "body_ids": tracked_bodies},
        params={"std": 0.3},
    )
    motion_body_ori = mdp2.Reward(
        tracking.motion_relative_body_orientation_error_exp,
        inputs={**TRACKED, **ANCHOR_ORI, "body_ids": tracked_bodies},
        params={"std": 0.4},
    )
    motion_body_lin_vel = mdp2.Reward(
        tracking.motion_global_body_velocity_error_exp,
        inputs={
            "motion_frame": mdp2.quantities.motion_frame,
            "body_com_vel_w": robot.body_com_vel_w,
            "clip_body_vel": clip["clip_body_lin_vel"],
            "body_ids": tracked_bodies,
        },
        params={"angular": False, "std": 1.0},
    )
    motion_body_ang_vel = mdp2.Reward(
        tracking.motion_global_body_velocity_error_exp,
        inputs={
            "motion_frame": mdp2.quantities.motion_frame,
            "body_com_vel_w": robot.body_com_vel_w,
            "clip_body_vel": clip["clip_body_ang_vel"],
            "body_ids": tracked_bodies,
        },
        params={"angular": True, "std": 3.14},
    )
    action_rate_l2 = mdp2.Reward(mdp.action_rate_l2, inputs={"actions": mdp2.last_action}, weight=-0.01)
    joint_limit = mdp2.Reward(
        mdp.joint_pos_limits,
        inputs={
            "joint_pos": robot.joint_pos,
            "soft_joint_pos_limits": robot.soft_joint_pos_limits,
            "joint_ids": joints,
        },
        weight=-10.0,
    )
    self_collisions = mdp2.Reward(
        tracking.self_collision_cost, inputs=SELF_CONTACTS, params={"threshold": 10.0}, weight=-10.0
    )


@configclass
class TerminationsCfg:
    time_out = mdp2.TimeLimit(episode_length_s=10.0)
    motion_end = mdp2.Termination(
        tracking.motion_end, inputs={"motion_frame": mdp2.quantities.motion_frame}, time_out=True
    )
    anchor_pos = mdp2.Termination(
        tracking.bad_anchor_pos_z_only, inputs={**TRACKED, **ANCHOR_POS}, params={"threshold": 0.25}
    )
    anchor_ori = mdp2.Termination(
        tracking.bad_anchor_ori,
        inputs={**TRACKED, **ANCHOR_ORI, "gravity_w": scene.gravity_w},
        params={"threshold": 0.8},
    )
    ee_body_pos = mdp2.Termination(
        tracking.bad_motion_body_pos_z_only,
        inputs={
            **TRACKED,
            "env_origins": scene.env_origins,
            "clip_body_pos": clip["clip_body_pos"],
            "body_ids": robot.bodies(*EE_BODIES),
        },
        params={"threshold": 0.25},
    )


@configclass
class EventsCfg:
    physics_material = mdp2.Event(
        mdp.randomize_rigid_body_material,
        mode=mdp2.EventMode.STARTUP,
        inputs={"asset": robot, "body_ids": bodies},
        params={"friction_range": (0.4, 1.2), "restitution_range": (0.0, 0.0)},
    )
    base_mass = mdp2.Event(
        mdp.randomize_rigid_body_mass,
        mode=mdp2.EventMode.STARTUP,
        inputs={"asset": robot, "body_ids": torso},
        params={
            "mass_distribution_params": (0.8, 1.25),
            "operation": "scale",
            "distribution": "log_uniform",
            "recompute_inertia": True,
        },
    )
    push_robot = mdp2.Event(
        mdp.push_by_setting_velocity,
        outputs={"root_com_vel_w": robot.root_com_vel_w},
        mode=mdp2.EventMode.INTERVAL,
        interval_range_s=(10.0, 15.0),
        resample_interval_on_reset=False,
        params={"velocity_range": ((-0.5, 0.5), (-0.5, 0.5), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0), (0.0, 0.0))},
    )
    reset_to_motion = mdp2.Event(
        tracking.reset_to_motion,
        inputs={
            "env_origins": scene.env_origins,
            "soft_joint_pos_limits": robot.soft_joint_pos_limits,
            "terminated": mdp2.terminated,
            "episode_steps": mdp2.quantities.episode_steps,
        },
        outputs={"joint_pos": robot.joint_pos, "joint_vel": robot.joint_vel, **ROOT_STATE},
        params={
            "motion_file": f"{ISAACLAB_NUCLEUS_DIR}/Motions/G1/v1/g1_jump_and_turn.npz",
            "pose_range": {
                "x": (-0.05, 0.05),
                "y": (-0.05, 0.05),
                "z": (-0.01, 0.01),
                "roll": (-0.1, 0.1),
                "pitch": (-0.1, 0.1),
                "yaw": (-0.2, 0.2),
            },
            "velocity_range": {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.2, 0.2),
                "roll": (-0.52, 0.52),
                "pitch": (-0.52, 0.52),
                "yaw": (-0.78, 0.78),
            },
            "joint_position_range": (-0.1, 0.1),
            "adaptive_kernel_size": 1,
            "adaptive_lambda": 0.8,
            "adaptive_uniform_ratio": 0.1,
            "adaptive_alpha": 0.001,
            "sampling_mode": "adaptive",
        },
    )


@configclass
class BeyondMimicTaskCfg(mdp2.TaskCfg):
    actions: ActionsCfg = ActionsCfg()
    quantities: QuantitiesCfg = QuantitiesCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()

    def to_task_cfg(self) -> mdp2.TaskCfg:
        """Size the task for the clip that ``reset_to_motion`` tracks, which launch overrides can choose."""
        params = self.events.reset_to_motion.params
        with np.load(retrieve_file_path(params["motion_file"]), allow_pickle=False) as data:
            frames, num_bodies = data["body_pos_w"].shape[:2]
            seconds = frames / data["fps"].item()
        params.update(frames=frames, bodies=num_bodies, bins=int(seconds) + 1)
        for use in (self.quantities.motion_frame, self.quantities.next_motion_frame, self.terminations.motion_end):
            use.params["frames"] = frames
        return super().to_task_cfg()


@configclass
class G1BeyondMimicEnvCfg(MDP2RLEnvCfg):
    scene: G1SceneCfg = G1SceneCfg(num_envs=4096, env_spacing=2.5)
    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        render_interval=4,
        physics=BeyondMimicPhysicsCfg(),
        physics_material=G1SceneCfg().terrain.physics_material,
    )
    task: BeyondMimicTaskCfg = BeyondMimicTaskCfg()
    decimation: int = 4

    def play_mode(self) -> None:
        super().play_mode()
        self.task.events = replace(self.task.events, push_robot=None)
