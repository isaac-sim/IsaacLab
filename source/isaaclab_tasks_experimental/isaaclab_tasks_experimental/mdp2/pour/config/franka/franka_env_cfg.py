# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Franka pours granular media from a grasped cup into a stationary receiver."""

import numpy as np
from isaaclab_experimental import mdp2
from isaaclab_experimental.envs import MDP2RLEnvCfg
from isaaclab_experimental.mdp2 import mdp

import isaaclab.sim as sim_utils
from isaaclab.envs.reset import BetaSamplingScoreCfg, ResetStateSamplerCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import TrackingCameraCfg, VisualizerCfg

from isaaclab_tasks.utils.presets import MultiBackendVisualizerCfg

from ... import mdp as pour
from ... import media, progress
from ... import reset as starts
from ...scene import (
    DEFAULT_FILL_LEVEL,
    MPM_ENTRY,
    TCP_OFFSET,
    PourPhysicsCfg,
    PourSceneCfg,
    fill_bounds,
)
from .policy_cfg import (
    EPISODE_LENGTH_S,
    HAND,
    ActionsCfg,
    PolicyCfg,
    fingers,
    robot,
    scene,
    source_cup,
    target_cup,
)
from .reset_cfg import STATE, PourStarts

particles = mdp2.Entity("media")
CUPS = {"source": source_cup.root_link_pose_w, "target": target_cup.root_link_pose_w}
WORKSPACE = {"lower": (-1.0, -1.0, -1.10), "upper": (1.5, 1.0, 1.5)}


@configclass
class CommandsCfg:
    target = mdp2.Command(pour.target_fraction, params={"fraction": 0.70})
    reset_info = mdp2.Command(starts.reset_info)


@configclass
class QuantitiesCfg:
    media = mdp2.Quantity(
        media.summary,
        inputs={
            **CUPS,
            "positions": particles.particle_pos_w,
            "velocities": particles.particle_vel_w,
            "source_velocity": source_cup.root_link_vel_w,
            "origins": scene.env_origins,
        },
        params={**WORKSPACE, "margin": 0.003, "table_height": 0.0},
    )
    unsafe = mdp2.Quantity(
        pour.rigid_failure,
        inputs={
            **HAND,
            **CUPS,
            "joint_pos": robot.joint_pos,
            "joint_vel": robot.joint_vel,
            "limits": robot.joint_pos_limits,
            "origins": scene.env_origins,
            "velocity": source_cup.root_link_vel_w,
        },
        params={
            **WORKSPACE,
            "tcp_offset": TCP_OFFSET,
            "clearance": 0.001,
            "joint_margin": 0.05,
            "max_joint_speed": 20.0,
            "max_speed": 10.0,
            "max_spin": 50.0,
        },
    )
    failure = mdp2.Quantity(
        pour.failure,
        inputs={"rigid": mdp2.quantities.unsafe, "summary": mdp2.quantities.media},
        params={"max_spill": 0.10},
    )
    success = mdp2.Quantity(
        pour.success,
        inputs={
            "summary": mdp2.quantities.media,
            "failure": mdp2.quantities.failure,
            "fraction": mdp2.commands.target,
        },
    )
    learning = mdp2.Quantity(
        progress.learning,
        inputs={
            **HAND,
            "cup_pose_w": source_cup.root_link_pose_w,
            "target_pose_w": target_cup.root_link_pose_w,
            "joint_pos": robot.joint_pos,
            "joint_pos_target": robot.joint_pos_target,
            "joint_ids": fingers,
            "env_origins": scene.env_origins,
            "success": mdp2.quantities.success,
            "failure": mdp2.quantities.failure,
            "episode_length": mdp2.episode_length,
            "reset_info": mdp2.commands.reset_info,
        },
        params={"tcp_offset": TCP_OFFSET, "contact_min_deflection": 0.001, "step_dt": mdp2.step_dt},
        record="Curriculum/local_progress",
    )


@configclass
class MediaCfg:
    cup_velocity = mdp2.Observation(
        media.cup_velocity,
        inputs={"velocity": source_cup.root_link_vel_w},
        params={"radius": 0.13, "speed": 0.5},
        clip=(-2.0, 2.0),
    )
    particles = mdp2.Observation(media.features, inputs={"summary": mdp2.quantities.media}, clip=(-2.0, 2.0))


@configclass
class PrivilegedCfg:
    success_dwell = mdp2.Observation(mdp.is_terminated, inputs={"terminated": mdp2.progress.done}, scale=0.2)
    lost_grasp_dwell = mdp2.Observation(
        mdp.value, inputs={"value": mdp2.term_state("quantities.learning", "lost_grasp_dwell")}
    )


@configclass
class ObservationsCfg:
    policy: PolicyCfg = PolicyCfg()
    media: MediaCfg = MediaCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class RewardsCfg:
    success = mdp2.Reward(
        pour.pulse, inputs={"value": mdp2.quantities.success}, params={"step_dt": mdp2.step_dt}, weight=5.0
    )
    action_magnitude = mdp2.Reward(mdp.action_l2, inputs={"actions": mdp2.last_action}, weight=-1.0e-4)
    action_rate = mdp2.Reward(mdp.action_rate_l2, inputs={"actions": mdp2.last_action}, weight=-1.0e-4)
    failure = mdp2.Reward(
        pour.pulse, inputs={"value": mdp2.quantities.failure}, params={"step_dt": mdp2.step_dt}, weight=-1.0
    )


@configclass
class TerminationsCfg:
    failure = mdp2.Termination(mdp.is_positive, inputs={"value": mdp2.quantities.failure})
    success = mdp2.Termination(mdp.is_true, inputs={"value": mdp2.progress.done})
    time_out = mdp2.TimeLimit(episode_length_s=EPISODE_LENGTH_S)


@configclass
class EventsCfg:
    reset = mdp2.Event(
        mdp.reset_to_states,
        inputs={
            "succeeded": mdp2.quantities.learning,
            "terminated": mdp2.terminated,
            "time_out": mdp2.time_out,
            "env_origins": scene.env_origins,
        },
        outputs=STATE,
        params={
            "source": PourStarts(),
            "shared": True,
            "sampler": ResetStateSamplerCfg(
                history_length=50,
                scores=[BetaSamplingScoreCfg(target=0.5, kappa=1.0)],
                uniform_weight=0.5,
            ),
        },
    )
    refill = mdp2.Event(
        starts.refill,
        inputs={"source_pose": source_cup.root_link_pose_w},
        outputs={"positions": particles.particle_pos_w, "velocities": particles.particle_vel_w},
        # Run forward kinematics before the progress term measures the initial grasp.
        commit=True,
    )


@configclass
class FrankaPourTaskCfg(mdp2.TaskCfg):
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    quantities: QuantitiesCfg = QuantitiesCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    done = mdp2.quantities.success


@configclass
class FrankaPourEnvCfg(MDP2RLEnvCfg):
    """PPO from validated starts with adaptive replay and a sparse transfer reward."""

    scene: PourSceneCfg = PourSceneCfg(num_envs=2, env_spacing=2.5)
    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        visualizer_cfgs=VisualizerCfg(
            eye=(1.4, 1.4, 0.9),
            lookat=(0.5, 0.0, 0.1),
            backend=MultiBackendVisualizerCfg(),
            cameras=[TrackingCameraCfg(eye=(1.4, 1.4, 0.9), lookat=(0.5, 0.0, 0.1))],
        )
    )
    grasp_contact_ke: float = 1.0e5
    grasp_contact_kd: float = 5.0e2
    grasp_contact_kf: float = 1.0e3
    collider_margin: float = 0.002

    source_fill_level: float = DEFAULT_FILL_LEVEL
    """Initial source-cup fill height as a fraction of the usable cavity height."""

    particle_max_velocity: float = 10.0
    mpm_cell_capacity_alignment: int = 256
    mpm_cell_cap_override: int | None = None
    task: FrankaPourTaskCfg = FrankaPourTaskCfg()
    decimation: int = 4

    def __post_init__(self) -> None:
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
        self.sim.use_newton_actuators = True
        self.sim.physics = PourPhysicsCfg()

    def play_mode(self) -> None:
        super().play_mode()
        self.scene.num_envs = 1
        self.task.events.reset.params["sampler"] = None
        source = self.task.events.reset.params["source"]
        if isinstance(source, PourStarts):
            source.table_only = True

    def configure_media(self) -> None:
        """Apply scene and particle overrides before Newton allocates the sparse grid."""
        cup = self.scene.source_cup.init_state
        media = self.scene.media
        media.init_state.pos, media.init_state.rot = cup.pos, cup.rot
        grid = media.spawn
        grid.lower, grid.upper = fill_bounds(self.source_fill_level)
        (solver,) = (entry.solver_cfg for entry in self.sim.physics.solver_cfg.entries if entry.name == MPM_ENTRY)
        capacity = self.mpm_cell_cap_override
        if capacity is None:
            if solver.grid_type != "sparse":
                return
            alignment = self.mpm_cell_capacity_alignment
            if alignment <= 0:
                raise ValueError("mpm_cell_capacity_alignment must be positive.")
            # One active cell per particle at most. The default 5 x 5 x 10 fill takes 256 cells per world.
            extent = np.asarray(grid.upper, dtype=np.float32) - np.asarray(grid.lower, dtype=np.float32)
            counts = np.maximum(np.ceil(grid.particles_per_cell * extent / grid.voxel_size), 1)
            if grid.particle_placement == "boundary":
                counts += 1
            per_world = (int(np.prod(counts)) + alignment - 1) // alignment * alignment
            capacity = per_world * self.scene.num_envs
        if capacity <= 0:
            raise ValueError("The MPM active-cell capacity must be positive.")
        solver.max_active_cell_count = capacity
