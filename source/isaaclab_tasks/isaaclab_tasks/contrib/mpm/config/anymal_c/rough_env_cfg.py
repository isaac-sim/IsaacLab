# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import TrackingCameraCfg, VisualizerCfg

from .env_cfg.action_cfg import ActionsCfg
from .env_cfg.commands_cfg import CommandsCfg
from .env_cfg.curriculum_cfg import CurriculumCfg
from .env_cfg.event_cfg import EventsCfg
from .env_cfg.observation_cfg import ObservationsCfg
from .env_cfg.physics_cfg import (
    ACTIVE_CELLS_PER_ENV,
    LOWER_NODES_PER_ENV,
    SNOW_ENTRY,
    UPPER_NODES_PER_ENV,
    AnymalCMPMPhysicsCfg,
)
from .env_cfg.reward_cfg import RewardsCfg
from .env_cfg.scene_cfg import SURFACE_CELLS_PER_ENV, AnymalCMPMSceneCfg
from .env_cfg.termination_cfg import TerminationsCfg


@configclass
class AnymalCMPMRoughEnvCfg(ManagerBasedRLEnvCfg):
    """Velocity tracking of an ANYmal C on rough terrain covered with snow.

    The snow is a Newton MPM particle pool that follows the robot, with a tile cache by default; select
    ``presets=no_cache`` for the pool without it. Observations, actions and the robot's solver settings are those
    of ``IsaacContrib-Velocity-Rough-AnymalC``, so a policy of that task runs here unchanged.
    """

    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=0.005,
        render_interval=4,
        physics=AnymalCMPMPhysicsCfg(),
        visualizer_cfgs=VisualizerCfg(
            cameras=[
                TrackingCameraCfg(
                    eye=(1.8, -3.0, 1.1),
                    lookat=(0.15, 0.0, 0.0),
                    focal_length=26.0,
                    track_path="robot",
                    follow_heading=True,
                    heading_smoothing_time_constant=0.2,
                )
            ]
        ),
    )
    decimation: int = 4
    episode_length_s: float = 20.0
    scene: AnymalCMPMSceneCfg = AnymalCMPMSceneCfg(num_envs=16, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.sim.physics_material = self.scene.terrain.physics_material
        # the terrain generator sorts its tiles by difficulty only when the curriculum moves the robots over them
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.curriculum = self.curriculum.terrain_levels is not None

    def validate_config(self) -> None:
        """Reserve the grid cells of the snow and of its drawn surface for the final number of environments."""
        snow = next(entry for entry in self.sim.physics.solver_cfg.entries if entry.name == SNOW_ENTRY)
        snow.solver_cfg.max_active_cell_count = ACTIVE_CELLS_PER_ENV * self.scene.num_envs
        snow.solver_cfg.max_lower_node_count = LOWER_NODES_PER_ENV * self.scene.num_envs
        snow.solver_cfg.max_upper_node_count = UPPER_NODES_PER_ENV * self.scene.num_envs
        surface = self.scene.snow.spawn.visual_surface
        if surface is not None:
            surface.max_grid_cells = SURFACE_CELLS_PER_ENV * self.scene.num_envs

    def play_mode(self):
        """Play on a smaller terrain, with the robots spread over it, without the random pushes."""
        super().play_mode()
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False
        self.events.push_robot = None
