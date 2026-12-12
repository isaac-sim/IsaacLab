# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import TrackingCameraCfg, VisualizerCfg

from isaaclab_tasks.utils import preset

from .env_cfg import (
    ActionsCfg,
    AnymalCMPMPhysicsCfg,
    AnymalCMPMSceneCfg,
    CommandsCfg,
    EventsCfg,
    ObservationsCfg,
    RewardsCfg,
    TerminationsCfg,
)
from .env_cfg.physics_cfg import ACTIVE_CELLS_PER_ENV, SNOW_ENTRY
from .env_cfg.scene_cfg import SURFACE_CELLS_PER_ENV, TEST_BED_SIZE


@configclass
class AnymalCMPMEnvCfg(ManagerBasedRLEnvCfg):
    """Velocity tracking of an ANYmal C on flat ground covered with snow.

    The snow is a Newton MPM particle pool that follows the robot, with a tile cache by default; select
    ``presets=no_cache`` for the pool without it. Observations, actions and the robot's solver settings are those
    of ``IsaacContrib-Velocity-Flat-AnymalC``, so a policy of that task runs here unchanged.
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
    scene: AnymalCMPMSceneCfg = AnymalCMPMSceneCfg(
        num_envs=16, env_spacing=preset(default=4.0, testbed=TEST_BED_SIZE[0] + 1.0)
    )
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()

    def __post_init__(self):
        self.sim.physics_material = self.scene.terrain.physics_material

    def validate_config(self) -> None:
        """Reserve the grid cells of the snow and of its drawn surface for the final number of environments."""
        snow = next(entry for entry in self.sim.physics.solver_cfg.entries if entry.name == SNOW_ENTRY)
        snow.solver_cfg.max_active_cell_count = ACTIVE_CELLS_PER_ENV * self.scene.num_envs
        self.scene.snow.spawn.visual_surface.max_grid_cells = SURFACE_CELLS_PER_ENV * self.scene.num_envs

    def play_mode(self):
        """Play without the random pushes."""
        super().play_mode()
        self.events.push_robot = None
