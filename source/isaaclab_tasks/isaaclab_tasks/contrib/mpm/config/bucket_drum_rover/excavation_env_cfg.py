# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.sim as sim_utils
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils import configclass
from isaaclab.visualizers import TrackingCameraCfg, VisualizerCfg

from .env_cfg.action_cfg import ActionsCfg
from .env_cfg.event_cfg import EventsCfg
from .env_cfg.observation_cfg import ObservationsCfg
from .env_cfg.physics_cfg import ACTIVE_CELLS_PER_ENV, SOIL_ENTRY, BucketDrumRoverPhysicsCfg
from .env_cfg.scene_cfg import SURFACE_CELLS_PER_ENV, BucketDrumRoverSceneCfg
from .env_cfg.termination_cfg import TerminationsCfg


@configclass
class BucketDrumRoverEnvCfg(ManagerBasedRLEnvCfg):
    """A rover with two bucket drums on a layer of soil that it can dig, carry and dump.

    The soil is a Newton MPM particle pool with a tile cache that follows the rover. The actions are the wheel
    speeds, the arm angles and the drum speeds. The environment has no reward: it is driven by a script.
    """

    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=0.005,
        render_interval=4,
        physics=BucketDrumRoverPhysicsCfg(),
        visualizer_cfgs=VisualizerCfg(
            cameras=[
                TrackingCameraCfg(eye=(2.5, -4.0, 2.2), lookat=(0.0, 0.0, 0.2), focal_length=26.0, track_path="robot")
            ]
        ),
    )
    decimation: int = 4
    episode_length_s: float = 120.0
    scene: BucketDrumRoverSceneCfg = BucketDrumRoverSceneCfg(num_envs=1, env_spacing=12.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    rewards = {}
    commands = {}

    def __post_init__(self):
        self.sim.physics_material = self.scene.terrain.physics_material

    def validate_config(self) -> None:
        """Reserve the grid cells of the soil and of its drawn surface for the final number of environments."""
        soil = next(entry for entry in self.sim.physics.solver_cfg.entries if entry.name == SOIL_ENTRY)
        soil.solver_cfg.max_active_cell_count = ACTIVE_CELLS_PER_ENV * self.scene.num_envs
        surface = self.scene.soil.spawn.visual_surface
        if surface is not None:
            surface.max_grid_cells = SURFACE_CELLS_PER_ENV * self.scene.num_envs
