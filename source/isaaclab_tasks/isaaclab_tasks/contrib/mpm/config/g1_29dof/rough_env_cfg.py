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
from .env_cfg.physics_cfg import PARTICLE_ENTRY, PhysicsCfg
from .env_cfg.reward_cfg import RewardsCfg
from .env_cfg.scene_cfg import SceneCfg
from .env_cfg.termination_cfg import TerminationsCfg


@configclass
class G1MPMRoughEnvCfg(ManagerBasedRLEnvCfg):
    """Velocity tracking of a Unitree G1 with box feet on rough terrain covered with sand.

    The sand is a Newton MPM particle object, coupled to the robot through its feet: a pool that follows the robot
    over the terrain. The feet's contact state comes from a contact sensor that reads the force of the sand from
    the coupled solver.
    """

    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(
        dt=0.005,
        render_interval=4,
        physics=PhysicsCfg(),
        visualizer_cfgs=VisualizerCfg(
            cameras=[
                TrackingCameraCfg(
                    eye=(2.0, -3.0, 1.4),
                    lookat=(0.0, 0.0, 0.2),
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
    scene: SceneCfg = SceneCfg(num_envs=16, env_spacing=4.0)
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
        """Reserve the grid cells of the sand and of its drawn surface for the final number of environments."""
        particle = next(entry for entry in self.sim.physics.solver_cfg.entries if entry.name == PARTICLE_ENTRY)
        spawn = self.scene.particle.spawn
        particle.solver_cfg.max_active_cell_count = spawn.get_max_active_cell_count() * self.scene.num_envs
        if spawn.visual_surface is not None:
            spawn.visual_surface.max_grid_cells = spawn.get_max_surface_cell_count() * self.scene.num_envs

    def play_mode(self):
        """Play on a smaller terrain, with the robots spread over it, without robot randomization and pushes."""
        super().play_mode()
        self.scene.terrain.max_init_terrain_level = None
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False
        self.events.add_base_mass = None
        self.events.physics_material = None
        self.events.scale_actuator_gains = None
        self.events.push_robot = None
        self.events.mpm_material = None
        self.events.mpm_material_log = None
        self.curriculum.command_vel = None
