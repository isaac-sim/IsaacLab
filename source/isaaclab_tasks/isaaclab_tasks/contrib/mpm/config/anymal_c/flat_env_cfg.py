# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from isaaclab_tasks.utils import preset

from .env_cfg.physics_cfg import ROBOT_ENTRY
from .env_cfg.scene_cfg import GROUND_SURFACE, TEST_BED, TEST_BED_SIZE, TEST_BED_SURFACE
from .env_cfg.termination_cfg import LEFT_TEST_BED
from .rough_env_cfg import AnymalCMPMRoughEnvCfg


@configclass
class AnymalCMPMFlatEnvCfg(AnymalCMPMRoughEnvCfg):
    """Velocity tracking of an ANYmal C on flat ground covered with snow.

    The snow lies on the ground plane that all environments share, or with ``presets=testbed`` on a test bed in
    every environment. Observations, actions and the robot's solver settings are those of
    ``IsaacContrib-Velocity-Flat-AnymalC``, so a policy of that task runs here unchanged.
    """

    def __post_init__(self):
        super().__post_init__()

        # physics: the settings of the rigid flat task
        robot = next(entry for entry in self.sim.physics.solver_cfg.entries if entry.name == ROBOT_ENTRY)
        robot.solver_cfg.njmax = 120
        robot.solver_cfg.nconmax = 15
        robot.solver_cfg.cone = "elliptic"
        robot.solver_cfg.impratio = 100.0
        # scene
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        self.scene.terrain.visual_material = None
        self.scene.height_scanner = None
        self.scene.snow_catch = None
        # observations
        self.observations.policy.height_scan = None
        # rewards
        self.rewards.flat_orientation_l2.weight = -5.0
        self.rewards.dof_torques_l2.weight = -2.5e-5
        # curriculum
        self.curriculum.terrain_levels = None

        # The snow's surface. Shapes outside the environments give one surface shared by all of them: the ground
        # plane. Shapes that belong to the environments give each environment its own surface: its test bed.
        self.scene.env_spacing = preset(default=4.0, testbed=TEST_BED_SIZE[0] + 1.0)
        self.scene.test_bed = preset(default=None, testbed=TEST_BED)
        self.scene.snow.streaming.surface_prim_path = preset(default=GROUND_SURFACE, testbed=TEST_BED_SURFACE)
        # the layer starts on top of its surface
        self.scene.snow.init_state.pos = preset(default=(0.0, 0.0, 0.0), testbed=(0.0, 0.0, TEST_BED_SIZE[2]))
        # an episode ends before the robot reaches the edge of its test bed
        self.terminations.left_test_bed = preset(default=None, testbed=LEFT_TEST_BED)
