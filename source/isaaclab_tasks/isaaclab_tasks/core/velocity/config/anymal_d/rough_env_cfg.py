# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the ANYmal-D velocity-tracking environment on rough terrain."""

from isaaclab.utils import configclass, replace

from isaaclab_assets.robots.anymal import ANYMAL_D_CFG

from ...velocity_env_cfg import LocomotionVelocityRoughEnvCfg


@configclass
class AnymalDRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    """Configuration for the ANYmal-D velocity-tracking environment on rough terrain."""

    def __post_init__(self):
        super().__post_init__()
        self.sim.visualizer_cfgs.cameras[0].eye = (2.0, -3.0, 1.4)

        self.sim.physics.newton_steel.solver_cfg.iterations = 16
        # scene
        self.scene.robot = replace(
            ANYMAL_D_CFG,
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=replace(ANYMAL_D_CFG.spawn, variants={"Colliders": "minimal"}),
            init_state=replace(ANYMAL_D_CFG.init_state, pos=(0.0, 0.0, 0.65)),
        )
        # sense only the bodies with colliders: the others never report a contact
        self.scene.contact_forces.prim_path = "{ENV_REGEX_NS}/Robot/(base|.*_FOOT)"
        # the minimal colliders leave the thighs without colliders, so their undesired contacts are always zero
        self.rewards.undesired_contacts = None
