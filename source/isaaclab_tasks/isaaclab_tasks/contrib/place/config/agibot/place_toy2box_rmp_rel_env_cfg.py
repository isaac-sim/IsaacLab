# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import os

from isaaclab.controllers.config.rmp_flow import AGIBOT_RIGHT_ARM_RMPFLOW_CFG
from isaaclab.envs.mdp.actions.rmpflow_actions_cfg import RMPFlowActionCfg

# Preserve imports from the original task module while both controllers are available.
from .place_toy2box_env_cfg import (  # noqa: F401
    ActionsCfg,
    AgibotPlaceSceneCfg,
    AgibotPlaceToy2BoxEnvCfg,
    EventCfgPlaceToy2Box,
    ObservationsCfg,
    PhysicsCfg,
    PlaceToy2BoxEnvCfg,
    TerminationsCfg,
    raise_if_unsupported_newton_physics,
)


class RmpFlowAgibotPlaceToy2BoxEnvCfg(AgibotPlaceToy2BoxEnvCfg):
    """Place the toy truck in the box with right-arm RMPFlow."""

    def __post_init__(self) -> None:
        super().__post_init__()
        use_relative_mode_env = os.getenv("USE_RELATIVE_MODE", "True")
        self.use_relative_mode = use_relative_mode_env.lower() in ["true", "1", "t"]

        self.actions.arm_action = RMPFlowActionCfg(
            asset_name="robot",
            joint_names=["right_arm_joint.*"],
            body_name="right_gripper_center",
            controller=AGIBOT_RIGHT_ARM_RMPFLOW_CFG,
            scale=1.0,
            use_relative_mode=self.use_relative_mode,
        )
