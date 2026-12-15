# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import os

from isaaclab.controllers.config.rmp_flow import AGIBOT_LEFT_ARM_RMPFLOW_CFG
from isaaclab.envs.mdp.actions.rmpflow_actions_cfg import RMPFlowActionCfg

# Keep configuration imports from the original task module working.
from .place_toy2box_env_cfg import ActionsCfg  # noqa: F401
from .place_upright_mug_env_cfg import (  # noqa: F401
    AgibotPlaceUprightMugEnvCfg,
    EventCfgPlaceUprightMug,
    ObservationsCfg,
    TerminationsCfg,
)


class RmpFlowAgibotPlaceUprightMugEnvCfg(AgibotPlaceUprightMugEnvCfg):
    """Place the mug upright with left-arm RMPFlow."""

    def __post_init__(self) -> None:
        super().__post_init__()
        use_relative_mode_env = os.getenv("USE_RELATIVE_MODE", "True")
        self.use_relative_mode = use_relative_mode_env.lower() in ["true", "1", "t"]

        self.actions.arm_action = RMPFlowActionCfg(
            asset_name="robot",
            joint_names=["left_arm_joint.*"],
            body_name="gripper_center",
            controller=AGIBOT_LEFT_ARM_RMPFLOW_CFG,
            scale=1.0,
            body_offset=RMPFlowActionCfg.OffsetCfg(rot=[0.0, -0.7071, 0.0, 0.7071]),
            use_relative_mode=self.use_relative_mode,
        )
