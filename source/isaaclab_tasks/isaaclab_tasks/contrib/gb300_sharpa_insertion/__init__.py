# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Manager-based GB300 Ethernet cable insertion and extraction example."""

import gymnasium as gym

gym.register(
    id="IsaacContrib-RJ45-Pickup-Rizon-Sharpa",
    entry_point=f"{__name__}.pickup_env:PickupEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.pickup_env_cfg:PickupEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.agents:PickupPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
