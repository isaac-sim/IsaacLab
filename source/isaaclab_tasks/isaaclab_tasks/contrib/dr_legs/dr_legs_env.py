# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Manager-based environment behavior shared by the DR Legs tasks."""

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.common import VecEnvStepReturn


def dr_legs_step(env: ManagerBasedRLEnv, action: torch.Tensor) -> VecEnvStepReturn:
    """Step of the DR Legs tasks, declared as their ``step_fn``, which discards invalid solver rewards."""
    env.extras.pop("final_obs", None)
    env.extras.pop("images", None)
    env.step_physics(action)
    env.reset_buf = env.termination_manager.compute()
    env.reward_buf = env.reward_manager.compute(dt=env.step_dt)
    env.reward_buf[~torch.isfinite(env.reward_buf)] = 0.0
    env_ids = env.reset_buf.nonzero(as_tuple=False).squeeze(-1).int()
    if len(env_ids) > 0:
        env.reset_envs(env_ids)
    return env.observe(), env.reward_buf, env.reset_terminated, env.reset_time_outs, env.extras
