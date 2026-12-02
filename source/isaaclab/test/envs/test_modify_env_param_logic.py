# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Kit-free tests for :class:`isaaclab.envs.mdp.modify_env_param` address resolution."""

from types import SimpleNamespace

import isaaclab.envs.mdp as mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm


def test_modify_env_param_indexes_into_dict_values():
    """An indexed address part resolves through a dictionary key, e.g. ``params.ranges[1].high``."""
    env = SimpleNamespace(params={"ranges": [SimpleNamespace(high=1.0), SimpleNamespace(high=2.0)]})
    cfg = CurrTerm(func=mdp.modify_env_param, params={"address": "params.ranges[1].high"})
    term = mdp.modify_env_param(cfg, env)

    term(env, None, "params.ranges[1].high", modify_fn=lambda env, env_ids, value: value * 10)

    assert env.params["ranges"][1].high == 20.0
