# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from types import SimpleNamespace

import pytest

import isaaclab.envs.mdp as mdp
from isaaclab.managers import CurriculumTermCfg as CurrTerm

pytestmark = pytest.mark.kitless


def test_modify_env_param_resolves_indexed_addresses() -> None:
    """Indexed addresses resolve through dictionaries and may end at a list or tuple element."""
    env = SimpleNamespace(
        params={"ranges": [SimpleNamespace(high=1.0), SimpleNamespace(high=2.0)], "range[high]": 4.0},
        command_manager=SimpleNamespace(cfg=SimpleNamespace(lin_vel_x=(-1.0, 1.0))),
        weights=[1.0, 2.0],
    )

    terms = {}

    def step(address: str, delta: float, term_type: type[mdp.modify_env_param] = mdp.modify_env_param) -> None:
        cfg = CurrTerm(func=term_type, params={"address": address})
        term = terms.setdefault(address, term_type(cfg, env))
        assert cfg.params["address"] == address
        term(env, None, address, modify_fn=lambda env, env_ids, value: value + delta)

    step("params.ranges[1].high", 1.0)
    step("weights[1]", 1.0)
    step("params.range[high]", 1.0)
    # two persistent terms rebuild the same tuple in turn, so each must see the other's replacement
    for _ in range(2):
        step("command_manager.cfg.lin_vel_x[0]", -1.0)
        step("commands.lin_vel_x[-1]", 1.0, mdp.modify_term_cfg)

    assert env.params["ranges"][1].high == 3.0
    assert env.weights == [1.0, 3.0]
    assert env.params["range[high]"] == 5.0
    assert env.command_manager.cfg.lin_vel_x == (-3.0, 3.0)
