# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.test.utils import launch_test_simulation

launch_test_simulation()

import pytest

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def cleanup_simulation_context():
    """Release the simulation context after each test."""
    yield
    SimulationContext.clear_instance()


# -------------------------------------------------------------------------------------
# apply_mass_properties empty-list no-op (creation is covered in test_schema_writer_nested_targets.py)
# -------------------------------------------------------------------------------------


def test_spawn_shape_with_empty_mass_list_is_noop():
    from isaaclab.sim.schemas import UsdPhysicsRigidBodyCfg

    sim_utils.create_new_stage()
    SimulationContext(SimulationCfg(dt=0.01))
    cfg = sim_utils.CuboidCfg(
        size=(1, 1, 1),
        rigid_props={"": [UsdPhysicsRigidBodyCfg(rigid_body_enabled=True)]},
        mass_props={"": []},
    )
    # an entry with an empty fragment list routes through the fragment path and applies nothing (no exception)
    cfg.func("/World/Cube", cfg)
    prim = sim_utils.get_current_stage().GetPrimAtPath("/World/Cube")
    # mass anchor is not required when there are zero fragments to apply
    assert not prim.GetAttribute("physics:mass").HasAuthoredValue()
