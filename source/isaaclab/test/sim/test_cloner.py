# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Clone topology contracts and OVPhysX collision-filter routing."""

from isaaclab.cloner import (
    UsdReplicateContext,
    grid_transforms,
    make_clone_plan,
    usd_replicate,
)
from isaaclab.sim import SimulationCfg, SpawnerCfg, build_simulation_context
from isaaclab.sim.utils import queries
from isaaclab.test.utils import resolve_test_sim_device

pytest.importorskip("ovphysx")
from isaaclab_ov.physics import OvPhysxCfg, OvPhysxManager  # noqa: E402

pytestmark = [pytest.mark.integration, pytest.mark.ov]
