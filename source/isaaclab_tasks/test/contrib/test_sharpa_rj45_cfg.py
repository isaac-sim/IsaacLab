# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration contracts for the Sharpa RJ45 example."""

import newton
import pytest

from isaaclab_tasks.contrib.gb300_sharpa_insertion.env_cfg import GB300SharpaInsertionEnvCfg


@pytest.mark.unit
def test_rj45_rigid_pipeline_enables_latest_contact_matching() -> None:
    """The task builds its rigid pipeline with matching and deterministic contact order."""
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    body = builder.add_body()
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    model = builder.finalize(device="cpu")

    cfg = GB300SharpaInsertionEnvCfg().sim.physics.collision_cfg
    pipeline = newton.CollisionPipeline(model, **cfg.to_pipeline_args())

    assert pipeline.contact_matching == "latest"
    assert pipeline.deterministic
