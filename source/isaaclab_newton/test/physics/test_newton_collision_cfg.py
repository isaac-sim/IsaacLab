# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the Newton collision pipeline configuration."""

from __future__ import annotations

from isaaclab_newton.physics import HydroelasticSDFCfg, NewtonCollisionPipelineCfg
from newton.geometry import HydroelasticSDF


def test_default_hydroelastic_cfg_converts_to_newton_config():
    """The default hydroelastic config only carries fields that Newton's config accepts."""
    args = NewtonCollisionPipelineCfg(sdf_hydroelastic_config=HydroelasticSDFCfg()).to_pipeline_args()
    assert isinstance(args["sdf_hydroelastic_config"], HydroelasticSDF.Config)
