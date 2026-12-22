# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Regression test for _LulaRmpFlowSmoothed._euler_integration with jerk smoothing disabled."""

import numpy as np

from isaaclab.controllers.rmp_flow import _LulaRmpFlowSmoothed


def test_rmp_flow_euler_integration_without_jerk_smoothing_flags() -> None:
    """Disabling both jerk smoothing flags must still evaluate qdd_eval without UnboundLocalError."""
    policy = object.__new__(_LulaRmpFlowSmoothed)
    policy._reset_smoothing_state()
    policy.maximum_substep_size = 0.01
    policy.use_big_jerk_speed_scaling = False
    policy.use_medium_jerk_truncation = False
    policy.speed_scalar_alpha_blend = 0.985
    policy._evaluate_acceleration = lambda q, qd: np.ones_like(q)

    q_out, qd_out = policy._euler_integration(np.zeros(2), np.zeros(2), frame_duration=0.02)
    np.testing.assert_allclose(qd_out, np.array([0.01, 0.01]))
    np.testing.assert_allclose(q_out, np.array([0.0, 0.0]))
