# Copyright (c) 2025-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Initialization contracts shared by the explicit ideal-PD and the implicit actuator models."""

import pytest
import torch

from isaaclab.actuators import IdealPDActuatorCfg, ImplicitActuatorCfg
from isaaclab.utils import instantiate

# Shapes broadcast the same scalar parameters, so one multi-env, multi-joint shape covers them.
NUM_ENVS, NUM_JOINTS = 2, 2
pytestmark = pytest.mark.unit

JOINT_NAMES = [f"joint_{d}" for d in range(NUM_JOINTS)]


def _ones() -> torch.Tensor:
    return torch.ones(NUM_ENVS, NUM_JOINTS)


@pytest.mark.parametrize(
    ("cfg_class", "is_implicit", "effort_limit_name"),
    [(IdealPDActuatorCfg, False, "actuator_effort_limit"), (ImplicitActuatorCfg, True, "joint_effort_limit")],
)
@pytest.mark.parametrize("usd_default", [False, True])
def test_actuator_init_minimum(cfg_class, is_implicit: bool, effort_limit_name: str, usd_default: bool):
    """Unset gains fall back to the USD defaults, set gains win, and limits default to infinity."""
    stiffness = None if usd_default else 200
    damping = None if usd_default else 10
    actuator_cfg = cfg_class(joint_names_expr=JOINT_NAMES, stiffness=stiffness, damping=damping)
    # Stand-ins for the USD defaults read in by the articulation.
    stiffness_default, damping_default = 300, 20

    actuator = instantiate(
        actuator_cfg,
        joint_names=JOINT_NAMES,
        joint_ids=list(range(NUM_JOINTS)),
        num_envs=NUM_ENVS,
        device="cpu",
        stiffness=stiffness_default,
        damping=damping_default,
    )

    assert actuator.is_implicit_model is is_implicit
    torch.testing.assert_close(actuator.computed_effort, torch.zeros(NUM_ENVS, NUM_JOINTS))
    torch.testing.assert_close(actuator.applied_effort, torch.zeros(NUM_ENVS, NUM_JOINTS))
    torch.testing.assert_close(getattr(actuator, effort_limit_name), torch.inf * _ones())
    torch.testing.assert_close(actuator.actuator_velocity_limit, torch.inf * _ones())
    torch.testing.assert_close(actuator.stiffness, (stiffness_default if usd_default else stiffness) * _ones())
    torch.testing.assert_close(actuator.damping, (damping_default if usd_default else damping) * _ones())


@pytest.mark.parametrize(
    ("cfg_class", "limit_name"),
    [
        (IdealPDActuatorCfg, "actuator_effort_limit"),
        (IdealPDActuatorCfg, "actuator_velocity_limit"),
        (ImplicitActuatorCfg, "joint_effort_limit"),
        (ImplicitActuatorCfg, "actuator_velocity_limit"),
    ],
)
def test_actuator_init_limits(cfg_class, limit_name: str):
    """A cfg-provided limit wins over the constructor (USD) default; an unset one keeps the default."""
    limit_default = 5000  # stand-in for the USD default value read in by the articulation
    for cfg_limit in (None, 300):
        actuator_cfg = cfg_class(joint_names_expr=JOINT_NAMES, stiffness=200, damping=10, **{limit_name: cfg_limit})
        actuator = instantiate(
            actuator_cfg,
            joint_names=JOINT_NAMES,
            joint_ids=list(range(NUM_JOINTS)),
            num_envs=NUM_ENVS,
            device="cpu",
            stiffness=actuator_cfg.stiffness,
            damping=actuator_cfg.damping,
            **{limit_name: limit_default},
        )
        expected = cfg_limit if cfg_limit is not None else limit_default
        torch.testing.assert_close(getattr(actuator, limit_name), expected * _ones())


def test_ideal_pd_without_effort_limit_applies_computed_effort():
    """Without a cfg or USD effort limit, the explicit PD output is applied unclamped."""
    from isaaclab.utils.types import ArticulationActions

    actuator_cfg = IdealPDActuatorCfg(joint_names_expr=JOINT_NAMES, stiffness=200.0, damping=10.0)
    actuator = instantiate(
        actuator_cfg,
        joint_names=JOINT_NAMES,
        joint_ids=list(range(NUM_JOINTS)),
        num_envs=NUM_ENVS,
        device="cpu",
        stiffness=actuator_cfg.stiffness,
        damping=actuator_cfg.damping,
    )
    action = ArticulationActions(
        joint_positions=10.0 * _ones(), joint_velocities=0.1 * _ones(), joint_efforts=torch.zeros(NUM_ENVS, NUM_JOINTS)
    )
    applied = actuator.compute(action, joint_pos=_ones(), joint_vel=-0.1 * _ones())

    expected = (200.0 * (10.0 - 1.0) + 10.0 * (0.1 + 0.1)) * _ones()
    torch.testing.assert_close(actuator.computed_effort, expected)
    torch.testing.assert_close(applied.joint_efforts, expected)
