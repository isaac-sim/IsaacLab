# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration of the Cosmos3 world model."""

from __future__ import annotations

from dataclasses import MISSING

from isaaclab.utils import configclass

from ..remote import RemoteModelCfg


@configclass
class JointMappingCfg:
    """Robot-specific conversion of joint targets to Cosmos3 controls.

    ``class_type`` is built as ``class_type(cfg)`` and provides ``encode(joint_targets, start_joint_state)``, which
    maps joint targets [rad], shape ``(T, J)``, and the joint positions at the start of the chunk, shape ``(J,)``, to
    normalized ``unified_v1`` controls, shape ``(T, 59)``. The mapping belongs to the task, which owns the robot
    description and the normalization data.
    """

    class_type: type | str = MISSING


@configclass
class Cosmos3Cfg(RemoteModelCfg):
    """Cosmos3 served by ``isaaclab-cosmos-world-model-server`` in the Cosmos Framework's environment."""

    class_type: type | str = "{DIR}.cosmos3_model:Cosmos3Model"

    joint_mapping: JointMappingCfg | None = None
    """Joint mapping of the robot. Needed to drive the model with joint targets; replaying recorded controls does
    not need it."""
