# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Optional simulation-attribute bindings, without importing the OVStage runtime."""

from dataclasses import MISSING

from isaaclab.utils import configclass


@configclass
class AttributeBindingCfg:
    """An attribute on one prim per environment, in USD traversal order."""

    prim_path: str = MISSING
    """Absolute prim path expression, using the same matching rules as assets and cameras."""

    attribute: str = MISSING
    """Attribute name. Use separate attributes for commands and predicted state."""


@configclass
class OvstageModelDataCfg:
    """Route the neural manager's inputs and camera chunks through the simulation-owned OVStage.

    Bind every model input and output. Layouts come from the model's typed declarations, or from the
    scene-sized command and camera buffers for legacy models. OVStage is loaded only when configured.
    """

    inputs: dict[str, AttributeBindingCfg] = {}
    """Model input name to command attribute."""

    outputs: dict[str, AttributeBindingCfg] = {}
    """Model output name (``view/output``) to camera attribute, including chunk provenance."""
