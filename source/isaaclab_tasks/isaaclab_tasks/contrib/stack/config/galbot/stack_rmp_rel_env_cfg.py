# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Compatibility import for serialized Galbot joint-position policies."""

import warnings

from . import stack_visuomotor_env_cfg


def __getattr__(name: str) -> type:
    if name == "GalbotLeftArmJointPositionCubeStackVisuomotorEnvCfg":
        warnings.warn(
            f"Import {name} from stack_visuomotor_env_cfg instead of stack_rmp_rel_env_cfg.",
            DeprecationWarning,
            stacklevel=2,
        )
        return stack_visuomotor_env_cfg.GalbotLeftArmJointPositionCubeStackVisuomotorEnvCfg
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
