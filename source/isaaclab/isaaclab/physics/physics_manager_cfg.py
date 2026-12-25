# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Base configuration for physics managers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import MISSING
from typing import TYPE_CHECKING, Any, ClassVar

from ..utils import configclass

if TYPE_CHECKING:
    from .physics_manager import PhysicsManager


@configclass
class PhysicsCfg:
    """Abstract base configuration for physics managers.

    This base class contains physics backend-specific parameters.
    Subclasses should override the class_type to return the appropriate
    physics manager class.

    Shared simulation parameters (dt, gravity, physics_prim_path, physics_material)
    are read directly from :class:`SimulationCfg` by the physics manager.
    """

    prepare_launch: ClassVar[Callable | None] = None
    """Validate consumers against the complete configuration and return a startup context manager."""

    launcher_type: ClassVar[str | None] = None
    """Deprecated in 3.2. Use a static :attr:`prepare_launch` function."""

    class_type: type[PhysicsManager] | Any = MISSING
    """The physics manager class to use. Must be set by subclasses."""

    mesh_variant_source_root: str | None = None
    """USD source namespace for native mesh variants, when provided by the backend."""

    deterministic: bool = False
    """Whether to request reproducible physics from the backend. Defaults to False.

    This is the backend-agnostic form of the request, set by the ``--deterministic`` command-line
    flag. Each physics manager translates it into its own settings when the simulation starts, and
    raises when its configuration cannot provide the guarantee. A backend-specific determinism
    attribute set explicitly, such as
    :attr:`~isaaclab_newton.physics.NewtonCfg.deterministic_mode`, is the more specific instruction
    and takes precedence.

    Deterministic execution can increase memory use and reduce simulation performance.
    """
