# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Base configuration of the environment.

This module defines the general configuration of the environment. It includes parameters for
configuring the environment instances, viewer settings, and simulation parameters.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import copy
from dataclasses import MISSING
from typing import Any, Literal

from ..physics import PhysicsCfg
from ..utils import configclass
from ..visualizers import VisualizerBackendCfg, VisualizerCfg
from ..visualizers.visualizer_cfg import migrate_visualizer_cfgs
from .spawners.materials.physics_materials_cfg import RigidBodyMaterialBaseCfg


@configclass
class BackendCfg:
    """Declarative settings and value identity for a simulation-owned resource.

    Finalize all fields before registration and treat them as read-only afterward.
    """

    class_type: Callable[[BackendCfg], Any] = MISSING
    """Constructor called through ``instantiate(cfg)``; the returned resource must implement ``close()``."""


@configclass
class SimulationCfg:
    """Configuration for simulation physics.

    This class contains the main simulation parameters including physics time-step, gravity,
    device settings, and physics backend configuration.
    """

    device: str = "cuda:0"
    """The device to run the simulation on. Default is ``"cuda:0"``.

    Valid options are:

    - ``"cpu"``: Use CPU.
    - ``"cuda"``: Use GPU 0.
    - ``"cuda:N"``: Use GPU, where N is the device ID. For example, "cuda:0".
    """

    dt: float = 1.0 / 60.0
    """The physics simulation time-step (in seconds). Default is 0.0167 seconds."""

    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    """The gravity vector (in m/s^2). Default is (0.0, 0.0, -9.81)."""

    physics_prim_path: str = "/physicsScene"
    """The prim path where the USD PhysicsScene is created. Default is "/physicsScene"."""

    physics_material: RigidBodyMaterialBaseCfg = RigidBodyMaterialBaseCfg()
    """Default physics material settings for rigid bodies. Default is RigidBodyMaterialBaseCfg.

    The physics engine defaults to this physics material for all the rigid body prims that do not have any
    physics material specified on them.

    The material is created at the path: ``{physics_prim_path}/defaultMaterial``.
    """

    render_interval: int = 1
    """The number of physics simulation steps per rendering step. Default is 1."""

    enable_scene_query_support: bool = False
    """Enable/disable scene query support for collision shapes. Default is False.

    This flag allows performing collision queries (raycasts, sweeps, and overlaps) on actors and
    attached shapes in the scene. This is useful for implementing custom collision detection logic
    outside of the physics engine.

    If set to False, the physics engine does not create the scene query manager and the scene query
    functionality will not be available. However, this provides some performance speed-up.

    Note:
        This flag is overridden to True inside the :class:`SimulationContext` class when running the simulation
        with the GUI enabled. This is to allow certain GUI features to work properly.
    """

    use_newton_actuators: bool = True
    """Use native actuators for supported explicit actuator configurations. Default is True.

    When ``True``, supported explicit configs, such as :class:`IdealPDActuatorCfg`
    and :class:`DCMotorCfg`, author ``NewtonActuator`` USD prims. Newton executes
    them in its solver. PhysX and OVPhysX execute them through a shared host
    adapter during :meth:`~isaaclab.assets.Articulation.write_data_to_sim`.

    For covered joints, configs are authored onto existing USD actuators with a
    matching drive, so values a config leaves unset keep the asset's value; other
    USD actuators are replaced. Joints without a config keep their USD-authored
    actuators. Implicit actuators are unchanged: the solver applies their drive
    gains. Set this flag to ``False`` to use the deprecated Isaac Lab actuator
    execution path.

    Warning:
        Torch checkpoints referenced by Newton actuator prims may execute code
        when loaded. Only use actuator assets and checkpoints from trusted sources.
    """

    physics: PhysicsCfg | None = None
    """Physics manager configuration. Default is None (uses NewtonCfg()).

    This configuration determines which physics manager to use. Override with
    a different config (e.g., OvPhysxCfg) to use a different physics backend.
    """

    create_stage_in_memory: bool = False
    """If stage is first created in memory. Default is False.

    Creating the stage in memory can reduce start-up time.
    """

    logging_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "WARNING"
    """The logging level. Default is "WARNING"."""

    save_logs_to_file: bool = True
    """Save logs to a file. Default is True."""

    log_dir: str | None = None
    """The directory to save the logs to. Default is None.

    If :attr:`save_logs_to_file` is True, the logs will be saved to the directory specified by :attr:`log_dir`.
    If None, the logs will be saved to the temp directory.
    """

    visualizer_cfgs: list[VisualizerCfg] | VisualizerCfg = VisualizerCfg()
    """Concrete visualizer configurations. Defaults to no active visualizer.

    Select built-in visualizers with ``--viz`` or supply configured instances directly.
    """

    default_visualizer_cfg: VisualizerCfg | None = None
    """Deprecated in Isaac Lab 3.2; translated once into :attr:`visualizer_cfgs` before launch."""


def select_visualizers(
    sim: SimulationCfg, selection: list[tuple[str, type[VisualizerBackendCfg], dict]] | None = None, *, preview=False
) -> list[VisualizerCfg]:
    """Bind the selected windows and keep all configured producers available for recording."""
    declarations = sim.visualizer_cfgs
    if preview:
        # Only the viewer, window and backend receive launch overrides. Keep shared image sources by identity.
        declarations = [copy(v) for v in declarations] if isinstance(declarations, list) else [copy(declarations)]
        for viewer in declarations:
            if viewer is not None:
                viewer.window = copy(viewer.window)
                viewer.backend = copy(viewer.backend)
    declarations = migrate_visualizer_cfgs(declarations, sim.default_visualizer_cfg)
    sim.default_visualizer_cfg = None
    configured = []
    for viewer in declarations:
        if isinstance(viewer.backend, list) and viewer.backend:
            configured.extend(viewer.replace(backend=backend) for backend in viewer.backend)
        else:
            configured.append(viewer)
    if selection is None:
        sim.visualizer_cfgs = [viewer for viewer in configured if viewer.backend]
        return configured

    sim.visualizer_cfgs = []
    for name, backend, options in selection:
        matches = [v for v in configured if v.backend and v.backend.visualizer_type == name]
        if not matches:
            matches = [v.replace(backend=backend(**options)) for v in declarations or [VisualizerCfg()]]
        elif options:
            matches = [v.replace(backend=v.backend.replace(**options)) for v in matches]
        sim.visualizer_cfgs.extend(matches)
    return configured
