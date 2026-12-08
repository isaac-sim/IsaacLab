# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import re
import warnings
from collections.abc import Callable
from dataclasses import MISSING
from typing import TYPE_CHECKING

from ..cloner import CloneCfg, InclusionSet
from ..cloner import add as clone_add
from ..utils import configclass, find_unique_string_name, replace

if TYPE_CHECKING:
    from ..assets import AssetBaseCfg
    from .interactive_scene import InteractiveScene


@configclass
class CollisionGroupCfg:
    """Declarative membership and filtering rules for one collision group.

    Prim selectors are regular expressions matched against the entire prim path. A group filters
    collisions with the groups named by :attr:`filtered_groups`. When
    :attr:`invert_filtered_groups` is set, it instead filters collisions with every group not
    named by :attr:`filtered_groups`.
    """

    prim_path_exprs: tuple[str, ...] = MISSING
    """Whole-path regular expressions selecting collider prims in this group."""

    filtered_groups: tuple[str, ...] = ()
    """Names of collision groups used by this group's filtering rule."""

    invert_filtered_groups: bool = False
    """Whether :attr:`filtered_groups` is the allow-list rather than the deny-list."""

    def validate_config(self) -> None:
        """Validate the selector regular expressions."""
        for field_name in ("prim_path_exprs", "filtered_groups"):
            values = getattr(self, field_name)
            if not isinstance(values, (list, tuple)):
                raise TypeError(f"CollisionGroupCfg.{field_name} must be a list or tuple of strings.")
            if not all(isinstance(value, str) for value in values):
                raise TypeError(f"CollisionGroupCfg.{field_name} must contain only strings.")
        if not isinstance(self.invert_filtered_groups, bool):
            raise TypeError("CollisionGroupCfg.invert_filtered_groups must be a bool.")
        for selector in self.prim_path_exprs:
            try:
                re.compile(selector)
            except (re.error, TypeError) as exc:
                raise ValueError(f"Invalid collision-group prim-path regex {selector!r}: {exc}.") from exc


@configclass
class InteractiveSceneCfg:
    """Configuration for the interactive scene.

    The users can inherit from this class to add entities to their scene. This is then parsed by the
    :class:`InteractiveScene` class to create the scene.

    .. note::
        The adding of entities to the scene is sensitive to the order of the attributes in the configuration.
        Please make sure to add the entities in the order you want them to be added to the scene.
        The recommended order of specification is terrain, physics-related assets (articulations and rigid bodies),
        sensors and non-physics-related assets (lights).

    For example, to add a robot to the scene, the user can create a configuration class as follows:

    .. code-block:: python

        import isaaclab.sim as sim_utils
        from isaaclab.assets import AssetBaseCfg
        from isaaclab.scene import InteractiveSceneCfg
        from isaaclab.sensors.ray_caster import RayCasterCfg
        from isaaclab.sensors.ray_caster.patterns import GridPatternCfg
        from isaaclab.utils import configclass, replace

        from isaaclab_assets.robots.anymal import ANYMAL_C_CFG


        @configclass
        class MySceneCfg(InteractiveSceneCfg):
            # terrain - flat terrain plane
            terrain = TerrainImporterCfg(
                prim_path="/World/ground",
                terrain_type="plane",
            )

            # articulation - robot 1
            robot_1 = replace(ANYMAL_C_CFG, prim_path="{ENV_REGEX_NS}/Robot_1")
            # articulation - robot 2
            robot_2 = replace(ANYMAL_C_CFG, prim_path="{ENV_REGEX_NS}/Robot_2")
            robot_2.init_state.pos = (0.0, 1.0, 0.6)

            # sensor - ray caster attached to the base of robot 1 that scans the ground
            height_scanner = RayCasterCfg(
                prim_path="{ENV_REGEX_NS}/Robot_1/base",
                offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
                ray_alignment="yaw",
                pattern_cfg=GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
                debug_vis=True,
                mesh_prim_paths=["/World/ground"],
            )

            # extras - light
            light = AssetBaseCfg(
                prim_path="/World/light",
                spawn=sim_utils.DistantLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 500.0)),
            )

    """

    class_type: type[InteractiveScene] | str = "{DIR}.interactive_scene:InteractiveScene"
    """The class to use for the interactive scene.

    Defaults to :class:`isaaclab.scene.InteractiveScene`.
    """

    num_envs: int = MISSING
    """Number of environment instances handled by the scene."""

    env_spacing: float = MISSING
    """Spacing between environments.

    This is the default distance between environment origins in the scene. Used only when the
    number of environments is greater than one.
    """

    lazy_sensor_update: bool = True
    """Whether to update sensors only when they are accessed. Default is True.

    If true, the sensor data is only updated when their attribute ``data`` is accessed. Otherwise, the sensor
    data is updated every time sensors are updated.
    """

    replicate_physics: bool | None = None
    """Deprecated and ignored. Clone contexts are selected per asset."""

    def __post_init__(self) -> None:
        if self.replicate_physics is not None:
            warnings.warn(
                "InteractiveSceneCfg.replicate_physics is deprecated and ignored.", DeprecationWarning, stacklevel=2
            )

    clone_cfg: CloneCfg = CloneCfg()
    """Clone execution and legal scene-combination configuration."""

    export_usd_path: str | None = None
    """USD file to export environment 0 to after asset initialization. Defaults to None (no export).

    The export happens before startup events and the first physics step; see
    :meth:`~isaaclab.scene.InteractiveScene.export_to_usd`. On PhysX and OvPhysX, setting it also has the
    scene read the engine before its assets initialize, which the export compares against.
    """

    collision_filter: dict[str, CollisionGroupCfg] | None = None
    """Declarative collision groups keyed by stable policy names. Defaults to ``None``.

    Selectors identify collider prims, not their containing assets. The scene passes these
    relationships to its clone plan; the active physics backend realizes them during assembly.
    Cross-environment isolation is configured separately by :attr:`CloneCfg.isolate_environments`.
    """

    def validate_config(self) -> None:
        """Validate scene collision relationships."""
        if self.collision_filter is None:
            return
        if not isinstance(self.collision_filter, dict):
            raise TypeError("InteractiveSceneCfg.collision_filter must be a dictionary or None.")
        for group_name, group_cfg in self.collision_filter.items():
            if not isinstance(group_name, str):
                raise TypeError("InteractiveSceneCfg.collision_filter keys must be strings.")
            if not isinstance(group_cfg, CollisionGroupCfg):
                raise TypeError(
                    f"Collision group {group_name!r} must be a CollisionGroupCfg, got {type(group_cfg).__name__}."
                )

        known_groups = set(self.collision_filter)
        unknown_groups = sorted(
            {name for group in self.collision_filter.values() for name in group.filtered_groups} - known_groups
        )
        if unknown_groups:
            raise ValueError(f"Collision filter references unknown groups: {', '.join(unknown_groups)}.")


def add(
    target: InteractiveSceneCfg,
    source: InteractiveSceneCfg,
    *,
    asset_skip: Callable[[AssetBaseCfg], bool] | None = None,
) -> InteractiveSceneCfg:
    """Fold the source scene's environment assets into ``target`` as a new clone combination.

    ``target`` accumulates the fold: it keeps its execution settings and clone
    combinations, gains the source scene's assets, and is returned. Both scenes
    contribute spawned :class:`~isaaclab.assets.AssetBaseCfg` fields at literal
    ``{ENV_REGEX_NS}/Leaf`` roots. An asset equal to an existing binding reuses
    it (each binding at most once per call); other assets receive a unique field
    name and prim path. Sensors, terrain importers, rigid-object collections,
    and spawnless assets do not participate and are cleared from ``target``.
    Global assets are not composed: skip them with :paramref:`asset_skip` and
    attach shared world assets after the fold. Both operands are consumed.

    Args:
        target: Scene that accumulates the fold.
        source: Scene whose environment assets are added. It must not declare
            clone combinations of its own.
        asset_skip: Optional predicate called with each spawned asset
            configuration. An asset is omitted when the predicate returns
            :data:`True`. The predicate must not mutate the configuration.

    Returns:
        ``target``, extended with the source scene's assets and one new clone combination.

    Raises:
        ValueError: If a scene has no environment asset or an asset root is
            global or malformed, or if the added scene declares clone combinations.
    """
    if source.clone_cfg.clone_combinations:
        raise ValueError("the added scene must not declare clone combinations; fold it as the base scene instead.")

    target_assets = _scene_assets(target, asset_skip)
    source_assets = _scene_assets(source, asset_skip)
    if not target_assets or not source_assets:
        raise ValueError("both scenes must contain at least one spawned environment asset.")

    # ``target`` accumulates only the participating assets: clear everything else
    base_fields = InteractiveSceneCfg.__dataclass_fields__
    target_names = {name for name, _ in target_assets}
    for name in [
        n for n, v in vars(target).items() if n not in base_fields and v is not None and n not in target_names
    ]:
        setattr(target, name, None)

    # an empty clone configuration is homogeneous: make the base combination explicit
    if not target.clone_cfg.clone_combinations:
        clone_add(target.clone_cfg, InclusionSet(assets=[name for name, _ in target_assets]))

    # a duplicate is an asset equal to an existing binding; each binding is
    # reused at most once per call so distinct twins survive
    available = dict(target_assets)
    added_names: list[str] = []
    used_names = set(dir(target))
    paths = {cfg.prim_path for _, cfg in target_assets}
    for source_name, cfg in source_assets:
        target_name = next((name for name, existing in available.items() if existing == cfg), None)
        if target_name is not None:
            del available[target_name]
        else:
            target_name = find_unique_string_name(source_name, lambda name: name not in used_names)
            if cfg.prim_path in paths:
                cfg = replace(cfg, prim_path=find_unique_string_name(cfg.prim_path, lambda path: path not in paths))
            setattr(target, target_name, cfg)
            used_names.add(target_name)
            paths.add(cfg.prim_path)
        added_names.append(target_name)

    clone_add(target.clone_cfg, InclusionSet(assets=list(dict.fromkeys(added_names))))
    return target


def _scene_assets(
    scene_cfg: InteractiveSceneCfg,
    asset_skip: Callable[[AssetBaseCfg], bool] | None,
) -> list[tuple[str, AssetBaseCfg]]:
    """List the environment-scoped spawned assets of one scene."""
    # Deferred: config construction must stay importable without isaaclab.assets
    # (kitless factories); only scene composition pays for it.
    from ..assets import AssetBaseCfg  # noqa: PLC0415

    env_root = "{ENV_REGEX_NS}/"
    base_fields, assets = InteractiveSceneCfg.__dataclass_fields__, []
    for name, value in vars(scene_cfg).items():
        # only spawned assets compose; sensors, terrains, and collections are not AssetBaseCfg
        if name in base_fields or not isinstance(value, AssetBaseCfg) or value.spawn is None:
            continue
        if asset_skip is not None and asset_skip(value):
            continue
        path = value.prim_path
        if not (isinstance(path, str) and path.startswith(env_root) and path[len(env_root) :].isidentifier()):
            raise ValueError(
                f"scene composition requires assets at literal '{{ENV_REGEX_NS}}/Leaf' roots; {name!r} uses"
                f" {path!r}. Skip global assets with asset_skip and attach shared world assets to the composed scene."
            )
        assets.append((name, value))
    return assets
