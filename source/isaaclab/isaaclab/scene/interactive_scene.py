# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import copy
import logging
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from ..terrains.terrain_importer import TerrainImporter

import torch
import warp as wp

from pxr import UsdUtils

# Note: This is a temporary import for the VisuoTactileSensorCfg class.
# It will be removed once the VisuoTactileSensor class is added to the core Isaac Lab framework.
from isaaclab_contrib.sensors.tacsl_sensor import VisuoTactileSensorCfg

from .. import cloner
from .. import sim as sim_utils
from ..assets import (
    Articulation,
    ArticulationCfg,
    Asset,
    AssetBaseCfg,
    CableObject,
    CableObjectCfg,
    DeformableObject,
    DeformableObjectCfg,
    RigidObject,
    RigidObjectCfg,
    RigidObjectCollection,
    RigidObjectCollectionCfg,
    SurfaceGripper,
    SurfaceGripperCfg,
    VisualMaterial,
    VisualMaterialCfg,
)
from ..markers import VisualizationMarkers, VisualizationMarkersCfg
from ..physics import PhysicsEvent
from ..sensors import CameraCfg, ContactSensorCfg, FrameTransformerCfg, LidarCfg, SensorBase, SensorBaseCfg
from ..sim import SimulationContext
from ..sim.usd_export import UsdExporter
from ..utils import instantiate, validate
from .interactive_scene_cfg import InteractiveSceneCfg

if TYPE_CHECKING:
    from pxr import Sdf  # noqa: F401

logger = logging.getLogger(__name__)


class EntityRows:
    """Mapping between a partial physics view and global environments, in backend row order."""

    def __init__(self, env_ids: Sequence[int], num_envs: int, device: str):
        self._members = frozenset(env_ids)
        if len(self._members) != len(env_ids) or any(i < 0 or i >= num_envs for i in env_ids):
            raise ValueError("A partial view must have at most one row per environment.")
        self.env_ids = torch.tensor(env_ids, device=device, dtype=torch.long)
        self.instance_ids = torch.full((num_envs,), -1, device=device, dtype=torch.long)
        self.instance_ids[self.env_ids] = torch.arange(len(env_ids), device=device)

    def indices_for(self, other: EntityRows) -> slice | torch.Tensor:
        """Index this asset in the row order of a required peer."""
        if self is other:
            return slice(None)
        if not other._members <= self._members:
            raise ValueError("The selected assets do not share all required environments.")
        return self.instance_ids[other.env_ids]

    def select(self, env_ids: Sequence[int] | slice | torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return matching view rows and environment IDs in request order."""
        rows = self.instance_ids[env_ids, ...]
        rows = rows[rows >= 0]
        return rows, self.env_ids[rows]

    def scatter(self, values: torch.Tensor) -> torch.Tensor:
        """Write per-instance results in global order, with zeros for absent instances."""
        result = values.new_zeros((len(self.instance_ids), *values.shape[1:]))
        return result.index_copy_(0, self.env_ids, values)


class InteractiveScene:
    """A scene that contains entities added to the simulation.

    The interactive scene parses the :class:`InteractiveSceneCfg` class to create the scene.
    Based on the specified number of environments, it clones the entities and groups them into different
    categories (e.g., articulations, sensors, etc.). It builds one clone plan for all environments and
    dispatches each asset to its declared clone contexts. Heterogeneous per-environment assets are
    declared through :attr:`~isaaclab.scene.InteractiveSceneCfg.clone_cfg` and
    :attr:`~isaaclab.cloner.CloneCfg.clone_combinations`.

    For clone combinations, ``entity_rows[name]`` maps partial or reordered articulation and rigid
    object views to global environments. Assets with one row per environment in scene order use
    global IDs directly and have no entry. The scene rebuilds the mapping when physics becomes ready.

    Each entity is registered to scene based on its name in the configuration class. For example, if the user
    specifies a robot in the configuration class as follows:

    .. code-block:: python

        from isaaclab.scene import InteractiveSceneCfg
        from isaaclab.utils import configclass, replace

        from isaaclab_assets.robots.anymal import ANYMAL_C_CFG


        @configclass
        class MySceneCfg(InteractiveSceneCfg):
            # ANYmal-C robot spawned in each environment
            robot = replace(ANYMAL_C_CFG, prim_path="{ENV_REGEX_NS}/Robot")

    Then the robot can be accessed from the scene as follows:

    .. code-block:: python

        from isaaclab.scene import InteractiveScene

        # create 128 environments
        scene = InteractiveScene(MySceneCfg(num_envs=128), sim)

        # access the robot from the scene
        robot = scene["robot"]
        # access the robot based on its type
        robot = scene.articulations["robot"]

    .. note::
        It is important to note that the scene only performs common operations on the entities. For example,
        resetting the internal buffers, writing the buffers to the simulation and updating the buffers from the
        simulation. The scene does not perform any task specific to the entity. For example, it does not apply
        actions to the robot or compute observations from the robot. These tasks are handled by different
        modules called "managers" in the framework. Please refer to the :mod:`isaaclab.managers` sub-package
        for more details.
    """

    def __init__(self, cfg: InteractiveSceneCfg, sim: SimulationContext):
        """Initializes the scene.

        Args:
            cfg: The configuration class for the scene.
            sim: The simulation the scene belongs to.
        """
        validate(cfg)
        self.cfg = cfg
        self._terrain = None
        self._articulations = {}
        self._cable_objects = {}
        self._deformable_objects = {}
        self._rigid_objects = {}
        self._rigid_object_collections = {}
        self._sensors = {}
        self._surface_grippers = {}
        self._visual_materials = {}
        self._extras: dict[str, Asset | VisualizationMarkers] = {}
        self.sim = sim
        self.stage = sim.stage
        self.stage_id = UsdUtils.StageCache.Get().GetId(sim.stage).ToLongInt()
        self.physics_backend = self.sim.backend_manager.backend_name
        self._physics_scene_path = None
        clone_cfg = self.cloner_cfg = copy.deepcopy(self.cfg.clone_cfg)
        # the template is authoritative; the regex form is the same namespace spelled for matching
        self._env_fmt = clone_cfg.clone_template
        self.env_prim_paths = [self._env_fmt.format(i) for i in range(self.cfg.num_envs)]
        self._ALL_INDICES = torch.arange(self.cfg.num_envs, dtype=torch.long, device=self.device)

        asset_cfgs, world_prototypes, weights = self._collect_asset_cfgs()
        cfg_fields = InteractiveSceneCfg.__dataclass_fields__
        scene_from_cfg = any(name not in cfg_fields and cfg is not None for name, cfg in vars(self.cfg).items())
        if scene_from_cfg:
            options = dict(env_template=self._env_fmt, world_prototypes=world_prototypes, weights=weights)
            options.update(clone_strategy=clone_cfg.clone_strategy, collision_filter=self.cfg.collision_filter)
            with (
                sim_utils.use_stage(self.stage),
                cloner.ReplicateSession(asset_cfgs, self.num_envs, self.cfg.env_spacing, **options) as session,
            ):
                positions = session.plan.positions
                self._add_entities_from_cfg()
        else:
            positions = cloner.grid_transforms(self.num_envs, self.cfg.env_spacing)[0]
            # Direct tasks may use regex spawners before declaring their clone plan.
            self.stage.DefinePrim(self.env_prim_paths[0], "Xform")
        self.entity_rows: dict[str, EntityRows] = {}
        if clone_cfg.clone_combinations:
            # Assets bind views at order 10. Managers start consuming their rows at order 20.
            sim.backend_manager.register_callback(
                self._bind_entity_rows, PhysicsEvent.PHYSICS_READY, order=15, owner=self
            )
        self._env_origins = positions
        self._env_origins_plan = self.sim.get_clone_plan()

        # The USD export compares the engine with what it loaded, so a scene that exports reads that before
        # assets (order 10) write to it.
        self._usd_export_base = None
        if self.cfg.export_usd_path is not None:
            # The registrations end when this scene is freed.
            self.sim.backend_manager.register_callback(
                self._read_usd_export_base, PhysicsEvent.PHYSICS_READY, order=0, owner=self
            )
            # A stopped simulation loads the stage again when it is ready.
            self.sim.backend_manager.register_callback(self._clear_usd_export_base, PhysicsEvent.STOP, owner=self)

    def _bind_entity_rows(self, event) -> None:
        """Read actual view order once. Clone membership alone does not specify backend row order."""
        self.entity_rows.clear()
        views = {}
        for name, asset in (*self._articulations.items(), *self._rigid_objects.items()):
            if cloner.path.match(asset.cfg.prim_path, self._env_fmt) is None:
                continue
            paths = asset.root_view.prim_paths[: asset.num_instances]
            ids = tuple(int(cloner.path.match(path, self._env_fmt).instance) for path in paths)
            if len(ids) != self.num_envs or any(i != row for row, i in enumerate(ids)):
                if ids not in views:
                    views[ids] = EntityRows(ids, self.num_envs, self.device)
                self.entity_rows[name] = views[ids]

    def _clear_usd_export_base(self, event) -> None:
        """Forget the USD export's base; the stage loads again when a stopped simulation is ready."""
        self._usd_export_base = None

    def _read_usd_export_base(self, event) -> None:
        """Read the USD export's base; a failure is kept for :meth:`export_to_usd` rather than stopping the run."""
        if self._usd_export_base is not None:
            return  # Isaac Sim dispatches the event again after the assets have initialized, before any stop
        try:
            self._usd_export_base = UsdExporter(self).read_engine_base()
        except Exception as error:
            logger.warning(f"USD export is unavailable: reading the engine at startup failed ({error}).")
            self._usd_export_base = error

    def _collect_asset_cfgs(
        self,
    ) -> tuple[list[Any], tuple[tuple[int | tuple[int, ...], ...], ...] | None, np.ndarray | None]:
        """Flatten user-declared cfgs and declare shared prim roots for clone planning.

        Expands :class:`~isaaclab.assets.RigidObjectCollectionCfg` into its members,
        resolves ``{ENV_REGEX_NS}`` macros, lets an enclosing asset own nested materials,
        and returns asset declarations and valid clone combinations.
        """

        cfg_fields = InteractiveSceneCfg.__dataclass_fields__
        items = [(name, cfg) for name, cfg in self.cfg.__dict__.items() if name not in cfg_fields and cfg is not None]
        scene_asset_names = [name for name, _ in items]
        flat_items: list[tuple[str, Any]] = []
        for asset_name, asset_cfg in items:
            children = list(
                asset_cfg.rigid_objects.values() if isinstance(asset_cfg, RigidObjectCollectionCfg) else [asset_cfg]
            )
            children.extend(value for value in vars(asset_cfg).values() if isinstance(value, VisualizationMarkersCfg))
            for child in children:
                child.prim_path = cloner.expand_env_regex_ns(child.prim_path, self._env_fmt)
                flat_items.append((asset_name, child))
        flat_items.sort(key=lambda item: isinstance(item[1], SensorBaseCfg))

        owner_paths, visual_materials = [], []
        for _, cfg in flat_items:
            if isinstance(cfg, VisualMaterialCfg):
                visual_materials.append(cfg)
            elif isinstance(cfg, AssetBaseCfg) and cfg.spawn is not None:
                if cloner.path.match(cfg.prim_path, self._env_fmt) is not None:
                    owner_paths.append(cfg.prim_path)
        nested_visual_material_ids = set()
        for cfg in visual_materials:
            if any(cloner.path.relative_to(cfg.prim_path, owner) not in (None, "") for owner in owner_paths):
                nested_visual_material_ids.add(id(cfg))
        nested_material_names = {name for name, cfg in flat_items if id(cfg) in nested_visual_material_ids}
        scene_asset_names = [name for name in scene_asset_names if name not in nested_material_names]

        combinations = self.cloner_cfg.clone_combinations
        cfgs: list[Any] = []
        clone_asset_names: list[str] = []
        variant_cfgs: list[list[sim_utils.SpawnerCfg]] = []
        prototype_indices: list[int] = []
        prototype_count = 0
        for asset_name, child in flat_items:
            if id(child) in nested_visual_material_ids:
                if child.spawn is not None:
                    child.spawn.spawn_path = child.prim_path
                continue
            cfgs.append(child)
            count = cloner.num_spawn_variants(getattr(child, "spawn", None))
            is_per_env = cloner.path.match(child.prim_path, self._env_fmt) is not None
            is_spawned = isinstance(child, (AssetBaseCfg, CameraCfg, LidarCfg)) and child.spawn is not None
            if is_per_env and is_spawned and combinations:
                clone_asset_names.append(asset_name)
                spawn = child.spawn
                if isinstance(spawn, sim_utils.MultiAssetSpawnerCfg):
                    candidates = [copy.copy(candidate) for candidate in spawn.assets_cfg]
                    if spawn.semantic_tags:
                        for candidate in candidates:
                            candidate.semantic_tags = [*(candidate.semantic_tags or ()), *spawn.semantic_tags]
                elif isinstance(spawn, sim_utils.MultiUsdFileCfg) and not isinstance(spawn.usd_path, str):
                    candidates = [copy.copy(spawn) for _ in spawn.usd_path]
                    for candidate, usd_path in zip(candidates, spawn.usd_path, strict=True):
                        candidate.usd_path = usd_path
                else:
                    candidates = [spawn]
                variant_cfgs.append(candidates)
                prototype_indices.extend(range(prototype_count, prototype_count + count))
            prototype_count += count

        if combinations and clone_asset_names:
            worlds, weights = cloner.make_valid_clone_combinations(
                clone_asset_names, variant_cfgs, combinations, all_asset_names=scene_asset_names
            )

            def remap(slot):
                return prototype_indices[slot] if isinstance(slot, int) else tuple(remap(choice) for choice in slot)

            worlds = tuple(tuple(remap(slot) for slot in world) for world in worlds)
            return cfgs, worlds, weights
        return cfgs, None, None

    def filter_collisions(self, global_prim_paths: list[str] | None = None):
        """Deprecated and ignored.

        Cloned worlds are isolated while the scene is assembled, and assets outside the environment
        namespace collide with every world. Declare other collider relationships with
        :attr:`~isaaclab.scene.InteractiveSceneCfg.collision_filter`.

        Args:
            global_prim_paths: Ignored.
        """
        warnings.warn(
            "InteractiveScene.filter_collisions() is deprecated and ignored; cloned worlds are always isolated.",
            DeprecationWarning,
            stacklevel=2,
        )

    def __str__(self) -> str:
        """Returns a string representation of the scene."""
        msg = f"<class {self.__class__.__name__}>\n"
        msg += f"\tNumber of environments: {self.cfg.num_envs}\n"
        msg += f"\tEnvironment spacing   : {self.cfg.env_spacing}\n"
        msg += f"\tSource prim name      : {self.env_prim_paths[0]}\n"
        return msg

    """
    Properties.
    """

    @property
    def physics_scene_path(self) -> str:
        """The path to the USD Physics Scene."""
        if self._physics_scene_path is None:
            # Prefer a prim with PhysxSceneAPI applied (Isaac Sim flow).  Fall
            # back to any UsdPhysics.Scene prim (kitless OvPhysX flow does not
            # load the omni.physx schema, so the auto-created scene only
            # carries the stock USD type without PhysxSceneAPI).
            fallback_path: str | None = None
            for prim in self.stage.Traverse():
                if "PhysxSceneAPI" in prim.GetAppliedSchemas():
                    self._physics_scene_path = prim.GetPrimPath().pathString
                    logger.info(f"Physics scene prim path: {self._physics_scene_path}")
                    break
                if fallback_path is None and prim.GetTypeName() == "PhysicsScene":
                    fallback_path = prim.GetPrimPath().pathString
            if self._physics_scene_path is None and fallback_path is not None:
                self._physics_scene_path = fallback_path
                logger.info(f"Physics scene prim path (no PhysxSceneAPI): {self._physics_scene_path}")
            if self._physics_scene_path is None:
                raise RuntimeError("No physics scene found! Please make sure one exists.")
        return self._physics_scene_path

    @property
    def physics_dt(self) -> float:
        """The physics timestep of the scene."""
        return self.sim.get_physics_dt()

    @property
    def device(self) -> str:
        """The device on which the scene is created."""
        return self.sim.device

    @property
    def env_ns(self) -> str:
        """The parent namespace of the declared environment template."""
        return self._env_fmt.rsplit("/", 1)[0]

    @property
    def env_regex_ns(self) -> str:
        """The declared environment template with its instance slot expanded to a path expression."""
        return self._env_fmt.format("[^/]+")

    @property
    def num_envs(self) -> int:
        """The number of environments handled by the scene."""
        return self.cfg.num_envs

    @property
    def env_origins(self) -> torch.Tensor:
        """Per-env world origins, shape ``(num_envs, 3)``."""
        if self._terrain is not None:
            return self._terrain.env_origins
        plan = self.sim.get_clone_plan()
        if plan is not None and plan is not self._env_origins_plan:
            self._env_origins = plan.positions
            self._env_origins_plan = plan
        if not isinstance(self._env_origins, torch.Tensor):
            self._env_origins = torch.as_tensor(self._env_origins, device=self._ALL_INDICES.device)
        return self._env_origins

    @property
    def terrain(self) -> TerrainImporter | None:
        """The terrain in the scene. If None, then the scene has no terrain.

        Note:
            We treat terrain separate from :attr:`extras` since terrains define environment origins and are
            handled differently from other miscellaneous entities.
        """
        return self._terrain

    @property
    def articulations(self) -> dict[str, Articulation]:
        """A dictionary of articulations in the scene."""
        return self._articulations

    @property
    def cable_objects(self) -> dict[str, CableObject]:
        """A dictionary of cable objects in the scene."""
        return self._cable_objects

    @property
    def deformable_objects(self) -> dict[str, DeformableObject]:
        """A dictionary of deformable objects in the scene."""
        return self._deformable_objects

    @property
    def rigid_objects(self) -> dict[str, RigidObject]:
        """A dictionary of rigid objects in the scene."""
        return self._rigid_objects

    @property
    def rigid_object_collections(self) -> dict[str, RigidObjectCollection]:
        """A dictionary of rigid object collections in the scene."""
        return self._rigid_object_collections

    @property
    def sensors(self) -> dict[str, SensorBase]:
        """A dictionary of the sensors in the scene, such as cameras and contact reporters."""
        return self._sensors

    @property
    def surface_grippers(self) -> dict[str, SurfaceGripper]:
        """A dictionary of the surface grippers in the scene."""
        return self._surface_grippers

    @property
    def visual_materials(self) -> dict[str, VisualMaterial]:
        """Scene-declared runtime-writable visual materials."""
        return self._visual_materials

    @property
    def clone_plan(self) -> cloner.ClonePlan | None:
        """Clone plan owned by the active simulation.

        Forwards to :meth:`SimulationContext.get_clone_plan`, which is the canonical owner.
        The plan records the source paths, destination templates, and the per-env source
        assignment mask. Cfg-owned scenes publish it before constructing their entities;
        direct scenes publish it when their explicit clone lifecycle begins.
        """
        return self.sim.get_clone_plan()

    @property
    def extras(self) -> dict[str, Asset | VisualizationMarkers]:
        """A dictionary of scene entities without runtime simulation views.

        The keys are the names of miscellaneous authoring-only assets or visualization markers.

        As an example, lights or other props in the scene that do not have any attributes or properties that you
        want to alter at runtime can be added to this dictionary.

        Note:
            These are not reset or updated by the scene. They are mainly other prims that are not necessarily
            handled by the interactive scene, but are useful to be accessed by the user.

        """
        return self._extras

    @property
    def state(self) -> dict[str, dict[str, dict[str, torch.Tensor]]]:
        """A dictionary of the state of the scene entities in the simulation world frame.

        Please refer to :meth:`get_state` for the format.
        """
        return self.get_state(is_relative=False)

    @property
    def is_graphable(self) -> bool:
        """Whether :meth:`write_data_to_sim` can be recorded into a CUDA graph."""
        writers = (
            self._articulations,
            self._cable_objects,
            self._deformable_objects,
            self._rigid_objects,
            self._surface_grippers,
            self._rigid_object_collections,
        )
        return all(asset.is_graphable for assets in writers for asset in assets.values())

    """
    Operations.
    """

    def close(self) -> None:
        """Release scene-owned surface-gripper callbacks before destroying the physics backend."""
        for gripper in self._surface_grippers.values():
            gripper.close()

    def export_to_usd(self, path: str, env_id: int = 0) -> str:
        """Export one environment as USD that reproduces its initialized physics.

        The file keeps the scene's USD, with assets as references to their source files, and adds
        the values the physics engine holds that an import of that USD would not produce, and the
        initial state that articulation joints and volume deformables reset to. Call it after asset
        initialization and before the first physics step. Other state, events after initialization, and
        controllers are not exported. On PhysX and OvPhysX, the scene must be created with
        :attr:`~isaaclab.scene.InteractiveSceneCfg.export_usd_path` set.

        Args:
            path: Destination USD file.
            env_id: Environment to export. Defaults to 0.

        Returns:
            The destination path.
        """
        return UsdExporter(self, env_id).export(path, self.cfg.export_usd_localize_assets)

    def reset(
        self, env_ids: Sequence[int] | slice | torch.Tensor | None = None, env_mask: wp.array | None = None
    ) -> None:
        """Resets the scene entities.

        Args:
            env_ids: The indices of the environments to reset.
                Defaults to None (all instances).
            env_mask: Boolean mask of the environments to reset. Shape is (num_envs,). Takes precedence over
                ``env_ids`` and resets without synchronizing the device. Defaults to None.
        """
        reset_all = env_mask is None and (env_ids is None or isinstance(env_ids, slice) and env_ids == slice(None))
        for entities in (
            self._articulations,
            self._cable_objects,
            self._deformable_objects,
            self._rigid_objects,
            self._surface_grippers,
            self._rigid_object_collections,
            self._sensors,
        ):
            for name, entity in entities.items():
                rows = self.entity_rows.get(name)
                if rows is None or reset_all:
                    entity.reset(env_ids=env_ids, env_mask=env_mask)
                elif env_mask is not None:
                    entity.reset(env_mask=wp.from_torch(wp.to_torch(env_mask)[rows.env_ids]))
                else:
                    indices, _ = rows.select(env_ids)
                    if indices.numel():
                        entity.reset(env_ids=indices)

    def write_data_to_sim(self):
        """Writes the data of the scene entities to the simulation."""
        # -- assets
        for articulation in self._articulations.values():
            articulation.write_data_to_sim()
        for cable_object in self._cable_objects.values():
            cable_object.write_data_to_sim()
        for deformable_object in self._deformable_objects.values():
            deformable_object.write_data_to_sim()
        for rigid_object in self._rigid_objects.values():
            rigid_object.write_data_to_sim()
        for surface_gripper in self._surface_grippers.values():
            surface_gripper.write_data_to_sim()
        for rigid_object_collection in self._rigid_object_collections.values():
            rigid_object_collection.write_data_to_sim()

    def update(self, dt: float) -> None:
        """Update the scene entities.

        Args:
            dt: The amount of time passed from last :meth:`update` call.
        """
        # Publish transforms before eager sensors read their Fabric-backed poses.
        if not self.cfg.lazy_sensor_update:
            self.sim.render_context.update_scene_state(self.sim.get_physics_step_count())

        # -- assets
        for articulation in self._articulations.values():
            articulation.update(dt)
        for cable_object in self._cable_objects.values():
            cable_object.update(dt)
        for deformable_object in self._deformable_objects.values():
            deformable_object.update(dt)
        for rigid_object in self._rigid_objects.values():
            rigid_object.update(dt)
        for rigid_object_collection in self._rigid_object_collections.values():
            rigid_object_collection.update(dt)
        for surface_gripper in self._surface_grippers.values():
            surface_gripper.update(dt)
        # -- sensors
        force_recompute = not self.cfg.lazy_sensor_update
        batched_sensors: list[SensorBase] = []
        for sensor in self._sensors.values():
            if force_recompute and getattr(sensor.cfg, "render_on_demand", False) is True:
                sensor.update(dt, force_recompute=False)  # rendered when its data is read, not on every update
            elif force_recompute and sensor.supports_batch_update:
                # Defer buffer refresh until all sensors have advanced.
                sensor.update(dt, force_recompute=False)
                batched_sensors.append(sensor)
            else:
                sensor.update(dt, force_recompute=force_recompute)

        # Process batched sensors only during eager updates.
        if batched_sensors:
            SensorBase._process_batch(batched_sensors)

    """
    Operations: Scene State.
    """

    def reset_to(
        self,
        state: dict[str, dict[str, dict[str, torch.Tensor]]],
        env_ids: Sequence[int] | None = None,
        is_relative: bool = False,
    ):
        """Resets the entities in the scene to the provided state.

        Args:
            state: The state to reset the scene entities to. Please refer to :meth:`get_state` for the format.
            env_ids: The indices of the environments to reset. Defaults to None, in which case
                all environment instances are reset.
            is_relative: If set to True, the state is considered relative to the environment origins.
                Defaults to False.
        """
        # resolve env_ids
        if env_ids is None:
            env_ids = self._ALL_INDICES
        # articulations
        for asset_name, articulation in self._articulations.items():
            asset_state = state["articulation"][asset_name]
            # root state
            root_pose = asset_state["root_pose"].clone().to(self.device)
            if is_relative:
                root_pose[:, :3] += self.env_origins[env_ids]
            root_velocity = asset_state["root_velocity"].clone().to(self.device)
            articulation.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
            articulation.write_root_velocity_to_sim_index(root_velocity=root_velocity, env_ids=env_ids)
            # joint state
            joint_position = asset_state["joint_position"].clone().to(self.device)
            joint_velocity = asset_state["joint_velocity"].clone().to(self.device)
            articulation.write_joint_position_to_sim_index(position=joint_position, env_ids=env_ids)
            articulation.write_joint_velocity_to_sim_index(velocity=joint_velocity, env_ids=env_ids)
            # FIXME: This is not generic as it assumes PD control over the joints.
            #   This assumption does not hold for effort controlled joints.
            articulation.set_joint_position_target_index(target=joint_position, env_ids=env_ids)
            articulation.set_joint_velocity_target_index(target=joint_velocity, env_ids=env_ids)
        # cable objects
        for asset_name, cable_object in self._cable_objects.items():
            asset_state = state["cable_object"][asset_name]
            segment_pose = asset_state["segment_pose"].clone().to(self.device)
            if is_relative:
                segment_pose[..., :3] += self.env_origins[env_ids, None, :]
            segment_velocity = asset_state["segment_velocity"].clone().to(self.device)
            cable_object.write_segment_pose_to_sim_index(segment_pose=segment_pose, env_ids=env_ids)
            cable_object.write_segment_velocity_to_sim_index(segment_velocity=segment_velocity, env_ids=env_ids)
        # deformable objects
        for asset_name, deformable_object in self._deformable_objects.items():
            asset_state = state["deformable_object"][asset_name]
            nodal_position = asset_state["nodal_position"].clone().to(self.device)
            if is_relative:
                nodal_position += self.env_origins[env_ids, None, :]
            nodal_velocity = asset_state["nodal_velocity"].clone().to(self.device)
            deformable_object.write_nodal_pos_to_sim(nodal_position, env_ids=env_ids)
            deformable_object.write_nodal_velocity_to_sim(nodal_velocity, env_ids=env_ids)
        # rigid objects
        for asset_name, rigid_object in self._rigid_objects.items():
            asset_state = state["rigid_object"][asset_name]
            root_pose = asset_state["root_pose"].clone().to(self.device)
            if is_relative:
                root_pose[:, :3] += self.env_origins[env_ids]
            root_velocity = asset_state["root_velocity"].clone().to(self.device)
            rigid_object.write_root_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids)
            rigid_object.write_root_velocity_to_sim_index(root_velocity=root_velocity, env_ids=env_ids)
        # rigid object collections
        for asset_name, rigid_object_collection in self._rigid_object_collections.items():
            asset_state = state["rigid_object_collection"][asset_name]
            body_pose = asset_state["body_pose"].clone().to(self.device)
            if is_relative:
                body_pose[..., :3] += self.env_origins[env_ids, None, :]
            body_velocity = asset_state["body_velocity"].clone().to(self.device)
            rigid_object_collection.write_body_pose_to_sim_index(body_poses=body_pose, env_ids=env_ids)
            rigid_object_collection.write_body_velocity_to_sim_index(body_velocities=body_velocity, env_ids=env_ids)
        # surface grippers
        for asset_name, surface_gripper in self._surface_grippers.items():
            asset_state = state["gripper"][asset_name]
            surface_gripper.set_grippers_command(asset_state, indices=env_ids)

        # write data to simulation to make sure initial state is set
        # this propagates the joint targets to the simulation
        self.write_data_to_sim()

    def get_state(self, is_relative: bool = False) -> dict[str, dict[str, dict[str, torch.Tensor]]]:
        """Returns the state of the scene entities.

        Based on the type of the entity, the state comprises of different components.

        * For an articulation, the state comprises of the root pose, root velocity, and joint position and velocity.
        * For a cable object, the state comprises of the segment pose and velocity.
        * For a deformable object, the state comprises of the nodal position and velocity.
        * For a rigid object, the state comprises of the root pose and root velocity.
        * For a rigid object collection, the state comprises of the pose and velocity of each body.

        The returned state is a dictionary with the following format:

        .. code-block:: python

            {
                "articulation": {
                    "entity_1_name": {
                        "root_pose": torch.Tensor,
                        "root_velocity": torch.Tensor,
                        "joint_position": torch.Tensor,
                        "joint_velocity": torch.Tensor,
                    },
                    "entity_2_name": {
                        "root_pose": torch.Tensor,
                        "root_velocity": torch.Tensor,
                        "joint_position": torch.Tensor,
                        "joint_velocity": torch.Tensor,
                    },
                },
                "cable_object": {
                    "entity_3_name": {
                        "segment_pose": torch.Tensor,
                        "segment_velocity": torch.Tensor,
                    }
                },
                "deformable_object": {
                    "entity_4_name": {
                        "nodal_position": torch.Tensor,
                        "nodal_velocity": torch.Tensor,
                    }
                },
                "rigid_object": {
                    "entity_5_name": {
                        "root_pose": torch.Tensor,
                        "root_velocity": torch.Tensor,
                    }
                },
                "rigid_object_collection": {
                    "entity_6_name": {
                        "body_pose": torch.Tensor,
                        "body_velocity": torch.Tensor,
                    }
                },
            }

        where ``entity_N_name`` is the name of the entity registered in the scene.

        Args:
            is_relative: If set to True, the state is considered relative to the environment origins.
                Defaults to False.

        Returns:
            A dictionary of the state of the scene entities.
        """
        state = {}
        # articulations
        state["articulation"] = {}
        for asset_name, articulation in self._articulations.items():
            asset_state = {}
            asset_state["root_pose"] = articulation.data.root_pose_w.torch.clone()
            if is_relative:
                asset_state["root_pose"][:, :3] -= self.env_origins
            asset_state["root_velocity"] = articulation.data.root_vel_w.torch.clone()
            asset_state["joint_position"] = articulation.data.joint_pos.torch.clone()
            asset_state["joint_velocity"] = articulation.data.joint_vel.torch.clone()
            state["articulation"][asset_name] = asset_state
        # cable objects
        state["cable_object"] = {}
        for asset_name, cable_object in self._cable_objects.items():
            asset_state = {}
            asset_state["segment_pose"] = cable_object.data.segment_pose_w.torch.clone()
            if is_relative:
                asset_state["segment_pose"][..., :3] -= self.env_origins[:, None, :]
            asset_state["segment_velocity"] = cable_object.data.segment_velocity_w.torch.clone()
            state["cable_object"][asset_name] = asset_state
        # deformable objects
        state["deformable_object"] = {}
        for asset_name, deformable_object in self._deformable_objects.items():
            asset_state = {}
            asset_state["nodal_position"] = deformable_object.data.nodal_pos_w.torch.clone()
            if is_relative:
                asset_state["nodal_position"] -= self.env_origins[:, None, :]
            asset_state["nodal_velocity"] = deformable_object.data.nodal_vel_w.torch.clone()
            state["deformable_object"][asset_name] = asset_state
        # rigid objects
        state["rigid_object"] = {}
        for asset_name, rigid_object in self._rigid_objects.items():
            asset_state = {}
            asset_state["root_pose"] = rigid_object.data.root_pose_w.torch.clone()
            if is_relative:
                asset_state["root_pose"][:, :3] -= self.env_origins
            asset_state["root_velocity"] = rigid_object.data.root_vel_w.torch.clone()
            state["rigid_object"][asset_name] = asset_state
        # rigid object collections
        state["rigid_object_collection"] = {}
        for asset_name, rigid_object_collection in self._rigid_object_collections.items():
            asset_state = {}
            asset_state["body_pose"] = rigid_object_collection.data.body_pose_w.torch.clone()
            if is_relative:
                asset_state["body_pose"][..., :3] -= self.env_origins[:, None, :]
            asset_state["body_velocity"] = rigid_object_collection.data.body_vel_w.torch.clone()
            state["rigid_object_collection"][asset_name] = asset_state
        # surface grippers
        state["gripper"] = {}
        for asset_name, gripper in self._surface_grippers.items():
            state["gripper"][asset_name] = wp.to_torch(gripper.state).clone()
        return state

    """
    Operations: Iteration.
    """

    def keys(self) -> list[str]:
        """Returns the keys of the scene entities.

        Returns:
            The keys of the scene entities.
        """
        all_keys = ["terrain"]
        for asset_family in [
            self._articulations,
            self._cable_objects,
            self._deformable_objects,
            self._rigid_objects,
            self._rigid_object_collections,
            self._sensors,
            self._surface_grippers,
            self._visual_materials,
            self._extras,
        ]:
            all_keys += list(asset_family.keys())
        return all_keys

    def __getitem__(self, key: str) -> Any:
        """Returns the scene entity with the given key.

        Args:
            key: The key of the scene entity.

        Returns:
            The scene entity.
        """
        if key == "terrain":
            return self._terrain

        all_keys = ["terrain"]
        # check if it is in other dictionaries
        for asset_family in [
            self._articulations,
            self._cable_objects,
            self._deformable_objects,
            self._rigid_objects,
            self._rigid_object_collections,
            self._sensors,
            self._surface_grippers,
            self._visual_materials,
            self._extras,
        ]:
            out = asset_family.get(key)
            # if found, return
            if out is not None:
                return out
            all_keys += list(asset_family.keys())
        # if not found, raise error
        raise KeyError(f"Scene entity with key '{key}' not found. Available Entities: '{all_keys}'")

    """
    Internal methods.
    """

    def _add_entities_from_cfg(self):  # noqa: C901
        """Add scene entities from the config."""
        from ..terrains.terrain_importer_cfg import TerrainImporterCfg  # noqa: PLC0415

        # Parent prototypes must exist before anything spawned below them; sensors initialize last.
        cfg_fields = InteractiveSceneCfg.__dataclass_fields__
        all_items = [(name, cfg) for name, cfg in vars(self.cfg).items() if name not in cfg_fields and cfg is not None]
        ordered_items = sorted(
            all_items,
            key=lambda item: (
                isinstance(item[1], SensorBaseCfg),
                len(sim_utils.split_path_expr(getattr(item[1], "prim_path", ""))),
            ),
        )

        for asset_name, asset_cfg in ordered_items:
            # create asset
            if isinstance(asset_cfg, TerrainImporterCfg):
                # terrains are special entities since they define environment origins
                asset_cfg.num_envs = self.cfg.num_envs
                asset_cfg.env_spacing = self.cfg.env_spacing
                self._terrain = instantiate(asset_cfg)
            elif isinstance(asset_cfg, ArticulationCfg):
                self._articulations[asset_name] = instantiate(asset_cfg, self.sim)
            elif isinstance(asset_cfg, CableObjectCfg):
                self._cable_objects[asset_name] = instantiate(asset_cfg, self.sim)
            elif isinstance(asset_cfg, DeformableObjectCfg):
                self._deformable_objects[asset_name] = instantiate(asset_cfg, self.sim)
            elif isinstance(asset_cfg, RigidObjectCfg):
                self._rigid_objects[asset_name] = instantiate(asset_cfg, self.sim)
            elif isinstance(asset_cfg, RigidObjectCollectionCfg):
                self._rigid_object_collections[asset_name] = instantiate(asset_cfg, self.sim)
            elif isinstance(asset_cfg, SurfaceGripperCfg):
                self._surface_grippers[asset_name] = instantiate(asset_cfg, self.sim)
            elif isinstance(asset_cfg, SensorBaseCfg):
                # Update target frame path(s)' regex name space for FrameTransformer
                if isinstance(asset_cfg, FrameTransformerCfg):
                    for target_frame in asset_cfg.target_frames:
                        target_frame.prim_path = cloner.expand_env_regex_ns(target_frame.prim_path, self._env_fmt)
                elif isinstance(asset_cfg, ContactSensorCfg):
                    asset_cfg.filter_prim_paths_expr = [
                        cloner.expand_env_regex_ns(p, self._env_fmt) for p in asset_cfg.filter_prim_paths_expr
                    ]
                    if hasattr(asset_cfg, "sensor_shape_prim_expr") and asset_cfg.sensor_shape_prim_expr:
                        asset_cfg.sensor_shape_prim_expr = [
                            cloner.expand_env_regex_ns(p, self._env_fmt) for p in asset_cfg.sensor_shape_prim_expr
                        ]
                    if hasattr(asset_cfg, "filter_shape_prim_expr") and asset_cfg.filter_shape_prim_expr:
                        asset_cfg.filter_shape_prim_expr = [
                            cloner.expand_env_regex_ns(p, self._env_fmt) for p in asset_cfg.filter_shape_prim_expr
                        ]
                elif isinstance(asset_cfg, VisuoTactileSensorCfg):
                    if hasattr(asset_cfg, "camera_cfg") and asset_cfg.camera_cfg is not None:
                        asset_cfg.camera_cfg.prim_path = cloner.expand_env_regex_ns(
                            asset_cfg.camera_cfg.prim_path, self._env_fmt
                        )
                    if (
                        hasattr(asset_cfg, "contact_object_prim_path_expr")
                        and asset_cfg.contact_object_prim_path_expr is not None
                    ):
                        asset_cfg.contact_object_prim_path_expr = cloner.expand_env_regex_ns(
                            asset_cfg.contact_object_prim_path_expr, self._env_fmt
                        )

                self._sensors[asset_name] = instantiate(asset_cfg, self.sim)
            elif isinstance(asset_cfg, VisualMaterialCfg):
                self._visual_materials[asset_name] = instantiate(asset_cfg, self.sim)
            elif isinstance(asset_cfg, VisualizationMarkersCfg):
                self._extras[asset_name] = instantiate(asset_cfg)
            elif isinstance(asset_cfg, AssetBaseCfg):
                self._extras[asset_name] = instantiate(asset_cfg, self.sim)
            else:
                raise ValueError(f"Unknown asset config type for {asset_name}: {asset_cfg}")
