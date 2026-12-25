# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Backend implementations of MDP event terms for Newton."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import torch
import warp as wp
from newton import ModelFlags

from isaaclab.envs.mdp.events import _GravityRandomization, _randomize_prop_by_op
from isaaclab.envs.mdp.visual_events import _compile_distribution
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils import math as math_utils

from ... import assets
from ...assets.mpm_object.mpm_object_data import MATERIAL_PARAMETERS

if TYPE_CHECKING:
    from newton import Model

    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.sim import SimulationContext


def rigid_body_material_bindings(
    asset: RigidObject | Articulation, body_ids: Sequence[int] | slice, model: Model
) -> tuple[wp.array, wp.array, torch.Tensor]:
    """Bind the friction and restitution of an asset's collision shapes in Newton's model.

    Args:
        asset: The asset.
        body_ids: The bodies whose shapes to select, in public articulation order.
        model: Newton's model.

    Returns:
        The friction and restitution of every shape of the asset, of shape ``(num_instances, num_shapes)``, and the
        indices along their shape axis of the shapes of the ``body_ids`` bodies, on the CPU.
    """
    friction = asset.root_view.get_attribute("shape_material_mu", model)[:, 0]
    restitution = asset.root_view.get_attribute("shape_material_restitution", model)[:, 0]
    if isinstance(asset, assets.Articulation) and body_ids != slice(None):
        # The view's shape axis follows the model's shape order, which is not grouped by body,
        # so select each backend body's own shape indices.
        body_shapes = asset.root_view.body_shapes
        backend_body_ids = asset.map_body_ids_to_backend(body_ids)
        shape_indices_list = [shape_id for body_id in backend_body_ids for shape_id in body_shapes[body_id]]
        shape_indices = torch.tensor(shape_indices_list, dtype=torch.long)
    else:
        shape_indices = torch.arange(friction.shape[1], dtype=torch.long)
    return friction, restitution, shape_indices


class RigidBodyMaterialWriter:
    """Masked writes of the friction and restitution of the collision shapes of an asset's bodies to Newton's model.

    The writes take every world and select the masked ones on the device, so that CUDA graphs can capture them.
    """

    def __init__(self, sim: SimulationContext, asset: RigidObject | Articulation, body_ids: Sequence[int]) -> None:
        """Bind the materials of the shapes of the ``body_ids`` bodies.

        Args:
            sim: The simulation.
            asset: The asset.
            body_ids: The bodies whose shapes to write, in public articulation order.
        """
        self._manager = sim.backend_manager
        friction, restitution, shape_indices = rigid_body_material_bindings(
            asset, body_ids, self._manager.backend.model
        )
        self.num_shapes = friction.shape[1]
        """The number of collision shapes of the asset."""
        self._bindings = (wp.to_torch(friction), wp.to_torch(restitution))
        self._shape_indices = shape_indices.to(asset.device)

    def write_mask(self, friction: torch.Tensor, restitution: torch.Tensor, env_mask: torch.Tensor) -> None:
        """Write the friction and restitution of the bodies' shapes in the masked worlds.

        Args:
            friction: The friction of every shape of the asset. Shape is (num_instances, num_shapes).
            restitution: The restitution of every shape of the asset. Shape is (num_instances, num_shapes).
            env_mask: The worlds to write. Shape is (num_instances,).
        """
        shapes = self._shape_indices
        for binding, values in zip(self._bindings, (friction, restitution)):
            binding[:, shapes] = torch.where(env_mask[:, None], values[:, shapes], binding[:, shapes])
        self._manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


class randomize_rigid_body_material(ManagerTermBase):
    """Sample friction and restitution per shape.

    Newton uses one friction coefficient, so ``dynamic_friction_range``, ``num_buckets``,
    and ``make_consistent`` are ignored.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        """Initialize the asset bindings and sampling state.

        Args:
            cfg: Event configuration.
            env: Environment owning this term.
        """
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        asset: RigidObject | Articulation = env.scene[asset_cfg.name]

        self.asset = asset
        self.asset_cfg = asset_cfg
        self._newton_manager = env.sim.backend_manager

        self._static_friction_range = cfg.params["static_friction_range"]
        self._restitution_range = cfg.params["restitution_range"]

        model = self._newton_manager.backend.model
        self._friction_binding, self._restitution_binding, self._shape_indices = rigid_body_material_bindings(
            asset, asset_cfg.body_ids, model
        )

        self._contact_bindings = []
        for parameter, attribute in (
            ("contact_stiffness_range", "shape_material_ke"),
            ("contact_damping_range", "shape_material_kd"),
        ):
            value_range = cfg.params.get(parameter)
            if value_range is not None:
                binding = asset._root_view.get_attribute(attribute, model)[:, 0]
                self._contact_bindings.append((binding, value_range))

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice | None,
        static_friction_range: tuple[float, float],
        dynamic_friction_range: tuple[float, float],
        restitution_range: tuple[float, float],
        num_buckets: int,
        asset_cfg: SceneEntityCfg,
        make_consistent: bool = False,
    ) -> None:
        """Sample friction and restitution for the selected shapes.

        Args:
            env: Environment owning this term.
            env_ids: Environment selection. None selects all environments.
            static_friction_range: Friction bounds captured at construction.
            dynamic_friction_range: Unused; Newton has a single friction coefficient.
            restitution_range: Restitution bounds captured at construction.
            num_buckets: Unused; Newton samples continuous values.
            asset_cfg: Asset and body selection resolved at construction.
            make_consistent: Unused; Newton has a single friction coefficient.
        """
        device = env.device
        if env_ids is None:
            env_ids = slice(None)
        env_rows = env_ids if isinstance(env_ids, slice) else env_ids[:, None]

        num_shapes = len(self._shape_indices)
        shape_idx = self._shape_indices.to(device)

        friction_range = torch.tensor(self._static_friction_range, device=device)
        restitution_range_t = torch.tensor(self._restitution_range, device=device)
        friction_view = wp.to_torch(self._friction_binding)
        restitution_view = wp.to_torch(self._restitution_binding)

        num_envs = len(range(env.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        friction_samples = math_utils.sample_uniform(
            friction_range[0], friction_range[1], (num_envs, num_shapes), device=device
        )
        restitution_samples = math_utils.sample_uniform(
            restitution_range_t[0], restitution_range_t[1], (num_envs, num_shapes), device=device
        )
        friction_view[env_rows, shape_idx] = friction_samples
        restitution_view[env_rows, shape_idx] = restitution_samples

        for binding, value_range in self._contact_bindings:
            values = wp.to_torch(binding)
            values[env_rows, shape_idx] = math_utils.sample_uniform(*value_range, (num_envs, num_shapes), device=device)

        self._newton_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


class randomize_rigid_body_collider_offsets(ManagerTermBase):
    """Newton backend implementation for collider offset randomization.

    Maps PhysX concepts to Newton's geometry properties:

    - ``rest_offset`` -> ``shape_margin`` (Newton margin)
    - ``contact_offset`` -> ``shape_gap`` (Newton gap = contact_offset - margin)

    See the `Newton collision schema`_ for details.

    .. _Newton collision schema: https://newton-physics.github.io/newton/latest/concepts/collisions.html
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        """Initialize the asset bindings and sampling state.

        Args:
            cfg: Event configuration.
            env: Environment owning this term.
        """
        super().__init__(cfg, env)
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        asset: RigidObject | Articulation = env.scene[asset_cfg.name]

        self.asset = asset
        self._newton_manager = env.sim.backend_manager

        model = self._newton_manager.backend.model
        self._sim_bind_shape_margin = asset._root_view.get_attribute("shape_margin", model)[:, 0]  # type: ignore
        self._sim_bind_shape_gap = asset._root_view.get_attribute("shape_gap", model)[:, 0]  # type: ignore

        self.default_margin = wp.to_torch(self._sim_bind_shape_margin).clone()
        self.default_gap = wp.to_torch(self._sim_bind_shape_gap).clone()

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice | None,
        asset_cfg: SceneEntityCfg,
        rest_offset_distribution_params: tuple[float, float] | None = None,
        contact_offset_distribution_params: tuple[float, float] | None = None,
        distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
    ) -> None:
        """Sample offsets and translate them to Newton margins and gaps.

        Args:
            env: Environment owning this term.
            env_ids: Environment selection; None selects all environments.
            asset_cfg: Asset selection; collider randomization operates on every body.
            rest_offset_distribution_params: Rest offset distribution parameters [m].
            contact_offset_distribution_params: Contact offset distribution parameters [m].
            distribution: Sampling distribution for the offsets.
        """
        if env_ids is None:
            env_ids = slice(None)

        margin_view = wp.to_torch(self._sim_bind_shape_margin)

        if rest_offset_distribution_params is not None:
            margin = self.default_margin.clone()
            margin = _randomize_prop_by_op(
                margin,
                rest_offset_distribution_params,
                None,
                slice(None),
                operation="abs",
                distribution=distribution,
            )
            self.default_margin[env_ids] = margin[env_ids]
            margin_view[env_ids] = margin[env_ids]
        if contact_offset_distribution_params is not None:
            current_margin = self.default_margin
            contact_offset = torch.zeros_like(self.default_gap)
            contact_offset = _randomize_prop_by_op(
                contact_offset,
                contact_offset_distribution_params,
                None,
                slice(None),
                operation="abs",
                distribution=distribution,
            )
            gap = torch.clamp(contact_offset - current_margin, min=0.0)
            self.default_gap[env_ids] = gap[env_ids]
            gap_view = wp.to_torch(self._sim_bind_shape_gap)
            gap_view[env_ids] = gap[env_ids]
        if rest_offset_distribution_params is not None or contact_offset_distribution_params is not None:
            self._newton_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


class randomize_physics_scene_gravity(_GravityRandomization):
    """Randomize selected Newton worlds, leaving the global world unchanged.

    Add and scale start from configured gravity each call. Distribution is fixed at
    construction; distribution parameters [m/s^2] may change at runtime.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        """Initialize gravity sampling for the active simulation.

        Args:
            cfg: Event configuration.
            env: Environment owning this term.
        """
        super().__init__(cfg, env, device=env.device)
        self._manager = env.sim.backend_manager

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice | None,
        gravity_distribution_params: tuple[list[float], list[float]],
        operation: Literal["add", "scale", "abs"],
        distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
    ) -> None:
        """Sample and set gravity.

        Args:
            env: Environment owning this term.
            env_ids: Environment selection; None selects all environments.
            gravity_distribution_params: Distribution parameters [m/s^2] for add/abs, dimensionless for scale.
            operation: Apply absolute values, add to the baseline, or scale the baseline.
            distribution: Sampling distribution; gravity terms cache this at construction.
        """
        model = self._manager.backend.model
        if model is None or model.gravity is None:
            raise RuntimeError("Newton model is not initialized. Cannot randomize gravity.")
        # The trailing global-world row is not an environment.
        gravity = wp.to_torch(model.gravity)[: env.num_envs]
        rows = slice(None) if env_ids is None else env_ids
        self._sample_gravity(gravity, rows, gravity_distribution_params, operation)
        self._manager.add_model_change(ModelFlags.MODEL_PROPERTIES)


class randomize_visual_shape(ManagerTermBase):
    """Sample one color per selected link and write Newton shape storage on device."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        channels = cfg.params["channels"]
        if tuple(channels) != ("color",):
            raise NotImplementedError("Newton per-shape randomization currently supports only the 'color' channel.")
        asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        asset = env.scene[asset_cfg.name]
        if isinstance(asset_cfg.body_ids, slice):
            ids = range(asset.num_bodies)[asset_cfg.body_ids]
        else:
            ids = asset_cfg.body_ids
        self._writer = env.sim.backend_manager.create_visual_shape_color_writer(asset, tuple(ids))
        self._sample = _compile_distribution(channels["color"], env.device)
        self._all_env_ids = torch.arange(env.num_envs, dtype=torch.int32, device=self._writer.device)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice | None,
        asset_cfg: SceneEntityCfg,
        channels: dict[str, tuple | dict],
    ) -> None:
        del asset_cfg, channels
        if env_ids is None:
            env_ids = slice(None)
        selected = self._all_env_ids[env_ids] if isinstance(env_ids, slice) else env_ids.to(dtype=torch.int32)
        model = env.sim.backend_manager.backend.model
        if self._writer.model is not model:
            self._writer.rebind(model)
        self._writer(self._sample((len(selected), self._writer.body_count)), selected)


@configclass
class MPMMaterialRangesCfg:
    """Bounds for fields of :class:`~isaaclab_newton.sim.spawners.mpm.MPMParticleMaterialCfg`."""

    uniform: dict[str, tuple[float, float]] = {}
    """Uniform bounds. Density and Young's modulus must be positive."""

    log_uniform: dict[str, tuple[float, float]] = {}
    """Positive bounds in physical units for fields sampled uniformly in log space."""

    def validate_config(self) -> None:
        """Require one valid range per randomized field."""
        if not self.uniform and not self.log_uniform:
            raise ValueError("Expected at least one MPM material parameter.")
        if overlap := self.uniform.keys() & self.log_uniform.keys():
            raise ValueError(f"Multiple distributions for MPM material parameters {overlap}.")
        fields = self.uniform | self.log_uniform
        bounds = torch.tensor(list(fields.values()), dtype=torch.float32, device="cpu")
        for name, (low, high) in zip(fields, bounds.tolist(), strict=True):
            if name not in MATERIAL_PARAMETERS:
                raise ValueError(f"Unknown MPM material parameter {name!r}; expected one of {MATERIAL_PARAMETERS}.")
            positive = name in self.log_uniform or name in ("density", "young_modulus")
            if not (-math.inf < low <= high < math.inf) or (positive and low <= 0):
                raise ValueError(f"Invalid MPM material range for {name!r}: {(low, high)}.")


class randomize_mpm_material(ManagerTermBase):
    """Draw each material field once per selected environment and broadcast it to its particles.

    Density changes particle masses at fixed radius and leaves kinematic particles unchanged.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self.asset = env.scene[cfg.params["asset_cfg"].name]
        if not isinstance(self.asset, assets.MPMObject):
            raise TypeError(f"Expected an MPMObject, got {type(self.asset).__name__}.")

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice | None,
        asset_cfg: SceneEntityCfg,
        ranges: MPMMaterialRangesCfg,
    ) -> None:
        """Sample the current ranges in a single draw and write compact rows in selection order."""
        if self.asset.num_instances != env.num_envs:
            env_ids = self.asset.instance_ids(env_ids)
            if env_ids.numel() == 0:
                return
        elif env_ids is None:
            env_ids = slice(None)
        count = len(range(env.num_envs)[env_ids]) if isinstance(env_ids, slice) else len(env_ids)
        bounds = ranges.uniform | {name: (math.log(lo), math.log(hi)) for name, (lo, hi) in ranges.log_uniform.items()}
        values = math_utils.sample_uniform_from_ranges(bounds, tuple(bounds), count, self.device).float()
        if ranges.log_uniform:
            values[:, len(ranges.uniform) :].exp_()
        material = dict(zip(bounds, values.split(1, dim=1), strict=True))
        # Consume Torch temporaries on their producer stream and order subsequent Warp reads after the scatter.
        stream = wp.stream_from_torch(torch.cuda.current_stream(values.device)) if values.is_cuda else None
        with wp.ScopedStream(stream, sync_exit=True):
            self.asset.set_material_index(material=material, env_ids=env_ids)


def zero_final_obs_on_solver_fault(env: ManagerBasedRLEnv, env_ids: torch.Tensor | slice) -> None:
    """Zero complete terminal observation rows for solver-faulted worlds, including history.

    Configure as the first reset event, before any event rewrites physics state and refreshes the
    lazy fault query. Acts on all flagged rows in ``extras["final_obs"]`` when final observations are
    enabled. Normal environment reset clears the affected observation histories.
    """
    final_obs = env.extras.get("final_obs")
    if final_obs is None:
        return
    faults = wp.to_torch(env.sim.backend_manager.get_non_finite_worlds())
    for group in final_obs.values():
        for data in group.values() if isinstance(group, dict) else (group,):
            data.masked_fill_(faults.reshape((-1,) + (1,) * (data.ndim - 1)), 0.0)
