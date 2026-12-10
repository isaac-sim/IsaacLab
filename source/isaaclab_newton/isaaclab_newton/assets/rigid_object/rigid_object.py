# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import re
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import warp as wp
from newton import ModelFlags
from newton.selection import ArticulationView

import isaaclab.utils.string as string_utils
from isaaclab.assets.rigid_object.base_rigid_object import BaseRigidObject
from isaaclab.utils.warp import ProxyArray, memory
from isaaclab.utils.warp.index_kernel import IndexKernelDispatcher
from isaaclab.utils.warp.memory import resolve_ids
from isaaclab.utils.wrench_composer import WrenchComposer

from isaaclab_newton.assets import kernels as shared_kernels

from .rigid_object_data import RigidObjectData

if TYPE_CHECKING:
    from isaaclab.assets.rigid_object.rigid_object_cfg import RigidObjectCfg
    from isaaclab.sim import SimulationContext


@wp.kernel(enable_backward=False)
def _body_variant_selection(
    selections: wp.array(dtype=Any),
    worlds: wp.array(dtype=Any),
    bodies_by_world: wp.array(dtype=wp.int32),
    bodies: wp.array(dtype=wp.int32),
    variants: wp.array(dtype=wp.int32),
):
    index = wp.tid()
    bodies[index] = bodies_by_world[wp.int32(worlds[index])]
    variants[index] = wp.int32(selections[index])


_BODY_VARIANT_SELECTION = IndexKernelDispatcher(_body_variant_selection, ("selections", "worlds"))


@wp.kernel(enable_backward=False)
def _masked_body_variant_selection(
    selections: wp.array(dtype=wp.int32),
    env_mask: wp.array(dtype=wp.bool),
    bodies_by_world: wp.array(dtype=wp.int32),
    bodies: wp.array(dtype=wp.int32),
    variants: wp.array(dtype=wp.int32),
):
    world = wp.tid()
    bodies[world] = bodies_by_world[world]
    # Newton leaves the bodies of out-of-range variants unchanged.
    variants[world] = wp.where(env_mask[world], selections[world], -1)


class RigidObject(BaseRigidObject):
    """A rigid object asset class.

    Rigid objects are assets comprising of rigid bodies. They can be used to represent dynamic objects
    such as boxes, spheres, etc. A rigid body is described by its pose, velocity and mass distribution.

    For an asset to be considered a rigid object, the root prim of the asset must have the `USD RigidBodyAPI`_
    applied to it. This API is used to define the simulation properties of the rigid body. On playing the
    simulation, the physics engine will automatically register the rigid body and create a corresponding
    rigid body handle. This handle can be accessed using the :attr:`root_view` attribute.

    .. _`USD RigidBodyAPI`: https://openusd.org/dev/api/class_usd_physics_rigid_body_a_p_i.html
    """

    cfg: RigidObjectCfg
    """Configuration instance for the rigid object."""

    __backend_name__: str = "newton"
    """The name of the backend for the rigid object."""

    is_graphable = True

    def __init__(self, cfg: RigidObjectCfg, sim: SimulationContext):
        """Initialize the rigid object.

        Args:
            cfg: A configuration instance.
            sim: The simulation the asset belongs to.
        """
        super().__init__(cfg, sim)

    """
    Properties
    """

    @property
    def data(self) -> RigidObjectData:
        return self._data

    @property
    def num_instances(self) -> int:
        return self.root_view.count

    @property
    def num_bodies(self) -> int:
        """Number of bodies in the asset.

        This is always 1 since each object is a single rigid body.
        """
        return 1

    @property
    def body_names(self) -> list[str]:
        """Ordered names of bodies in the rigid object."""
        return self.root_view.link_names

    @property
    def mesh_variant_ids(self) -> ProxyArray:
        """Selected native body-variant index for each environment."""
        if not self.is_initialized:
            raise RuntimeError("Mesh variant selection requires an initialized rigid object.")
        if self._variant_body_indices is None:
            raise NotImplementedError(
                "Reset-time mesh variant selection is unavailable for this spawner and Newton backend configuration."
            )
        selected = self.root_view.get_attribute("body_variant", self._backend_manager.backend.model)[:, 0, 0]
        return ProxyArray(selected)

    @property
    def root_view(self) -> ArticulationView:
        """Root view for the asset.

        .. note::
            Use this view with caution. It requires handling of tensors in a specific way.
        """
        return self._root_view

    @property
    def instantaneous_wrench_composer(self) -> WrenchComposer:
        """Instantaneous wrench composer.

        Returns a :class:`~isaaclab.utils.wrench_composer.WrenchComposer` instance. Wrenches added or set to this wrench
        composer are only valid for the current simulation step. At the end of the simulation step, the wrenches set
        to this object are discarded. This is useful to apply forces that change all the time, things like drag forces
        for instance.
        """
        return self._instantaneous_wrench_composer

    @property
    def permanent_wrench_composer(self) -> WrenchComposer:
        """Permanent wrench composer.

        Returns a :class:`~isaaclab.utils.wrench_composer.WrenchComposer` instance. Wrenches added or set to this wrench
        composer are persistent and are applied to the simulation at every step. This is useful to apply forces that
        are constant over a period of time, things like the thrust of a motor for instance.
        """
        return self._permanent_wrench_composer

    """
    Operations.
    """

    def reset(self, env_ids: Sequence[int] | None = None, env_mask: wp.array | None = None) -> None:
        """Reset the rigid object.

        Args:
            env_ids: Environment indices. If None, then all indices are used.
            env_mask: Environment mask. If None, then all the instances are updated. Shape is (num_instances,).
        """
        # resolve all indices
        if (env_ids is None) or (env_ids == slice(None)):
            env_ids = slice(None)
        # reset external wrench
        self._instantaneous_wrench_composer.reset(env_ids, env_mask)
        self._permanent_wrench_composer.reset(env_ids, env_mask)

    def write_mesh_variant_to_sim(
        self,
        variant_ids: torch.Tensor | wp.array,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
    ) -> None:
        """Select native geometry and inertial properties for the requested environments.

        Variant indices follow the order of the configured multi-asset spawner. Selectors must be
        signed int32/int64 Torch or Warp arrays on the asset device. Selection uses the active Warp
        stream; the caller coordinates Torch/Warp streams and keeps input storage alive until completion.
        """
        if not self.is_initialized:
            raise RuntimeError("Mesh variant selection requires an initialized rigid object.")
        if self._variant_body_indices is None:
            raise NotImplementedError(
                "Reset-time mesh variant selection is unavailable for this spawner and Newton backend configuration."
            )
        env_ids = self._resolve_env_ids(env_ids)
        selection_count = env_ids.shape[0]
        if variant_ids.shape != (selection_count,) or env_ids.shape != (selection_count,):
            raise ValueError("Mesh variants require one selection per environment index.")
        if not selection_count:
            return
        model = self._backend_manager.backend.model
        bodies = self._variant_selection_bodies[:selection_count]
        variants = self._variant_selection_ids[:selection_count]
        wp.launch(
            _BODY_VARIANT_SELECTION.select(variant_ids, env_ids),
            dim=selection_count,
            inputs=[variant_ids, env_ids, self._variant_body_indices],
            outputs=[bodies, variants],
            device=self.device,
        )
        flags = model.select_body_variants(variants, bodies=bodies)
        self._backend_manager.add_model_change(flags)
        env_mask = shared_kernels.mask_from_ids(env_ids, self._ALL_INDICES, self._ALL_ENV_MASK, self._index_env_mask)
        self._backend_manager.invalidate_body_state(env_mask, consume_mask=env_mask is self._index_env_mask)
        self.data._reset_body_com_pose_b_dependents()

    def write_mesh_variant_to_sim_mask(
        self,
        variant_ids: torch.Tensor | wp.array,
        env_mask: wp.array | None = None,
    ) -> None:
        """Select native geometry and inertial properties for the masked environments.

        Like :meth:`write_mesh_variant_to_sim`, but over a mask, so that a CUDA graph can capture it.

        .. note::
            This method expects full data: the variants of every environment, of which the masked ones are selected.

        Args:
            variant_ids: Variant ID per environment, int32, in the spawner's list order. Shape is (num_instances,).
            env_mask: Environment mask. If None, every environment is selected. Shape is (num_instances,).
        """
        if not self.is_initialized:
            raise RuntimeError("Mesh variant selection requires an initialized rigid object.")
        if self._variant_body_indices is None:
            raise NotImplementedError(
                "Reset-time mesh variant selection is unavailable for this spawner and Newton backend configuration."
            )
        if env_mask is None:
            env_mask = self._ALL_ENV_MASK
        if isinstance(variant_ids, torch.Tensor):
            variant_ids = wp.from_torch(variant_ids.to(torch.int32), dtype=wp.int32)
        if variant_ids.shape != (self.num_instances,):
            raise ValueError("Mesh variants require one selection per environment.")
        bodies, variants = self._variant_selection_bodies, self._variant_selection_ids
        wp.launch(
            _masked_body_variant_selection,
            dim=self.num_instances,
            inputs=[variant_ids, env_mask, self._variant_body_indices],
            outputs=[bodies, variants],
            device=self.device,
        )
        flags = self._backend_manager.backend.model.select_body_variants(variants, bodies=bodies)
        self._backend_manager.add_model_change(flags)
        self._backend_manager.invalidate_body_state(env_mask)
        self.data._reset_body_com_pose_b_dependents()

    def write_data_to_sim(self) -> None:
        """Write external wrench to the simulation.

        .. note::
            We write external wrench to the simulation here since this function is called before the simulation step.
            This ensures that the external wrench is applied at every simulation step.
        """
        # write external wrench
        if self._instantaneous_wrench_composer.pending or self._permanent_wrench_composer.pending:
            if self._instantaneous_wrench_composer.pending:
                composer = self._instantaneous_wrench_composer
                composer.add_raw_buffers_from(self._permanent_wrench_composer)
            else:
                composer = self._permanent_wrench_composer
            force_b, torque_b, _ = composer.get_forces_and_torques()
            wp.launch(
                shared_kernels.update_wrench_array_with_force_and_torque,
                dim=(self.num_instances, self.num_bodies),
                device=self.device,
                inputs=[
                    force_b,
                    torque_b,
                    self._data.body_link_pose_w.warp,
                    self._data._sim_bind_body_external_wrench,
                    self._ALL_ENV_MASK,
                    self._ALL_BODY_MASK,
                ],
            )
        self._instantaneous_wrench_composer.reset()

    def update(self, dt: float) -> None:
        """Updates the simulation data.

        Args:
            dt: The time step size in seconds.
        """
        self.data.update(dt)

    """
    Operations - Finders.
    """

    def find_bodies(
        self,
        name_keys: str | Sequence[str],
        preserve_order: bool = False,
        *,
        as_proxy: bool = False,
    ) -> tuple[list[int] | ProxyArray, list[str]]:
        """Find bodies in the rigid body based on the name keys.

        Please check the :func:`isaaclab.utils.string.resolve_matching_names` function for more
        information on the name matching.

        Args:
            name_keys: A regular expression or a list of regular expressions to match the body names.
            preserve_order: Whether to preserve the order of the name keys in the output. Defaults to False.
            as_proxy: Whether to return cached proxy indices. Defaults to False.

        Returns:
            Matched body indices and names.
        """
        body_ids, body_names = string_utils.resolve_matching_names(name_keys, self.body_names, preserve_order)
        resolved_ids = self._resolve_finder_indices(body_ids, domain="body", as_proxy=as_proxy, legacy_type="list")
        return resolved_ids, body_names

    """
    Operations - Write to simulation.
    """

    def write_root_pose_to_sim_index(
        self,
        *,
        root_pose: torch.Tensor | wp.array,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
        skip_forward: bool = False,
    ) -> None:
        """Set the root pose over selected environment indices into the simulation.

        The root pose comprises of the cartesian position and quaternion orientation in (x, y, z, w).

        .. note::
            This method expects partial data.

        .. note::
            May trigger per-environment FK recomputation and solver reset (Kamino) for the affected environments.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        Args:
            root_pose: Root poses in simulation frame. Shape is (len(env_ids), 7)
                or (len(env_ids),) with dtype wp.transformf.
            env_ids: Environment indices. If None, then all indices are used.
            skip_forward: Whether to skip invalidating cached data after the write. When True, the caller
                must invalidate stale cached data before reading it back. Defaults to False.
        """
        self.write_root_link_pose_to_sim_index(root_pose=root_pose, env_ids=env_ids, skip_forward=skip_forward)

    def write_root_pose_to_sim_mask(
        self,
        *,
        root_pose: torch.Tensor | wp.array,
        env_mask: wp.array | None = None,
        skip_forward: bool = False,
    ) -> None:
        """Set the root pose over selected environment mask into the simulation.

        .. note::
            This method expects full data.

        .. note::
            May trigger per-environment FK recomputation and solver reset (Kamino) for the affected environments.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        Args:
            root_pose: Root poses in simulation frame. Shape is (num_instances, 7)
                or (num_instances,) with dtype wp.transformf.
            env_mask: Environment mask. If None, then all the instances are updated. Shape is (num_instances,).
            skip_forward: Whether to skip invalidating cached data after the write. When True, the caller
                must invalidate stale cached data before reading it back. Defaults to False.
        """
        self.write_root_link_pose_to_sim_mask(root_pose=root_pose, env_mask=env_mask, skip_forward=skip_forward)

    def write_root_velocity_to_sim_index(
        self,
        *,
        root_velocity: torch.Tensor | wp.array,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
        skip_forward: bool = False,
    ) -> None:
        """Set the root center of mass velocity over selected environment indices into the simulation.

        The velocity comprises linear velocity (x, y, z) and angular velocity (x, y, z) in that order.

        .. note::
            This sets the velocity of the root's center of mass rather than the root's frame.

        .. note::
            This method expects partial data.

        .. note::
            May trigger per-environment FK recomputation and solver reset (Kamino) for the affected environments.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        Args:
            root_velocity: Root center of mass velocities in simulation world frame. Shape is (len(env_ids), 6)
                or (len(env_ids),) with dtype wp.spatial_vectorf.
            env_ids: Environment indices. If None, then all indices are used.
            skip_forward: Whether to skip invalidating cached data after the write. When True, the caller
                must invalidate stale cached data before reading it back. Defaults to False.
        """
        self.write_root_com_velocity_to_sim_index(
            root_velocity=root_velocity, env_ids=env_ids, skip_forward=skip_forward
        )

    def write_root_velocity_to_sim_mask(
        self,
        *,
        root_velocity: torch.Tensor | wp.array,
        env_mask: wp.array | None = None,
        skip_forward: bool = False,
    ) -> None:
        """Set the root center of mass velocity over selected environment mask into the simulation.

        .. note::
            This method expects full data.

        .. note::
            May trigger per-environment FK recomputation and solver reset (Kamino) for the affected environments.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        Args:
            root_velocity: Root center of mass velocities in simulation world frame. Shape is (num_instances, 6)
                or (num_instances,) with dtype wp.spatial_vectorf.
            env_mask: Environment mask. If None, then all the instances are updated. Shape is (num_instances,).
            skip_forward: Whether to skip invalidating cached data after the write. When True, the caller
                must invalidate stale cached data before reading it back. Defaults to False.
        """
        self.write_root_com_velocity_to_sim_mask(
            root_velocity=root_velocity, env_mask=env_mask, skip_forward=skip_forward
        )

    def write_root_link_pose_to_sim_index(
        self,
        *,
        root_pose: torch.Tensor | wp.array,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
        skip_forward: bool = False,
    ) -> None:
        """Set the root link pose over selected environment indices into the simulation.

        The root pose comprises of the cartesian position and quaternion orientation in (x, y, z, w).

        .. note::
            This method expects partial data.

        .. note::
            May trigger per-environment FK recomputation and solver reset (Kamino) for the affected environments.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        Args:
            root_pose: Root link poses in simulation frame. Shape is (len(env_ids), 7)
                or (len(env_ids),) with dtype wp.transformf.
            env_ids: Environment indices. If None, then all indices are used.
            skip_forward: Whether to skip invalidating cached data after the write. When True, the caller
                must invalidate stale cached data before reading it back. Defaults to False.
        """
        # resolve all indices
        env_ids = self._resolve_env_ids(env_ids)
        self.assert_shape_and_dtype(root_pose, (env_ids.shape[0],), wp.transformf, "root_pose")
        wp.launch(
            shared_kernels.set_root_link_pose_to_sim_index_kernel(env_ids),
            dim=env_ids.shape[0],
            inputs=[root_pose, env_ids],
            outputs=[self.data._sim_bind_root_link_pose_w],
            device=self.device,
        )
        # Nonfloating root bindings write model.joint_X_p, not state.joint_q.
        if self._backend_manager.backend.solver is not None and not self.root_view.is_floating_base:
            self._backend_manager.add_model_change(ModelFlags.JOINT_PROPERTIES)
        # Let the data class handle the invalidation of pose-dependent properties.
        if not skip_forward:
            self.data._reset_pose()
            self._invalidate_fk_index(env_ids)

    def write_root_link_pose_to_sim_mask(
        self,
        *,
        root_pose: torch.Tensor | wp.array,
        env_mask: wp.array | None = None,
        skip_forward: bool = False,
    ) -> None:
        """Set the root link pose over selected environment mask into the simulation.

        The root pose comprises of the cartesian position and quaternion orientation in (x, y, z, w).

        .. note::
            This method expects full data.

        .. note::
            May trigger per-environment FK recomputation and solver reset (Kamino) for the affected environments.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        Args:
            root_pose: Root poses in simulation frame. Shape is (num_instances, 7)
                or (num_instances,) with dtype wp.transformf.
            env_mask: Environment mask. If None, then all the instances are updated. Shape is (num_instances,).
            skip_forward: Whether to skip invalidating cached data after the write. When True, the caller
                must invalidate stale cached data before reading it back. Defaults to False.
        """
        if env_mask is None:
            env_mask = self._ALL_ENV_MASK
        self.assert_shape_and_dtype_mask(root_pose, (env_mask,), wp.transformf, "root_pose")

        wp.launch(
            shared_kernels.set_root_link_pose_to_sim_mask,
            dim=root_pose.shape[0],
            inputs=[root_pose, env_mask],
            outputs=[self.data._sim_bind_root_link_pose_w],
            device=self.device,
        )
        if self._backend_manager.backend.solver is not None and not self.root_view.is_floating_base:
            self._backend_manager.add_model_change(ModelFlags.JOINT_PROPERTIES)
        # Let the data class handle the invalidation of pose-dependent properties.
        if not skip_forward:
            self.data._reset_pose()
            self._backend_manager.invalidate_fk(articulation_ids=self.root_view.articulation_ids, env_mask=env_mask)

    def write_root_com_pose_to_sim_index(
        self,
        *,
        root_pose: torch.Tensor | wp.array,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
        skip_forward: bool = False,
    ) -> None:
        """Set the root center of mass pose over selected environment indices into the simulation.

        The root pose comprises of the cartesian position and quaternion orientation in (x, y, z, w).
        The COM axes are aligned with the link frame, so the quaternion sets the link orientation.
        These axes need not coincide with the principal axes of inertia.

        .. note::
            This method expects partial data.

        .. note::
            May trigger per-environment FK recomputation and solver reset (Kamino) for the affected environments.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        Args:
            root_pose: Root center of mass poses in simulation frame. Shape is (len(env_ids), 7)
                or (len(env_ids),) with dtype wp.transformf.
            env_ids: Environment indices. If None, then all indices are used.
            skip_forward: Whether to skip invalidating cached data after the write. When True, the caller
                must invalidate stale cached data before reading it back. Defaults to False.
        """
        # resolve all indices
        env_ids = self._resolve_env_ids(env_ids)
        self.assert_shape_and_dtype(root_pose, (env_ids.shape[0],), wp.transformf, "root_pose")
        # Note: we are doing a single launch for faster performance. Prior versions would call
        # write_root_link_pose_to_sim after this.
        wp.launch(
            shared_kernels.set_root_com_pose_to_sim_index_kernel(env_ids),
            dim=env_ids.shape[0],
            inputs=[root_pose, self.data.body_com_pos_b, env_ids],
            outputs=[self.data._sim_bind_root_link_pose_w],
            device=self.device,
        )
        if self._backend_manager.backend.solver is not None and not self.root_view.is_floating_base:
            self._backend_manager.add_model_change(ModelFlags.JOINT_PROPERTIES)
        # Let the data class handle the invalidation of pose-dependent properties.
        if not skip_forward:
            self.data._reset_pose()
            self._invalidate_fk_index(env_ids)

    def write_root_com_pose_to_sim_mask(
        self,
        *,
        root_pose: torch.Tensor | wp.array,
        env_mask: wp.array | None = None,
        skip_forward: bool = False,
    ) -> None:
        """Set the root center of mass pose over selected environment mask into the simulation.

        The root pose comprises of the cartesian position and quaternion orientation in (x, y, z, w).
        The COM axes are aligned with the link frame, so the quaternion sets the link orientation.
        These axes need not coincide with the principal axes of inertia.

        .. note::
            This method expects full data.

        .. note::
            May trigger per-environment FK recomputation and solver reset (Kamino) for the affected environments.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        Args:
            root_pose: Root center of mass poses in simulation frame. Shape is (num_instances, 7)
                or (num_instances,) with dtype wp.transformf.
            env_mask: Environment mask. If None, then all the instances are updated. Shape is (num_instances,).
            skip_forward: Whether to skip invalidating cached data after the write. When True, the caller
                must invalidate stale cached data before reading it back. Defaults to False.
        """
        if env_mask is None:
            env_mask = self._ALL_ENV_MASK
        self.assert_shape_and_dtype_mask(root_pose, (env_mask,), wp.transformf, "root_pose")
        wp.launch(
            shared_kernels.set_root_com_pose_to_sim_mask,
            dim=root_pose.shape[0],
            inputs=[root_pose, self.data.body_com_pos_b, env_mask],
            outputs=[self.data._sim_bind_root_link_pose_w],
            device=self.device,
        )
        if self._backend_manager.backend.solver is not None and not self.root_view.is_floating_base:
            self._backend_manager.add_model_change(ModelFlags.JOINT_PROPERTIES)
        # Let the data class handle the invalidation of pose-dependent properties.
        if not skip_forward:
            self.data._reset_pose()
            self._backend_manager.invalidate_fk(articulation_ids=self.root_view.articulation_ids, env_mask=env_mask)

    def write_root_com_velocity_to_sim_index(
        self,
        *,
        root_velocity: torch.Tensor | wp.array,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
        skip_forward: bool = False,
    ) -> None:
        """Set the root center of mass velocity over selected environment indices into the simulation.

        The velocity comprises linear velocity (x, y, z) and angular velocity (x, y, z) in that order.

        .. note::
            This sets the velocity of the root's center of mass rather than the root's frame.

        .. note::
            This method expects partial data.

        .. note::
            May trigger per-environment FK recomputation and solver reset (Kamino) for the affected environments.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        Args:
            root_velocity: Root center of mass velocities in simulation world frame.
                Shape is (len(env_ids), 6) or (num_instances, 6),
                or (len(env_ids),) / (num_instances,) with dtype wp.spatial_vectorf.
            env_ids: Environment indices. If None, then all indices are used.
            skip_forward: Whether to skip invalidating cached data after the write. When True, the caller
                must invalidate stale cached data before reading it back. Defaults to False.
        """
        # resolve all indices
        env_ids = self._resolve_env_ids(env_ids)
        self.assert_shape_and_dtype(root_velocity, (env_ids.shape[0],), wp.spatial_vectorf, "root_velocity")
        wp.launch(
            shared_kernels.set_root_com_velocity_to_sim_index_kernel(env_ids),
            dim=env_ids.shape[0],
            inputs=[root_velocity, env_ids, 1],
            outputs=[self.data._sim_bind_root_com_vel_w, self.data.body_com_acc_w],
            device=self.device,
        )
        # Let the data class handle the invalidation of velocity-dependent properties.
        if not skip_forward:
            self.data._reset_velocity()
            self._invalidate_fk_index(env_ids)

    def write_root_com_velocity_to_sim_mask(
        self,
        *,
        root_velocity: torch.Tensor | wp.array,
        env_mask: wp.array | None = None,
        skip_forward: bool = False,
    ) -> None:
        """Set the root center of mass velocity over selected environment mask into the simulation.

        The velocity comprises linear velocity (x, y, z) and angular velocity (x, y, z) in that order.

        .. note::
            This sets the velocity of the root's center of mass rather than the root's frame.

        .. note::
            This method expects full data.

        .. note::
            May trigger per-environment FK recomputation and solver reset (Kamino) for the affected environments.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        Args:
            root_velocity: Root center of mass velocities in simulation world frame. Shape is (num_instances, 6)
                or (num_instances,) with dtype wp.spatial_vectorf.
            env_mask: Environment mask. If None, then all the instances are updated. Shape is (num_instances,).
            skip_forward: Whether to skip invalidating cached data after the write. When True, the caller
                must invalidate stale cached data before reading it back. Defaults to False.
        """
        if env_mask is None:
            env_mask = self._ALL_ENV_MASK
        self.assert_shape_and_dtype_mask(root_velocity, (env_mask,), wp.spatial_vectorf, "root_velocity")
        wp.launch(
            shared_kernels.set_root_com_velocity_to_sim_mask,
            dim=root_velocity.shape[0],
            inputs=[root_velocity, env_mask, 1],
            outputs=[self.data._sim_bind_root_com_vel_w, self.data.body_com_acc_w],
            device=self.device,
        )
        # Let the data class handle the invalidation of velocity-dependent properties.
        if not skip_forward:
            self.data._reset_velocity()
            self._backend_manager.invalidate_fk(articulation_ids=self.root_view.articulation_ids, env_mask=env_mask)

    def write_root_link_velocity_to_sim_index(
        self,
        *,
        root_velocity: torch.Tensor | wp.array,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
        skip_forward: bool = False,
    ) -> None:
        """Set the root link velocity over selected environment indices into the simulation.

        The velocity comprises linear velocity (x, y, z) and angular velocity (x, y, z) in that order.

        .. note::
            This sets the velocity of the root's frame rather than the root's center of mass.

        .. note::
            This method expects partial data or full data.

        .. note::
            May trigger per-environment FK recomputation and solver reset (Kamino) for the affected environments.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        Args:
            root_velocity: Root frame velocities in simulation world frame.
                Shape is (len(env_ids), 6) or (len(env_ids),) with dtype wp.spatial_vectorf.
            env_ids: Environment indices. If None, then all indices are used.
            skip_forward: Whether to skip invalidating cached data after the write. When True, the caller
                must invalidate stale cached data before reading it back. Defaults to False.
        """
        # resolve all indices
        env_ids = self._resolve_env_ids(env_ids)
        self.assert_shape_and_dtype(root_velocity, (env_ids.shape[0],), wp.spatial_vectorf, "root_velocity")
        # Note: we are doing a single launch for faster performance. Prior versions would do multiple launches.
        wp.launch(
            shared_kernels.set_root_link_velocity_to_sim_index_kernel(env_ids),
            dim=env_ids.shape[0],
            inputs=[root_velocity, self.data.body_com_pos_b, self.data._sim_bind_root_link_pose_w, env_ids, 1],
            outputs=[self.data._sim_bind_root_com_vel_w, self.data.body_com_acc_w],
            device=self.device,
        )
        # Let the data class handle the invalidation of velocity-dependent properties.
        if not skip_forward:
            self.data._reset_velocity()
            self._invalidate_fk_index(env_ids)

    def write_root_link_velocity_to_sim_mask(
        self,
        *,
        root_velocity: torch.Tensor | wp.array,
        env_mask: wp.array | None = None,
        skip_forward: bool = False,
    ) -> None:
        """Set the root link velocity over selected environment mask into the simulation.

        The velocity comprises linear velocity (x, y, z) and angular velocity (x, y, z) in that order.

        .. note::
            This sets the velocity of the root's frame rather than the root's center of mass.

        .. note::
            This method expects full data.

        .. note::
            May trigger per-environment FK recomputation and solver reset (Kamino) for the affected environments.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        Args:
            root_velocity: Root frame velocities in simulation world frame. Shape is (num_instances, 6)
                or (num_instances,) with dtype wp.spatial_vectorf.
            env_mask: Environment mask. If None, then all the instances are updated. Shape is (num_instances,).
            skip_forward: Whether to skip invalidating cached data after the write. When True, the caller
                must invalidate stale cached data before reading it back. Defaults to False.
        """
        if env_mask is None:
            env_mask = self._ALL_ENV_MASK
        self.assert_shape_and_dtype_mask(root_velocity, (env_mask,), wp.spatial_vectorf, "root_velocity")
        wp.launch(
            shared_kernels.set_root_link_velocity_to_sim_mask,
            dim=root_velocity.shape[0],
            inputs=[root_velocity, self.data.body_com_pos_b, self.data._sim_bind_root_link_pose_w, env_mask, 1],
            outputs=[self.data._sim_bind_root_com_vel_w, self.data.body_com_acc_w],
            device=self.device,
        )
        # Let the data class handle the invalidation of velocity-dependent properties.
        if not skip_forward:
            self.data._reset_velocity()
            self._backend_manager.invalidate_fk(articulation_ids=self.root_view.articulation_ids, env_mask=env_mask)

    def invalidate_state_mask(self, *, env_mask: wp.array | None = None) -> None:
        """Invalidate the cached data derived from the root state of the masked worlds, and schedule their forward
        kinematics.

        Args:
            env_mask: Environment mask. If None, then all the instances are invalidated. Shape is (num_instances,).
        """
        if env_mask is None:
            env_mask = self._ALL_ENV_MASK
        self.data._reset_pose()
        self.data._reset_velocity()
        self._backend_manager.invalidate_fk(articulation_ids=self.root_view.articulation_ids, env_mask=env_mask)

    """
    Operations - Setters.
    """

    def set_masses_index(
        self,
        *,
        masses: torch.Tensor | wp.array,
        body_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
    ) -> None:
        """Set masses of all bodies using indices.

        .. note::
            This method expects partial data.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        Args:
            masses: Masses of all bodies. Shape is (len(env_ids), len(body_ids)).
            body_ids: The body indices to set the masses for. Defaults to None (all bodies).
            env_ids: The environment indices to set the masses for. Defaults to None (all environments).
        """
        # resolve all indices
        env_ids = self._resolve_env_ids(env_ids)
        body_ids = self._resolve_body_ids(body_ids)
        self.assert_shape_and_dtype(masses, (env_ids.shape[0], body_ids.shape[0]), wp.float32, "masses")
        wp.launch(
            shared_kernels.write_body_mass_and_inverse_index_kernel(env_ids, body_ids),
            dim=(env_ids.shape[0], body_ids.shape[0]),
            inputs=[
                masses,
                env_ids,
                body_ids,
                self._ALL_BODY_INDICES,
                False,
                self.data._sim_bind_body_inertia,
            ],
            outputs=[
                self.data._sim_bind_body_mass,
                self.data._sim_bind_body_mass,
                self.data._sim_bind_body_inv_mass,
                self.data._sim_bind_body_inv_inertia,
            ],
            device=self.device,
        )
        # tell the physics engine that some of the body properties have been updated
        self._backend_manager.add_model_change(ModelFlags.BODY_INERTIAL_PROPERTIES)

    def set_masses_mask(
        self,
        *,
        masses: torch.Tensor | wp.array,
        body_mask: wp.array | None = None,
        env_mask: wp.array | None = None,
    ) -> None:
        """Set masses of all bodies using masks.

        .. note::
            This method expects full data.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        Args:
            masses: Masses of all bodies. Shape is (num_instances, num_bodies).
            body_mask: Body mask. If None, then all bodies are used.
            env_mask: Environment mask. If None, then all the instances are updated. Shape is (num_instances,).
        """
        # resolve masks
        if env_mask is None:
            env_mask = self._ALL_ENV_MASK
        if body_mask is None:
            body_mask = self._ALL_BODY_MASK
        self.assert_shape_and_dtype_mask(masses, (env_mask, body_mask), wp.float32, "masses")
        wp.launch(
            shared_kernels.write_body_mass_and_inverse_mask,
            dim=(env_mask.shape[0], body_mask.shape[0]),
            inputs=[
                masses,
                env_mask,
                body_mask,
                self._ALL_BODY_INDICES,
                False,
                self.data._sim_bind_body_inertia,
            ],
            outputs=[
                self.data._sim_bind_body_mass,
                self.data._sim_bind_body_mass,
                self.data._sim_bind_body_inv_mass,
                self.data._sim_bind_body_inv_inertia,
            ],
            device=self.device,
        )
        # tell the physics engine that some of the body properties have been updated
        self._backend_manager.add_model_change(ModelFlags.BODY_INERTIAL_PROPERTIES)

    def set_coms_index(
        self,
        *,
        coms: torch.Tensor | wp.array,
        body_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
    ) -> None:
        """Set center of mass position of all bodies using indices.

        .. note::
            This method expects partial data.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        .. caution::
            Unlike the PhysX version of this method, this method does not set the center of mass orientation.
            Only the position is set. This is because Newton considers the center of mass orientation to always be
            aligned with the body frame.

        Args:
            coms: Center of mass position of all bodies. Shape is (len(env_ids), len(body_ids), 3).
                Poses with a trailing dimension of 7 (dtype wp.transformf) are also accepted; their
                orientation is ignored.
            body_ids: The body indices to set the center of mass pose for. Defaults to None (all bodies).
            env_ids: The environment indices to set the center of mass pose for. Defaults to None (all environments).
        """
        # resolve all indices
        env_ids = memory.resolve_1d_indices(self._resolve_env_ids(env_ids))
        body_ids = memory.resolve_1d_indices(self._resolve_body_ids(body_ids))
        coms = shared_kernels.com_positions(coms)
        self.assert_shape_and_dtype(coms, (env_ids.shape[0], body_ids.shape[0]), wp.vec3f, "coms")
        selected = wp.indexedarray(self.data.body_com_pos_b.warp, [env_ids, body_ids])
        values = wp.from_torch(coms, dtype=wp.vec3f) if isinstance(coms, torch.Tensor) else coms
        wp.copy(selected, values)
        self.data._reset_body_com_pose_b_dependents()
        # tell the physics engine that some of the body properties have been updated
        self._backend_manager.add_model_change(ModelFlags.BODY_INERTIAL_PROPERTIES)

    def set_coms_mask(
        self,
        *,
        coms: torch.Tensor | wp.array,
        body_mask: wp.array | None = None,
        env_mask: wp.array | None = None,
    ) -> None:
        """Set center of mass position of all bodies using masks.

        .. note::
            This method expects full data.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        .. caution::
            Unlike the PhysX version of this method, this method does not set the center of mass orientation.
            Only the position is set. This is because Newton considers the center of mass orientation to always be
            aligned with the body frame.

        Args:
            coms: Center of mass position of all bodies. Shape is (num_instances, num_bodies, 3).
                Poses with a trailing dimension of 7 (dtype wp.transformf) are also accepted; their
                orientation is ignored.
            body_mask: Body mask. If None, then all bodies are used.
            env_mask: Environment mask. If None, then all the instances are updated. Shape is (num_instances,).
        """
        # resolve masks
        if env_mask is None:
            env_mask = self._ALL_ENV_MASK
        if body_mask is None:
            body_mask = self._ALL_BODY_MASK
        coms = shared_kernels.com_positions(coms)
        self.assert_shape_and_dtype_mask(coms, (env_mask, body_mask), wp.vec3f, "coms")
        wp.launch(
            memory.make_masked_copy(wp.vec3f, 2),
            dim=(env_mask.shape[0], body_mask.shape[0]),
            inputs=[coms, env_mask, body_mask],
            outputs=[self.data.body_com_pos_b],
            device=self.device,
        )
        self.data._reset_body_com_pose_b_dependents()
        # tell the physics engine that some of the body properties have been updated
        self._backend_manager.add_model_change(ModelFlags.BODY_INERTIAL_PROPERTIES)

    def set_inertias_index(
        self,
        *,
        inertias: torch.Tensor | wp.array,
        body_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
    ) -> None:
        """Set inertias of all bodies using indices.

        .. note::
            This method expects partial data.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        Args:
            inertias: Inertias of all bodies. Shape is (len(env_ids), len(body_ids), 9).
            body_ids: The body indices to set the inertias for. Defaults to None (all bodies).
            env_ids: The environment indices to set the inertias for. Defaults to None (all environments).
        """
        # resolve all indices
        env_ids = self._resolve_env_ids(env_ids)
        body_ids = self._resolve_body_ids(body_ids)
        self.assert_shape_and_dtype(inertias, (env_ids.shape[0], body_ids.shape[0], 9), wp.float32, "inertias")
        wp.launch(
            shared_kernels.write_body_inertia_and_inverse_index_kernel(env_ids, body_ids),
            dim=(env_ids.shape[0], body_ids.shape[0]),
            inputs=[
                inertias,
                env_ids,
                body_ids,
                self._ALL_BODY_INDICES,
                False,
                self.data._sim_bind_body_mass,
            ],
            outputs=[
                self.data._sim_bind_body_inertia,
                self.data._sim_bind_body_inertia,
                self.data._sim_bind_body_inv_mass,
                self.data._sim_bind_body_inv_inertia,
            ],
            device=self.device,
        )
        # tell the physics engine that some of the body properties have been updated
        self._backend_manager.add_model_change(ModelFlags.BODY_INERTIAL_PROPERTIES)

    def set_inertias_mask(
        self,
        *,
        inertias: torch.Tensor | wp.array,
        body_mask: wp.array | None = None,
        env_mask: wp.array | None = None,
    ) -> None:
        """Set inertias of all bodies using masks.

        .. note::
            This method expects full data.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        Args:
            inertias: Inertias of all bodies. Shape is (num_instances, num_bodies, 9).
            body_mask: Body mask. If None, then all bodies are used.
            env_mask: Environment mask. If None, then all the instances are updated. Shape is (num_instances,).
        """
        # resolve masks
        if env_mask is None:
            env_mask = self._ALL_ENV_MASK
        if body_mask is None:
            body_mask = self._ALL_BODY_MASK
        self.assert_shape_and_dtype_mask(inertias, (env_mask, body_mask), wp.float32, "inertias", trailing_dims=(9,))
        wp.launch(
            shared_kernels.write_body_inertia_and_inverse_mask,
            dim=(env_mask.shape[0], body_mask.shape[0]),
            inputs=[
                inertias,
                env_mask,
                body_mask,
                self._ALL_BODY_INDICES,
                False,
                self.data._sim_bind_body_mass,
            ],
            outputs=[
                self.data._sim_bind_body_inertia,
                self.data._sim_bind_body_inertia,
                self.data._sim_bind_body_inv_mass,
                self.data._sim_bind_body_inv_inertia,
            ],
            device=self.device,
        )
        # tell the physics engine that some of the body properties have been updated
        self._backend_manager.add_model_change(ModelFlags.BODY_INERTIAL_PROPERTIES)

    def set_materials_mask(
        self,
        *,
        static_friction: torch.Tensor | wp.array,
        dynamic_friction: torch.Tensor | wp.array,
        restitution: torch.Tensor | wp.array,
        body_mask: wp.array | None = None,
        env_mask: wp.array | None = None,
    ) -> None:
        """Set the friction and restitution of the collision shapes of all bodies using masks.

        Newton has one friction coefficient, the static friction, so ``dynamic_friction`` is unused. The write runs
        on the device, so graphed pipelines can capture it.

        .. note::
            This method expects full data.

        Args:
            static_friction: Static friction coefficients of all bodies. Shape is (num_instances, num_bodies).
            dynamic_friction: Unused. Shape is (num_instances, num_bodies).
            restitution: Restitution coefficients of all bodies. Shape is (num_instances, num_bodies).
            body_mask: Body mask. If None, then all bodies are used. Shape is (num_bodies,).
            env_mask: Environment mask. If None, then all the instances are updated. Shape is (num_instances,).

        Raises:
            ValueError: If the solver shares materials across worlds, like Kamino with its own collision detection.
        """
        if self._backend_manager.shares_materials:
            raise ValueError("The solver shares materials across worlds, so they cannot be set per world.")
        if env_mask is None:
            env_mask = self._ALL_ENV_MASK
        if body_mask is None:
            body_mask = self._ALL_BODY_MASK
        self.assert_shape_and_dtype_mask(static_friction, (env_mask, body_mask), wp.float32, "static_friction")
        self.assert_shape_and_dtype_mask(restitution, (env_mask, body_mask), wp.float32, "restitution")
        wp.launch(
            shared_kernels.write_body_materials_to_shapes_mask,
            dim=self._shape_friction.shape,
            inputs=[static_friction, restitution, env_mask, body_mask, self._shape_body],
            outputs=[self._shape_friction, self._shape_restitution],
            device=self.device,
        )
        self._backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)

    @property
    def num_shapes(self) -> int:
        """Number of collision shapes of each instance, over all its bodies, in the order of the Newton model."""
        return self._shape_friction.shape[1]

    def set_shape_materials_mask(
        self,
        *,
        static_friction: torch.Tensor | wp.array,
        dynamic_friction: torch.Tensor | wp.array,
        restitution: torch.Tensor | wp.array,
        body_mask: wp.array | None = None,
        env_mask: wp.array | None = None,
    ) -> None:
        """Set the friction and restitution of each collision shape of the masked bodies using masks.

        Newton has one friction coefficient, the static friction, so ``dynamic_friction`` is unused. Shapes follow the
        order of the Newton model. The write runs on the device, so graphed pipelines can capture it.

        .. note::
            This method expects full data.

        Args:
            static_friction: Static friction coefficients of all shapes. Shape is (num_instances, num_shapes).
            dynamic_friction: Unused. Shape is (num_instances, num_shapes).
            restitution: Restitution coefficients of all shapes. Shape is (num_instances, num_shapes).
            body_mask: Mask of the bodies whose shapes are updated. If None, then all bodies are used.
                Shape is (num_bodies,).
            env_mask: Environment mask. If None, then all the instances are updated. Shape is (num_instances,).

        Raises:
            ValueError: If the solver shares materials across worlds, like Kamino with its own collision detection.
        """
        if self._backend_manager.shares_materials:
            raise ValueError("The solver shares materials across worlds, so they cannot be set per world.")
        env_mask = self._ALL_ENV_MASK if env_mask is None else env_mask
        body_mask = self._ALL_BODY_MASK if body_mask is None else body_mask
        for name, values in (("static_friction", static_friction), ("restitution", restitution)):
            self.assert_shape_and_dtype(values, (self.num_instances, self.num_shapes), wp.float32, name)
        wp.launch(
            shared_kernels.write_shape_materials_mask,
            dim=self._shape_friction.shape,
            inputs=[static_friction, restitution, env_mask, body_mask, self._shape_body],
            outputs=[self._shape_friction, self._shape_restitution],
            device=self.device,
        )
        self._backend_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)

    """
    Internal helper.
    """

    def _initialize_impl(self):
        model = self._backend_manager.backend.model
        self._root_view = ArticulationView(model, re.compile(self.cfg.prim_path + r"(?:/.*)?"), verbose=False)
        if self._root_view.link_count != 1 or self._root_view.articulation_ids.shape[1] != 1:
            raise RuntimeError(f"Expected one rigid body per object at '{self.cfg.prim_path}'.")
        self._variant_body_indices = None
        if self.num_mesh_variants > 1:
            articulation_starts = model.articulation_start.numpy()
            joint_children = model.joint_child.numpy()
            body_indices = joint_children[articulation_starts[self._root_view.articulation_ids.numpy().ravel()]]
            self._variant_body_indices = wp.array(body_indices, dtype=wp.int32, device=self.device)

        # container for data access
        self._data = RigidObjectData(self.root_view, self.device, backend_manager=self._backend_manager)

        # create buffers
        self._create_buffers()
        # process configuration
        self._process_cfg()
        # update the rigid body data
        self.update(0.0)
        # Let the rigid object data know that it is fully instantiated and ready to use.
        self.data.is_primed = True

    def _shape_material_bindings(self) -> tuple[wp.array, wp.array]:
        """Return the friction and restitution of the asset's shapes in the Newton model, per world and shape."""
        if not self._root_view.shape_count:
            empty = wp.zeros((self.num_instances, 0), dtype=wp.float32, device=self.device)
            return empty, empty
        model = self._backend_manager.backend.model
        attributes = ("shape_material_mu", "shape_material_restitution")
        return tuple(self._root_view.get_attribute(attribute, model)[:, 0] for attribute in attributes)

    def _create_buffers(self):
        """Create buffers for storing data."""
        # constants
        self._ALL_INDICES = wp.array(np.arange(self.num_instances, dtype=np.int32), device=self.device)
        self._ALL_ENV_MASK = wp.ones((self.num_instances,), dtype=wp.bool, device=self.device)
        self._index_env_mask = wp.zeros((self.num_instances,), dtype=wp.bool, device=self.device)
        self._ALL_BODY_INDICES = wp.array(np.arange(self.num_bodies, dtype=np.int32), device=self.device)
        self._ALL_BODY_MASK = wp.ones((self.num_bodies,), dtype=wp.bool, device=self.device)
        if self._variant_body_indices is not None:
            self._variant_selection_bodies = wp.empty(self.num_instances, dtype=wp.int32, device=self.device)
            self._variant_selection_ids = wp.empty(self.num_instances, dtype=wp.int32, device=self.device)

        # external wrench composer
        # a captured step records wrench work only once forces are written, so it is captured again then
        invalidate_graph = self._backend_manager.backend.invalidate_graph
        self._instantaneous_wrench_composer = WrenchComposer(self, on_first_use=invalidate_graph)
        self._permanent_wrench_composer = WrenchComposer(self, on_first_use=invalidate_graph)

        # shape materials; every shape belongs to the one body
        self._shape_friction, self._shape_restitution = self._shape_material_bindings()
        self._shape_body = wp.zeros(self._shape_friction.shape[1], dtype=wp.int32, device=self.device)

        # set information about rigid body into data
        self._data.body_names = self.body_names

    def _process_cfg(self) -> None:
        """Post processing of configuration parameters."""
        # default state
        # -- root state
        # note: we cast to tuple to avoid torch/numpy type mismatch.
        default_root_pose = tuple(self.cfg.init_state.pos) + tuple(self.cfg.init_state.rot)
        default_root_vel = tuple(self.cfg.init_state.lin_vel) + tuple(self.cfg.init_state.ang_vel)
        default_root_pose = np.tile(np.array(default_root_pose, dtype=np.float32), (self.num_instances, 1))
        default_root_vel = np.tile(np.array(default_root_vel, dtype=np.float32), (self.num_instances, 1))
        self._data.default_root_pose = wp.array(default_root_pose, dtype=wp.transformf, device=self.device)
        self._data.default_root_vel = wp.array(default_root_vel, dtype=wp.spatial_vectorf, device=self.device)

    def _invalidate_fk_index(self, env_ids: wp.array | torch.Tensor) -> None:
        """Schedule FK for env_ids through a scratch mask that the invalidation clears as it reads it."""
        env_mask = shared_kernels.mask_from_ids(env_ids, self._ALL_INDICES, self._ALL_ENV_MASK, self._index_env_mask)
        self._backend_manager.invalidate_fk(
            env_mask, self.root_view.articulation_ids, consume_mask=env_mask is self._index_env_mask
        )

    def _resolve_env_ids(self, env_ids: Sequence[int] | torch.Tensor | wp.array | None) -> wp.array | torch.Tensor:
        """Resolve environment indices to a warp array or tensor.

        Args:
            env_ids: Environment indices. If None, then all indices are used.

        Returns:
            A warp array of environment indices or a tensor of environment indices.
        """
        return resolve_ids(ids=env_ids, all_ids=self._ALL_INDICES)

    def _resolve_body_ids(self, body_ids: Sequence[int] | torch.Tensor | wp.array | None) -> wp.array | torch.Tensor:
        """Resolve body indices to a warp array or tensor.

        Args:
            body_ids: Body indices. If None, then all indices are used.

        Returns:
            A warp array of body indices or a tensor of body indices.
        """
        return resolve_ids(ids=body_ids, all_ids=self._ALL_BODY_INDICES)

    """
    Internal simulation callbacks.
    """

    def _invalidate_initialize_callback(self, event):
        """Invalidates the scene elements."""
        # call parent
        super()._invalidate_initialize_callback(event)
        # set all existing views to None to invalidate them
        self._root_view = None
        self._variant_body_indices = None
        self._variant_selection_bodies = None
        self._variant_selection_ids = None

    def write_root_state_to_sim(self, root_state: torch.Tensor, env_ids: Sequence[int] | torch.Tensor | None = None):
        """Deprecated, same as :meth:`write_root_link_pose_to_sim_index` and
        :meth:`write_root_com_velocity_to_sim_index`."""
        warnings.warn(
            "The function 'write_root_state_to_sim' will be deprecated in a future release. Please"
            " use 'write_root_link_pose_to_sim_index' and 'write_root_com_velocity_to_sim_index' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if isinstance(root_state, wp.array):
            raise ValueError("The root state must be a torch tensor, not a warp array.")
        self.write_root_link_pose_to_sim_index(root_pose=root_state[:, :7], env_ids=env_ids)
        self.write_root_com_velocity_to_sim_index(root_velocity=root_state[:, 7:], env_ids=env_ids)

    def write_root_com_state_to_sim(
        self, root_state: torch.Tensor, env_ids: Sequence[int] | torch.Tensor | None = None
    ):
        """Deprecated, same as :meth:`write_root_com_pose_to_sim_index` and
        :meth:`write_root_com_velocity_to_sim_index`."""
        warnings.warn(
            "The function 'write_root_com_state_to_sim' will be deprecated in a future release. Please"
            " use 'write_root_com_pose_to_sim_index' and 'write_root_com_velocity_to_sim_index' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if isinstance(root_state, wp.array):
            raise ValueError("The root state must be a torch tensor, not a warp array.")
        self.write_root_com_pose_to_sim_index(root_pose=root_state[:, :7], env_ids=env_ids)
        self.write_root_com_velocity_to_sim_index(root_velocity=root_state[:, 7:], env_ids=env_ids)

    def write_root_link_state_to_sim(
        self, root_state: torch.Tensor, env_ids: Sequence[int] | torch.Tensor | None = None
    ):
        """Deprecated, same as :meth:`write_root_link_pose_to_sim_index` and
        :meth:`write_root_link_velocity_to_sim_index`."""
        warnings.warn(
            "The function 'write_root_link_state_to_sim' will be deprecated in a future release. Please"
            " use 'write_root_link_pose_to_sim_index' and 'write_root_link_velocity_to_sim_index' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        if isinstance(root_state, wp.array):
            raise ValueError("The root state must be a torch tensor, not a warp array.")
        self.write_root_link_pose_to_sim_index(root_pose=root_state[:, :7], env_ids=env_ids)
        self.write_root_link_velocity_to_sim_index(root_velocity=root_state[:, 7:], env_ids=env_ids)
