# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""OVPhysX-backed RigidObject implementation."""

from __future__ import annotations

import re
import warnings
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp

from pxr import Usd, UsdPhysics

from isaaclab import cloner
from isaaclab.assets.rigid_object.base_rigid_object import BaseRigidObject
from isaaclab.assets.rigid_object.rigid_object_cfg import RigidObjectCfg
from isaaclab.sim.utils.queries import path_expr_to_glob, resolve_matching_prims_from_source
from isaaclab.utils.buffers import reset_timestamps
from isaaclab.utils.string import resolve_matching_names
from isaaclab.utils.warp import ProxyArray, memory
from isaaclab.utils.warp.memory import resolve_1d_mask, resolve_ids
from isaaclab.utils.wrench_composer import WrenchComposer

from isaaclab_ov import tensor_types as TT
from isaaclab_ov.assets import kernels as shared_kernels
from isaaclab_ov.assets.kernels import _body_wrench_to_world

from ...sim.views.ovphysx_view import OvPhysxView
from .rigid_object_data import RigidObjectData

if TYPE_CHECKING:
    from isaaclab.sim import SimulationContext


class RigidObject(BaseRigidObject):
    """A rigid object asset class.

    Rigid objects are assets comprising of rigid bodies. They can be used to represent dynamic objects
    such as boxes, spheres, etc. A rigid body is described by its pose, velocity and mass distribution.

    For an asset to be considered a rigid object, the root prim of the asset must have the `USD RigidBodyAPI`_
    applied to it. This API is used to define the simulation properties of the rigid body. On playing the
    simulation, the physics engine will automatically register the rigid body and create a corresponding
    rigid body handle. State is read and written through ovphysx ``TensorBinding`` objects acquired from
    the :class:`~isaaclab_ov.physics.OvPhysxManager`. Only free (non-articulated) rigid bodies are
    supported; prims under an ``ArticulationRootAPI`` should use
    :class:`~isaaclab_ov.assets.articulation.Articulation` instead.

    .. _`USD RigidBodyAPI`: https://openusd.org/dev/api/class_usd_physics_rigid_body_a_p_i.html
    """

    cfg: RigidObjectCfg
    """Configuration instance for the rigid object."""

    __backend_name__: str = "ovphysx"
    """The name of the backend for the rigid object."""

    def __init__(self, cfg: RigidObjectCfg, sim: SimulationContext):
        """Initialize the rigid object.

        Args:
            cfg: A configuration instance.
            sim: The simulation the asset belongs to.
        """
        super().__init__(cfg, sim)
        # The binding manager is created in ``_initialize_impl``; it owns all
        # TensorBinding creation, caching, and the CPU/GPU device policy.
        self._root_view: OvPhysxView | None = None

    """
    Properties
    """

    @property
    def data(self) -> RigidObjectData:
        return self._data

    @property
    def num_instances(self) -> int:
        return self._num_instances

    @property
    def num_bodies(self) -> int:
        """Number of bodies in the asset.

        This is always 1 since each object is a single rigid body.
        """
        return self._num_bodies

    @property
    def body_names(self) -> list[str]:
        """Ordered names of bodies in the rigid object."""
        return self._body_names

    @property
    def root_view(self) -> OvPhysxView:
        """Root view for the asset.

        On OVPhysX this is an :class:`~isaaclab_ov.sim.views.OvPhysxView`: a
        string-keyed binding manager over the per-tensor-type ``TensorBinding`` handles,
        rather than the single opaque view object used by the PhysX and Newton backends.
        Address attributes by their lowercased ``TensorType`` name (e.g.
        ``root_view.get_attribute("rigid_body_pose")``) or by the
        :class:`~isaaclab_ov.tensor_types.TensorType` member itself. For high-level
        state access (instance counts, prim paths, transforms), prefer the
        :attr:`num_instances`, :attr:`body_names`, and
        :attr:`~RigidObjectData.root_link_pose_w` accessors instead.

        .. note::
            Use this view with caution. It requires handling of tensors in a specific way.
        """
        return self._root_view

    @property
    def instantaneous_wrench_composer(self) -> WrenchComposer | None:
        """Instantaneous wrench composer.

        Returns a :class:`~isaaclab.utils.wrench_composer.WrenchComposer` instance. Wrenches added or set to this wrench
        composer are only valid for the current simulation step. At the end of the simulation step, the wrenches set
        to this object are discarded. This is useful to apply forces that change all the time, things like drag forces
        for instance.
        """
        return self._instantaneous_wrench_composer

    @property
    def permanent_wrench_composer(self) -> WrenchComposer | None:
        """Permanent wrench composer.

        Returns a :class:`~isaaclab.utils.wrench_composer.WrenchComposer` instance. Wrenches added or set to this wrench
        composer are persistent and are applied to the simulation at every step. This is useful to apply forces that
        are constant over a period of time, things like the thrust of a motor for instance.
        """
        return self._permanent_wrench_composer

    """
    Operations.
    """

    def reset(
        self, env_ids: Sequence[int] | torch.Tensor | wp.array | None = None, env_mask: wp.array | None = None
    ) -> None:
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

    def write_data_to_sim(self) -> None:
        """Write external wrench to the simulation.

        .. note::
            We write external wrench to the simulation here since this function is called before the simulation step.
            This ensures that the external wrench is applied at every simulation step.
        """
        inst = self._instantaneous_wrench_composer
        perm = self._permanent_wrench_composer
        if not inst.active and not perm.active:
            return
        if inst.active:
            if perm.active:
                inst.add_raw_buffers_from(perm)
            composer = inst
        else:
            composer = perm
        force_in, torque_in, is_global = composer.get_forces_and_torques()

        poses = self._data.body_link_pose_w.warp  # (N, 1) wp.transformf
        wp.launch(
            _body_wrench_to_world,
            dim=(self._num_instances, 1),
            inputs=[force_in, torque_in, poses, is_global],
            outputs=[self._wrench_buf],
            device=self._device,
        )
        self._root_view.set_attribute(TT.RIGID_BODY_WRENCH, self._wrench_buf_flat)
        inst.reset()

    def update(self, dt: float) -> None:
        """Updates the simulation data.

        Args:
            dt: The time step size in seconds.
        """
        self._data.update(dt)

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
        body_ids, body_names = resolve_matching_names(name_keys, self._body_names, preserve_order)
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

        Inputs are validated for all selected bodies. PhysX derives kinematic velocity from motion,
        so kinematic bodies keep their simulated and cached velocities.

        .. note::
            This sets the velocity of the root's center of mass rather than the root's frame.

        .. note::
            This method expects partial data.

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

        Inputs are validated for all selected bodies. PhysX derives kinematic velocity from motion,
        so kinematic bodies keep their simulated and cached velocities.

        .. note::
            This method expects full data.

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
        env_ids = self._resolve_env_ids(env_ids)
        self.assert_shape_and_dtype(root_pose, (env_ids.shape[0],), wp.transformf, "root_pose")
        sim_env_ids = self._sim_env_ids_view(env_ids.shape[0])
        wp.launch(
            shared_kernels.set_root_link_pose_to_sim_index_kernel(env_ids),
            dim=env_ids.shape[0],
            inputs=[root_pose, env_ids],
            outputs=[self.data._root_link_pose_w.data, sim_env_ids],
            device=self._device,
        )
        # Invalidate dependent timestamps.
        if not skip_forward:
            self.data._reset_pose()
        # Push cache to the wheel via an indexed write.
        self._root_view.set_attribute(
            TT.RIGID_BODY_POSE, self.data._root_link_pose_w.data.view(wp.float32), indices=sim_env_ids
        )
        self._backend_manager._scene_data_backend.transforms_timestamp += 1

    def write_root_link_pose_to_sim_mask(
        self, *, root_pose: torch.Tensor | wp.array, env_mask: wp.array | None = None, skip_forward: bool = False
    ) -> None:
        """Set the root link pose over selected environment mask into the simulation.

        The root pose comprises of the cartesian position and quaternion orientation in (x, y, z, w).

        .. note::
            This method expects full data.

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
        env_mask_wp = self._resolve_env_mask(env_mask)
        self.assert_shape_and_dtype(root_pose, (self._num_instances,), wp.transformf, "root_pose")
        wp.launch(
            shared_kernels.set_root_link_pose_to_sim_mask,
            dim=self._num_instances,
            inputs=[root_pose, env_mask_wp],
            outputs=[self.data._root_link_pose_w.data],
            device=self._device,
        )
        if not skip_forward:
            self.data._reset_pose()
        self._root_view.set_attribute(
            TT.RIGID_BODY_POSE, self.data._root_link_pose_w.data.view(wp.float32), mask=env_mask_wp
        )
        self._backend_manager._scene_data_backend.transforms_timestamp += 1

    def write_root_com_pose_to_sim_index(
        self,
        *,
        root_pose: torch.Tensor | wp.array,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
        skip_forward: bool = False,
    ) -> None:
        """Set the root center of mass pose over selected environment indices into the simulation.

        The root pose comprises of the cartesian position and quaternion orientation in (x, y, z, w).
        The orientation is the orientation of the principal axes of inertia.

        .. note::
            This method expects partial data.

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
        env_ids = self._resolve_env_ids(env_ids)
        self.assert_shape_and_dtype(root_pose, (env_ids.shape[0],), wp.transformf, "root_pose")
        sim_env_ids = self._sim_env_ids_view(env_ids.shape[0])
        wp.launch(
            shared_kernels.set_root_com_pose_to_sim_index_kernel(env_ids),
            dim=env_ids.shape[0],
            inputs=[root_pose, self.data.body_com_pose_b, env_ids],
            outputs=[self.data.root_com_pose_w, self.data._root_link_pose_w.data, sim_env_ids],
            device=self._device,
        )
        if not skip_forward:
            self.data._reset_pose(from_link=False)
        self._root_view.set_attribute(
            TT.RIGID_BODY_POSE, self.data._root_link_pose_w.data.view(wp.float32), indices=sim_env_ids
        )
        self._backend_manager._scene_data_backend.transforms_timestamp += 1

    def write_root_com_pose_to_sim_mask(
        self, *, root_pose: torch.Tensor | wp.array, env_mask: wp.array | None = None, skip_forward: bool = False
    ) -> None:
        """Set the root center of mass pose over selected environment mask into the simulation.

        The root pose comprises of the cartesian position and quaternion orientation in (x, y, z, w).
        The orientation is the orientation of the principal axes of inertia.

        .. note::
            This method expects full data.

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
        env_mask_wp = self._resolve_env_mask(env_mask)
        self.assert_shape_and_dtype(root_pose, (self._num_instances,), wp.transformf, "root_pose")
        wp.launch(
            shared_kernels.set_root_com_pose_to_sim_mask,
            dim=self._num_instances,
            inputs=[root_pose, self.data.body_com_pose_b, env_mask_wp],
            outputs=[self.data.root_com_pose_w, self.data._root_link_pose_w.data],
            device=self._device,
        )
        if not skip_forward:
            self.data._reset_pose(from_link=False)
        self._root_view.set_attribute(
            TT.RIGID_BODY_POSE, self.data._root_link_pose_w.data.view(wp.float32), mask=env_mask_wp
        )
        self._backend_manager._scene_data_backend.transforms_timestamp += 1

    def write_root_com_velocity_to_sim_index(
        self,
        *,
        root_velocity: torch.Tensor | wp.array,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
        skip_forward: bool = False,
    ) -> None:
        """Set the root center of mass velocity over selected environment indices into the simulation.

        The velocity comprises linear velocity (x, y, z) and angular velocity (x, y, z) in that order.

        Inputs are validated for all selected bodies. PhysX derives kinematic velocity from motion,
        so kinematic bodies keep their simulated and cached velocities.

        .. note::
            This sets the velocity of the root's center of mass rather than the root's frame.

        .. note::
            This method expects partial data.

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
        env_ids = self._resolve_env_ids(env_ids)
        self.assert_shape_and_dtype(root_velocity, (env_ids.shape[0],), wp.spatial_vectorf, "root_velocity")
        if self._is_kinematic:
            return
        if self._dynamic_mask is not None:
            mask = self._stage_indexed_velocity(root_velocity, env_ids)
            self.write_root_com_velocity_to_sim_mask(
                root_velocity=self._velocity_values, env_mask=mask, skip_forward=skip_forward
            )
            return
        sim_env_ids = self._sim_env_ids_view(env_ids.shape[0])
        wp.launch(
            shared_kernels.set_root_com_velocity_to_sim_index_kernel(env_ids),
            dim=env_ids.shape[0],
            inputs=[root_velocity, env_ids, 1],
            outputs=[self.data._root_com_vel_w.data, self.data.body_com_acc_w, sim_env_ids],
            device=self._device,
        )
        # Invalidate dependent timestamps.
        if not skip_forward:
            self.data._reset_velocity()
        self._root_view.set_attribute(
            TT.RIGID_BODY_VELOCITY, self.data._root_com_vel_w.data.view(wp.float32), indices=sim_env_ids
        )

    def write_root_com_velocity_to_sim_mask(
        self,
        *,
        root_velocity: torch.Tensor | wp.array,
        env_mask: wp.array | None = None,
        skip_forward: bool = False,
    ) -> None:
        """Set the root center of mass velocity over selected environment mask into the simulation.

        The velocity comprises linear velocity (x, y, z) and angular velocity (x, y, z) in that order.

        Inputs are validated for all selected bodies. PhysX derives kinematic velocity from motion,
        so kinematic bodies keep their simulated and cached velocities.

        .. note::
            This sets the velocity of the root's center of mass rather than the root's frame.

        .. note::
            This method expects full data.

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
        env_mask_wp = self._resolve_env_mask(env_mask)
        self.assert_shape_and_dtype(root_velocity, (self._num_instances,), wp.spatial_vectorf, "root_velocity")
        if self._is_kinematic:
            return
        env_mask_wp = self._dynamic_velocity_mask(env_mask_wp)
        wp.launch(
            shared_kernels.set_root_com_velocity_to_sim_mask,
            dim=self._num_instances,
            inputs=[root_velocity, env_mask_wp, 1],
            outputs=[self.data._root_com_vel_w.data, self.data.body_com_acc_w],
            device=self._device,
        )
        if not skip_forward:
            self.data._reset_velocity()
        self._root_view.set_attribute(
            TT.RIGID_BODY_VELOCITY, self.data._root_com_vel_w.data.view(wp.float32), mask=env_mask_wp
        )

    def write_root_link_velocity_to_sim_index(
        self,
        *,
        root_velocity: torch.Tensor | wp.array,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
        skip_forward: bool = False,
    ) -> None:
        """Set the root link velocity over selected environment indices into the simulation.

        The velocity comprises linear velocity (x, y, z) and angular velocity (x, y, z) in that order.

        Inputs are validated for all selected bodies. PhysX derives kinematic velocity from motion,
        so kinematic bodies keep their simulated and cached velocities.

        .. note::
            This sets the velocity of the root's frame rather than the root's center of mass.

        .. note::
            This method expects partial data.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        Args:
            root_velocity: Root frame velocities in simulation world frame. Shape is (len(env_ids), 6)
                or (len(env_ids),) with dtype wp.spatial_vectorf.
            env_ids: Environment indices. If None, then all indices are used.
            skip_forward: Whether to skip invalidating cached data after the write. When True, the caller
                must invalidate stale cached data before reading it back. Defaults to False.
        """
        env_ids = self._resolve_env_ids(env_ids)
        self.assert_shape_and_dtype(root_velocity, (env_ids.shape[0],), wp.spatial_vectorf, "root_velocity")
        if self._is_kinematic:
            return
        if self._dynamic_mask is not None:
            mask = self._stage_indexed_velocity(root_velocity, env_ids)
            self.write_root_link_velocity_to_sim_mask(
                root_velocity=self._velocity_values, env_mask=mask, skip_forward=skip_forward
            )
            return
        sim_env_ids = self._sim_env_ids_view(env_ids.shape[0])
        wp.launch(
            shared_kernels.set_root_link_velocity_to_sim_index_kernel(env_ids),
            dim=env_ids.shape[0],
            inputs=[
                root_velocity,
                self.data.body_com_pose_b,
                self.data.root_link_pose_w,
                env_ids,
                1,  # num_bodies is always 1 for RigidObject
            ],
            outputs=[
                self.data.root_link_vel_w,
                self.data._root_com_vel_w.data,
                self.data.body_com_acc_w,
                sim_env_ids,
            ],
            device=self._device,
        )
        if not skip_forward:
            self.data._reset_velocity(from_com=False)
        self._root_view.set_attribute(
            TT.RIGID_BODY_VELOCITY, self.data._root_com_vel_w.data.view(wp.float32), indices=sim_env_ids
        )

    def write_root_link_velocity_to_sim_mask(
        self,
        *,
        root_velocity: torch.Tensor | wp.array,
        env_mask: wp.array | None = None,
        skip_forward: bool = False,
    ) -> None:
        """Set the root link velocity over selected environment mask into the simulation.

        The velocity comprises linear velocity (x, y, z) and angular velocity (x, y, z) in that order.

        Inputs are validated for all selected bodies. PhysX derives kinematic velocity from motion,
        so kinematic bodies keep their simulated and cached velocities.

        .. note::
            This sets the velocity of the root's frame rather than the root's center of mass.

        .. note::
            This method expects full data.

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
        env_mask_wp = self._resolve_env_mask(env_mask)
        self.assert_shape_and_dtype(root_velocity, (self._num_instances,), wp.spatial_vectorf, "root_velocity")
        if self._is_kinematic:
            return
        env_mask_wp = self._dynamic_velocity_mask(env_mask_wp)
        wp.launch(
            shared_kernels.set_root_link_velocity_to_sim_mask,
            dim=self._num_instances,
            inputs=[root_velocity, self.data.body_com_pose_b, self.data.root_link_pose_w, env_mask_wp, 1],
            outputs=[self.data.root_link_vel_w, self.data._root_com_vel_w.data, self.data.body_com_acc_w],
            device=self._device,
        )
        if not skip_forward:
            self.data._reset_velocity(from_com=False)
        self._root_view.set_attribute(
            TT.RIGID_BODY_VELOCITY, self.data._root_com_vel_w.data.view(wp.float32), mask=env_mask_wp
        )

    def invalidate_state_mask(self, *, env_mask: wp.array | None = None) -> None:
        """Invalidate the cached data derived from the root state. The caches hold every instance, so the mask
        does not narrow it.

        Args:
            env_mask: Environment mask. Shape is (num_instances,).
        """
        self.data._reset_pose()
        self.data._reset_velocity()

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
        env_ids = memory.resolve_1d_indices(self._resolve_env_ids(env_ids))
        body_ids = memory.resolve_1d_indices(self._resolve_body_ids(body_ids))
        self.assert_shape_and_dtype(masses, (env_ids.shape[0], body_ids.shape[0]), wp.float32, "masses")
        if env_ids.shape[0] == 0 or body_ids.shape[0] == 0:
            return
        # Scatter user data into the cached _body_mass at (env_ids, body_ids).
        selected = wp.indexedarray(self.data._body_mass, [env_ids, body_ids])
        values = wp.from_torch(masses, dtype=wp.float32) if isinstance(masses, torch.Tensor) else masses
        wp.copy(selected, values)
        # Push cache to the wheel via pinned-CPU staging (RIGID_BODY_MASS is CPU-only).
        cpu_env_ids = self._get_cpu_env_ids(env_ids)
        wp.copy(self._cpu_body_mass, self.data._body_mass)
        wp.synchronize_stream(self._device)
        self._root_view.set_attribute(TT.RIGID_BODY_MASS, self._cpu_body_mass.flatten(), indices=cpu_env_ids)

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
        env_mask_wp = self._resolve_env_mask(env_mask)
        body_mask_wp = self._resolve_body_mask(body_mask)
        self.assert_shape_and_dtype(masses, (self._num_instances, self._num_bodies), wp.float32, "masses")
        wp.launch(
            memory.make_masked_copy(wp.float32, 2),
            dim=(self._num_instances, self._num_bodies),
            inputs=[masses, env_mask_wp, body_mask_wp],
            outputs=[self.data._body_mass],
            device=self._device,
        )
        wp.copy(self._cpu_body_mass, self.data._body_mass)
        wp.synchronize_stream(self._device)
        self._root_view.set_attribute(
            TT.RIGID_BODY_MASS, self._cpu_body_mass.flatten(), mask=self._get_cpu_env_mask(env_mask_wp)
        )

    def set_coms_index(
        self,
        *,
        coms: torch.Tensor | wp.array,
        body_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
    ) -> None:
        """Set center of mass pose of all bodies using indices.

        .. note::
            This method expects partial data.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        Args:
            coms: Center of mass pose of all bodies. Shape is (len(env_ids), len(body_ids), 7).
            body_ids: The body indices to set the center of mass pose for. Defaults to None (all bodies).
            env_ids: The environment indices to set the center of mass pose for. Defaults to None
                (all environments).
        """
        env_ids = memory.resolve_1d_indices(self._resolve_env_ids(env_ids))
        body_ids = memory.resolve_1d_indices(self._resolve_body_ids(body_ids))
        self.assert_shape_and_dtype(coms, (env_ids.shape[0], body_ids.shape[0]), wp.transformf, "coms")
        if env_ids.shape[0] == 0 or body_ids.shape[0] == 0:
            return
        selected = wp.indexedarray(self.data._body_com_pose_b.data, [env_ids, body_ids])
        values = wp.from_torch(coms, dtype=wp.transformf) if isinstance(coms, torch.Tensor) else coms
        wp.copy(selected, values)
        self.data._reset_body_com_pose_b_dependents()
        # Push cache to the wheel via pinned-CPU staging (RIGID_BODY_COM_POSE is CPU-only).
        cpu_env_ids = self._get_cpu_env_ids(env_ids)
        wp.copy(self._cpu_body_coms, self.data._body_com_pose_b.data.view(wp.float32))
        wp.synchronize_stream(self._device)
        # Wheel binding shape is (N, 7); squeeze singleton body dim with a flat float32 view.
        self._root_view.set_attribute(
            TT.RIGID_BODY_COM_POSE, self._cpu_body_coms.reshape((self._num_instances, 7)), indices=cpu_env_ids
        )

    def set_coms_mask(
        self,
        *,
        coms: torch.Tensor | wp.array,
        body_mask: wp.array | None = None,
        env_mask: wp.array | None = None,
    ) -> None:
        """Set center of mass pose of all bodies using masks.

        .. note::
            This method expects full data.

        .. tip::
            Both the index and mask methods have dedicated optimized implementations. Performance is similar for both.
            However, to allow graphed pipelines, the mask method must be used.

        Args:
            coms: Center of mass pose of all bodies. Shape is (num_instances, num_bodies, 7).
            body_mask: Body mask. If None, then all bodies are used.
            env_mask: Environment mask. If None, then all the instances are updated. Shape is (num_instances,).
        """
        env_mask_wp = self._resolve_env_mask(env_mask)
        body_mask_wp = self._resolve_body_mask(body_mask)
        self.assert_shape_and_dtype(coms, (self._num_instances, self._num_bodies), wp.transformf, "coms")
        wp.launch(
            memory.make_masked_copy(wp.transformf, 2),
            dim=(self._num_instances, self._num_bodies),
            inputs=[coms, env_mask_wp, body_mask_wp],
            outputs=[self.data._body_com_pose_b.data],
            device=self._device,
        )
        self.data._reset_body_com_pose_b_dependents()
        wp.copy(self._cpu_body_coms, self.data._body_com_pose_b.data.view(wp.float32))
        wp.synchronize_stream(self._device)
        self._root_view.set_attribute(
            TT.RIGID_BODY_COM_POSE,
            self._cpu_body_coms.reshape((self._num_instances, 7)),
            mask=self._get_cpu_env_mask(env_mask_wp),
        )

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
        env_ids = memory.resolve_1d_indices(self._resolve_env_ids(env_ids))
        body_ids = memory.resolve_1d_indices(self._resolve_body_ids(body_ids))
        self.assert_shape_and_dtype(inertias, (env_ids.shape[0], body_ids.shape[0], 9), wp.float32, "inertias")
        if env_ids.shape[0] == 0 or body_ids.shape[0] == 0:
            return
        selected = wp.indexedarray(self.data._body_inertia, [env_ids, body_ids])
        values = wp.from_torch(inertias, dtype=wp.float32) if isinstance(inertias, torch.Tensor) else inertias
        wp.copy(selected, values)
        # Push cache to the wheel via pinned-CPU staging (RIGID_BODY_INERTIA is CPU-only).
        cpu_env_ids = self._get_cpu_env_ids(env_ids)
        wp.copy(self._cpu_body_inertia, self.data._body_inertia)
        wp.synchronize_stream(self._device)
        # Wheel binding shape is (N, 9); flatten the singleton body dim.
        self._root_view.set_attribute(
            TT.RIGID_BODY_INERTIA, self._cpu_body_inertia.reshape((self._num_instances, 9)), indices=cpu_env_ids
        )
        # OVPhysX recomputes the principal-axis rotation when setting inertia, so the cached COM pose is stale.
        reset_timestamps([self.data._body_com_pose_b])
        self.data._reset_body_com_pose_b_dependents()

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
        env_mask_wp = self._resolve_env_mask(env_mask)
        body_mask_wp = self._resolve_body_mask(body_mask)
        self.assert_shape_and_dtype(inertias, (self._num_instances, self._num_bodies, 9), wp.float32, "inertias")
        wp.launch(
            memory.make_masked_copy(wp.float32, 3),
            dim=(self._num_instances, self._num_bodies, 9),
            inputs=[inertias, env_mask_wp, body_mask_wp],
            outputs=[self.data._body_inertia],
            device=self._device,
        )
        wp.copy(self._cpu_body_inertia, self.data._body_inertia)
        wp.synchronize_stream(self._device)
        self._root_view.set_attribute(
            TT.RIGID_BODY_INERTIA,
            self._cpu_body_inertia.reshape((self._num_instances, 9)),
            mask=self._get_cpu_env_mask(env_mask_wp),
        )
        # OVPhysX recomputes the principal-axis rotation when setting inertia, so the cached COM pose is stale.
        reset_timestamps([self.data._body_com_pose_b])
        self.data._reset_body_com_pose_b_dependents()

    """
    Internal helper.
    """

    def _initialize_impl(self) -> None:
        # acquire ovphysx instance
        physx_instance = self._backend_manager.get_physx_instance()
        if physx_instance is None:
            raise RuntimeError("OvPhysxManager has not been initialized yet.")
        self._ovphysx = physx_instance
        # Derive the device from PhysicsManager (which mirrors SimulationContext.cfg.device).
        # The ovphysx PhysX object does not expose a .device property; reading it would
        # raise AttributeError (masked by hasattr) and fall back to "cuda:0" even when the
        # simulation is running on CPU, causing a device mismatch in binding.read().
        self._device = self._backend_manager.get_device()

        # Resolve the rigid body root expression.
        def has_rigid_body_api(prim) -> bool:
            return bool(prim.HasAPI(UsdPhysics.RigidBodyAPI))

        resolve_kwargs = {"predicate": has_rigid_body_api, "expected_num_matches": 1}
        root_prim, root_prim_path_expr = resolve_matching_prims_from_source(self.cfg.prim_path, **resolve_kwargs)[0]

        # IsaacLab paths may use ``.*`` regex or ``{ENV_REGEX_NS}`` placeholder; ovphysx
        # ``create_tensor_binding`` expects fnmatch globs.
        pattern = re.sub(r"\{ENV_REGEX_NS\}", "*", root_prim_path_expr)
        pattern = path_expr_to_glob(pattern)
        self._binding_pattern = pattern

        # Eagerly create every binding the data container reads at init, so failures
        # surface here with a helpful message rather than as a raw wheel exception
        # (or a KeyError) at first writer call.
        paths = cloner.path.expand_env_pattern(pattern, self._backend_manager._sim.get_clone_plan())
        self._root_view = OvPhysxView(self._ovphysx, prim_paths=paths, device=self._device)
        for tt in (
            TT.RIGID_BODY_POSE,
            TT.RIGID_BODY_VELOCITY,
            TT.RIGID_BODY_WRENCH,
            TT.RIGID_BODY_MASS,
            TT.RIGID_BODY_COM_POSE,
            TT.RIGID_BODY_INERTIA,
        ):
            try:
                self._root_view.binding_for(tt)
            except Exception as e:
                raise RuntimeError(
                    f"OVPhysX could not create rigid-body binding {tt!r}. "
                    f"Check that prim_path={self._binding_pattern!r} matches "
                    f"at least one UsdPhysics.RigidBodyAPI prim and that the "
                    f"ovphysx wheel exposes the RIGID_BODY_* TensorType. "
                    f"Note: pattern resolution may currently include articulation "
                    f"links; an explicit selection policy is on the wheel-side roadmap."
                ) from e

        # read counts and body names from the root-pose binding
        root_pose = self._root_view.binding_for(TT.RIGID_BODY_POSE)
        self._num_instances = root_pose.count
        self._num_bodies = 1
        try:
            body_names_value = root_pose.body_names
            # body_names may be an empty list for non-articulation bindings; fall back to
            # the documented single-body default in that case.
            self._body_names = list(body_names_value) if body_names_value else ["base_link"]
        except (AttributeError, TypeError):
            # ovphysx TensorBinding raises TypeError (not AttributeError) when body_names
            # is queried on a non-articulation tensor type such as RIGID_BODY_POSE:
            # "Articulation metadata … is not available for tensor type 'RIGID_BODY_POSE'."
            # For a single-body rigid object the default ["base_link"] is always correct.
            self._body_names = ["base_link"]

        # container for data access
        self._data = RigidObjectData(
            self._root_view, self._device, check_shapes=self._check_shapes, backend_manager=self._backend_manager
        )

        # create buffers
        self._create_buffers()
        self._configure_velocity_writes(root_prim.GetStage())
        # process configuration
        self._process_cfg()
        # update the rigid body data
        self.update(0.0)
        # Let the rigid object data know that it is fully instantiated and ready to use.
        self._data.is_primed = True

    def _configure_velocity_writes(self, stage: Usd.Stage) -> None:
        """Read kinematic flags in binding order, including replicas with no authored USD prim."""
        plan = self._backend_manager._sim.get_clone_plan()
        replica_flags = {}
        if plan is not None:
            # Native OVPhysX clones share an authored prototype. Resolve each prototype once,
            # since different variants of a single asset may have different rigid body flags.
            roots = cloner.path.get_asset_prototype_paths(plan)
            templates, starts, worlds, offsets = cloner.path.get_world_prototype_asset_templates(
                plan, include_world_indices=True
            )
            for group in range(1, len(starts) - 1):
                for index in range(starts[group], starts[group + 1]):
                    match = cloner.path.match(self._binding_pattern, templates[index])
                    if match is None:
                        continue
                    root = roots[plan.topology.world_prototypes[index]]
                    if root is None:
                        continue
                    source = stage.GetPrimAtPath(root + match.suffix)
                    if source:
                        dynamic = not UsdPhysics.RigidBodyAPI(source).GetKinematicEnabledAttr().Get()
                        for world in worlds[offsets[group] : offsets[group + 1]]:
                            replica_flags[templates[index].format(world) + match.suffix] = dynamic

        def is_dynamic(path: str) -> bool:
            prim = stage.GetPrimAtPath(path)
            if prim:
                return not UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get()
            if path not in replica_flags:
                raise RuntimeError(f"Could not resolve the USD source of OVPhysX rigid body {path!r}.")
            return replica_flags[path]

        dynamic = np.array([is_dynamic(path) for path in self._root_view.prim_paths], dtype=bool)
        self._is_kinematic = not dynamic.any()
        if not self._is_kinematic and not dynamic.all():
            self._dynamic_mask = wp.array(dynamic, dtype=wp.bool, device=self._device)
            self._velocity_mask = wp.empty_like(self._dynamic_mask)
            self._velocity_values = wp.empty(self._num_instances, dtype=wp.spatial_vectorf, device=self._device)

    def _stage_indexed_velocity(self, velocity: torch.Tensor | wp.array, env_ids: torch.Tensor | wp.array) -> wp.array:
        """Expand partial values on device so mixed bindings can use the masked velocity writers."""
        if env_ids.shape[0] == 0:
            self._velocity_mask.zero_()
            return self._velocity_mask
        indices = memory.resolve_1d_indices(env_ids)
        values = wp.from_torch(velocity, dtype=wp.spatial_vectorf) if isinstance(velocity, torch.Tensor) else velocity
        wp.copy(wp.indexedarray(self._velocity_values, [indices]), values)
        return resolve_1d_mask(ids=indices, all_mask=self._ALL_TRUE_ENV_MASK, scratch_mask=self._velocity_mask)

    def _dynamic_velocity_mask(self, mask: wp.array) -> wp.array:
        """Exclude kinematic rows from both cache and simulator updates without changing the caller's mask."""
        if self._dynamic_mask is None:
            return mask
        if mask is self._ALL_TRUE_ENV_MASK:
            return self._dynamic_mask
        torch.logical_and(wp.to_torch(mask), wp.to_torch(self._dynamic_mask), out=wp.to_torch(self._velocity_mask))
        return self._velocity_mask

    def _create_buffers(self) -> None:
        """Create buffers for storing data."""
        N = self._num_instances
        B = 1  # rigid object always has a single body
        device = self._device

        self._dynamic_mask: wp.array | None = None

        # constants
        self._ALL_INDICES = wp.array(np.arange(N, dtype=np.int32), device=device)
        self._ALL_BODY_INDICES = wp.array(np.arange(B, dtype=np.int32), device=device)
        self._sim_env_ids = wp.empty(N, dtype=wp.int32, device=device)
        self._sim_env_ids_views: dict[int, wp.array] = {}
        # All-true masks for default mask paths. These let ``set_attribute(..., mask=...)``
        # cover all instances when no env_mask is supplied, without converting back to indices.
        self._ALL_TRUE_ENV_MASK = wp.array(np.ones(N, dtype=bool), dtype=wp.bool, device=device)
        self._ALL_TRUE_BODY_MASK = wp.array(np.ones(B, dtype=bool), dtype=wp.bool, device=device)

        # external wrench composer
        # The kernel writes into the (N, 1, 9) view; the binding consumes the (N, 9) view --
        # both alias the same allocation, so we cache the flat reshape once.
        self._wrench_buf = wp.zeros((N, 1, 9), dtype=wp.float32, device=device)
        self._wrench_buf_flat = wp.array(
            ptr=self._wrench_buf.ptr,
            shape=(N, 9),
            dtype=wp.float32,
            device=device,
            copy=False,
        )
        self._instantaneous_wrench_composer = WrenchComposer(self, supports_world_at_com=True)
        self._permanent_wrench_composer = WrenchComposer(self, supports_world_at_com=True)

        # set information about rigid body into data
        self._data.body_names = self._body_names

        # Pre-allocated pinned CPU buffers for OVPhysX TensorBinding writes. The wheel
        # requires CPU arrays for "model" property updates (mass / coms / inertia); pinned
        # host memory enables DMA fast path and avoids per-call ``wp.clone`` allocation.
        self._cpu_env_ids_all = wp.zeros(N, dtype=wp.int32, device="cpu", pinned=True)
        wp.copy(self._cpu_env_ids_all, self._ALL_INDICES)
        wp.synchronize_stream(self._device)
        self._cpu_env_ids = wp.empty(N, dtype=wp.int32, device="cpu", pinned=True)
        self._cpu_env_ids_views: dict[int, wp.array] = {}
        self._cpu_body_mass = wp.zeros((N, B), dtype=wp.float32, device="cpu", pinned=True)
        self._cpu_body_coms = wp.zeros((N, B, 7), dtype=wp.float32, device="cpu", pinned=True)
        self._cpu_body_inertia = wp.zeros((N, B, 9), dtype=wp.float32, device="cpu", pinned=True)
        # Pinned-host mask staging for CPU-only binding writes (mass/coms/inertia).
        self._cpu_env_mask = wp.zeros(N, dtype=wp.bool, device="cpu", pinned=True)

    def _process_cfg(self) -> None:
        """Post processing of configuration parameters."""
        # default state
        # -- root state
        # note: we cast to tuple to avoid torch/numpy type mismatch.
        default_root_pose = tuple(self.cfg.init_state.pos) + tuple(self.cfg.init_state.rot)
        default_root_vel = tuple(self.cfg.init_state.lin_vel) + tuple(self.cfg.init_state.ang_vel)
        default_root_pose = np.tile(np.array(default_root_pose, dtype=np.float32), (self._num_instances, 1))
        default_root_vel = np.tile(np.array(default_root_vel, dtype=np.float32), (self._num_instances, 1))
        self._data.default_root_pose = wp.array(default_root_pose, dtype=wp.transformf, device=self._device)
        self._data.default_root_vel = wp.array(default_root_vel, dtype=wp.spatial_vectorf, device=self._device)

    def _resolve_env_ids(self, env_ids: Sequence[int] | torch.Tensor | wp.array | None) -> wp.array | torch.Tensor:
        """Resolve environment indices.

        Args:
            env_ids: Environment indices. If None, then all indices are used.

        Returns:
            Environment indices on ``self._device``.
        """
        return resolve_ids(ids=env_ids, all_ids=self._ALL_INDICES)

    def _sim_env_ids_view(self, count: int) -> wp.array:
        """Return a cached prefix of the simulator-index scratch buffer."""
        if count not in self._sim_env_ids_views:
            self._sim_env_ids_views[count] = wp.array(
                ptr=self._sim_env_ids.ptr,
                shape=(count,),
                dtype=wp.int32,
                device=self._device,
                copy=False,
            )
        return self._sim_env_ids_views[count]

    def _resolve_body_ids(self, body_ids: Sequence[int] | torch.Tensor | wp.array | None) -> wp.array | torch.Tensor:
        """Resolve body indices.

        Args:
            body_ids: Body indices. If None, then all indices are used.

        Returns:
            Body indices.
        """
        return resolve_ids(ids=body_ids, all_ids=self._ALL_BODY_INDICES)

    def _resolve_env_mask(self, env_mask: wp.array | None) -> wp.array:
        """Resolve an environment mask to a ``wp.bool`` array.

        Args:
            env_mask: Environment mask. If None, then the pre-allocated all-true mask is used.

        Returns:
            A warp ``wp.bool`` array on ``self._device``.
        """
        return resolve_1d_mask(mask=env_mask, all_mask=self._ALL_TRUE_ENV_MASK)

    def _resolve_body_mask(self, body_mask: wp.array | None) -> wp.array:
        """Resolve a body mask to a ``wp.bool`` array.

        Args:
            body_mask: Body mask. If None, then the pre-allocated all-true mask is used.

        Returns:
            A warp ``wp.bool`` array on ``self._device``.
        """
        return resolve_1d_mask(mask=body_mask, all_mask=self._ALL_TRUE_BODY_MASK)

    def _get_cpu_env_mask(self, env_mask: wp.array) -> wp.array:
        """Return a pinned-host CPU copy of *env_mask* for a CPU-only binding write.

        ``set_attribute(mask=...)`` requires the mask on the binding's native device,
        which is CPU for mass / coms / inertia. Reuses the pre-allocated
        ``_cpu_env_mask`` pinned buffer.
        """
        wp.copy(self._cpu_env_mask, env_mask)
        wp.synchronize_stream(env_mask.device)
        return self._cpu_env_mask

    def _get_cpu_env_ids(self, env_ids: wp.array | torch.Tensor, sim_env_ids: wp.array | None = None) -> wp.array:
        """Return CPU int32 indices, using the pre-allocated pinned ``_cpu_env_ids_all``
        fast path when *env_ids* matches ``_ALL_INDICES``.
        """
        if isinstance(env_ids, torch.Tensor):
            if env_ids.dtype == torch.int64 and sim_env_ids is None:
                return wp.from_torch(env_ids.to(device="cpu", dtype=torch.int32), dtype=wp.int32)
            env_ids = wp.from_torch(env_ids)
        if env_ids.ptr == self._ALL_INDICES.ptr:
            return self._cpu_env_ids_all
        if env_ids.dtype == wp.int64:
            if sim_env_ids is None:
                return wp.from_torch(wp.to_torch(env_ids).to(device="cpu", dtype=torch.int32), dtype=wp.int32)
            env_ids = sim_env_ids
        if str(env_ids.device) == "cpu":
            return env_ids
        cpu_env_ids = self._cpu_env_ids_view(env_ids.shape[0])
        wp.copy(cpu_env_ids, env_ids)
        wp.synchronize_stream(env_ids.device)
        return cpu_env_ids

    def _cpu_env_ids_view(self, count: int) -> wp.array:
        """Return a cached prefix of the CPU simulator-index scratch buffer."""
        if count not in self._cpu_env_ids_views:
            self._cpu_env_ids_views[count] = wp.array(
                ptr=self._cpu_env_ids.ptr,
                shape=(count,),
                dtype=wp.int32,
                device="cpu",
                copy=False,
            )
        return self._cpu_env_ids_views[count]

    def _get_binding(self, tensor_type: int):
        """Return a cached TensorBinding, creating it on first access.

        Bindings are lightweight handles (a pointer + shape metadata into PhysX's
        shared GPU buffer). Creating one does NOT allocate new GPU memory -- the
        underlying simulation buffers are allocated once by PhysX regardless of how
        many bindings point into them. Still, we defer creation so that tensor types
        the user never queries are never looked up.

        Args:
            tensor_type: The TensorType constant identifying which simulation buffer
                to bind (e.g. :attr:`~isaaclab_ov.tensor_types.RIGID_BODY_POSE`).

        Returns:
            The cached TensorBinding for ``tensor_type``.
        """
        return self._root_view.try_binding_for(tensor_type)

    """
    Internal simulation callbacks.
    """

    def _invalidate_initialize_callback(self, event) -> None:
        """Invalidates the scene elements."""
        super()._invalidate_initialize_callback(event)
        # Drop the view (and the bindings it caches) on stop so a destroyed/stale binding is
        # not held across the reset; ``_initialize_impl`` rebuilds a fresh view on the next play.
        self._root_view = None

    def write_root_state_to_sim(
        self,
        root_state: torch.Tensor | wp.array,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
    ) -> None:
        """Deprecated, same as :meth:`write_root_link_pose_to_sim_index` and
        :meth:`write_root_com_velocity_to_sim_index`."""
        warnings.warn(
            "The function 'write_root_state_to_sim' will be deprecated in a future release. Please"
            " use 'write_root_link_pose_to_sim_index' and 'write_root_com_velocity_to_sim_index' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.write_root_link_pose_to_sim_index(root_pose=root_state[:, :7], env_ids=env_ids)
        self.write_root_com_velocity_to_sim_index(root_velocity=root_state[:, 7:], env_ids=env_ids)

    def write_root_com_state_to_sim(
        self,
        root_state: torch.Tensor | wp.array,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
    ) -> None:
        """Deprecated, same as :meth:`write_root_com_pose_to_sim_index` and
        :meth:`write_root_com_velocity_to_sim_index`."""
        warnings.warn(
            "The function 'write_root_com_state_to_sim' will be deprecated in a future release. Please"
            " use 'write_root_com_pose_to_sim_index' and 'write_root_com_velocity_to_sim_index' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.write_root_com_pose_to_sim_index(root_pose=root_state[:, :7], env_ids=env_ids)
        self.write_root_com_velocity_to_sim_index(root_velocity=root_state[:, 7:], env_ids=env_ids)

    def write_root_link_state_to_sim(
        self,
        root_state: torch.Tensor | wp.array,
        env_ids: Sequence[int] | torch.Tensor | wp.array | None = None,
    ) -> None:
        """Deprecated, same as :meth:`write_root_link_pose_to_sim_index` and
        :meth:`write_root_link_velocity_to_sim_index`."""
        warnings.warn(
            "The function 'write_root_link_state_to_sim' will be deprecated in a future release. Please"
            " use 'write_root_link_pose_to_sim_index' and 'write_root_link_velocity_to_sim_index' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.write_root_link_pose_to_sim_index(root_pose=root_state[:, :7], env_ids=env_ids)
        self.write_root_link_velocity_to_sim_index(root_velocity=root_state[:, 7:], env_ids=env_ids)
