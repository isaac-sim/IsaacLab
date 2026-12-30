# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Base class for contact sensor data containers."""

from __future__ import annotations

from abc import ABC, abstractmethod

from ...utils.leapp import (
    Axis,
    AxisKind,
    Kind,
    body_pose_axes_resolver,
    body_quat_axes_resolver,
    body_xyz_axes_resolver,
    body_xyz_history_axes_resolver,
    leapp_tensor_semantics,
)
from ...utils.warp import ProxyArray


class BaseContactSensorData(ABC):
    """Data container for the contact reporting sensor.

    This base class defines the interface for contact sensor data. Backend-specific
    implementations should inherit from this class and provide the actual data storage.

    :attr:`net_forces_w` is the total contact force (normal + friction), reported even when
    :attr:`ContactSensorCfg.track_friction_forces` is False. The same applies to
    :attr:`net_forces_w_history`, :attr:`force_matrix_w`, and :attr:`force_matrix_w_history`.

    :attr:`friction_forces_w` is the aggregate friction force, the same quantity as
    :attr:`net_friction_forces_w`.
    """

    _body_names: list[str] | None = None

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind=Kind.FRAME_POSE, axes_resolver=body_pose_axes_resolver)
    def pose_w(self) -> ProxyArray | None:
        """Pose of the sensor origin in world frame.

        None if :attr:`ContactSensorCfg.track_pose` is False.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind=Kind.FRAME_POSITION, axes_resolver=body_xyz_axes_resolver)
    def pos_w(self) -> ProxyArray | None:
        """Position of the sensor origin in world frame.

        Shape is (num_instances, num_sensors), dtype = wp.vec3f. In torch this resolves to
        (num_instances, num_sensors, 3).

        None if :attr:`ContactSensorCfg.track_pose` is False.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind=Kind.FRAME_ORIENTATION, axes_resolver=body_quat_axes_resolver)
    def quat_w(self) -> ProxyArray | None:
        """Orientation of the sensor origin in world frame.

        Shape is (num_instances, num_sensors), dtype = wp.quatf. In torch this resolves to
        (num_instances, num_sensors, 4). The orientation is provided in (x, y, z, w) format.

        None if :attr:`ContactSensorCfg.track_pose` is False.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind=Kind.VECTOR3D, axes_resolver=body_xyz_axes_resolver)
    def net_normal_forces_w(self) -> ProxyArray | None:
        """Net normal contact forces acting on the sensor bodies [N], expressed in world axes.

        Shape is (num_instances, num_sensors), dtype = wp.vec3f. In torch this resolves to
        (num_instances, num_sensors, 3).

        The net total contact force is the sum of this quantity and
        :attr:`net_friction_forces_w`.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind=Kind.VECTOR3D, axes_resolver=body_xyz_history_axes_resolver)
    def net_normal_forces_w_history(self) -> ProxyArray | None:
        """History of net normal contact forces [N].

        Shape is (num_instances, history_length, num_sensors), dtype = wp.vec3f. In torch this resolves to
        (num_instances, history_length, num_sensors, 3).
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind=Kind.VECTOR3D, axes_resolver=body_xyz_axes_resolver)
    def normal_force_matrix_w(self) -> ProxyArray | None:
        """Normal contact forces [N] filtered between sensor and filtered bodies.

        Shape is (num_instances, num_sensors, num_filter_shapes), dtype = wp.vec3f. In torch this resolves to
        (num_instances, num_sensors, num_filter_shapes, 3).

        None if :attr:`ContactSensorCfg.filter_prim_paths_expr` is empty.

        The total contact force matrix is the sum of this quantity and
        :attr:`friction_force_matrix_w`.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind=Kind.VECTOR3D, axes_resolver=body_xyz_history_axes_resolver)
    def normal_force_matrix_w_history(self) -> ProxyArray | None:
        """History of filtered normal contact forces [N].

        Shape is (num_instances, history_length, num_sensors, num_filter_shapes), dtype = wp.vec3f.
        In torch this resolves to (num_instances, history_length, num_sensors, num_filter_shapes, 3).

        None if :attr:`ContactSensorCfg.filter_prim_paths_expr` is empty.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind=Kind.FRAME_POSITION, axes_resolver=body_xyz_axes_resolver)
    def contact_pos_w(self) -> ProxyArray | None:
        """Average position of contact points.

        Shape is (num_instances, num_sensors, num_filter_shapes), dtype = wp.vec3f. In torch this resolves to
        (num_instances, num_sensors, num_filter_shapes, 3).

        None if :attr:`ContactSensorCfg.track_contact_points` is False.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind=Kind.VECTOR3D, axes_resolver=body_xyz_axes_resolver)
    def net_friction_forces_w(self) -> ProxyArray | None:
        """The net friction contact forces [N] in world frame.

        Shape is (num_instances, num_sensors), dtype = wp.vec3f. In torch this resolves to
        (num_instances, num_sensors, 3).

        None if :attr:`ContactSensorCfg.track_friction_forces` is False.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind=Kind.VECTOR3D, axes_resolver=body_xyz_history_axes_resolver)
    def net_friction_forces_w_history(self) -> ProxyArray | None:
        """History of net friction contact forces [N] in world frame.

        Shape is (num_instances, history_length, num_sensors), dtype = wp.vec3f. In torch this resolves to
        (num_instances, history_length, num_sensors, 3).

        None if :attr:`ContactSensorCfg.track_friction_forces` is False.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind=Kind.VECTOR3D, axes_resolver=body_xyz_axes_resolver)
    def friction_force_matrix_w(self) -> ProxyArray | None:
        """Friction contact forces [N] filtered between sensor and filtered bodies.

        Shape is (num_instances, num_sensors, num_filter_shapes), dtype = wp.vec3f. In torch this resolves to
        (num_instances, num_sensors, num_filter_shapes, 3).

        None if :attr:`ContactSensorCfg.track_friction_forces` is False or no filter objects are configured.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind=Kind.VECTOR3D, axes_resolver=body_xyz_history_axes_resolver)
    def friction_force_matrix_w_history(self) -> ProxyArray | None:
        """History of filtered friction contact forces [N].

        Shape is (num_instances, history_length, num_sensors, num_filter_shapes), dtype = wp.vec3f.
        In torch this resolves to (num_instances, history_length, num_sensors, num_filter_shapes, 3).

        None if :attr:`ContactSensorCfg.track_friction_forces` is False or no filter objects are configured.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind=Kind.VECTOR3D, axes_resolver=body_xyz_axes_resolver)
    def net_forces_w(self) -> ProxyArray | None:
        """The net total contact forces [N] in world frame.

        Shape is (num_instances, num_sensors), dtype = wp.vec3f. In torch this resolves to
        (num_instances, num_sensors, 3).

        This is the sum of :attr:`net_normal_forces_w` and :attr:`net_friction_forces_w`. It includes
        friction even when :attr:`ContactSensorCfg.track_friction_forces` is False.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind=Kind.VECTOR3D, axes_resolver=body_xyz_history_axes_resolver)
    def net_forces_w_history(self) -> ProxyArray | None:
        """History of net total contact forces [N] in world frame.

        Shape is (num_instances, history_length, num_sensors), dtype = wp.vec3f. In torch this resolves to
        (num_instances, history_length, num_sensors, 3).

        It includes friction even when :attr:`ContactSensorCfg.track_friction_forces` is False.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind=Kind.VECTOR3D, axes_resolver=body_xyz_axes_resolver)
    def force_matrix_w(self) -> ProxyArray | None:
        """Total filtered contact forces [N] between sensor and filtered bodies.

        Shape is (num_instances, num_sensors, num_filter_shapes), dtype = wp.vec3f. In torch this resolves to
        (num_instances, num_sensors, num_filter_shapes, 3).

        This is the sum of :attr:`normal_force_matrix_w` and :attr:`friction_force_matrix_w`. It includes
        friction even when :attr:`ContactSensorCfg.track_friction_forces` is False.

        None if :attr:`ContactSensorCfg.filter_prim_paths_expr` is empty.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind=Kind.VECTOR3D, axes_resolver=body_xyz_history_axes_resolver)
    def force_matrix_w_history(self) -> ProxyArray | None:
        """History of total filtered contact forces [N].

        Shape is (num_instances, history_length, num_sensors, num_filter_shapes), dtype = wp.vec3f.
        In torch this resolves to (num_instances, history_length, num_sensors, num_filter_shapes, 3).

        It includes friction even when :attr:`ContactSensorCfg.track_friction_forces` is False.

        None if :attr:`ContactSensorCfg.filter_prim_paths_expr` is empty.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind=Kind.VECTOR3D, axes_resolver=body_xyz_axes_resolver)
    def friction_forces_w(self) -> ProxyArray | None:
        """The net total friction contact forces [N] in world frame.

        Shape is (num_instances, num_sensors), dtype = wp.vec3f. In torch this resolves to
        (num_instances, num_sensors, 3).

        This is the same quantity as :attr:`net_friction_forces_w`.

        None if :attr:`ContactSensorCfg.track_friction_forces` is False.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind="time/duration", axes=[Axis(AxisKind.SYSTEM), Axis(AxisKind.ELEMENT)])
    def last_air_time(self) -> ProxyArray | None:
        """Time spent in air before last contact.

        Shape is (num_instances, num_sensors), dtype = wp.float32.

        None if :attr:`ContactSensorCfg.track_air_time` is False.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind="time/duration", axes=[Axis(AxisKind.SYSTEM), Axis(AxisKind.ELEMENT)])
    def current_air_time(self) -> ProxyArray | None:
        """Time spent in air since last detach.

        Shape is (num_instances, num_sensors), dtype = wp.float32.

        None if :attr:`ContactSensorCfg.track_air_time` is False.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind="time/duration", axes=[Axis(AxisKind.SYSTEM), Axis(AxisKind.ELEMENT)])
    def last_contact_time(self) -> ProxyArray | None:
        """Time spent in contact before last detach.

        Shape is (num_instances, num_sensors), dtype = wp.float32.

        None if :attr:`ContactSensorCfg.track_air_time` is False.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    @leapp_tensor_semantics(kind="time/duration", axes=[Axis(AxisKind.SYSTEM), Axis(AxisKind.ELEMENT)])
    def current_contact_time(self) -> ProxyArray | None:
        """Time spent in contact since last contact.

        Shape is (num_instances, num_sensors), dtype = wp.float32.

        None if :attr:`ContactSensorCfg.track_air_time` is False.
        """
        raise NotImplementedError
