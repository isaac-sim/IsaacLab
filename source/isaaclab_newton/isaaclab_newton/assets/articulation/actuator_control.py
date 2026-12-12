# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton actuator control adapter."""

from __future__ import annotations

import logging
import weakref
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp
from newton import Model, ModelFlags

from isaaclab.actuators import ActuatorCollection, ImplicitActuator
from isaaclab.actuators.actuator_bam_cfg import BamActuatorCfg
from isaaclab.actuators.actuator_base_cfg import _is_implicit_actuator_cfg
from isaaclab.actuators.actuator_control import ArticulationActuatorControl
from isaaclab.actuators.newton import build_implicit_dof_mask
from isaaclab.actuators.newton import kernels as actuator_kernels
from isaaclab.actuators.newton.adapter import NewtonActuatorAdapter, NewtonActuatorSelection
from isaaclab.assets.articulation import ordering_kernels
from isaaclab.sim.schemas.schemas_actuators import validate_newton_native_actuator_cfgs

from isaaclab_newton.actuators.bam import BamCommandLag, BamFriction
from isaaclab_newton.assets.articulation.joint_coordinates import scatter_joint_coordinates
from isaaclab_newton.physics.mjwarp_solver_cfg import MJWarpSolverCfg

if TYPE_CHECKING:
    from .articulation import Articulation

logger = logging.getLogger(__name__)


class NewtonActuatorControl(ArticulationActuatorControl):
    """Actuator control adapter for the Newton backend."""

    def __init__(self, articulation: Articulation):
        """Initialize the control adapter.

        Args:
            articulation: Newton articulation that owns backend simulation handles.
        """
        super().__init__(articulation)
        # the hooks that the control registers end with the articulation, which owns them
        self._articulation_ref = weakref.ref(articulation)
        self._bam_cfgs: dict[str, BamActuatorCfg] = {}
        self.bam_frictions: dict[str, BamFriction] = {}
        """Gearbox friction of each BAM group, keyed by group name."""

    def prepare_native_actuators(self, collection: ActuatorCollection, actuator_cfgs: dict) -> set[str]:
        articulation = self._articulation
        articulation._has_newton_actuators = False
        articulation._implicit_dof_mask = None
        articulation.newton_actuator_adapter = None

        if not getattr(articulation._sim_cfg, "use_newton_actuators", False):
            return set()

        validate_newton_native_actuator_cfgs(actuator_cfgs)
        native_group_names = {
            name for name, actuator_cfg in actuator_cfgs.items() if not _is_implicit_actuator_cfg(actuator_cfg)
        }
        if not native_group_names:
            return set()

        self._bam_cfgs = {name: cfg for name, cfg in actuator_cfgs.items() if isinstance(cfg, BamActuatorCfg)}
        if self._bam_cfgs:
            solver_cfg = articulation._sim_cfg.physics.solver_cfg
            if not isinstance(solver_cfg, MJWarpSolverCfg) or solver_cfg.use_mujoco_cpu:
                raise ValueError(
                    "BAM actuators require Newton's MJWarp solver (MJWarpSolverCfg with use_mujoco_cpu=False)."
                )
            articulation._backend_manager.request_solver_observables(
                "qfrc_bias", "qfrc_constraint", "qfrc_frictionloss", owner=self._articulation_ref()
            )
        self._native_actuator_path_active = True
        articulation._has_newton_actuators = True
        # BAM shares its command lag over an environment's DOFs. The first articulation to
        # activate the path creates every actuator's state, so the stride is set for all BAM lags here.
        model_actuators = (
            self._articulation._backend_manager.backend.model.actuators
            if self._articulation._backend_manager.backend is not None
            else []
        )
        for actuator in model_actuators:
            if isinstance(actuator.command_interface, BamCommandLag):
                actuator.command_interface.env_dof_stride = len(actuator.indices) // self.num_instances
        self._articulation._backend_manager.activate_newton_actuator_path()

        return native_group_names

    def finalize_native_actuators(self, collection: ActuatorCollection) -> NewtonActuatorSelection | None:
        if not self._native_actuator_path_active:
            # Native execution can be activated by another articulation. Keep the environment's
            # physics loop in Python whenever a Lab model needs compute() on every physics step.
            if any(type(actuator) is not ImplicitActuator for actuator in collection.values()):
                self._articulation._backend_manager.backend.lab_actuators_active = True
            return None

        articulation = self._articulation
        # BAM's viscous friction is constant, so it lives in the joint model and survives property resyncs.
        # A fit that leaves it unset keeps the joint's own coefficient.
        for name, cfg in self._bam_cfgs.items():
            if cfg.motor.friction_viscous is None:
                continue
            articulation.write_joint_viscous_friction_coefficient_to_sim_index(
                joint_viscous_friction_coeff=cfg.motor.friction_viscous,
                joint_ids=collection._group_joint_indices[name],
            )
        adapter = self._articulation._backend_manager.backend.actuators
        if adapter is not None:
            arti_start = self._joint_dof_offset()
            binding = adapter.bind_articulation(
                implicit_joint_indices=collection._implicit_group_joint_indices(),
                dof_offset=arti_start,
                num_joints=self.num_joints,
            )
            articulation.newton_actuator_adapter = adapter
            articulation._implicit_dof_mask = binding.implicit_dof_mask
            articulation._implicit_dof_mask_owner = binding.implicit_dof_mask_owner
            articulation._data._sim_bind_joint_computed_effort = binding.computed_effort_view
        else:
            articulation._implicit_dof_mask, articulation._implicit_dof_mask_owner = build_implicit_dof_mask(
                collection._implicit_group_joint_indices(),
                self.num_joints,
                self.device,
            )
            articulation._data._sim_bind_joint_computed_effort = wp.zeros(
                (self.num_instances, self.num_joints),
                dtype=wp.float32,
                device=self.device,
            )

        # the collection owns this control; a weak proxy keeps the pair out of a reference cycle
        self._collection = weakref.proxy(collection)
        articulation._backend_manager.register_post_actuator_callback(
            self._sync_torque_telemetry, owner=self._articulation_ref()
        )
        if self._bam_cfgs:
            self._create_bam_frictions(collection, adapter)

        if adapter is None:
            return None
        return NewtonActuatorSelection(actuators=adapter.actuators, joint_dof_indices=self._joint_dof_indices())

    def compute_native_actuators(self, collection: ActuatorCollection, dt: float) -> bool:
        return self._native_actuator_path_active

    def submit_commands(self, collection: ActuatorCollection) -> None:
        """Publish the collection's targets to the backend arrays."""
        articulation = self._articulation
        data = articulation.data
        if self._native_actuator_path_active:
            # Newton consumes raw explicit-actuator targets through joint_act.
            user_effort = collection._joint_effort_target
            user_pos_target = collection._joint_pos_target
            user_vel_target = collection._joint_vel_target
            write_pos_target = True
            write_vel_target = True
            write_joint_act = True
        else:
            # Lab executors publish processed targets; only implicit joints use
            # the backend position and velocity drives.
            user_effort = collection._joint_effort_target_sim
            user_pos_target = collection._joint_pos_target_sim
            user_vel_target = collection._joint_vel_target_sim
            write_pos_target = collection.has_implicit_actuators
            write_vel_target = collection.has_implicit_actuators
            write_joint_act = False

        if data.has_joint_ordering:
            ordering_kernels.launch_reorder_joint_targets_user_to_backend(
                user_effort=user_effort,
                user_pos_target=user_pos_target,
                user_vel_target=user_vel_target,
                backend_to_user=articulation._joint_backend_to_user_map(),
                write_effort=True,
                write_pos_target=write_pos_target,
                write_vel_target=write_vel_target,
                write_joint_act=write_joint_act,
                backend_effort=data._sim_bind_joint_effort,
                backend_pos_target=data._sim_bind_joint_position_target,
                backend_vel_target=data._sim_bind_joint_velocity_target,
                backend_joint_act=data._sim_bind_joint_act,
                device=self.device,
            )
        else:
            data._sim_bind_joint_effort.assign(user_effort)
            if write_pos_target:
                data._sim_bind_joint_position_target.assign(user_pos_target)
            if write_vel_target:
                data._sim_bind_joint_velocity_target.assign(user_vel_target)
            if write_joint_act:
                data._sim_bind_joint_act.assign(user_effort)

        # Newton takes coordinate-layout position targets from 1.6 on; every branch above writes
        # DOF-indexed targets, so the staging buffer has to be scattered across unconditionally.
        # Sequenced after the writes above (not a try/finally) so an exception mid-write leaves the
        # staging buffer unflushed rather than scattering a half-written buffer into joint_target_q.
        if articulation.data._joint_targets_need_conversion:
            scatter_joint_coordinates(
                articulation.data._joint_coord_map,
                articulation.data._sim_bind_joint_position_target,
                articulation.data._sim_bind_joint_target_coords,
                articulation._ALL_ENV_MASK,
            )

    def reset_native_actuators(self, env_ids: Sequence[int] | slice, env_mask: wp.array | None = None) -> None:
        if self._native_actuator_path_active and self._articulation._backend_manager.backend.actuators is not None:
            self._articulation._backend_manager.backend.actuators.reset(env_ids, env_mask)
        for friction in self.bam_frictions.values():
            friction.reset(env_ids, env_mask)

    def _sync_torque_telemetry(self) -> None:
        """Publish the efforts the Newton actuators computed and applied in this physics step."""
        articulation, collection = self._articulation, self._collection
        # Telemetry reads _sim_bind_joint_pos inside the decimation loop, ahead of the
        # post-step gather, so the DOF-space view is re-derived here.
        articulation._data._gather_joint_coordinates()
        wp.launch(
            actuator_kernels.sync_torque_telemetry,
            dim=(self.num_instances, self.num_joints),
            inputs=[
                articulation._data._sim_bind_joint_pos,
                articulation._data._sim_bind_joint_vel,
                collection._joint_pos_target,
                collection._joint_vel_target,
                articulation._data.joint_stiffness.warp,
                articulation._data.joint_damping.warp,
                articulation._data.joint_effort_limits.warp,
                articulation._implicit_dof_mask,
                articulation._data._sim_bind_joint_effort,
                articulation._data._sim_bind_joint_computed_effort,
                articulation._joint_user_to_backend_map(),
                articulation.data.has_joint_ordering,
            ],
            outputs=[
                collection._computed_effort,
                collection._applied_effort,
            ],
            device=self.device,
        )

    def _create_bam_frictions(self, collection: ActuatorCollection, adapter: NewtonActuatorAdapter) -> None:
        """Create each BAM group's gearbox friction, sample its supply, and hook the friction into every step.

        Before the actuators, the budget is computed from the previous solve's loads and published as the servos'
        joint friction. After them, the applied effort is recorded and the solver re-reads the joint friction.
        """
        articulation = self._articulation
        manager = articulation._backend_manager
        backend = manager.backend
        all_joints = list(range(self.num_joints))
        dofs = self._joint_dof_indices()
        for name, cfg in self._bam_cfgs.items():
            ids = collection._group_joint_indices[name]
            group_dofs = dofs[:, all_joints[ids] if isinstance(ids, slice) else ids.tolist()]
            friction = BamFriction(
                cfg.motor,
                wp.array(group_dofs.flatten().numpy(), dtype=wp.uint32, device=self.device),
                self.num_instances,
            )
            self.bam_frictions[name] = friction
            self._sample_bam_supply(cfg, group_dofs[:, 0].tolist(), adapter)
            manager.register_pre_actuator_callback(
                lambda friction=friction: friction.compute_budget(
                    backend.state_0.joint_qd, manager.get_solver_observables(), backend.model.joint_friction
                ),
                owner=self._articulation_ref(),
            )

        def record_effort_and_publish_friction() -> None:
            for friction in self.bam_frictions.values():
                friction.record_applied_effort(backend.control.joint_f)
            backend.solver.notify_model_changed(ModelFlags.JOINT_DOF_FORCE_PROPERTIES)

        manager.register_post_actuator_callback(record_effort_and_publish_friction, owner=self._articulation_ref())

    def _sample_bam_supply(self, cfg: BamActuatorCfg, servo_dofs: list[int], adapter: NewtonActuatorAdapter) -> None:
        """Sample the nominal voltage and resistance of a BAM group's supply in each environment, held across resets.

        Args:
            cfg: Group configuration.
            servo_dofs: Model DOF of the group's first servo in each environment.
            adapter: Adapter whose actuators draw from the supplies.
        """
        rows = {}
        for actuator in adapter.actuators:
            if actuator.actuator_indices is not None:
                rows.update(zip(actuator.indices.numpy().tolist(), actuator.actuator_indices.numpy().tolist()))
        loads = [rows[dof] for dof in servo_dofs]
        for supply in adapter.power_supplies:
            owners = np.repeat(np.arange(supply.num_power_supplies), np.diff(supply.load_start.numpy()))
            supply_of_load = dict(zip(supply.loads.numpy().tolist(), owners.tolist()))
            if loads[0] in supply_of_load:
                break
        ids = torch.tensor([supply_of_load[load] for load in loads], device=self.device)
        for values, value_range in (
            (supply.nominal_voltage, cfg.vin_range),
            (supply.resistance, cfg.supply_resistance_range),
        ):
            if value_range is not None:
                wp.to_torch(values)[ids] = torch.empty(len(ids), device=self.device).uniform_(*value_range)

    def _joint_dof_indices(self) -> torch.Tensor:
        """Return the model DOF of every joint, shape ``(num_instances, num_joints)`` in public joint order."""
        view = self._articulation._root_view
        dof_layout = view.frequency_layouts[Model.AttributeFrequency.JOINT_DOF]
        dofs = torch.from_numpy(dof_layout.get_absolute_indices(view.world_count, view.count_per_world))
        dofs = dofs.reshape(self.num_instances, self.num_joints)
        return dofs[:, self._articulation.map_joint_ids_to_backend(slice(None))]

    def _joint_dof_offset(self) -> int:
        """Return the first selected joint DOF's model offset within an environment."""
        dof_layout = self._articulation._root_view.frequency_layouts[Model.AttributeFrequency.JOINT_DOF]
        if dof_layout.slice is not None:
            selection_offset = dof_layout.slice.start
        elif dof_layout.indices is not None:
            selection_offset = int(dof_layout.indices.numpy()[0])
        else:
            selection_offset = 0
        return dof_layout.offset + selection_offset
