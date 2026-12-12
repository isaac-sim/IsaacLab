# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The BAM servo parts that Newton's actuator components do not provide.

Newton runs the firmware, the current and PWM limits, the DC motor, the supply and the play-angle read. Isaac Lab
adds a random command lag, as a Newton command interface, and the gearbox friction that MJWarp applies as a DOF
friction constraint.

Importing this module registers :class:`BamCommandLag` under the ``IsaacLabBamCommandLagAPI`` USD token and Newton's
:class:`~newton.actuators.ActuatorSensorEncoder` under ``IsaacLabActuatorEncoderAPI``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import warp as wp
from newton.actuators import (
    ActuatorSensorEncoder,
    CommandInterfaceDelay,
    ComponentKind,
    register_actuator_component,
)

from isaaclab.actuators.actuator_bam_cfg import BAM_COMMAND_LAG_API, BAM_ENCODER_API, BAM_MODEL_FLAGS, BamMotorCfg

from .bam_kernels import (
    BamFrictionFit,
    bam_command_lag_advance_kernel,
    bam_command_lag_draw_kernel,
    bam_command_lag_reset_kernel,
    bam_friction_budget_kernel,
    gather_dof_values_kernel,
)

if TYPE_CHECKING:
    from isaaclab.assets import Articulation

_LAG_STREAM_FIELDS = ("lag", "step_count", "phase", "rng_seed")
_FRICTION_FIT_FIELDS = (
    "friction_base",
    "friction_stribeck",
    "dtheta_stribeck",
    "alpha",
    "load_friction_motor",
    "load_friction_external",
    "load_friction_motor_stribeck",
    "load_friction_external_stribeck",
    "load_friction_motor_quad",
    "load_friction_external_quad",
)


class BamCommandLag(CommandInterfaceDelay):
    """Random command lag of BAM servos: a Newton delay whose lag is drawn every step.

    Each step draws one lag per environment, shared by the environment's DOFs of this actuator, into
    :attr:`~newton.actuators.CommandInterfaceDelay.delay_steps` before the delayed read. A draw is attempted every
    ``update_period`` steps on a random per-environment phase, and is skipped with probability ``hold_prob``. The
    authored ``delay_steps`` is the maximum lag, which sizes the buffer.
    """

    SHARED_PARAMS: ClassVar[set[str]] = {"min_delay", "hold_prob", "update_period", "seed"}

    env_dof_stride: int = 1
    """DOFs per environment of this actuator, which share one lag stream. Set before the states are created."""

    @dataclass
    class State(CommandInterfaceDelay.State):
        """Delay buffer and per-DOF lag stream."""

        lag: wp.array[wp.int32] | None = None
        """Lag of the last step [physics steps], shape ``(N,)``."""

        step_count: wp.array[wp.int32] | None = None
        """Steps since the last reset, shape ``(N,)``."""

        phase: wp.array[wp.int32] | None = None
        """Offset of the draw period, shape ``(N,)``."""

        rng_seed: wp.array[wp.int32] | None = None
        """Episode seed of each DOF's environment, shape ``(N,)``."""

        update_period: int = 0
        """Physics steps between draws."""

        env_dof_stride: int = 1
        """DOFs sharing one lag stream."""

        seed: int = 0
        """Base seed of the lag and phase draws."""

        reset_count: int = 0
        """Number of resets applied, which decorrelates successive episodes."""

        def assign(self, other: BamCommandLag.State) -> None:
            """Copy another state into this one, keeping this state's array storage."""
            for name, value in vars(self).items():
                if isinstance(value, wp.array):
                    value.assign(getattr(other, name))
            self.reset_count = other.reset_count

        def reset(self, mask: wp.array[wp.bool] | None = None) -> None:
            """Clear the delay buffer and restart the lag stream of the masked DOFs with a new episode seed."""
            super().reset(mask)
            self.reset_count += 1
            wp.launch(
                bam_command_lag_reset_kernel,
                dim=len(self.lag),
                inputs=[mask, self.update_period, self.env_dof_stride, self.seed + self.reset_count],
                outputs=[self.lag, self.step_count, self.phase, self.rng_seed],
                device=self.lag.device,
            )

    @classmethod
    def resolve_arguments(cls, args: dict[str, Any]) -> dict[str, Any]:
        """Resolve the lag range and draw settings; unrelated attributes of the prim are ignored.

        Raises:
            ValueError: If the lag range is negative or reversed, or the hold probability lies outside [0, 1].
        """
        max_delay = int(args.get("delay_steps", 0))
        resolved = {
            "delay_steps": max_delay,
            "min_delay": int(args.get("min_delay", 0)),
            "hold_prob": float(args.get("delay_hold_prob", 0.0)),
            "update_period": int(args.get("delay_update_period", 0)),
            "seed": int(args.get("delay_seed", 0)),
        }
        if not 0 <= resolved["min_delay"] <= max_delay:
            raise ValueError(f"The lag range [{resolved['min_delay']}, {max_delay}] must be ordered and non-negative")
        if not 0.0 <= resolved["hold_prob"] <= 1.0:
            raise ValueError(f"delay_hold_prob must lie in [0, 1], got {resolved['hold_prob']}")
        if resolved["update_period"] < 0:
            raise ValueError(f"delay_update_period must not be negative, got {resolved['update_period']}")
        return resolved

    def __init__(
        self,
        delay_steps: wp.array[int],
        max_delay: int | None = None,
        min_delay: int = 0,
        hold_prob: float = 0.0,
        update_period: int = 0,
        seed: int = 0,
    ):
        """Initialize the lag.

        Args:
            delay_steps: Maximum lag of each DOF [physics steps], shape ``(N,)``. Overwritten by every draw.
            max_delay: Delay buffer depth. ``None`` uses the largest entry of *delay_steps*.
            min_delay: Minimum lag [physics steps].
            hold_prob: Probability of keeping the current lag at a draw [-].
            update_period: Physics steps between draws. ``0`` draws every step.
            seed: Base seed of the lag and phase draws.
        """
        super().__init__(delay_steps, max_delay)
        self.min_delay = min_delay
        self.hold_prob = hold_prob
        self.update_period = update_period
        self.seed = seed

    def state(self, num_actuators: int, device: wp.Device) -> BamCommandLag.State:
        """Create a delay state with a freshly seeded lag stream."""
        delay = super().state(num_actuators, device)
        state = BamCommandLag.State(
            **vars(delay),
            **{name: wp.zeros(num_actuators, dtype=wp.int32, device=device) for name in _LAG_STREAM_FIELDS},
            update_period=self.update_period,
            env_dof_stride=self.env_dof_stride,
            seed=self.seed,
        )
        state.reset(None)
        return state

    def compute(self, target_pos, target_vel, feedforward, target_pos_indices, target_vel_indices, state, dt=None):
        """Draw this step's lags, then return the delayed targets."""
        wp.launch(
            bam_command_lag_draw_kernel,
            dim=len(state.lag),
            inputs=[
                state.lag,
                state.step_count,
                state.phase,
                state.rng_seed,
                self.min_delay,
                self.buf_depth,
                self.hold_prob,
                self.update_period,
            ],
            outputs=[self.delay_steps],
            device=state.lag.device,
        )
        return super().compute(target_pos, target_vel, feedforward, target_pos_indices, target_vel_indices, state, dt)

    def update_state(self, target_pos, target_vel, feedforward, pos_indices, vel_indices, current_state, next_state):
        """Push the commands into the delay buffer and carry the lag stream to the next state."""
        super().update_state(target_pos, target_vel, feedforward, pos_indices, vel_indices, current_state, next_state)
        if next_state is None:
            return
        wp.launch(
            bam_command_lag_advance_kernel,
            dim=len(current_state.lag),
            inputs=[self.delay_steps, current_state.step_count, current_state.phase, current_state.rng_seed],
            outputs=[next_state.lag, next_state.step_count, next_state.phase, next_state.rng_seed],
            device=current_state.lag.device,
        )


class BamFriction:
    """Gearbox friction of a BAM group's servos, which MuJoCo applies as a DOF friction constraint.

    Before each actuator step, :meth:`compute_budget` turns the servo velocity, the previous solve's external load and
    the previous step's applied effort into a velocity-independent friction budget, and writes it into the model's
    joint friction for the next solve. After the step, :meth:`record_applied_effort` stores the applied effort for the
    next budget. Both run in CUDA graphs.
    """

    def __init__(self, motor: BamMotorCfg, dof_indices: wp.array, num_envs: int):
        """Initialize the friction state of a group's servo DOFs.

        Args:
            motor: Identified motor and gearbox fit.
            dof_indices: Model DOF of each servo, environment-major, shape ``(num_envs * num_group_joints,)``.
            num_envs: Number of environments.
        """
        device = dof_indices.device
        self.dof_indices = dof_indices
        """Model DOF of each servo, environment-major, shape ``(N,)``."""
        self.fit = BamFrictionFit()
        """Friction fit of the servos' motor."""
        for name in _FRICTION_FIT_FIELDS:
            setattr(self.fit, name, getattr(motor, name))
        for flag, value in BAM_MODEL_FLAGS[motor.model].items():
            setattr(self.fit, flag, value)
        shape = (num_envs, len(dof_indices) // num_envs)
        self.friction_scale = wp.ones(shape, dtype=wp.float32, device=device)
        """Multiplier of the friction budget [-], shape ``(num_envs, num_group_joints)``. Writable."""
        self.prev_applied_torque = wp.zeros(shape, dtype=wp.float32, device=device)
        """Applied effort of the previous step [N.m], shape ``(num_envs, num_group_joints)``. Zeroed on reset."""
        self.friction_budget = wp.zeros(shape, dtype=wp.float32, device=device)
        """Velocity-independent friction budget of the last step [N.m], shape ``(num_envs, num_group_joints)``."""

    def compute_budget(self, joint_qd: wp.array, observables: Any, joint_friction: wp.array) -> None:
        """Compute this step's friction budget from the previous solve's loads and write it into the joint friction.

        Args:
            joint_qd: Joint velocities of the simulation state [rad/s].
            observables: Newton MuJoCo solver observables with ``qfrc_bias``, ``qfrc_constraint`` and
                ``qfrc_frictionloss`` [N.m].
            joint_friction: Model joint friction the solver applies [N.m]; the servo DOFs receive the budget.
        """
        wp.launch(
            bam_friction_budget_kernel,
            dim=len(self.dof_indices),
            inputs=[
                joint_qd,
                self.dof_indices,
                observables.qfrc_bias,
                observables.qfrc_constraint,
                observables.qfrc_frictionloss,
                self.prev_applied_torque.flatten(),
                self.friction_scale.flatten(),
                self.fit,
            ],
            outputs=[self.friction_budget.flatten(), joint_friction],
            device=self.dof_indices.device,
        )

    def record_applied_effort(self, joint_f: wp.array) -> None:
        """Store the effort the actuators applied this step.

        Args:
            joint_f: Control efforts after the actuator step [N.m].
        """
        wp.launch(
            gather_dof_values_kernel,
            dim=len(self.dof_indices),
            inputs=[joint_f, self.dof_indices],
            outputs=[self.prev_applied_torque.flatten()],
            device=self.dof_indices.device,
        )

    def reset(self, env_ids: Sequence[int] | slice, env_mask: wp.array | None = None) -> None:
        """Clear the applied-effort history of the given environments; *env_mask* takes precedence."""
        selection = wp.to_torch(env_mask) if env_mask is not None else env_ids
        wp.to_torch(self.prev_applied_torque)[selection] = 0.0


def get_bam_friction_scale(articulation: Articulation, name: str) -> wp.array:
    """Return the live friction-budget multiplier of a BAM actuator group.

    Args:
        articulation: Newton articulation that owns the group.
        name: Actuator group name.

    Returns:
        The writable multiplier [-], shape ``(num_envs, num_group_joints)``.

    Raises:
        KeyError: If the articulation has no BAM group *name*.
    """
    return articulation._actuator_control.bam_frictions[name].friction_scale


register_actuator_component(BAM_COMMAND_LAG_API, BamCommandLag, ComponentKind.COMMAND_INTERFACE)
register_actuator_component(BAM_ENCODER_API, ActuatorSensorEncoder, ComponentKind.SENSOR)
