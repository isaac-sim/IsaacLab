# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING
from typing import Literal

from isaaclab.utils.configclass import configclass

from .actuator_base_cfg import ActuatorBaseCfg

BAM_COMMAND_LAG_API = "IsaacLabBamCommandLagAPI"
"""USD API schema token of the BAM random command lag, an Isaac Lab-registered Newton command interface."""

BAM_ENCODER_API = "IsaacLabActuatorEncoderAPI"
"""USD API schema token under which Isaac Lab registers Newton's :class:`~newton.actuators.ActuatorSensorEncoder`."""

BAM_STIFF_SOLREF_FRICTION: tuple[float, float] = (-5.0e4, -2.0e2)
"""Stiff ``(-stiffness, -damping)`` friction solref from the reference BAM implementation [N.m/rad, N.m.s/rad]."""

BAM_STIFF_SOLIMP_FRICTION: tuple[float, float, float, float, float] = (0.99, 0.9999, 0.001, 0.5, 2.0)
"""Friction-constraint impedance profile paired with :data:`BAM_STIFF_SOLREF_FRICTION` [-]."""

BAM_MODEL_FLAGS: dict[str, dict[str, int]] = {
    "m1": {"stribeck": 0, "load_dependent": 0, "quadratic": 0},
    "m2": {"stribeck": 1, "load_dependent": 0, "quadratic": 0},
    "m5": {"stribeck": 1, "load_dependent": 1, "quadratic": 0},
    "m6": {"stribeck": 1, "load_dependent": 1, "quadratic": 1},
}
"""Gearbox friction terms each BAM model enables."""


@configclass
class BamMotorCfg:
    """Identified BAM motor and gearbox fit, shared by all joints of an actuator group."""

    model: Literal["m1", "m2", "m5", "m6"] = MISSING
    """Friction variant: Coulomb, Stribeck, directional load-dependent, or quadratic."""

    kt: float = MISSING
    """Motor torque/back-EMF constant [N.m/A or V.s/rad]."""

    resistance: float = MISSING
    """Winding resistance [Ohm]."""

    error_gain: float = MISSING
    """Position-error-to-duty-cycle factor per unit of firmware gain [1/rad]."""

    max_pwm: float = 1.0
    """Maximum duty-cycle magnitude [-]."""

    max_current: float = MISSING
    """Firmware current limit [A]. Zero disables current limiting."""

    friction_base: float = MISSING
    """Coulomb friction [N.m]."""

    friction_viscous: float = MISSING
    """Viscous friction coefficient [N.m.s/rad], applied as passive joint damping."""

    friction_stribeck: float = 0.0
    """Additional near-rest friction [N.m]."""

    dtheta_stribeck: float = 1.0
    """Stribeck decay velocity [rad/s]."""

    alpha: float = 1.0
    """Stribeck decay exponent [-]."""

    load_friction_motor: float = 0.0
    """Motor-side load-dependent friction coefficient [-]."""

    load_friction_external: float = 0.0
    """External-side load-dependent friction coefficient [-]."""

    load_friction_motor_stribeck: float = 0.0
    """Motor-side near-rest load-dependent friction coefficient [-]."""

    load_friction_external_stribeck: float = 0.0
    """External-side near-rest load-dependent friction coefficient [-]."""

    load_friction_motor_quad: float = 0.0
    """Motor-side quadratic load-coupling coefficient [1/(N.m)]."""

    load_friction_external_quad: float = 0.0
    """External-side quadratic load-coupling coefficient [1/(N.m)]."""

    def validate_config(self) -> None:
        """Reject friction variants the BAM drive does not implement.

        Raises:
            ValueError: If the model is not m1, m2, m5, or m6.
        """
        if self.model not in BAM_MODEL_FLAGS:
            raise ValueError(f"Unsupported BAM model {self.model!r}; expected m1, m2, m5, or m6.")


@configclass
class BamActuatorCfg(ActuatorBaseCfg):
    """Configuration for the BAM voltage-domain servo actuator.

    Requires ``use_newton_actuators=True`` with Newton's MJWarp solver. Like other explicit
    actuators, it replaces existing USD actuators on the selected joints. Newton runs the firmware
    (:class:`~newton.actuators.ActuatorControlPD` with duty output), the current and PWM limits
    (:class:`~newton.actuators.ClampingCurrentDuty`), the DC motor (:class:`~newton.actuators.MotorDC`), the
    supply (:class:`~newton.actuators.PowerSupplyDCSource`) and the play-angle read
    (:class:`~newton.actuators.ActuatorSensorEncoder`). Isaac Lab adds the random command lag, as a Newton command
    interface, and the gearbox friction.

    The motor torque is not clamped further: the current limit and the PWM range bound it.
    :attr:`~isaaclab.actuators.ActuatorBaseCfg.actuator_effort_limit` must stay unset.
    """

    class_type: type | None = None
    """None: Newton builds the actuator from the authored USD schemas."""

    stiffness: dict[str, float] | float | None = None
    """Unused. The firmware gain is :attr:`kp_fw`."""

    damping: dict[str, float] | float | None = None
    """Unused. Damping is the motor's back-EMF."""

    motor: BamMotorCfg = MISSING
    """Identified motor and gearbox fit."""

    kp_fw: float = MISSING
    """Firmware proportional gain [-]."""

    vin: float = MISSING
    """Nominal supply voltage [V]. Overridden by :attr:`vin_range` when set."""

    vin_range: tuple[float, float] | None = None
    """Range of the per-environment supply voltage [V], sampled once and held across resets."""

    supply_resistance: float = 0.0
    """Series resistance of the supply [Ohm]. Overridden by :attr:`supply_resistance_range` when set.

    Each environment's group joints share one supply, whose voltage drops by this resistance times the current the
    motors draw. Zero disables sag.
    """

    supply_resistance_range: tuple[float, float] | None = None
    """Range of the per-environment supply resistance [Ohm], sampled once and held across resets."""

    min_delay: int = 0
    """Minimum command delay [physics steps]."""

    max_delay: int = 0
    """Maximum command delay [physics steps]. Zero disables the delay."""

    delay_hold_prob: float = 0.0
    """Probability of keeping the current lag instead of resampling it [-]."""

    delay_update_period: int = 0
    """Physics steps between lag resamples, with a random per-environment phase. Zero resamples every step."""

    backlash_joint_template: str | None = None
    """Name of each servo's passive gearbox-play hinge, formatted with the servo joint name.

    For example ``"passive_{}_backlash"``. The hinge must be a revolute sibling of the servo joint. When set, the
    firmware reads servo plus play angle, while back-EMF, friction, and applied torque stay on the servo joint.
    None disables backlash.
    """

    stiff_frictionloss: bool = True
    """Use a stiff friction-constraint solver reference, since MJWarp has no noslip solver.

    Authored as the servo joints' ``mjc:solreffriction`` and ``mjc:solimpfriction``.
    """

    def validate_config(self) -> None:
        """Reject an effort limit, which the native composition does not apply.

        Raises:
            ValueError: If :attr:`~isaaclab.actuators.ActuatorBaseCfg.actuator_effort_limit` is set.
        """
        if self.actuator_effort_limit is not None:
            raise ValueError(
                "BAM has no effort limit: Newton's clamps bound the motor duty, not its torque. Limit the torque"
                " through motor.max_current and motor.max_pwm instead."
            )
