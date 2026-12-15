* **Breaking:** Changed :class:`~isaaclab.actuators.BamActuatorCfg` to author Newton's actuator components:
  ``NewtonPDControlAPI`` with duty output, ``NewtonCurrentDutyClampingAPI``, ``NewtonDCMotorAPI``, and one
  ``NewtonDCSource`` per group that the servos draw from through ``newton:powerSupply``. A delay authors Isaac
  Lab's ``IsaacLabBamCommandLagAPI`` and a backlash template ``IsaacLabActuatorEncoderAPI`` on the play hinge. BAM
  now replaces the selected joints' USD actuators and requires the complete motor fit, ``kp_fw`` and ``vin``.
* **Breaking:** Changed the BAM supply sag to a series resistance on the supply current,
  ``vin - supply_resistance * I``, instead of ``vin - sag_gain * sum_j |tau_j|``. Removed ``vin_drop_gain_range``
  and ``vin_min``; set ``supply_resistance_range`` instead.
* **Breaking:** Changed :class:`~isaaclab.actuators.BamActuatorCfg` to reject ``actuator_effort_limit``: Newton's
  clamps bound the motor duty, and the current limit holds the torque near ``kt * max_current``.
