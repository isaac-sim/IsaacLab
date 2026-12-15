* Changed Newton-executed BAM servos to run on Newton's :class:`~newton.actuators.ActuatorControlPD` with duty
  output, :class:`~newton.actuators.ClampingCurrentDuty`, :class:`~newton.actuators.MotorDC`,
  :class:`~newton.actuators.PowerSupplyDCSource` and :class:`~newton.actuators.ActuatorSensorEncoder`. Isaac Lab
  keeps the random command lag and the gearbox friction, which reads the previous solve's loads from the MuJoCo
  solver observables.
* Changed the BAM supply to one per actuator group and environment, so separate BAM groups of one robot sag
  independently.
