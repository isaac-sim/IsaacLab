* Changed :class:`~isaaclab_newton.actuators.DriveBam` to derive from Newton's
  ``ActuatorControlBase`` and register as a ``ComponentKind.CONTROL`` component, following Newton
  1.9's rename of actuator drives to actuator controls. Use ``actuator.control`` instead of
  ``actuator.drive`` to reach a Newton actuator's BAM drive.
