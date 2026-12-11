* **Breaking:** Removed ``isaaclab_newton.actuators.DriveBam``. Configure BAM servos through
  :class:`~isaaclab.actuators.BamActuatorCfg` as before, and write the friction scale through
  :func:`~isaaclab_newton.actuators.get_bam_friction_scale` instead of the drive's ``friction_scale``.
  ``kp_scale``, ``kd_scale``, ``vin`` and ``sag_gain`` have no replacement; the configuration's ranges sample the
  supply.
* **Breaking:** Removed ``isaaclab_newton.physics.MjWarpActuatorBridge``.
