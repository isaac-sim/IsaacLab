* Fixed native Newton actuators on the PhysX backend reading stale ``joint_pos`` across decimation substeps
  when using the default identity joint ordering (``has_joint_ordering == False``).
  :meth:`~isaaclab_physx.assets.articulation.actuator_control.PhysxActuatorControl.compute_native_actuators`
  now refreshes ``joint_pos`` and ``joint_vel`` unconditionally before computing torques.
