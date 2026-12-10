* **Breaking:** Removed ``OvPhysxCfg.legacy_joint_friction_replacements``. OVPhysX ignores the legacy
  ``physxJoint:jointFriction`` coefficient, as Newton does, and articulations write the friction efforts of their
  actuator configuration when they initialize. Declare ``friction``, ``dynamic_friction`` and ``viscous_friction`` on
  the articulation's actuators instead.
