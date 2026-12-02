* **Breaking:** Removed ``PhysicsManager.binding_init_event`` and ``SensorBase.initialize_event``.
  Register asset and sensor initialization callbacks on ``PhysicsEvent.PHYSICS_READY`` instead.
