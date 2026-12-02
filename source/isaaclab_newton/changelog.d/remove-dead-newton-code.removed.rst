* Removed ``isaaclab_newton.sim.spawners.mpm.create_mpm_particle_visualization``, which had no callers; the MPM
  spawner authors its own particle visualization prim.
* Removed the unused :meth:`~isaaclab_newton.physics.NewtonManager.is_fabric_enabled` and
  ``NewtonManager.request_extended_contact_attribute`` methods.
* Removed the unused ``ContactSensorCfg.sensor_body_prim_expr`` alias of ``prim_path``.
* Removed unused joint-limit, joint-velocity and joint-state kernel selectors from the Newton articulation kernels.
