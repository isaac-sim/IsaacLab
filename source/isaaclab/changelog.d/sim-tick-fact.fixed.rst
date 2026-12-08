* Fixed :meth:`~isaaclab.sim.SimulationContext.get_physics_step_count` to count the physics steps integrated, after
  each step, so a Newton step that runs the whole decimation loop counts every physics step in it and a step that
  integrates nothing counts none. :meth:`~isaaclab.physics.PhysicsManager.get_simulation_time` derives from that
  count on every backend, which also fixes it returning 0 on PhysX.
