* Changed the default physics of :class:`~isaaclab.sim.SimulationCfg` from Isaac Sim PhysX to
  :class:`~isaaclab_newton.physics.NewtonCfg`, so a simulation that leaves ``physics`` unset no longer
  needs Kit for physics. Set :class:`~isaaclab_isaacsim.physics.PhysxCfg` to keep Isaac Sim PhysX.
