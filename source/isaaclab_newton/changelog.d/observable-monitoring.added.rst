* Added :attr:`~isaaclab_newton.physics.NewtonCfg.monitors` with
  :class:`~isaaclab_newton.physics.MJWarpOverflowMonitorCfg` and
  :class:`~isaaclab_newton.physics.MJWarpConvergenceMonitorCfg`, which retain every substep's
  measurement on the device, including inside CUDA graphs, and warn or raise at a configured interval.
