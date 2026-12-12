* Added :attr:`~isaaclab_newton.physics.NewtonCfg.monitors` with
  :class:`~isaaclab_newton.physics.MJWarpOverflowMonitorCfg`, which retains every substep's overflow flags on the
  device, including inside CUDA graphs, and warns or raises at a configured interval.
