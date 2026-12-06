* Changed :class:`~isaaclab_newton.physics.CouplerSolver` to step a coupled solver in a Warp task group while the
  step is recorded in a CUDA graph, so that independent entries of the coupled step are recorded as concurrent
  branches. This applies only with a Warp and a Newton that provide task groups; otherwise the step is unchanged.
