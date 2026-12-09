* Fixed :class:`~isaaclab_newton.physics.MPMSolver` ignoring sparse-grid capacity overflows on eager steps; the rebuild
  status is now checked after every step, so a run without CUDA graph capture raises the overflow too.
