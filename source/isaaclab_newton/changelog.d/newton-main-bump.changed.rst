* Changed Kamino solvers with the ``"moreau"`` integrator to own their Newton collision pipeline, built from
  :attr:`~isaaclab_newton.physics.NewtonCfg.collision_cfg`, because Moreau-Jean detects contacts at the mid-point of
  every step. :attr:`~isaaclab_newton.physics.NewtonCfg.collision_decimation` does not apply to them.
