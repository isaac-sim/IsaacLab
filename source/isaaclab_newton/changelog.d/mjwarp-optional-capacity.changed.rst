* Changed :attr:`~isaaclab_newton.physics.MJWarpSolverCfg.njmax` to default to ``None``, which lets the solver
  size the constraint capacity from the model, consistent with ``nconmax``. Set ``njmax=300`` to keep the
  previous fixed capacity.
