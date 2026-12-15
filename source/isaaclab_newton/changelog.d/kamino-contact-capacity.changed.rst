* Changed :attr:`~isaaclab_newton.physics.KaminoSCCSolverCfg.max_contacts_per_world` to be forwarded to Newton's
  per-world contact capacity, which also accepts one capacity per world, ``"estimate"`` and ``"upper_bound"``.
  When ``None``, Newton estimates each world's capacity from the shape pairs it contains, instead of splitting
  ``model.rigid_contact_max`` evenly across worlds. Set ``"upper_bound"`` for the most conservative sizing.
