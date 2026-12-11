* Changed the default :attr:`~isaaclab_newton.physics.KaminoSCCSolverCfg.integrator` of the Kamino solver configs
  from ``"moreau"`` to ``"euler"``, which Kamino already ran: Newton 1.9 fell back to Euler whenever Newton's
  collision pipeline supplied the contacts.
* Changed Kamino solvers with the ``"moreau"`` integrator to own their Newton collision pipeline, built from
  :attr:`~isaaclab_newton.physics.NewtonCfg.collision_cfg`, because Moreau-Jean detects contacts at the mid-point of
  every step. :attr:`~isaaclab_newton.physics.NewtonCfg.collision_decimation` does not apply to them.
