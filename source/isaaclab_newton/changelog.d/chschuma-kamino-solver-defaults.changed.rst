* Changed the default :attr:`~isaaclab_newton.physics.KaminoSCCCfg.bilateral_solver_type` from ``"LLTB"`` to
  ``"LLTBRCM"``, matching Newton's default. LLTBRCM gave identical solutions and 11 to 66 % shorter environment
  steps on the Cartpole, Four-bar Pole, Ant, AnymalD, G1 and DR Legs Kamino presets.
* Changed the default :attr:`~isaaclab_newton.physics.KaminoPADMMCfg.use_graph_conditionals` to ``True``, matching
  Newton's default. P-ADMM now stops once every world has converged instead of replaying all iterations, which
  shortened Cartpole and Four-bar Pole steps by about 20 % and added at most 3 % on contact-rich tasks.
