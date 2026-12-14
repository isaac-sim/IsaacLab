* Changed the default :attr:`~isaaclab_newton.physics.KaminoSCCCfg.bilateral_solver_type` from ``"LLTB"`` to
  ``"LLTBRCM"``, matching Newton's default. On the Cartpole, Four-bar Pole, Ant, AnymalD, G1 and DR Legs Kamino
  presets, LLTBRCM shortened mean environment steps by 11 to 66 %, and iteration counts, converged fractions and
  residuals agreed with LLTB to 2 to 3 digits.
* Changed the default :attr:`~isaaclab_newton.physics.KaminoPADMMCfg.use_graph_conditionals` to ``True``, matching
  Newton's default. P-ADMM now stops once every world has converged instead of replaying all iterations, which
  shortened mean Cartpole and Four-bar Pole steps by about 20 %. On the Ant, AnymalD, G1 and DR Legs tasks, which
  have contacts, the median step grew by at most 3 %; six repeated DR Legs runs showed no change in the mean.
* Set ``bilateral_solver_type="LLTB"`` or ``use_graph_conditionals=False`` to keep the previous behavior.
