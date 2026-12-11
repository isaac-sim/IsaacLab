* **Breaking:** Removed ``use_collision_detector`` and ``collision_detector`` from the Kamino solver configs, and
  :class:`KaminoCollisionDetectorCfg`, because Newton retired Kamino's internal collision detector. Kamino now
  always takes contacts from Newton's collision pipeline; configure it with
  :attr:`~isaaclab_newton.physics.NewtonCfg.collision_cfg`.
* Removed ``NewtonManager.shares_materials`` and ``NewtonSolver.shares_materials``. Only Kamino's internal
  detector shared one material table across environments, so material randomization is now always per
  environment and shape.
