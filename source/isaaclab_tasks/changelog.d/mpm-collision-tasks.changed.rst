* Changed the Franka Pour task to author its bowls' MPM collider margin and friction with
  :class:`~isaaclab_newton.sim.schemas.MPMCollisionCfg` on the cup spawns, instead of overwriting their rigid
  margin and friction in a Newton builder hook. The solver receives the same collider materials.
