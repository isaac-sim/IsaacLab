* Changed the Franka Pour task to author its bowls' MPM collider margin and friction with
  :class:`~isaaclab_newton.sim.schemas.MPMCollisionCfg` on the cup spawns, instead of overwriting their rigid
  margin and friction in a Newton builder hook. The solver receives the same collider materials.
* Changed the Rizon-Sharpa coffee demo to author its container and spoon MPM margins with
  :class:`~isaaclab_newton.sim.schemas.MPMCollisionCfg` on their spawns, and added
  ``CoffeeDemoEnvCfg.container_margin_voxels`` for the container margin that was fixed at 0.3 voxels. The solver
  receives the same collider materials.
