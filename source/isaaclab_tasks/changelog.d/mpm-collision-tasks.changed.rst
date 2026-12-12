* Changed the Franka Pour task and the Rizon-Sharpa coffee demo to author their colliders' roles with
  :class:`~isaaclab_newton.sim.schemas.NewtonCollisionRolesCfg` and their MPM margins and friction with
  :class:`~isaaclab_newton.sim.schemas.MPMCollisionCfg` on the scene spawns, instead of rewriting shape flags,
  margins and friction in Newton builder hooks. The solvers receive the same shapes and collider materials.
* Added ``CoffeeDemoEnvCfg.container_margin_voxels`` for the coffee demo's container margin, which was fixed at
  0.3 voxels.
