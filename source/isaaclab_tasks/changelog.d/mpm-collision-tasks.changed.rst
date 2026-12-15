* Changed the Franka Pour task and the Rizon-Sharpa coffee demo to declare which colliders touch the MPM media with
  scene :attr:`~isaaclab.scene.InteractiveSceneCfg.collision_filter` groups, and to author their MPM margins and
  friction with :class:`~isaaclab_newton.sim.schemas.MPMCollisionCfg` on the scene spawns, instead of rewriting shape
  flags, margins and friction in Newton builder hooks.
* Added ``CoffeeDemoEnvCfg.container_margin_voxels`` for the coffee demo's container margin, which was fixed at
  0.3 voxels.
