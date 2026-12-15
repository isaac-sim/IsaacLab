* Changed the Franka Pour task and the Rizon-Sharpa coffee demo to author their MPM margins and friction with
  :class:`~isaaclab_newton.sim.schemas.MPMCollisionCfg` on the scene spawns, instead of rewriting them in Newton
  builder hooks. The coffee demo keeps its containers and spoon out of rigid contact with a scene
  :attr:`~isaaclab.scene.InteractiveSceneCfg.collision_filter` group.
* Added ``CoffeeDemoEnvCfg.container_margin_voxels`` for the coffee demo's container margin, which was fixed at
  0.3 voxels.
