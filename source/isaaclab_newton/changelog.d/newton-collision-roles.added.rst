* Added :class:`~isaaclab_newton.sim.schemas.NewtonCollisionRolesCfg` to choose per collider whether it collides with
  other shapes, with particles, or both. The Newton cloner applies the authored ``isaaclab:newton:collideShapes`` and
  ``isaaclab:newton:collideParticles`` attributes to the imported shapes before replication.
