* Added :meth:`~isaaclab.physics.PhysicsManager.set_gravity_mask`, which sets the gravity of the masked worlds, and
  :attr:`~isaaclab.physics.PhysicsManager.per_world_gravity`, which tells whether each world has its own. Backends
  with one gravity for the scene set it to that of the first masked world, through
  :meth:`~isaaclab.physics.PhysicsManager.set_gravity`.
