* Added :meth:`~isaaclab.physics.PhysicsManager.set_gravity_mask`, which sets the gravity of the masked worlds, and
  :attr:`~isaaclab.physics.PhysicsManager.per_world_gravity`, which tells whether each world has its own. Backends
  with one gravity for the scene set it to that of the first masked world, through
  :meth:`~isaaclab.physics.PhysicsManager.set_gravity`.
* Added :meth:`~isaaclab.assets.BaseArticulation.invalidate_state_mask` and
  :meth:`~isaaclab.assets.BaseRigidObject.invalidate_state_mask`, which do the work that state writes skip with
  ``skip_forward``, so that several writes can share it.
* Added :meth:`~isaaclab.assets.BaseArticulation.set_materials_mask` and
  :meth:`~isaaclab.assets.BaseRigidObject.set_materials_mask`, which set the friction and restitution of every
  shape of the masked bodies, per world and body.
