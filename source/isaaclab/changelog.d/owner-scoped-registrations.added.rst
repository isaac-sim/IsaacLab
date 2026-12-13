* Added :class:`~isaaclab.physics.OwnedCallback`, a registered callback that ends with an explicit owner without
  keeping it alive: the owner and its own methods are held weakly, any other callable until the owner ends.
* Added :meth:`~isaaclab.physics.PhysicsManager.deregister_owner` to end every registration of an owner when it is
  removed or closed, and :meth:`~isaaclab.physics.PhysicsManager.end_freed_owners` to end the registrations of freed
  owners at a safe point. Dispatch, registration and the Newton step call it.
