* Added :class:`~isaaclab.physics.WeakCallback`, a bound method held weakly: calling it once its object is freed
  does nothing, and it compares equal to the method it holds.
* Added :meth:`~isaaclab.physics.PhysicsManager.deregister_owner` to end every registration an object made.
