* Changed the PhysX manager to register Isaac events through
  :meth:`~isaaclab.physics.PhysicsManager.register_callback`, so those registrations also end with their owner, and
  to store the exception of every subscribed callback, which the carb event bus would otherwise swallow.
* **Breaking:** Changed the Isaac Sim assets and sensors to take the simulation they belong to as a required
  constructor argument, ``Articulation(cfg, sim)``. :class:`~isaaclab_isaacsim.assets.SurfaceGripper` takes it
  positionally instead of as an optional keyword.
