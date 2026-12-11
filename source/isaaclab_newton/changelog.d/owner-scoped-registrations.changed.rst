* **Breaking:** Changed the Newton step hooks and solver-output requests to hold their owner weakly, so a hook or
  request ends when its owner is freed, and :meth:`~isaaclab.physics.PhysicsManager.deregister_owner` also ends an
  owner's step hooks and solver-output requests. Owners of solver-output requests must be weakly referenceable; keep
  an object that registers a hook alive for as long as the hook should run.
* **Breaking:** Changed the Newton assets and sensors to take the simulation they belong to as a required
  constructor argument, ``Articulation(cfg, sim)``. :class:`~isaaclab_newton.assets.SurfaceGripper` takes it
  positionally instead of as an optional keyword.
