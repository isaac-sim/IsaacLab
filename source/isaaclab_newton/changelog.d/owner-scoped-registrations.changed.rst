* **Breaking:** Changed the Newton step hooks and solver-output requests to hold their owner weakly, so a hook or
  request ends when its owner is freed, and :meth:`~isaaclab.physics.PhysicsManager.deregister_owner` also ends an
  owner's step hooks and solver-output requests. Owners of solver-output requests must be weakly referenceable; keep
  an object that registers a hook alive for as long as the hook should run.
