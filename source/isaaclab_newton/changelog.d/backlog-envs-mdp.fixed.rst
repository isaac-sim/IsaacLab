* Fixed :class:`~isaaclab.envs.mdp.randomize_physics_scene_gravity` on Newton accumulating repeated ``"add"`` and
  ``"scale"`` calls, which could flip gravity upward. Each call now starts from ``env.sim.cfg.gravity``, as on PhysX.
