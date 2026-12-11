* Added :attr:`~isaaclab.scene.InteractiveSceneCfg.collision_filter` and
  :class:`~isaaclab.physics.CollisionGroupCfg` to declare collider relationships with whole-path selectors
  and symmetric deny or allow group rules. The physics backend applies them during scene assembly;
  standalone workflows pass them to :class:`~isaaclab.cloner.ReplicateSession` or
  :func:`~isaaclab.cloner.replicate`.
* Added :mod:`isaaclab.physics.usd_collision_filter`, which compiles scene groups, authored USD collision
  groups, and environment isolation into standard USD collision groups for backends that read them.
  Authored groups follow standard ``UsdPhysics`` semantics, including merge groups and
  ``physics:invertFilteredGroups``.
