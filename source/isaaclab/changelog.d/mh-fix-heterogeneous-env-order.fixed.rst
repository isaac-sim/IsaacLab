* Fixed PhysX asset views mapping view index ``i`` to a different environment when a multi-asset spawner
  placed prototypes outside ``env_0``. :class:`~isaaclab.cloner.UsdReplicateContext` now orders the
  environment prims by index, so resets no longer move tables and objects of ``Isaac-Lift-Franka`` into
  other environments.
