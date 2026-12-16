* **Breaking:** :data:`~isaaclab_assets.robots.universal_robots.UR10_LONG_SUCTION_CFG` and
  :data:`~isaaclab_assets.robots.universal_robots.UR10_SHORT_SUCTION_CFG` now compensate gravity on Newton.
  Their ``spawn.rigid_props`` is a list. Apply overrides to the corresponding ``PhysxRigidBodyCfg`` or
  ``MujocoRigidBodyCfg`` entry.
