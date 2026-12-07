* Changed the ``physx`` physics preset to always select the task's :class:`~isaaclab_ov.physics.OvPhysxCfg` when the
  task has one. It selected Isaac Sim PhysX when Kit was running. The DR legs, G1 terrain, SO101 keyboard, NIST and
  surface-gripper stack tasks have no OvPhysX configuration and keep Isaac Sim PhysX under ``physx``.
