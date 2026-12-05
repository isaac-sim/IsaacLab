* Changed the ``physx`` physics preset to always select the task's :class:`~isaaclab_ov.physics.OvPhysxCfg`. It
  selected Isaac Sim PhysX when Kit was running.
* Changed the Galbot right-arm and UR10 surface-gripper stack tasks to set Isaac Sim PhysX directly, since the
  surface gripper only runs on Isaac Sim.
