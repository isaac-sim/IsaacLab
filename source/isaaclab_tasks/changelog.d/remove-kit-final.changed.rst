* Renamed ``isaaclab_tasks.contrib.stack.config.galbot.stack_rmp_rel_env_cfg`` to ``stack_visuomotor_env_cfg``.
  :class:`~isaaclab_tasks.contrib.stack.config.galbot.stack_visuomotor_env_cfg.GalbotLeftArmJointPositionCubeStackVisuomotorEnvCfg`
  no longer reads the ``USE_RELATIVE_MODE`` environment variable and always uses keyboard and SpaceMouse
  teleoperation, the previous default.
