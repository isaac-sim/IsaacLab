* **Breaking:** Removed the unused ``use_fabric`` argument from ``parse_env_cfg()``. Pass overrides by keyword.
* **Breaking:** Renamed ``isaaclab_tasks.contrib.stack.config.galbot.stack_rmp_rel_env_cfg`` to ``stack_visuomotor_env_cfg``.
  :class:`~isaaclab_tasks.contrib.stack.config.galbot.stack_visuomotor_env_cfg.GalbotLeftArmJointPositionCubeStackVisuomotorEnvCfg`
  no longer reads the ``USE_RELATIVE_MODE`` environment variable and always uses keyboard and SpaceMouse
  teleoperation, the previous default.
* **Breaking:** Removed ``IsaacContrib-Place-Toy2Box-Agibot-Right-Arm-RmpFlow``,
  ``IsaacContrib-Place-Mug-Agibot-Left-Arm-RmpFlow``, ``IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-RmpFlow``,
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-RmpFlow``,
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor`` and
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-RmpFlow``.
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-Joint-Position`` stays.
* **Breaking:** Removed ``SURFACE_GRIPPER_PHYSX_CFG``, the ``raise_if_surface_gripper_on_newton`` and ``raise_if_surface_gripper_on_gpu``
  helpers, and the ``randomize_visual_texture_material`` stack event.
