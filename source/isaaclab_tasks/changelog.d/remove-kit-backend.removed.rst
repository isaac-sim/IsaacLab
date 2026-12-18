* **Breaking:** Removed the unused ``use_fabric`` argument from ``parse_env_cfg()``. Pass overrides by keyword.
* Moved ``GalbotLeftArmJointPositionCubeStackVisuomotorEnvCfg`` from ``stack_rmp_rel_env_cfg``
  to ``stack_visuomotor_env_cfg``. The old import still works with a deprecation warning.
* **Breaking:** Unset ``USE_RELATIVE_MODE`` for joint-position policies. XR wrist poses are not
  joint targets. For keyboard or SpaceMouse control, use
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-IK-Rel``.
* **Breaking:** Removed ``IsaacContrib-Place-Toy2Box-Agibot-Right-Arm-RmpFlow``,
  ``IsaacContrib-Place-Mug-Agibot-Left-Arm-RmpFlow``, ``IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-RmpFlow``,
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-RmpFlow``,
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor`` and
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-RmpFlow``.
  Use the matching ``-IK-Rel`` tasks for new commands. Keep Isaac Lab 3.1 for RMPflow recordings.
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-Joint-Position`` stays.
* **Breaking:** Removed ``SURFACE_GRIPPER_PHYSX_CFG``, the ``raise_if_surface_gripper_on_newton`` and ``raise_if_surface_gripper_on_gpu``
  helpers, and the ``randomize_visual_texture_material`` stack event.
