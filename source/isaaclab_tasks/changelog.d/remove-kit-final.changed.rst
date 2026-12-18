* Moved ``GalbotLeftArmJointPositionCubeStackVisuomotorEnvCfg`` from ``stack_rmp_rel_env_cfg``
  to ``stack_visuomotor_env_cfg``. The old import still works with a deprecation warning.
* **Breaking:** Unset ``USE_RELATIVE_MODE`` for joint-position policies. XR wrist poses are not
  joint targets. For keyboard or SpaceMouse control, use
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-IK-Rel``.
