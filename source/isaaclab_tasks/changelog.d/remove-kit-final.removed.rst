* **Breaking:** Removed ``IsaacContrib-Place-Toy2Box-Agibot-Right-Arm-RmpFlow``,
  ``IsaacContrib-Place-Mug-Agibot-Left-Arm-RmpFlow``, ``IsaacContrib-Stack-Cube-Galbot-Right-Arm-Suction-RmpFlow``,
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-RmpFlow``,
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor`` and
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-RmpFlow``.
  Use the matching ``-IK-Rel`` tasks for new commands. Keep Isaac Lab 3.1 for RMPflow recordings.
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-Joint-Position`` stays.
* **Breaking:** Removed ``SURFACE_GRIPPER_PHYSX_CFG``, the ``raise_if_surface_gripper_on_newton`` and ``raise_if_surface_gripper_on_gpu``
  helpers, and the ``randomize_visual_texture_material`` stack event.
