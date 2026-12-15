* Added the ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-IK-Rel`` and
  ``IsaacContrib-Stack-Cube-Galbot-Left-Arm-Gripper-Visuomotor-IK-Rel`` tasks. They drive the Galbot left arm with
  relative end-effector pose commands through differential IK, so they run without Isaac Sim, unlike the RMPflow
  variants. Both IK tasks keep commanded arm positions within Galbot's soft joint limits.
