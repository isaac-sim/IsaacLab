* Changed the ``IsaacContrib-Stack-Cube-UR10-Long-Suction-IK-Rel`` and ``IsaacContrib-Stack-Cube-UR10-Short-Suction-IK-Rel``
  tasks to run on Newton with the Newton surface gripper instead of Isaac Sim's surface gripper, on the default
  device instead of the CPU. Their cubes are now plain boxes, because Newton fits the block USDs' bounding-cube
  colliders as rotated boxes and the blocks rest tilted.
