* Changed OVRTX lidars to write their poses to the engine only when the pose version of their parent changes. A
  lidar mounted on a frame without a rigid body under OvPhysX writes its pose once instead of at every step.
