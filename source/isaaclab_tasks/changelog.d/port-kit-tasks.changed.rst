* Changed the PhysX physics of the G1 Terrain, Keyboard SO101, Drone ARL, and NutPour and ExhaustPipe GR1T2 Pink IK
  tasks from Isaac Sim PhysX to :class:`~isaaclab_ov.physics.OvPhysxCfg`, so they run without Kit. The two Pink IK
  tasks load the committed GR1T2 kinematics URDF instead of converting the robot USD with Isaac Sim at startup.
