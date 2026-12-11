* Changed the PhysX physics of the G1 Terrain, Keyboard SO101, Drone ARL, and NutPour and ExhaustPipe GR1T2 Pink IK
  tasks from Isaac Sim PhysX to :class:`~isaaclab_ov.physics.OvPhysxCfg`, so they run without Kit. The two Pink IK
  tasks load the committed GR1T2 kinematics URDF instead of converting the robot USD with Isaac Sim at startup.
* Changed the Humanoid AMP tasks to :class:`~isaaclab_ov.physics.OvPhysxCfg`. The motion files are matched to the
  robot through the ``mjcf:<axis>:name`` joint attributes, because OVPhysX names multi-axis joint DOFs
  ``<joint>:<n>``.
* Changed the PhysX physics of the DrLegs Hold Pose and Walk tasks to :class:`~isaaclab_ov.physics.OvPhysxCfg`.
  OVPhysX ignores the asset's legacy PhysX joint friction, so the tasks run without it until calibrated actuator
  friction values exist.
