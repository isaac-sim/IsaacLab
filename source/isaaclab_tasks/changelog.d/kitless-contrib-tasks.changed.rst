* Moved the ``IsaacContrib-Humanoid-AMP-*`` and H2 Sharpa tasks from Isaac Sim PhysX to OVPhysX.
* Stopped importing :mod:`isaaclab_isaacsim` in the contrib Stack, Lift and humanoid teleoperation tasks that
  run on OVPhysX or Newton. The surface-gripper tasks keep Isaac Sim PhysX.
