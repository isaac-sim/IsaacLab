* **Breaking:** Changed the Galbot right-arm suction and UR10 suction stack tasks to run on Newton, the only
  backend that implements :class:`~isaaclab.assets.SurfaceGripperCfg`. They no longer force CPU simulation.
* Changed the H2 Sharpa pack-AGX and pick-and-place-apple tasks and the G1 Inspire pick-place task to
  :class:`~isaaclab_ov.physics.OvPhysxCfg`.
