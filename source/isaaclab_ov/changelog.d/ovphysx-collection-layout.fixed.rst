* Fixed :class:`~isaaclab_ov.assets.RigidObjectCollection` with seven bodies, or six for velocities, reading its fused
  bindings as the instance-major layout of the test mock, which mis-sized its data and wrote and read state at the wrong
  rows: the layout now comes from the rank of the pose binding.
