* Added :attr:`~isaaclab.sim.views.BaseFrameView.world_pose_version`, which changes with each pose write through a
  view whose poses only those writes change, so a caller can keep the poses it read at one version. It is ``None``
  by default, because physics can move the prims of a view at any time.
