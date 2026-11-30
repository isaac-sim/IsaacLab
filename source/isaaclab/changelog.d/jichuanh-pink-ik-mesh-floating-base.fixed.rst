* Fixed :class:`~isaaclab.controllers.pink_ik.PinkIKController` raising ``FileNotFoundError`` when
  :attr:`~isaaclab.controllers.pink_ik.PinkIKControllerCfg.mesh_path` points to a local mesh directory.
* Fixed :class:`~isaaclab.controllers.pink_ik.PinkIKController` raising ``ValueError: 'floating_base' is not in list``
  for floating-base robots, loaded from ``usd_path`` or from a URDF with the floating root joint the URDF exporter
  writes. Pink IK locks that root at the model origin, so the robot base sits there as for a fixed-base robot; a
  floating root joint with a non-zero origin is rejected.
