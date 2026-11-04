* Fixed :class:`~isaaclab.controllers.pink_ik.PinkIKController` raising ``FileNotFoundError`` when
  :attr:`~isaaclab.controllers.pink_ik.PinkIKControllerCfg.mesh_path` points to a local mesh directory.
* Fixed :class:`~isaaclab.controllers.pink_ik.PinkIKController` raising ``ValueError: 'floating_base' is not in list``
  for floating-base robots loaded from ``usd_path`` or from a URDF with a floating root joint. The floating root is
  now locked at the robot base, the frame Pink IK targets are expressed in.
