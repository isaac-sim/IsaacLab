* Fixed :class:`~isaaclab.controllers.pink_ik.PinkIKController` raising ``FileNotFoundError`` when
  :attr:`~isaaclab.controllers.pink_ik.PinkIKControllerCfg.mesh_path` points to a local mesh directory.
* Fixed :class:`~isaaclab.controllers.pink_ik.PinkIKController` raising ``ValueError: 'floating_base' is not in list``
  for floating-base robots loaded from ``usd_path``. The USD-to-URDF conversion now fixes the exporter's floating root
  joint, so the robot base is the frame Pink IK targets are expressed in, as for a fixed-base robot.
