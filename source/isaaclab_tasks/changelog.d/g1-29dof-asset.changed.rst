* Changed ``Isaac-Motion-Tracking-G1`` to use :obj:`~isaaclab_assets.robots.unitree.G1_CFG` instead of a task-local copy.
  The motor settings of every joint are unchanged, but the actuators are now grouped by motor instead of by limb, so
  update overrides of the former ``legs``, ``feet``, ``waist``, ``waist_yaw`` and ``arms`` groups.
* Changed the G1 locomanipulation tasks to use :obj:`~isaaclab_assets.robots.unitree.G1_HIGH_PD_CFG`, the new name of
  ``G1_29DOF_CFG``. The robot settings are unchanged.
