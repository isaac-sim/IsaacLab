* **Breaking:** ``Isaac-Motion-Tracking-G1`` now uses :obj:`~isaaclab_assets.robots.unitree.G1_CFG`. Motor gains are
  unchanged. Replace actuator overrides for ``legs``, ``feet``, ``waist``, ``waist_yaw`` and ``arms`` with the corresponding
  motor groups. For example, hip roll and knee joints now use ``7520_22``, while hip pitch and yaw use ``7520_14``.
* Changed the G1 locomanipulation tasks to use :obj:`~isaaclab_assets.robots.unitree.G1_HIGH_PD_CFG`, the new name of
  ``G1_29DOF_CFG``. The robot settings are unchanged.
