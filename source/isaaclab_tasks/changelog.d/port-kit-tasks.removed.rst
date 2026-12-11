* Removed the PhysX particle variant of the G1 Terrain granular course, which needed Kit. The course runs on
  Newton MPM and raises a :class:`ValueError` when :class:`~isaaclab_ov.physics.OvPhysxCfg` is selected.
