* Fixed :class:`~isaaclab_ov.assets.RigidObject` and :class:`~isaaclab_ov.assets.RigidObjectCollection`
  raising a ``Long`` tensor error on the first reset when :attr:`~isaaclab.sim.SimulationCfg.gravity`
  held integer components such as ``(0, 0, 0)``.
