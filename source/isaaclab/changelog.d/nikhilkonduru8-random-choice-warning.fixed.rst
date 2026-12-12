* Fixed the deprecated ``random_choice`` warning of :class:`~isaaclab.sim.spawners.wrappers.MultiAssetSpawnerCfg`
  firing for default configurations. ``random_choice`` now defaults to False on it and on
  :class:`~isaaclab.sim.spawners.wrappers.MultiUsdFileCfg`, and setting it raises a :class:`FutureWarning`
  during config validation. The field will be removed in 3.2.
