* Added :attr:`~isaaclab.sim.spawners.from_files.from_files_cfg.FileCfg.make_uninstanceable` to
  :class:`~isaaclab.sim.spawners.from_files.from_files_cfg.UrdfFileCfg` and
  :class:`~isaaclab.sim.spawners.from_files.from_files_cfg.MjcfFileCfg` by moving it from
  :class:`~isaaclab.sim.spawners.from_files.from_files_cfg.UsdFileCfg` to the shared base, so spawn-time overrides
  such as ``collision_props`` reach the colliders the importers author inside USD instances.
