* Fixed type checkers rejecting :class:`~isaaclab_tasks.utils.PresetCfg` instances, such as a physics preset passed as
  ``SimulationCfg(physics=...)``: they now take a preset for the config that it resolves to.
