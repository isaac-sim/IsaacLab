* Moved OVRTX startup-mode resolution from :func:`~isaaclab.app.validate_launch` into
  :class:`~isaaclab_ov.app.OvrtxLauncher`, which resolves it through
  :meth:`~isaaclab.app.SimulationLauncher.resolve_configs`. Startup behavior is unchanged.
