* Added :meth:`~isaaclab.app.SimulationLauncher.resolve_configs`, which :func:`~isaaclab.app.launch_simulation`
  calls for each required runtime before any runtime starts, so a backend's launcher can derive its settings from
  every declared consumer. The core launcher no longer contains OVRTX startup-mode policy.
