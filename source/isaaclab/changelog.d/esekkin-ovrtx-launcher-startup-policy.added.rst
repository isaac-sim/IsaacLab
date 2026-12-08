* Added :meth:`~isaaclab.app.SimulationLauncher.resolve_configs`, which :func:`~isaaclab.app.validate_launch`
  calls for each required runtime, so a backend's launcher can derive its settings from every declared consumer
  before any runtime starts. The core launcher no longer contains OVRTX startup-mode policy.
