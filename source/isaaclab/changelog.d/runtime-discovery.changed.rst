* **Breaking:** Replaced ``launcher_type`` and ``SimulationLauncher`` with ``prepare_launch(consumers, configs)``.
  Validate shared requirements in this function and return a context manager for startup and cleanup.
* Reduced launch validation time by selecting physics and viewers during runtime discovery.
* **Breaking:** Omit ``--viz`` to run headlessly, including demos. Remove ``--viz none`` from existing commands.
  Pass ``--viz newton`` to open a viewer and ``--video`` to record SONIC.
