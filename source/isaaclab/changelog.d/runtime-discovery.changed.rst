* **Breaking:** ``launch_simulation`` yields the resolved input tree. When passing a simulation config,
  use ``as sim_cfg`` and read ``sim_cfg.physics``. Bare physics configs still yield the selected backend.
* Deprecated ``launcher_type`` and ``SimulationLauncher`` in favor of ``prepare_launch(consumers, configs)``.
  Validate shared requirements in this function and return a context manager for startup and cleanup.
* Refresh viewer cameras before collecting launch dependencies on each validation.
* **Breaking:** Omit ``--viz`` to run headlessly, including demos. The deprecated ``--viz none`` still works for one release.
  Pass ``--viz newton`` to open a viewer and ``--video`` to record SONIC.
