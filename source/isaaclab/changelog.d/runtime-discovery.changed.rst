* **Breaking:** ``launch_simulation`` yields the resolved input tree. When passing a simulation config,
  use ``as sim_cfg`` and read ``sim_cfg.physics``. Bare physics configs still yield the selected backend.
* **Breaking:** Removed ``launcher_type`` and ``SimulationLauncher``.
  Manage external resources with a context manager around ``launch_simulation``.
* **Breaking:** Replaced ``apply_render_mode`` and ``apply_minimal_shading_mode`` with ``RtxRenderSettingsCfg``.
* Refresh viewer cameras before collecting launch dependencies on each validation.
* **Breaking:** Omit ``--viz`` to run headlessly, including demos. The deprecated ``--viz none`` still works for one release.
  Pass ``--viz newton`` to open a viewer and ``--video`` to record SONIC.
