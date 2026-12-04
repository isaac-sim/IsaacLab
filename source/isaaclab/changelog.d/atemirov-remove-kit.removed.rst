* **Breaking:** Removed the Kit launcher, runtime bridges, mesh converter, Fabric toggle, Kit UI, and Isaac Sim installation support. Standalone Newton is now the default; migrated PhysX schema imports to ``isaaclab_ov``. Replaced Kit selectors with ``physics=ovphysx``, ``renderer=ovrtx``, and a standalone visualizer. See :ref:`kit-removal-migration`.

* Removed the Kit Fabric stage helpers and ``fabric`` arguments from USD stage utilities.
  Callers must use the USD stage or the standalone scene-data provider instead.
  ``render_enabled=False`` now suppresses automatic standalone rendering and visualization.

* Removed the Kit-only ``BenchmarkLauncherConfig.enable_cameras`` and ``xr`` options and
  ``BaseIsaacLabBenchmark.frametime_recorders`` argument. Standalone cameras use task
  renderer configuration; benchmark timing continues through standalone measurement hooks.

* Removed the Kit PhysX and Isaac RTX labels from benchmark run configurations. A configuration without
  explicit physics now reports the default Newton MJWarp backend.
