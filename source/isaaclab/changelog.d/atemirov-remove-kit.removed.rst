* **Breaking:** Removed the Kit launcher, runtime bridges, mesh converter, Fabric toggle, Kit UI, and Isaac Sim installation support. Used standalone Newton by default; migrated PhysX schema imports to ``isaaclab_ov``. Replaced Kit selectors with ``physics=ovphysx``, ``renderer=ovrtx``, and a standalone visualizer. See :ref:`kit-removal-migration`.

* Removed the Kit Fabric stage helpers and ``fabric`` arguments from USD stage utilities.
  Callers used the USD stage or the standalone scene-data provider instead.
  ``render_enabled=False`` now suppressed automatic standalone rendering and visualization.

* Removed the Kit-only ``BenchmarkLauncherConfig.enable_cameras`` and ``xr`` options and
  ``BaseIsaacLabBenchmark.frametime_recorders`` argument. Standalone cameras used task
  renderer configuration; benchmark timing continued through standalone measurement hooks.
