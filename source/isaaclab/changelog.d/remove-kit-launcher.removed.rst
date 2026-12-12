* **Breaking:** Removed Isaac Sim (Kit) launching from :func:`~isaaclab.app.launch_simulation`, along with
  :class:`isaaclab.app.AppLauncher`, ``isaaclab.app.sim_launcher.fuse_kit_args``, the ``--experience`` and
  ``--kit_args`` launcher options, the ``require_kit`` launcher key, and the Kit deprecation warning. Select
  Newton or OvPhysX physics and the OVRTX or Newton renderers instead.
* **Breaking:** Removed the Isaac Sim commands from the ``isaaclab`` CLI: ``-s``/``--sim``, ``--isaacsim_source``,
  the ``--isaac_path`` option of ``--editor``, the ``_isaac_sim`` runtime delegation of ``-p`` and the workflow
  commands, and ``isaaclab.cli.prebundles``.
* **Breaking:** Removed the ``experience`` and ``kit_args`` fields of
  :class:`~isaaclab.benchmark.BenchmarkLauncherConfig`, the ``frametime_recorders`` argument of the benchmark
  core, the ``physx`` micro-benchmark and asset-suite physics variants, and the PhysX-only legacy state-writer
  asset workloads. Use the ``ovphysx`` variant instead.
* **Breaking:** Removed the ``isaacsim``, ``kit`` and ``isaaclab_physx`` fields of
  :class:`~isaaclab.benchmark.Versions` and the ``physx`` physics backend label, and bumped the benchmark schema
  to 1.6.
* Removed the ``carb.settings`` backend of :class:`~isaaclab.app.SettingsManager`; settings are always stored
  in process.
