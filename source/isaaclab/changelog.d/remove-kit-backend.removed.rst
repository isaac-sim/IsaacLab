* **Breaking:** Removed the Kit backend and the remaining Kit experience. The ``isaaclab_isaacsim`` package
  remains an empty stub. Use ``isaaclab_ov`` for OVPhysX.
  Asset downloads use the US endpoint by default. Set ``ISAACSIM_ASSET_ROOT`` to use a local mirror.
* **Breaking:** Removed :class:`~isaaclab.app.AppLauncher`, :func:`~isaaclab.app.sim_launcher.fuse_kit_args` and the Kit launcher
  arguments ``--experience``, ``--kit_args`` and ``--enable_cameras``. ``require_kit`` is no longer accepted by
  :func:`~isaaclab.app.launch_simulation`, and :func:`~isaaclab.app.validate_launch` now returns only the configs.
* **Breaking:** Removed the ``physx`` (``isaaclab_isaacsim``) backend from the asset, sensor and frame-view factories and from the
  benchmark physics and asset-suite choices. Use ``newton`` or ``ovphysx``.
* **Breaking:** Removed the Kit extension helpers :func:`~isaaclab.sim.utils.enable_extension`,
  :func:`~isaaclab.sim.utils.disable_extension` and :func:`~isaaclab.sim.utils.get_extension_path`, and
  :func:`~isaaclab.utils.version.get_isaac_sim_version`, ``isaaclab.bootstrap_kernel`` and
  ``SettingsManager``. Select GPUs with ``SimulationCfg.device`` or ``--device``. Bare ``cuda`` selects GPU 0.
* **Breaking:** Removed the simulation settings accessors, ``has_gui``, ``has_offscreen_render``, and
  ``ViewerCfg.cam_prim_path``. Use ``needs_visualization_step`` for periodic viewer updates and
  ``can_render_rgb_array()`` for capture availability. Backend launchers now implement ``close()`` without an exit code.
* **Breaking:** Removed ``skip_app_pumping``, ``pumps_app_update()``, ``render_enabled``, ``has_rtx_sensors``,
  ``rerender_on_reset``, ``num_rerenders_on_reset`` and ``wait_for_textures``. Camera sensors refresh on demand
  after reset. Omit these options from environment configurations.
* **Breaking:** Removed the Kit marker backend of :class:`~isaaclab.markers.VisualizationMarkers`, the Kit prim-deletion callback of
  assets and sensors, and the Kit stage backend of :class:`~isaaclab.sim.SimulationContext`.
* **Breaking:** Removed the ``frametime_recorders`` argument of :class:`~isaaclab.benchmark.BaseIsaacLabBenchmark`, the
  ``enable_cameras``, ``experience`` and ``kit_args`` fields of :class:`~isaaclab.benchmark.BenchmarkLauncherConfig`
  and the Kit and Isaac Sim entries of the benchmark version metadata. Pass the ``backend_type`` alias
  by keyword so a positional frametime flag cannot be mistaken for a formatter.
* **Breaking:** Removed :func:`~isaaclab.utils.has_kit`. Replication no longer adds
  :class:`~isaaclab.cloner.UsdReplicateContext` on its own; list it in ``cloning_contexts`` to replicate spawned prims
  on the USD stage.
* **Breaking:** Removed ``SimulationCfg.use_fabric``. Omit this setting when creating the simulation
  configuration.
