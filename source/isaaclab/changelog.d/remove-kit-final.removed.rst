* Removed :class:`~isaaclab.app.AppLauncher`, :func:`~isaaclab.app.sim_launcher.fuse_kit_args` and the Kit launcher
  arguments ``--experience``, ``--kit_args`` and ``--enable_cameras``. ``require_kit`` is no longer accepted by
  :func:`~isaaclab.app.launch_simulation`, and :func:`~isaaclab.app.validate_launch` now returns only the configs.
* Removed the ``physx`` (``isaaclab_isaacsim``) backend from the asset, sensor and frame-view factories and from the
  benchmark physics and asset-suite choices. Use ``newton`` or ``ovphysx``.
* Removed the RMPflow controller: :class:`~isaaclab.controllers.rmp_flow.RmpFlowController`,
  :class:`~isaaclab.controllers.rmp_flow_cfg.RmpFlowControllerCfg`, the ``isaaclab.controllers.config.rmp_flow``
  configs (``FRANKA_RMPFLOW_CFG``, ``GALBOT_LEFT_ARM_RMPFLOW_CFG``, ``GALBOT_RIGHT_ARM_RMPFLOW_CFG``,
  ``AGIBOT_LEFT_ARM_RMPFLOW_CFG``, ``AGIBOT_RIGHT_ARM_RMPFLOW_CFG``, ``ISAACLAB_NUCLEUS_RMPFLOW_DIR``),
  :class:`~isaaclab.envs.mdp.actions.rmpflow_actions_cfg.RMPFlowActionCfg`,
  :class:`~isaaclab.envs.mdp.actions.rmpflow_task_space_actions.RMPFlowAction` and the ``resolve_rmpflow_path``,
  ``find_lula_prebundle_dir`` and ``import_lula`` helpers of :mod:`isaaclab.controllers.utils`.
* Removed USD-to-URDF conversion for the Pink IK controller: ``convert_usd_to_urdf`` and the
  ``usd_path`` and ``urdf_output_dir`` fields of :class:`~isaaclab.controllers.pink_ik.PinkIKControllerCfg`.
  Set ``urdf_path`` instead.
* Removed :class:`~isaaclab.sim.converters.MeshConverter`, :class:`~isaaclab.sim.converters.MeshConverterCfg` and the
  mesh-file form of :attr:`~isaaclab.sim.spawners.from_files.MeshFileCfg.mesh`. Use
  :class:`~isaaclab.sim.converters.UrdfConverter` or :class:`~isaaclab.sim.converters.MjcfConverter`, or pass a
  triangle mesh.
* Removed the Kit extension helpers :func:`~isaaclab.sim.utils.enable_extension`,
  :func:`~isaaclab.sim.utils.disable_extension` and :func:`~isaaclab.sim.utils.get_extension_path`, and
  :func:`~isaaclab.utils.version.get_isaac_sim_version`, ``isaaclab.bootstrap_kernel`` and
  ``SettingsManager.set_backend``.
* Removed the Replicator events :class:`~isaaclab.envs.mdp.events.randomize_visual_texture_material` and
  :class:`~isaaclab.envs.mdp.events.randomize_visual_color`.
* Removed the Kit marker backend of :class:`~isaaclab.markers.VisualizationMarkers`, the Kit prim-deletion callback of
  assets and sensors, and the Kit stage backend of :class:`~isaaclab.sim.SimulationContext`.
* Removed the ``frametime_recorders`` argument of :class:`~isaaclab.benchmark.BaseIsaacLabBenchmark`, the
  ``enable_cameras``, ``experience`` and ``kit_args`` fields of :class:`~isaaclab.benchmark.BenchmarkLauncherConfig`
  and the Kit and Isaac Sim entries of the benchmark version metadata.
* Removed :func:`~isaaclab.utils.has_kit`. Replication no longer adds
  :class:`~isaaclab.cloner.UsdReplicateContext` on its own; list it in ``cloning_contexts`` to replicate spawned prims
  on the USD stage.
* Removed the ``tactile-sensor`` example from ``isaaclab example``. It ran on Isaac Sim PhysX.
* Removed the scripts that needed Isaac Sim: ``scripts/tutorials/01_assets/run_surface_gripper.py``,
  ``scripts/tools/convert_mesh.py``, ``scripts/tools/convert_instanceable.py`` and
  ``scripts/tools/check_instanceable.py``. The surface gripper how-to shows the Newton surface gripper.
