* **Breaking:** Removed the ``isaaclab_isaacsim`` package and the remaining Kit experience. Use ``isaaclab_ov`` for OVPhysX.
  Asset downloads use the US endpoint by default. Set ``ISAACSIM_ASSET_ROOT`` to use a local mirror.
* **Breaking:** Removed :class:`~isaaclab.app.AppLauncher`, :func:`~isaaclab.app.sim_launcher.fuse_kit_args` and the Kit launcher
  arguments ``--experience``, ``--kit_args`` and ``--enable_cameras``. ``require_kit`` is no longer accepted by
  :func:`~isaaclab.app.launch_simulation`, and :func:`~isaaclab.app.validate_launch` now returns only the configs.
* **Breaking:** Removed the ``physx`` (``isaaclab_isaacsim``) backend from the asset, sensor and frame-view factories and from the
  benchmark physics and asset-suite choices. Use ``newton`` or ``ovphysx``.
* **Breaking:** Removed the Kit extension helpers :func:`~isaaclab.sim.utils.enable_extension`,
  :func:`~isaaclab.sim.utils.disable_extension` and :func:`~isaaclab.sim.utils.get_extension_path`, and
  :func:`~isaaclab.utils.version.get_isaac_sim_version`, ``isaaclab.bootstrap_kernel`` and
  ``SettingsManager.set_backend``.
* **Breaking:** Removed the Kit marker backend of :class:`~isaaclab.markers.VisualizationMarkers`, the Kit prim-deletion callback of
  assets and sensors, and the Kit stage backend of :class:`~isaaclab.sim.SimulationContext`.
* **Breaking:** Removed the ``frametime_recorders`` argument of :class:`~isaaclab.benchmark.BaseIsaacLabBenchmark`, the
  ``enable_cameras``, ``experience`` and ``kit_args`` fields of :class:`~isaaclab.benchmark.BenchmarkLauncherConfig`
  and the Kit and Isaac Sim entries of the benchmark version metadata.
* **Breaking:** Removed :func:`~isaaclab.utils.has_kit`. Replication no longer adds
  :class:`~isaaclab.cloner.UsdReplicateContext` on its own; list it in ``cloning_contexts`` to replicate spawned prims
  on the USD stage.
* **Breaking:** Removed ``SimulationCfg.use_fabric``. Omit this setting when creating the simulation
  configuration.
* **Breaking:** Removed the RMPflow controller: :class:`~isaaclab.controllers.rmp_flow.RmpFlowController`,
  :class:`~isaaclab.controllers.rmp_flow_cfg.RmpFlowControllerCfg`, the ``isaaclab.controllers.config.rmp_flow``
  configs (``FRANKA_RMPFLOW_CFG``, ``GALBOT_LEFT_ARM_RMPFLOW_CFG``, ``GALBOT_RIGHT_ARM_RMPFLOW_CFG``,
  ``AGIBOT_LEFT_ARM_RMPFLOW_CFG``, ``AGIBOT_RIGHT_ARM_RMPFLOW_CFG``, ``ISAACLAB_NUCLEUS_RMPFLOW_DIR``),
  :class:`~isaaclab.envs.mdp.actions.rmpflow_actions_cfg.RMPFlowActionCfg`,
  :class:`~isaaclab.envs.mdp.actions.rmpflow_task_space_actions.RMPFlowAction` and the ``resolve_rmpflow_path``,
  ``find_lula_prebundle_dir`` and ``import_lula`` helpers of :mod:`isaaclab.controllers.utils`.
  Use differential IK for new tasks. Run existing RMPflow workflows on Isaac Lab 3.1.
* **Breaking:** Removed USD-to-URDF conversion for the Pink IK controller: ``convert_usd_to_urdf`` and the
  ``usd_path`` and ``urdf_output_dir`` fields of :class:`~isaaclab.controllers.pink_ik.PinkIKControllerCfg`.
  Export a matching URDF before launch and set ``urdf_path``. Regenerate it after changing the USD kinematics.
* **Breaking:** Removed the Replicator events :class:`~isaaclab.envs.mdp.events.randomize_visual_texture_material` and
  :class:`~isaaclab.envs.mdp.events.randomize_visual_color`. Keep Isaac Lab 3.1 for Replicator
  color and texture workflows. Visual material randomization has different semantics.
* **Breaking:** Removed the Kit fallback for URDF conversion in ``scripts/tools/convert_instanceable.py``.
  Install the ``importers`` extra for URDFs. Mesh conversion continues to use trimesh.
