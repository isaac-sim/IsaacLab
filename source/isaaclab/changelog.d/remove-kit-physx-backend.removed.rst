* **Breaking:** Removed the Kit PhysX (``physx``) backend from the asset, sensor, :class:`~isaaclab.sim.views.FrameView`
  and event factories, and the prim-deletion callbacks only that backend dispatched. Use
  :class:`~isaaclab_ov.physics.OvPhysxCfg` or :class:`~isaaclab_newton.physics.NewtonCfg` instead.
* **Breaking:** Removed ``isaaclab.utils.has_kit``, ``isaaclab.utils.get_isaac_sim_version``,
  ``isaaclab.sim.enable_extension``, ``isaaclab.sim.disable_extension`` and ``isaaclab.sim.get_extension_path``,
  which required a running Kit application.
* **Breaking:** Removed :class:`~isaaclab.sim.converters.MeshConverter` and ``MeshConverterCfg``, which required the
  Kit asset converter. :class:`~isaaclab.sim.spawners.from_files.MeshFileCfg` loads mesh files with ``trimesh``.
* **Breaking:** Removed the Replicator events ``randomize_visual_color`` and ``randomize_visual_texture_material``.
  Use :class:`~isaaclab.envs.mdp.randomize_visual_material` instead.
* **Breaking:** Removed the Fabric code paths: ``isaaclab.cloner.disabled_fabric_change_notifies``, the ``fabric``
  argument of :func:`~isaaclab.sim.utils.get_current_stage` and the legacy prim utilities,
  ``SceneDataFormat.FabricMatrix44`` and ``SceneDataFormat.FabricPoints``, and ``isaaclab.utils.warp.fabric``.
* **Breaking:** Removed ``BaseVisualizer.pumps_app_update``, ``PhysicsManager.after_visualizers_render`` and the
  ``skip_app_pumping`` argument of :meth:`~isaaclab.sim.SimulationContext.render` and
  :meth:`~isaaclab.sim.SimulationContext.update_visualizers`.
* **Breaking:** Removed ``ManagerBasedRLMimicEnv.get_navigation_state`` and
  ``MimicEnvCfg.DataGenConfig.use_navigation_controller``, used only by the removed loco-manipulation data generation.
* **Breaking:** Removed the ``isaac_path`` argument and the Isaac Sim discovery helpers of
  :func:`isaaclab.utils.editor.setup_editor`.
* Removed ``isaaclab.bootstrap_kernel`` and the Isaac Sim ``pip_prebundle`` path reordering at import.
* **Breaking:** Removed :attr:`SimulationCfg.use_fabric`, which only the Kit Fabric path read.
