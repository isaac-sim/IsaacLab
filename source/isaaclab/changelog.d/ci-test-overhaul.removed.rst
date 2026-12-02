* Removed unused benchmark helpers ``build_run_config``, ``validate_warmup_steps`` and ``check_convergence``, the
  ``framework_iteration_count`` property of the RL-Games and RSL-RL early-stop wrappers, and the
  ``get_initial_data`` / ``get_runtime_data`` methods of the CPU, GPU, memory and version info recorders.
* Removed the unused ``isaaclab.cli.utils.is_arm``.
* Removed ``PinkIKController.update_null_space_joint_targets`` and the unused controller utilities
  ``change_revolute_to_fixed`` and ``change_revolute_to_fixed_regex``.
* Removed the unused live-plot classes ``EnvLiveVisualizer``, ``DefaultManagerBasedEnvLiveVisCfg`` and
  ``DefaultManagerBasedRLEnvLiveVisCfg``, the ``ManagerLiveVisualizer.get_vis_frame`` and ``get_vis_window``
  methods, and the ``ImagePlot.setEnabled`` and ``update_min_max`` methods.
* Removed the unused ``EpisodeData.get_next_joint_target``, ``HDF5DatasetFileHandler.demo_count`` and
  ``HDF5DatasetFileHandler.set_env_name``.
* Removed the unused Warp fabric kernels ``set_view_to_fabric_array`` and ``arange_k``.
