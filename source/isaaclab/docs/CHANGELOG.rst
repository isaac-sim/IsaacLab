Changelog
---------

.. towncrier release notes start

66.0.0 (2027-01-01)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added context manager support to ``SimulationContext`` so a ``with`` block can release a simulation on exit.
* Added :func:`~isaaclab.utils.mesh.read_triangle_mesh` to read local USD vertices and triangle indices.
  Vectorized quad and mixed-face triangulation while preserving triangle order and winding.
* Added USD ``Mesh`` support to :func:`~isaaclab.utils.mesh.create_trimesh_from_geom_shape` and
  :data:`~isaaclab.utils.mesh.PRIMITIVE_MESH_TYPES`.

Removed
^^^^^^^

* Removed the unused ``botocore``, ``starlette`` and ``PyOpenGL-accelerate`` dependencies, and ``aiohttp`` from the
  ``rl-games`` extra. Projects that import these packages need to declare them.

Fixed
^^^^^

* Fixed :func:`~isaaclab.utils.math.create_rotation_matrix_from_view` returning an invalid rotation when the view
  direction is almost parallel to the up axis.
* Fixed exceptions from simulation cleanup masking the original error in ``launch_simulation`` and ``build_simulation_context``.
* **Breaking:** Fixed :func:`~isaaclab.sensors.camera.utils.create_pointcloud_from_rgbd` truncating constant
  colors. Float components now produce ``float32`` even for whole values. For ``uint8`` output, pass three integers
  in [0, 255] with ``normalize_rgb=False``. Out-of-range integer colors now raise ``ValueError``.
* Removed the unused Numba dependency, which was incompatible with the installed NumPy version,
  and its coverage.py workaround in the ``test`` extra.


65.0.0 (2026-12-31)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab.sim.SimulationContext.from_stage` to find the simulation that owns a USD stage, and
  :meth:`~isaaclab.sim.SimulationContext.open_simulations` to list the simulations that are not closed.
* Added :func:`~isaaclab.utils.math.rigid_body_wrench_transform` and :func:`~isaaclab.utils.math.subtract_frame_velocities`.
  Made the point offset and rotation independently optional in :func:`~isaaclab.utils.math.rigid_body_twist_transform`.
* Added the ``collect`` argument of :meth:`SimulationContext.close` to leave the garbage collection to Python.

Changed
^^^^^^^

* Mimic now reads :class:`~isaaclab.envs.SubTaskConstraintConfig` directly. The generator owns the per-attempt
  state previously assembled by ``generate_runtime_subtask_constraints()``.
* Articulations now publish body acceleration together with pose and velocity in public link order.
* Changed :class:`~isaaclab.sim.SimulationContext` to hold no global instance. Environments no longer raise when another
  simulation is open, and a simulation is kept until :meth:`~isaaclab.sim.SimulationContext.close`, also when the script
  drops it.
* Changed :meth:`~isaaclab.sim.SimulationContext.reset` and :class:`~isaaclab.scene.InteractiveScene` to work on the
  stage of their own simulation when another stage is the current one.
* Changed the :class:`~isaaclab.sim.SimulationContext` constructor to close the simulation when creating a visualizer
  fails.
* **Breaking:** Changed :attr:`~isaaclab.sensors.RayCaster.meshes` from a class variable to an attribute that the ray
  casters of one simulation share, so that simulations with a mesh at the same path do not mix them up. Read it from a
  sensor instead of the class.
* Changed :class:`~isaaclab.envs.ManagerBasedEnv` to initialize its events and managers on the stage of its own
  simulation.
* **Breaking:** Changed ``SimulationContext.clear_stage()`` to an instance method. Call ``sim.clear_stage()`` to
  clear that simulation's stage even when another stage is current.
* Reduced repeated cyclic garbage collection during environment construction for direct and manager-based tasks.
* Deferred Matplotlib loading until a depth image needs a color map.

Removed
^^^^^^^

* **Breaking:** Removed ``SimulationContext.instance()``. Use the simulation of the environment, scene or asset, such as
  ``env.sim``, or :meth:`~isaaclab.sim.SimulationContext.from_stage` in functions that work on a USD stage.
* **Breaking:** Removed ``SimulationContext.clear_instance()``. Call :meth:`~isaaclab.sim.SimulationContext.close` on
  the simulation instead.

Fixed
^^^^^

* Fixed RSL-RL training benchmarks reporting a checkpoint from a similarly named run.
* Fixed ``euler_xyz_from_quat`` losing the remaining rotation at gimbal lock (pitch ±π/2). Torch and Warp assign that rotation to roll and set yaw to zero.
* Fixed :func:`~isaaclab.envs.mdp.terminations.bad_orientation` missing some upside-down roots when rounding pushed
  the projected gravity outside the domain of ``acos``.
* Fixed :class:`~isaaclab.devices.HaplyDevice` reporting a half turn about the z-axis instead of the identity
  orientation until the VerseGrip sent its first orientation.
* Fixed :class:`~isaaclab.envs.mdp.randomize_joint_parameters` adding to or scaling the armature that was set when
  the term first ran, instead of the default cached when the term was created. The term no longer emits deprecation
  warnings.
* Fixed ``isaaclab --new`` failing from an installed Isaac Lab wheel, which left out the project template's hidden
  files. Projects generated from a wheel now also get Isaac Lab's uv platforms, package indexes, dependency
  overrides and sources, as projects generated from a source checkout do. Without them ``uv sync`` could not
  resolve the project, and Windows would have received the CPU-only PyTorch build.
* Fixed generated projects failing their own ``pre-commit run --all-files``, because ``pyproject.toml`` ended
  with a blank line.
* Fixed assets, cameras, visibility edits and frame views targeting the current USD stage when given a different one.
* Fixed prim queries on standalone USD stages without a simulation.
* Fixed operational-space control to measure the force exerted by the tool, account for root rotation in tool velocity,
  and keep the commanded wrench at the tool when the task frame moves.


64.0.0 (2026-12-30)
~~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* **Breaking:** Removed the Isaac Sim-based Docker image. ``docker/Dockerfile.base`` and the ``base`` profile now
  provide the image formerly named ``kitless``. Replace the ``kitless`` profile with ``base``, and rebuild the image.
* **Breaking:** Removed ``isaaclab.cli.prebundles`` and ``isaaclab.cli.utils.extract_isaacsim_path``, which only
  served Isaac Sim installations. Use ``sys.executable`` in place of ``extract_python_exe()``.

Fixed
^^^^^

* Fixed :attr:`~isaaclab.envs.ManagerBasedRLEnv.max_episode_length`, :attr:`~isaaclab.envs.DirectRLEnv.max_episode_length`
  and :attr:`~isaaclab.envs.DirectMARLEnv.max_episode_length` being one step too long when the episode length is a
  multiple of the step time that does not divide exactly in floating point, e.g. 121 instead of 120 steps for
  ``episode_length_s=3.6`` with ``sim.dt=0.005`` and ``decimation=6``.
* Fixed cluster jobs failing to find ``.env.cluster`` because the code sync skipped the Docker environment files.


63.0.0 (2026-12-29)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.utils.configclass.ConfigGraph` for indexing alternatives and materializing independent configurations while preserving shared references.

Changed
^^^^^^^

* Camera settings use the nested configuration type declared by the selected renderer.
* **Breaking:** Renderer configs declare ``supported_outputs``. Query layouts on the renderer instance.
* Keep class variables out of serialized configuration.
* **Breaking:** Made the total-force and aggregate-friction properties of
  :class:`~isaaclab.sensors.BaseContactSensorData` abstract. Custom contact sensor backends must implement
  ``net_forces_w``, ``net_forces_w_history``, ``force_matrix_w``, ``force_matrix_w_history`` and ``friction_forces_w``.
* **Breaking:** ``launch_simulation`` yields the resolved input tree. When passing a simulation config,
  use ``as sim_cfg`` and read ``sim_cfg.physics``. Bare physics configs still yield the selected backend.
* **Breaking:** Removed ``launcher_type`` and ``SimulationLauncher``.
  Manage external resources with a context manager around ``launch_simulation``.
* **Breaking:** ``validate_launch`` now previews the selected consumers without modifying configuration.
  Use ``launch_simulation`` to apply selections. Viewer cameras belong to the launch scope.
* **Breaking:** Omit ``--viz`` to run headlessly, including demos. The deprecated ``--viz none`` still works for one release.
  Pass ``--viz newton`` to open a viewer and ``--video`` to record SONIC.

Removed
^^^^^^^

* **Breaking:** Removed ``isaaclab --isaacsim_source``, ``isaaclab --sim`` and the handling of a linked ``_isaac_sim``
  directory. Python commands always run in the active environment; delete any existing ``_isaac_sim`` link.
* **Breaking:** Removed the ``--isaac_path`` option of ``isaaclab --editor`` and the Isaac Sim parameters of
  :func:`~isaaclab.utils.editor.setup_editor` and :func:`~isaaclab.utils.editor.build_extra_paths`.
  Omit simulator paths and pass ``verbose`` by keyword.
* **Breaking:** Removed ``extract_isaacsim_exe``, ``is_isaac_sim_source_build`` and ``runs_isaac_sim_python`` from
  ``isaaclab.cli.utils``, and ``resolve_isaacsim_dir`` and ``read_isaacsim_extra_paths`` from
  :mod:`isaaclab.utils.editor`. Remove calls to them; Isaac Sim is no longer supported.
* **Breaking:** Removed ``isaaclab.cloner.disabled_fabric_change_notifies``, which had no effect without Kit.
  Remove the context manager from custom cloning code.

Fixed
^^^^^

* Fixed configuration handling of native callable defaults, callable references and objects in nested sequences,
  and array and byte payloads during dictionary updates.
* Fixed ``isaaclab list_envs --show_presets`` printing nothing for minutes. It now reports which task it is resolving on stderr.
* Fixed height field sampling so noise stops at the last allowed step, stone heights span a symmetric range,
  and obstacle sides can take every grid width including fixed widths. Clear cached terrains to regenerate them.


62.0.0 (2026-12-25)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Replaced generated OVPhysX suffixes in public body names with authored names.
  Use ``find_bodies("./gripper/base_link")`` to select one link or ``find_bodies("base_link")``
  for all matches. Use ``body_paths`` to disambiguate repeated names in ``body_ordering``.


61.0.0 (2026-12-24)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`isaaclab.utils.warp.ProxyArray.from_torch` to wrap a tensor that ``.torch`` then returns itself, so
  that autograd follows the values that Torch code writes through one and reads through the other.

Removed
^^^^^^^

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

Fixed
^^^^^

* Fixed required-field validation for callable objects, mesh converters and declared private fields.
  Validation now skips runtime function state and reports missing fields at the first path to each shared object.
* Fixed repeated resolution of shared scene entities and prevented discarded term settings from hiding later
  scene selections. Managers now finalize selections after all class terms are constructed.
* Fixed :func:`~isaaclab.envs.mdp.reset_scene_to_default` leaving every
  :class:`~isaaclab.assets.RigidObjectCollection` where the last episode ended. The event now restores the default
  poses and velocities of the collection's objects, as it does for the other assets.
* Fixed :meth:`~isaaclab.scene.InteractiveScene.get_state` and :meth:`~isaaclab.scene.InteractiveScene.reset_to`
  ignoring every :class:`~isaaclab.assets.RigidObjectCollection`, so recorded episodes lost the poses and velocities
  of its objects and could not be replayed from them. The state now holds them under ``rigid_object_collection``.
  Restoring a state recorded without this entry into a scene with a collection raises a ``KeyError``, so datasets of
  such scenes must be recorded again.
* Fixed :class:`~isaaclab.envs.mdp.UniformPoseCommand` initializing its pose command buffers with an XYZW 180-degree X rotation instead of the identity quaternion.


60.0.0 (2026-12-23)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``DifferentialInverseKinematicsAction.compute_command()`` to apply the controller's scale,
  offset and clipping to recorded actions without updating the controller target.

Removed
^^^^^^^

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


59.0.1 (2026-12-22)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a ``-p``/``--profile`` option to ``./docker/container.py``, accepted before or after the
  command, so stepping a container through ``build``, ``start``, ``enter``, and ``stop`` only changes
  the last argument (``./docker/container.py -p kitless start``). The positional
  ``<command> <profile>`` form is unchanged.

Changed
^^^^^^^

* Changed ``./docker/container.py enter`` to start the container when it is not already running,
  instead of failing with ``The container '<name>' is not running.``. This also resolves the
  ``X11 forwarding is enabled but the temporary .xauth file does not exist`` error that followed a
  ``stop``, since the file is recreated as part of starting.

Fixed
^^^^^

* Fixed ``./docker/container.py start`` (and ``enter``, which starts a stopped container) replacing a
  running container of the same profile started with another ``--suffix``. It now stops with an error
  naming that container; stop it before starting the profile under a new suffix.


59.0.0 (2026-12-19)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a warning when a contact sensor senses rigid bodies without an enabled collider. These bodies can never report a
  contact, yet the sensor updates their buffers each time it updates.
* Added :func:`~isaaclab.sim.utils.get_body_colliders` to get the colliders a rigid body owns.
* Add ``BaseDeformableObjectData.get_root_pos_vel_w()`` to read world-frame mean position and velocity together.

Changed
^^^^^^^

* **Breaking:** Renamed ``update_camera`` to ``update_sensor_pose`` and removed its intrinsics argument.
  Pass calibration separately to ``update_sensor_intrinsics`` (formerly ``update_camera_intrinsics``)
  with ``ProxyArray`` wrappers for both the intrinsic matrices and physical projection parameters.
  Custom :class:`~isaaclab.renderers.BaseRenderer` subclasses must implement ``update_sensor_pose``
  before they can be instantiated. Subclasses that support runtime calibration should access
  each calibration array through its ``.warp`` or ``.torch`` view in ``update_sensor_intrinsics``.
* **Breaking:** Renamed the time step hook on ``SimulationContext`` and ``BaseVisualizer`` to
  ``get_visualization_dt()``. Rename any ``get_rendering_dt()`` overrides and corresponding
  ``super()`` calls so visualization steps use the custom time step.

Deprecated
^^^^^^^^^^

* Deprecated the bundled ``rizon-sharpa-coffee`` demo, the ``sharpa-rj45`` and
  ``rizon-sharpa-teapot`` examples, and the ``rizon_sharpa`` robot variant of
  ``teapot-fill``. Pin Isaac Lab to a revision that still includes these demos
  to reproduce a bundled run. Continue to use ``isaaclab demo teapot-fill``
  for the kinematic MPM example.
* Deprecated ``get_rendering_dt()`` on ``SimulationContext`` and ``BaseVisualizer``. Existing
  calls forward to ``get_visualization_dt()``.

Removed
^^^^^^^

* Removed the bundled Sharpa RJ45 and Rizon–Sharpa coffee demos pending an updated demo repository.
  Pin a source checkout to a revision that includes them to reproduce earlier runs.


58.2.0 (2026-12-18)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``SimulationContext.step_visualization()`` to advance visualizers and invoke post-visualization callbacks.
* Added ``SimulationContext.needs_visualization_step`` to indicate when visualization should advance periodically.
* Added ``add_post_visualization_callback()`` and ``remove_post_visualization_callback()`` to ``SimulationContext``.
* Added the keyword-only ``visualize`` argument to ``SimulationContext.step()`` to control visualization after physics.

Changed
^^^^^^^

* Changed ``isaaclab microbenchmark`` to reject ``physics=physx`` for sensors before launching a child process.
  Use ``physics=ovphysx``, ``physics=newton_mjwarp`` or ``physics=newton_kamino`` for sensors.
  The ``physics=physx`` selector still works for asset benchmarks.
* **Breaking:** Removed the unused ``add_device`` and ``env_spacing`` benchmark helper arguments.
  Omit both arguments. Sensor benchmarks always accept ``--device`` and contact scenes use 2 m spacing.

Deprecated
^^^^^^^^^^

* Deprecated ``SimulationContext.render()`` in favor of ``SimulationContext.step_visualization()``.
* Deprecated ``SimulationContext.is_rendering`` in favor of the ``SimulationContext.needs_visualization_step`` property.
* Deprecated ``add_render_callback()`` and ``remove_render_callback()`` in favor of
  ``add_post_visualization_callback()`` and ``remove_post_visualization_callback()``, respectively.
* Deprecated the positional and keyword ``render`` argument to ``SimulationContext.step()``. Use ``visualize=`` instead.

Fixed
^^^^^

* Fixed task discovery in the bundled wheel so replay can load Mimic and steering-wheel recordings.


58.1.0 (2026-12-17)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab.scene.InteractiveSceneCfg.export_usd_localize_assets` to download the remote assets of a
  USD export into ``<name>_files/`` next to it and reference the downloads, so that an import that reads local
  files only, such as Newton's, opens the export on the machine that wrote it.
* Added :attr:`~isaaclab.sim.schemas.MassCfg.diagonal_inertia` and :attr:`~isaaclab.sim.schemas.MassCfg.center_of_mass`
  to author ``physics:diagonalInertia`` and ``physics:centerOfMass``.

Changed
^^^^^^^

* Changed :func:`~isaaclab.utils.assets.unmirror_file_path` to also map a temporary rewritten copy of a local USD
  layer back to that layer, instead of returning ``""``.

Fixed
^^^^^

* Fixed the USD export failing when a local USD layer the scene spawned references remote assets; the export
  references that layer instead of its temporary rewritten copy.
* Created private, unique output directories for asset conversions without an explicit USD directory.
* Fixed :func:`~isaaclab.envs.mdp.rewards.body_ang_vel_xy_l2` returning a ``(num_envs, 3)`` tensor of mixed body
  rates when more than one body is selected, including with the default ``SceneEntityCfg("robot")``. The term now
  returns one value per environment, the squared roll and pitch rates summed over the selected bodies.
* Fixed :func:`~isaaclab.envs.mdp.rewards.joint_pos_target_l2` wrapping the joint positions to ``[-pi, pi]`` instead of
  their deviations from ``target``, which made the penalty jump when a joint crossed pi for targets other than zero.
  It now wraps each deviation, as the MDP2 term does; the result for ``target=0`` is unchanged.


58.0.0 (2026-12-16)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab.assets.SurfaceGripperCfg.pad_force_limit` to set the Newton gripper's
  per-pad force limit for a single cup. Multiple cups share this limit. Pad stiffness and damping scale with it.

Changed
^^^^^^^

* **Breaking:** Consolidated camera submission into ``BaseRenderer.render(*paths)``.
  Call ``render(path)`` for one camera and replace ``render_batch(paths)`` with ``render(*paths)`` for a collection.
  Pass the path positionally if a caller previously used ``render(render_data=path)``.
  Custom renderers must implement ``render(self, *render_data: str)`` to accept any number of paths.
* **Breaking:** The multi-mesh ray-caster camera now uses OVPhysX. The PPISP camera runs without Isaac Sim
  and downloads remote input scenes before opening them. The URDF and MJCF converters now require the
  standalone importers. Run the scripts with ``uv run --extra importers``.
* Changed :class:`~isaaclab.sensors.ExposureCfg` to also set the exposure Newton renderers apply to scene-authored
  dome and distant lights: RTX's default exposure (1/1250), or none when the camera prim has the neutral exposure
  ``mode="neutral"`` authors. PPISP on the deprecated ``CameraCfg.isp_cfg`` path now selects neutral exposure on
  every renderer.
* Changed the ``pick-and-place`` demo to use the Newton surface gripper, so it no longer needs Isaac Sim.
* **Breaking:** Renamed ``CameraRenderSpec`` to ``SensorRenderSpec`` and widened its ``cfg`` field to ``SensorBaseCfg``.
  Import ``SensorRenderSpec`` from ``isaaclab.renderers`` and use ``prim_paths`` for the authored prim paths.

Fixed
^^^^^

* Fixed :class:`~isaaclab.controllers.DifferentialIKController` with ``ik_method="dls"`` or ``"adaptive_dls"``
  raising for the whole batch when one environment's Jacobian grew large enough to swamp the damping in float32.
  That environment now holds its current joint positions.
* Fixed slow parsing of malformed slice strings in task configurations.


57.1.0 (2026-12-15)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added configured camera dimensions and actual output buffer widths and heights to benchmark
  KPI metadata and benchmark schema version 1.6. Runtime, startup, training, and play benchmarks
  now write camera validation diagnostics and fail when output sizes differ from configuration
  or a configured camera output is unavailable. Validation reads cached shapes after timing.
* Added optional ``clip_to_soft_joint_limits`` to ``DifferentialInverseKinematicsActionCfg`` to bound the solved
  joint targets to the articulation's soft limits. Existing tasks leave clipping disabled by default.
* Added the ``worlds`` argument to :func:`isaaclab.physics.usd_collision_filter.author_environment_isolation`
  so that a backend can isolate only the worlds its stage holds.
* Added :attr:`~isaaclab.managers.ObservationManager.group_obs_term_layout`, the position of each value of each
  observation term in its group's output, including history samples and time-major ordering.
* Added :attr:`~isaaclab.managers.ActionTerm.action_names`, the names of a term's action components in the order of
  its action vector, or None when the term leaves them unnamed. :class:`~isaaclab.envs.mdp.actions.JointAction`,
  :class:`~isaaclab.envs.mdp.actions.JointPositionToLimitsAction` and
  :class:`~isaaclab.envs.mdp.actions.FixedTendonPositionAction` name them by their resolved joints or tendons, as the
  task-space terms already name their coordinates.

Changed
^^^^^^^

* Changed :class:`~isaaclab.sim.converters.MeshConverter` to read meshes with trimesh instead of Kit's asset
  converter, so mesh files convert without Isaac Sim. The meshes in a file are merged into one, and their vertex,
  face or material colors become display colors. ``scripts/tools/convert_mesh.py`` previews the result on OvPhysX,
  and ``scripts/tools/convert_instanceable.py`` starts Kit only to convert URDFs without the standalone importers.
  USD preview materials retain diffuse colors, base color textures, roughness and metallic factors.
  Each output USD has its own prototype and textures when several assets share an output directory.
* **Breaking:** :class:`~isaaclab.sim.converters.MeshConverter` no longer converts FBX files or complete material
  definitions such as normal maps and transparency. Export FBX assets to glTF or OBJ first.
* Changed the ``tactile-sensor`` example to run on OVPhysX with an OVRTX camera, so it needs the ``ov`` extra instead
  of Isaac Sim. It twists the contact object with 1e-4 N·m instead of 10 N·m, which threw the nut off the pad and left
  the tactile outputs at zero.
* Changed :func:`~isaaclab.utils.leapp.joint_names_resolver` to read only the public ``joint_names`` of the data
  object. LEAPP write interception passes the selected joint names instead of private ``_joint_names`` and
  ``_joint_ids`` attributes. Data objects whose joint tensors LEAPP labels must expose ``joint_names``.

Fixed
^^^^^

* Fixed :class:`~isaaclab.envs.mdp.randomize_rigid_body_inertia` modifying its cached default inertia when called
  for all environments and bodies, which made repeated randomizations accumulate instead of starting from the defaults.
* Fixed :class:`~isaaclab.envs.mdp.actions.PinkInverseKinematicsAction` taking the whole action tensor as hand
  joint targets when the controller has no hand joints (``num_hand_joints=0``).
* Fixed the RSL-RL training benchmark running with ``torch.backends.cudnn.benchmark`` off, which slowed
  convolutional policies. Environment seeding used to turn it on implicitly; the benchmark now enables it explicitly,
  as the regular trainer does, and ``--deterministic`` still disables it.
* Fixed :meth:`~isaaclab.managers.ObservationManager.get_active_iterable_terms` reporting values from other terms
  for groups with ``history_order="time"``. Each term's values are now read through
  :attr:`~isaaclab.managers.ObservationManager.group_obs_term_layout`, oldest history sample first.
* Fixed slow collision filtering at high environment counts. Groups shared by every environment no longer
  name each environment's group, so their USD relationships stay constant as environments grow.


57.0.0 (2026-12-13)
~~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* **Breaking:** Removed the ``isaacsim`` extra. Its ``isaacsim-core`` pin held ``imgui-bundle`` at 1.92.601, below
  the 1.93.101 the Newton viewer requires, and Kit no longer starts. Use Newton or OvPhysX physics instead, or
  Isaac Lab 3.1 for Kit workflows.

Fixed
^^^^^

* Fixed the Newton viewer failing on its first frame by requiring ``imgui-bundle>=1.93.101``.
* Fixed default scene resets for articulations whose root pose depends on their joint coordinates.


56.0.0 (2026-12-12)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`SchemaFragment._usd_attribute_format <isaaclab.sim.schemas.SchemaFragment._usd_attribute_format>` so
  the shared schema writer can name attributes that are not the camelCase field name, without a custom applier.
* Enabled ``--physics newton_steel`` playback in the NIST demo with explicit robot gravity compensation
  and larger constraint buffers, and provisioned SDF collisions for every finite collider while preserving
  authored part SDF settings.
* Added :attr:`~isaaclab.sim.PreviewSurfaceCfg.diffuse_color_primvar` to color a preview surface from a primvar of
  the bound geometry, such as ``"displayColor"`` for a mesh's vertex colors.
* Added :func:`~isaaclab.utils.seed.preserve_torch_determinism` to restore the PyTorch determinism settings when a
  run inside the caller's process returns.
* Added ``isaaclab.utils.module.preserve_attribute``, moved from ``isaaclab_rl.entrypoints.common``, which still
  exports it, so core utilities can restore scoped attributes.
* Added :meth:`~isaaclab.assets.BaseArticulation.invalidate_state_mask` and
  :meth:`~isaaclab.assets.BaseRigidObject.invalidate_state_mask`, which do the work that state writes skip with
  ``skip_forward``, so that several writes can share it.
* Added :class:`~isaaclab.envs.reset.BalancedStrataScore` and :class:`~isaaclab.envs.reset.BalancedStrataScoreCfg`,
  a sampling score that balances the weighted scores it wraps over the axes of the entries' strata, a metric, such as
  reset strategies and objects, by iterative proportional fitting inside CUDA graphs, with
  :attr:`~isaaclab.envs.reset.BalancedStrataScore.stratum_probabilities`.
* Added :meth:`~isaaclab.physics.PhysicsManager.supports_write_capture`, whether a CUDA graph can record the assets'
  masked state writes, and :attr:`~isaaclab.renderers.BaseRenderer.is_graphable` and
  :attr:`~isaaclab.renderers.BaseRenderer.is_reset_graphable`, whether it can record a renderer's renders and resets.
* Added :func:`~isaaclab.envs.mdp.events.actuator_gain_groups` and
  :func:`~isaaclab.envs.mdp.events.actuator_group_gains`, which resolve the actuator groups that have PD gains and
  read each group's gains where it keeps them, for :class:`~isaaclab.envs.mdp.events.randomize_actuator_gains` and
  its MDP2 counterpart.
* Added :func:`~isaaclab.envs.mdp.events.get_backend_events`, which selects the physics backend's event
  implementations from a simulation, for MDP1's backend-dispatched events and MDP2's.
* Added :meth:`~isaaclab.sim.SimulationContext.close`, which closes a simulation, whether or not it is the current
  one.

Changed
^^^^^^^

* Changed :func:`~isaaclab.sim.schemas.apply_rigid_body_properties`,
  :func:`~isaaclab.sim.schemas.apply_collision_properties` and :func:`~isaaclab.sim.schemas.apply_mass_properties`
  to validate every fragment before authoring, so fragments passed to them directly are checked like fragments in a
  validated spawner configuration.
* Changed the Newton dependency from the ``1.9.0`` PyPI release to the Newton ``main`` commit with per-shape MPM
  collider margin and friction (newton-physics/newton#5934).
* **Breaking:** Changed :func:`~isaaclab.sim.utils.stage.close_stage` to close one stage, the current one by default
  or the one it is given, where it cleared the stage cache and so closed the stages of every simulation. A simulation
  now closes its own stage. To close every cached stage as before, call ``UsdUtils.StageCache.Get().Clear()``.
* **Breaking:** Changed :class:`~isaaclab.sim.SimulationContext` to make each new context the current one, where it
  raised while another existed, so that a process can hold several simulations and give each to its scene.
  :meth:`~isaaclab.sim.SimulationContext.clear_instance` closes the current one.
* Changed :class:`~isaaclab.sim.SimulationContext` to make a new stage when there is no current stage, or when the
  current simulation is on it, where it took the first stage of the stage cache, such as one that a converter cached.
* Changed the Newton dependency from the ``release-1.9`` Git commit to the ``1.9.0`` PyPI release.

Removed
^^^^^^^

* Removed the ``arl-robot-1`` example program.

Fixed
^^^^^

* Fixed slow spawning in the Newton dominoes example by resolving exact schema fragment targets directly
  and skipping clone-template lookup for scenes containing only shared assets.
* Fixed missing keyboard controls and terminal instructions in the pick-and-place demo when using the Newton visualizer.
* Fixed :func:`~isaaclab.terrains.trimesh.mesh_terrains.repeated_objects_terrain` placing objects across the
  terrain edge and onto the center platform. Object footprints now stay inside the terrain and clear of the
  platform grown by its clearance about its center, instead of a keep-out that scaled the platform's world corners.
* Fixed environment seeding turning PyTorch determinism off: :func:`~isaaclab.utils.seed.configure_seed` without
  ``torch_deterministic`` no longer writes cuDNN or deterministic-algorithm settings, so ``--deterministic`` survives
  every environment init and seeded reset. The training benchmarks now honor ``--deterministic`` for PyTorch, and
  in-process benchmark runs through ``isaaclab.benchmark.run_benchmark`` or the benchmark CLI functions restore the
  caller's settings when the run returns.
* Fixed the deprecated ``random_choice`` warning of :class:`~isaaclab.sim.spawners.wrappers.MultiAssetSpawnerCfg`
  firing for default configurations. ``random_choice`` now defaults to False on it and on
  :class:`~isaaclab.sim.spawners.wrappers.MultiUsdFileCfg`, and setting it raises a :class:`FutureWarning`
  during config validation. The field will be removed in 3.2.


55.0.0 (2026-12-11)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added batched quaternion and tensor ``tau`` support to :func:`~isaaclab.utils.math.quat_slerp`, now composed from
  :func:`~isaaclab.utils.math.quat_box_minus` and :func:`~isaaclab.utils.math.quat_box_plus`.
* Added the ``set_current`` argument to :func:`~isaaclab.sim.utils.stage.create_new_stage`.
  ``create_new_stage(set_current=False)`` builds a Z-up stage in metres and kilograms that leaves the current stage
  and the USD stage cache unchanged, for a stage a component builds for itself.
* Added :class:`~isaaclab.physics.OwnedCallback`, a registered callback that ends with an explicit owner without
  keeping it alive: the owner and its own methods are held weakly, any other callable until the owner ends.
* Added :meth:`~isaaclab.physics.PhysicsManager.deregister_owner` to end every registration of an owner when it is
  removed or closed, and :meth:`~isaaclab.physics.PhysicsManager.end_freed_owners` to end the registrations of freed
  owners at a safe point. Dispatch, registration and the Newton step call it.
* Added :attr:`~isaaclab.scene.InteractiveSceneCfg.collision_filter` and
  :class:`~isaaclab.physics.CollisionGroupCfg` to declare collider relationships with whole-path selectors
  and symmetric deny or allow group rules. The physics backend applies them during scene assembly;
  standalone workflows pass them to :class:`~isaaclab.cloner.ReplicateSession` or
  :func:`~isaaclab.cloner.replicate`.
* Added :mod:`isaaclab.physics.usd_collision_filter`, which compiles scene groups, authored USD collision
  groups, and environment isolation into standard USD collision groups for backends that read them.
  Authored groups follow standard ``UsdPhysics`` semantics, including merge groups and
  ``physics:invertFilteredGroups``.

Changed
^^^^^^^

* Changed :func:`~isaaclab.actuators.newton.read_group_parameter` and
  :func:`~isaaclab.actuators.newton.write_group_parameter` to index the Newton actuator's parameter arrays
  directly, so a write touches only the addressed environments and joints instead of gathering and scattering
  every joint of every environment through Newton's selection API.
* **Breaking:** Changed :class:`~isaaclab.actuators.newton.adapter.NewtonActuatorSelection` to carry the DOF of
  every joint (``joint_dof_indices``) instead of ``view`` and ``joint_user_to_backend_indices``. Custom
  :meth:`~isaaclab.actuators.ActuatorControl.finalize_native_actuators` implementations should return
  ``NewtonActuatorSelection(actuators=..., joint_dof_indices=...)``.
* **Breaking:** Changed :func:`~isaaclab.sim.utils.prims.add_usd_reference` to raise a :class:`ValueError` when the
  stage authors no ``metersPerUnit``, which USD reads as centimeters, and the referenced file is in other units,
  instead of scaling the file by that fallback. Create a stage holding metres with
  :func:`~isaaclab.sim.utils.stage.create_new_stage`, or author the stage's units with
  :func:`pxr.UsdGeom.SetStageMetersPerUnit`.
* Changed :meth:`~isaaclab.physics.PhysicsManager.register_callback` to take an explicit ``owner``. The registration
  ends at the next safe point after the owner is freed, or through
  :meth:`~isaaclab.physics.PhysicsManager.deregister_owner`; without an owner it lasts until it is deregistered.
  Assets, sensors, managers and the scene register with ``owner=self``.
* Changed ``ArticulationActuatorControl`` to hold its articulation weakly, since the articulation owns its control.
  Backends pass the articulation itself.
* Changed assets and sensors to restore their current debug visualization when they initialize again, instead of
  resetting it to ``cfg.debug_vis``.
* **Breaking:** Changed ``VisMarkerRegistry.add_debug_vis_callback`` to keep one registration per owner and return
  nothing, and ``VisMarkerRegistry.clear_debug_vis_callback`` to find the registration by its owner. Owners do not
  store a ``_debug_vis_handle``; call ``add_debug_vis_callback(owner)`` and ``clear_debug_vis_callback(owner)``.
* **Breaking:** Changed :class:`~isaaclab.scene.InteractiveScene`, :class:`~isaaclab.assets.AssetBase`,
  :class:`~isaaclab.sensors.SensorBase` and every asset and sensor to take the simulation they belong to as a
  required constructor argument, and the scene to pass its simulation to every entity it builds. They no longer look
  up ``SimulationContext.instance()``. Pass the simulation context after the configuration:
  ``InteractiveScene(cfg, sim)``, ``Articulation(cfg, sim)`` or ``instantiate(cfg, sim)``; subclasses take ``sim``
  after ``cfg`` and forward it to ``super().__init__(cfg, sim)``. :class:`~isaaclab.assets.Asset`, the scene and
  sensors author on ``sim.stage`` instead of the current stage.
* Changed the console output of Isaac Lab without Kit to print warnings in yellow and errors in red on a terminal,
  so that they stand out from the output of native libraries. Redirected output stays plain. The ``NO_COLOR``
  environment variable turns the colors off, and ``FORCE_COLOR`` turns them on for output such as CI logs.
* Changed :class:`~isaaclab.utils.logger.ColoredFormatter` and the ``isaaclab`` CLI to print warnings and errors in the
  bold bright yellow and red of the native Omniverse logs. The normal yellow and red were hard to see next to them.
* Changed cloning to always isolate cloned worlds while the scene is assembled. Assets declared outside the
  environment namespace collide with every world; put interacting assets in one world.

Deprecated
^^^^^^^^^^

* Deprecated the ``axis_angle`` argument of :func:`~isaaclab.utils.math.interpolate_rotations`. It has no effect
  because axis-angle interpolation and SLERP follow the same geodesic.
* Deprecated ``InteractiveSceneCfg.filter_collisions``, ``InteractiveScene.filter_collisions()``,
  ``isaaclab.cloner.filter_collisions()``, ``AssetBaseCfg.collision_group``, and
  ``TerrainImporterCfg.collision_group``. They are ignored: cloned worlds are always isolated during assembly.
  Declare other collider relationships with :attr:`~isaaclab.scene.InteractiveSceneCfg.collision_filter`.

Removed
^^^^^^^

* **Breaking:** Removed ``isaaclab.actuators.newton.adapter.LightArticulationView``, which borrowed private
  Newton selection internals to serve actuator parameter access on PhysX and OVPhysX. Return
  ``NewtonActuatorSelection(actuators=..., joint_dof_indices=...)`` without a view instead.
* **Breaking:** Removed the ``__del__`` methods of :class:`~isaaclab.assets.AssetBase`,
  :class:`~isaaclab.sensors.SensorBase`, :class:`~isaaclab.managers.ManagerBase`,
  :class:`~isaaclab.managers.ActionTerm` and :class:`~isaaclab.managers.CommandTerm`, which only ended registrations
  that end with their owner. Subclasses drop their ``super().__del__()`` calls.
* **Breaking:** Removed ``PhysicsManager.safe_callback_invoke`` and the ``wrap_weak_ref`` argument of
  :meth:`~isaaclab.physics.PhysicsManager.register_callback`. Register the callback with ``owner=`` instead; the PhysX
  manager stores the exceptions of the callbacks it subscribes.
* Removed the Kit environment windows and widgets: the ``isaaclab.envs.ui`` and ``isaaclab.ui.widgets`` modules,
  the ``ui_window_class_type`` field of the environment configs, and the ``manager_visualizers`` attribute of the
  environments. Live plots in the Newton, Rerun and Viser visualizers are unchanged.
* Removed the ``kit`` visualizer type: ``--viz kit``, the ``viz:kit`` video source and the ``kit`` choice of
  :class:`~isaaclab.benchmark.BenchmarkLauncherConfig` visualizers. Use ``--viz newton`` and ``viz:newton``.
* Removed livestreaming: the ``livestream`` launcher argument, the ``LIVESTREAM`` environment variable and the
  ``livestream`` field of :class:`~isaaclab.benchmark.BenchmarkLauncherConfig`. Use the Rerun or Viser visualizer
  for remote viewing.
* Removed animation recording: the ``animation_recording``, ``animation_recording_start_time`` and
  ``animation_recording_stop_time`` fields of :class:`~isaaclab.benchmark.BenchmarkLauncherConfig` and
  ``PhysicsManager.supports_anim_recording``. It needed the windowed Kit app.

Fixed
^^^^^

* Fixed :func:`~isaaclab.utils.math.interpolate_rotations` discarding the start rotation ``R1`` when the rotation
  angle is below ``0.05`` radians.
* Fixed :func:`~isaaclab.utils.datasets.resample_motion` leaving non-unit root quaternions unnormalized during SLERP
  resampling, and fixed :class:`~isaaclab.utils.datasets.MotionLibrary` rejecting 1-element NPZ ``fps`` arrays under
  NumPy 2 or floating-point equivalent ``target_fps`` values.
* Fixed Newton-native neural actuators on PhysX and OVPhysX running their network up to about twice as slowly at large
  environment counts. Their Warp-NN kernels adapt to the actuator count again, and compile without libmathdx GEMMs so
  that a new environment count still compiles quickly.
* Fixed :class:`~isaaclab.controllers.DifferentialIKController` joint-limit avoidance returning NaN targets for
  every joint when a controlled joint has infinite limits, such as a continuous joint on PhysX; such joints now get
  no direct centering term of their own.
* Raised the Transformers pin to 5.17.0, the Hydra minimum to 1.4.0rc3, and the locked certifi to 2026.11.20 and
  Tokenizers to 0.23.3 to pick up upstream security fixes.
* Raised the locked TensorDict to 0.15.7 and TorchRL to 0.15.0, which removes orjson from the environment.
* Fixed headless Kit visualizers creating an unused Newton visualization marker backend.
* Fixed removed rigid objects, articulations, rigid object collections and actuator collections staying alive, with
  their GPU buffers, until a cyclic garbage collection, and removed entities keeping their physics callbacks and
  initializing again on the next reset.
* Fixed :func:`~isaaclab.utils.logger.configure_logging` writing ANSI color codes into redirected output, both in the
  log records and in the "Logging to file" banner. It now prints in color only on a terminal.
* Fixed the deprecation warnings of ``rerender_on_reset`` containing ANSI color codes, which reached log files and
  pipes. The console logging now colors warnings itself.
* Removed decorative ANSI colors from standalone benchmark, installation, training, and Docker scripts.
* Fixed a deprecated ``ViewerCfg`` that only overrides ``cam_prim_path`` resetting the configured visualizer view.
* Fixed the docstring of the deprecated ``max_effort`` alias on :class:`~isaaclab.sim.schemas.UsdPhysicsDriveCfg`,
  which named 3.2 as its removal release. The alias is removed in 4.0, as its deprecation warning states.


54.0.0 (2026-12-10)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added short names to ``--agent`` in the benchmark play entry points, matching training and playback.
* Added ``PhysicsManager.check_step()`` to check asynchronous physics failures after publishing completed state
  and simulation time, including outer graph replays.
* Added :func:`isaaclab.sim.utils.make_ancestors_uninstanceable`, which disables instancing on the instances
  enclosing a prim so the prim is no longer an instance proxy.
* Added a ``variants`` argument to :func:`~isaaclab.sim.utils.prims.create_prim` and
  :func:`~isaaclab.sim.utils.prims.add_usd_reference` that selects variants of the referenced file before its
  units are converted.

Changed
^^^^^^^

* Defined the ``--device``, ``--viz``, ``--verbose``, ``--info``, ``--deterministic`` and ``--max_visible_envs``
  launcher options in :mod:`isaaclab.app` instead of the Kit launcher. :func:`~isaaclab.app.add_launcher_args`
  adds the same options as before.
* Changed ``--viz`` to no longer set ``visualizer_explicit`` on the parsed arguments. Nothing reads it, and it
  was already documented as removed; check ``args_cli.visualizer`` instead.
* Switched the optional Newton Neural dependency to the PyPI wheel and exposed the
  ``newton-neural`` extra in published Isaac Lab wheels.
* Changed the ``PhysicsManager.step()`` contract to count only completed physics steps, returning zero during graph
  recording. Outer graph callers must call ``SimulationContext.after_replay(num_steps)`` after every replay,
  including the first, to publish simulation time and check asynchronous failures.
* **Breaking:** ``--device`` now defaults to ``None``, so a task's ``SimulationCfg.device`` selects the simulation
  device unless ``--device`` is given; macOS still runs on the CPU when it is omitted. Scripts that copy
  ``args_cli.device`` into a configuration before :func:`~isaaclab.app.launch_simulation` should drop the copy, since
  launching applies an explicit ``--device``, and read the device from ``env.device`` or after launch instead.
* **Breaking:** Changed the :attr:`~isaaclab.sim.UsdFileCfg.scale` of a file in other units to apply on top of
  the conversion to the stage's units. Remove a ``scale`` that only undid the units on Isaac Lab 3.0. A file whose
  ``metersPerUnit`` contradicts its geometry now spawns at the size its metadata declares: correct the file's
  metadata.
* Changed :func:`~isaaclab.sim.utils.transforms.standardize_xform_ops` to leave the scale unchanged for a
  ``xformOp:scale:unitsResolve`` attribute outside ``xformOpOrder``, which has no effect in USD, instead of
  multiplying it into the scale.
* Changed :func:`~isaaclab.sim.utils.stage.create_new_stage` to declare the Z-up, meter and kilogram conventions
  of Isaac Lab stages, so that referenced files are converted to them.
* Changed DC motor and neural actuator configs to author ``NewtonEffortSpeedClampingAPI`` instead of
  ``NewtonDCMotorClampingAPI``, which ``newton-usd-schemas`` 0.9 deprecates. A kept asset actuator prim
  with the deprecated schema now gets the replacement with its values unchanged.
* Changed the minimum ``newton-usd-schemas`` version to 0.9.0, which Newton 1.9 requires for its
  actuator schemas.

Removed
^^^^^^^

* Removed the deprecated Kit XR OpenXR devices and retargeters from :mod:`isaaclab.devices.openxr`
  (``OpenXRDevice``, ``ManusVive`` and the ``retargeters`` package). Use :class:`~isaaclab_teleop.IsaacTeleopDevice`
  with ``--ovxr``. :mod:`isaaclab.devices.openxr` keeps only the ``XrCfg`` and ``remove_camera_configs`` forwards.
* Removed :mod:`isaaclab.ui.xr_widgets` and ``PinkIKControllerCfg.xr_enabled``, which drew Kit XR widgets.
* Removed the ``xr`` option of :class:`~isaaclab.benchmark.BenchmarkLauncherConfig` and the Kit XR handling of the
  ``/isaaclab/xr/enabled`` and ``/isaaclab/xr/auto_start`` settings in
  :class:`~isaaclab.sim.SimulationContext` and :class:`~isaaclab.markers.VisualizationMarkers`.

Fixed
^^^^^

* Fixed resets requested from a visualizer or the UI being reported as terminated in
  :class:`~isaaclab.envs.ManagerBasedRLEnv`, :class:`~isaaclab.envs.DirectRLEnv` and
  :class:`~isaaclab.envs.DirectMARLEnv`. They are now reported as truncated without changing the task's
  termination and timeout buffers used by reset-time metrics and curricula.
* Fixed standalone URDF and MJCF conversion failing with "Cannot find a valid schema" for PhysX schemas such as
  ``PhysicsJointStateAPI`` after the process had created prims. The ``importers`` extra now installs
  ``physx-usd-schemas``.
* Fixed the Mimic locomanipulation occupancy-map utilities failing with ``No module named 'cv2'`` without Isaac Sim.
  The ``mimic`` extra now installs ``opencv-python-headless-noffmpeg``, the OpenCV build Isaac Sim uses.
* Raised the ``rlinf`` extra's virtualenv minimum to 21.17.0 and the packaging override minimum to 26.3, the GR00T
  Diffusers pin to 0.39.0, and the msgpack minimum in the pi0.5 client's documented command to 1.2.4 to select
  upstream security fixes.
* Raised the Pillow minimum to 13.0.0, GitPython to 3.2.1 and aiohttp to 3.14.5 (with yarl 1.25.1)
  to select upstream security fixes, overriding Isaac Sim 6.2's older pins in source and wheel installations.
* Fixed the Newton GL visualizer failing to start in a Wayland session with ``undefined symbol: glfwGetX11Window``.
  Importing ``mujoco`` loaded the Python ``glfw`` package, which picks a Wayland-only GLFW in that session and made the
  later ``imgui_bundle`` import fail. Isaac Lab uses MuJoCo only for physics, so importing ``isaaclab`` now
  defaults ``MUJOCO_GL`` to ``disable``, matching the Isaac Lab Docker image. An existing ``MUJOCO_GL`` value is kept.
* Fixed redundant Warp-NN compilation when PhysX and OVPhysX use Newton-native neural actuators at different
  environment counts.
* Fixed interactive pick-and-place launch commands to include the teleoperation extra.
* Fixed demo and example install hints and gallery commands, which used ``uvx`` without the package index and
  dependency overrides that Isaac Sim and Isaac Capture need. Hints now name the extras to install, and the gallery
  builds ``uv run`` commands, which take those settings from the checkout.
* Preserved USD asset path expressions during localization so conditional sublayers
  in assets such as the Isaac Sim 6.3 UR10e compose correctly.
* Fixed workflows replacing a task's simulation device, such as the CPU device that surface-gripper tasks require,
  with ``cuda:0`` when ``--device`` is omitted.
* Fixed USD files referenced with :func:`~isaaclab.sim.utils.prims.add_usd_reference`, which includes those spawned
  with :class:`~isaaclab.sim.UsdFileCfg`, ignoring their ``metersPerUnit`` and ``kilogramsPerUnit`` since Isaac Lab
  3.0. A file in millimeters keeps its size, placement, mass, inertia, joint limits and drive gains in a meter
  stage again. As with the Omniverse Metrics Assembler in Isaac Lab 2.3, a ``xformOp:scale:unitsResolve`` op on
  the referencing prim converts the file's geometry, and the file stays referenced and unchanged.
* Fixed :func:`~isaaclab.sim.utils.transforms.standardize_xform_ops` applying a ``xformOp:scale:unitsResolve`` op
  twice when it follows a scale op, applying a referenced one again when the prim is standardized again, and
  dropping the scale of a prim without a ``xformOp:scale`` op, such as one from a unitsResolve, single-axis scale
  or transform op. Superseded transform attributes are removed regardless of their operation suffix.
* Fixed robot albedo textures that reference ``<UDIM>`` tiles, such as the Rizon 4s arm, failing to
  load in the Newton viewer by updating Newton to the ``release-1.9`` commit that imports first-row
  UDIM tiles as a shared atlas.


53.0.0 (2026-12-09)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab.app.SimulationLauncher.resolve_configs`, which :func:`~isaaclab.app.launch_simulation`
  calls for each required runtime before any runtime starts, so a backend's launcher can derive its settings from
  every declared consumer. The core launcher no longer contains OVRTX startup-mode policy.

Changed
^^^^^^^

* Changed :class:`~isaaclab.envs.ManagerBasedEnv`, :class:`~isaaclab.envs.ManagerBasedRLEnv`, and
  :class:`~isaaclab.envs.DirectRLEnv` to clear ``extras["images"]`` at the start of each step and reset, like
  ``extras["final_obs"]``, so images a task publishes are logged once by RL libraries that read them, such as RSL-RL.
* Resolve OVRTX startup modes from the complete launch configuration, including nested sensors, viewer cameras,
  and tensor-processor inputs, before constructing runtime consumers.
* Changed the RSL-RL benchmark early-stop wrapper to close each success-rate iteration from the runner's
  ``iteration_callbacks`` instead of counting environment steps. On convergence the converged iteration is now
  logged and saved before training stops.
* Changed the default Isaac Sim asset release from 6.2 to 6.3 in the asset root resolution, the Kit app files, the
  China mirror profile and the documentation links.

Removed
^^^^^^^

* **Breaking:** Removed the automatic Torch inference fallback from neural actuators, and the export of TorchScript
  files to ONNX. The network file's extension selects the runtime: an ``.onnx`` file runs with Warp-NN and fails at
  initialization on unsupported operators or shapes; any other file is a TorchScript module that Torch runs, which a
  CUDA graph cannot record. Replace the legacy ANYdrive ``anydrive_3_lstm_jit.pt`` asset with
  ``anydrive_3_lstm.onnx`` in the same directory to keep Warp-NN.

Fixed
^^^^^

* Fixed the console logging handlers installed by :func:`~isaaclab.app.launch_simulation` to write to the current
  ``sys.stdout`` / ``sys.stderr``. A handler installed while the notebooks hid simulation output in a temporary file
  kept that file after it closed, so a later log record, such as the cached checkpoint notice on a notebook rerun,
  printed a ``ValueError: I/O operation on closed file`` logging traceback.
* Fixed :func:`~isaaclab.utils.assets.retrieve_file_path` leaving rewritten USD layers in the temporary
  directory after exit. They are now removed at process exit unless ``download_dir`` is given.
* Fixed :class:`~isaaclab.benchmark.recorders.VersionInfoRecorder` recording no MuJoCo version when MuJoCo 4.1 or
  later is installed, which ships as ``mujoco-core``.
* Fixed :func:`~isaaclab.sim.schemas.define_deformable_body_properties` overwriting the authored visual topology
  of Newton volume deformables and invalidating their texture coordinates.
* Fixed volume deformable visual embedding rejecting every tetrahedron of sub-millimeter bodies, failing for
  large meshes with vertices far outside the simulation hull, and warning for vertices only marginally outside it.
* Fixed pre-tetrahedralized volume deformables with an authored but empty visual mesh failing setup; the mesh now
  takes the tetrahedral surface.
* Fixed the play benchmarks loading the published checkpoint for another ``--agent`` configuration.
* Fixed late camera render-setting errors by validating type-name/value pairs before camera startup.
  A setting left as a string by a shell-stripped command-line override gets quoting guidance.
* Fixed regex clone-source resolution with ``resolve_prim_path_mapping``, preserving every matching
  hierarchy and destination occurrence.
* Fixed the simulation clock to count the physics steps integrated: :meth:`~isaaclab.physics.PhysicsManager.step` and
  ``after_replay`` return them, so a Newton step folding the decimation loop counts each one, an idle step none, and
  :meth:`~isaaclab.physics.PhysicsManager.get_simulation_time` (count times ``dt``) is no longer 0 on PhysX.
* Fixed the Windows CLI passing quoted arguments to ``.bat`` launchers, such as ``python.bat -c "import sys"``,
  with escaped quotes that ``cmd.exe`` split into several arguments.
* Fixed the RSL-RL benchmark early-stop wrapper for ``rsl-rl-lib-extras`` 6.1, which leaves the runner
  iteration unset until the first update; it no longer saves ``model_None.pt`` or fails counting iterations.


52.0.0 (2026-12-08)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``DirectMARLEnvCfg.num_rerenders_on_reset`` so multi-agent environments can refresh RTX images after resets.

Changed
^^^^^^^

* Changed the network actuators to accept an ONNX network file whichever actuator runs it (``use_newton_actuators``):
  Newton runs it with Warp-NN inside its CUDA graph, and :class:`~isaaclab.actuators.ActuatorNetLSTM` runs an LSTM
  file in Newton's neural-drive layout, so one file serves both. An LSTM ONNX file must now take that layout's
  time-major input, keep its scales inside its graph and use the graph names ``input``, ``h0``, ``c0`` and
  ``torque``, ``h1``, ``c1``, which its metadata gives Newton with the state size.
* Changed the deprecated forwards of PhysX schema and material names in :mod:`isaaclab.sim.schemas` and
  :mod:`isaaclab.sim.spawners.materials` to resolve from :mod:`isaaclab_ov`.
* Changed the default physics of :class:`~isaaclab.sim.SimulationCfg` from Isaac Sim PhysX to
  :class:`~isaaclab_newton.physics.NewtonCfg`, so a simulation that leaves ``physics`` unset no longer
  needs Kit for physics. Set :class:`~isaaclab_isaacsim.physics.PhysxCfg` to keep Isaac Sim PhysX.
* Changed the ``physx`` physics option of :func:`~isaaclab.app.launch_simulation` to always select
  :class:`~isaaclab_ov.physics.OvPhysxCfg`. It selected Isaac Sim PhysX when Kit was running.

Removed
^^^^^^^

* Removed :class:`~isaaclab.physics.PhysxAutoCfg` and the ``isaacsim_physx`` physics option of
  :func:`~isaaclab.app.launch_simulation`. Isaac Sim PhysX remains the physics of a
  :class:`~isaaclab.sim.SimulationCfg` without ``physics``.
* Removed ``isaaclab.utils.backend_utils.KIT_SELECTOR_REPLACEMENTS`` and ``warn_kit_selector`` with the last Kit
  selector.
* Removed the ``isaacsim_physx`` variant of the asset benchmark suites. Use ``physx``.

Fixed
^^^^^

* Fixed :class:`~isaaclab.utils.buffers.DelayBuffer` returning older samples when its lag rose within an episode,
  including :attr:`~isaaclab.managers.ObservationTermCfg.delay_hold_prob` below 1.0; reads now rise by at most one
  lag per sample, so no read is older than the previous one.
* Fixed :func:`~isaaclab.terrains.trimesh.mesh_terrains.star_terrain` sizing its bars from the x side only, which made
  the bars cross the sub-terrain edge or stop short of the border when the sub-terrain is not square.
* Fixed :func:`~isaaclab.utils.io.dump_yaml` writing slices, such as the default index selections of
  :class:`~isaaclab.managers.SceneEntityCfg`, with the Python-specific ``!!python/object/apply:builtins.slice`` tag
  that :func:`~isaaclab.utils.io.load_yaml` could not read back, so the ``params/env.yaml`` written by the training
  scripts failed to load. Slices are now written as ``"slice(start,stop,step)"`` strings.
* Fixed the computed and applied efforts of implicit actuators reading the joint state of an earlier physics step on
  PhysX when the articulation keeps the backend joint order: :class:`~isaaclab.actuators.ActuatorCollection` now
  refreshes the joint state before computing them.
* Fixed ``launch_simulation`` dropping caller-set solver and GPU buffer values when ``--physics``
  named the backend the config already used.
* Fixed automatic and visualizer resets publishing stale poses to cameras, observations, and post-reset recorders.
  Both reset sources now share one reset, forward, and render sequence without advancing actuator commands.
  Viewer resets preserve natural episode-completion accounting.
* Fixed frozen camera poses being read before reset events move their parents. The first capture refreshes only
  reset cameras, while preserving explicit pose writes and the cached poses of cameras that were not reset.


51.0.0 (2026-12-06)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* **Breaking:** Resolved contact filter regexes against complete physical-body paths before creating
  PhysX views. Each unique body expression now contributes one column. Container-only and unmatched
  filters raise during initialization; use ``/World/Robot/.*`` for descendants and ``{ENV_REGEX_NS}``
  instead of native ``env_*`` globs. Explicit environment selectors remain explicit.
* Fixed the loading screen hiding :class:`FutureWarning` and :class:`DeprecationWarning` messages raised during a successful startup on an interactive console. They now print through the normal warning hook when the screen closes, without needing ``--info``.
* Fixed ``--video`` failing with a raw ``ModuleNotFoundError: moviepy`` when the ``video`` extra is not installed. :class:`~isaaclab.envs.utils.video_recorder.VideoRecorder` now raises a :class:`ModuleNotFoundError` that names the extra.


50.0.0 (2026-12-05)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab.sim.spawners.from_files.from_files_cfg.FileCfg.make_uninstanceable` to
  :class:`~isaaclab.sim.spawners.from_files.from_files_cfg.UrdfFileCfg` and
  :class:`~isaaclab.sim.spawners.from_files.from_files_cfg.MjcfFileCfg` by moving it from
  :class:`~isaaclab.sim.spawners.from_files.from_files_cfg.UsdFileCfg` to the shared base, so spawn-time overrides
  such as ``collision_props`` reach the colliders the importers author inside USD instances.
* Added :class:`~isaaclab.visualizers.TrackingCameraCfg`, a perspective camera that frames an environment or follows
  an asset with optional smoothed heading. Added the ``viz:<type>:tracking`` video source, which records the first
  tracking camera whichever view the window shows. A visualizer opts in by overriding
  :attr:`~isaaclab.visualizers.BaseVisualizer.has_tracking_view` and
  :meth:`~isaaclab.visualizers.BaseVisualizer.render_tracking_rgb_array`, which Newton GL does.

Changed
^^^^^^^

* Changed :meth:`~isaaclab.utils.buffers.CircularBuffer.__getitem__` to index from the clamped key alone, since
  the first append after a reset already fills every slot. Lookups run about a third faster on CUDA.
* Changed :class:`~isaaclab.utils.tensor_processors.DigitalFilter` to keep its input and output history in ring
  buffers evaluated by a single matmul, instead of rolling both histories every step. Recursive filters run about
  1.8 times as fast on CUDA.
* **Breaking:** Register camera captures with ``create_render_data(spec, data_path=path)``.
  The caller supplies the absolute path, uses it for subsequent operations, and receives no return value.
* Changed the default camera renderer to :class:`~isaaclab_newton.renderers.NewtonWarpRendererCfg`. A
  :class:`~isaaclab.sensors.CameraCfg` without ``renderer_cfg`` used the Isaac RTX renderer.
* Changed :func:`~isaaclab.app.launch_simulation` so cameras no longer start Kit.

Removed
^^^^^^^

* **Breaking:** Removed the ``x_n``, ``y_n``, ``A`` and ``B`` attributes of
  :class:`~isaaclab.utils.tensor_processors.DigitalFilter`. The history now lives in ring buffers whose layout
  depends on the step count. Read the coefficients from :attr:`~isaaclab.utils.tensor_processors.DigitalFilterCfg.A`
  and :attr:`~isaaclab.utils.tensor_processors.DigitalFilterCfg.B` instead.
* Removed ``isaaclab.utils.renderers.isaac_rtx_per_env_scene_partition_enabled`` and the
  ``ISAAC_LAB_ENABLE_ISAAC_RTX_PER_ENV_SCENE_PARTITION`` environment variable with the Isaac RTX camera renderer.
* Removed the ``isaacsim_rtx`` rendering backend from the benchmark result schema.

Fixed
^^^^^

* Fixed joint position and velocity actions keeping a stale default offset after reset events changed
  the asset's default joint state. The offset of the reset environments now reloads on reset.
* Fixed :class:`~isaaclab.envs.mdp.modify_env_param` and :class:`~isaaclab.envs.mdp.modify_term_cfg` raising an
  error for an address that ends at an indexed element, such as ``"commands.base_velocity.ranges.lin_vel_x[1]"``.
  Setting an element of a tuple now replaces the tuple on its owner.
* Simplified curriculum address ownership: parse paths once and resolve current values directly, without
  cached accessor closures or destructor cleanup. Manager shorthand is translated before initialization.
* Fixed PhysX :class:`~isaaclab_isaacsim.assets.RigidObjectCollection` raising ``AttributeError`` on prim-deletion
  events, including the stage-wide event sent when the simulation closes, so its callbacks were never cleared.
  Collections now share :class:`~isaaclab.assets.AssetBase`'s deletion handling and match the deleted path against
  every member object's prim path.
* Fixed USD replication ordering for nested environment templates while preserving unrelated sibling order.
* Fixed the ``"variable"`` and ``"variable_kp"`` impedance modes of
  :class:`~isaaclab.controllers.joint_impedance.JointImpedanceController` and
  :class:`~isaaclab.controllers.operational_space.OperationalSpaceController` clamping the commanded impedance
  parameters in place. This wrote the clamped values back into the caller's command tensor, and
  ``set_command`` raised for commands that are broadcast or carry a gradient. The command is now only read, without retaining its autograd graph in controller state.
* Fixed the ``"variable_kp"`` impedance mode of
  :class:`~isaaclab.controllers.joint_impedance.JointImpedanceController` ignoring
  :attr:`~isaaclab.controllers.joint_impedance_cfg.JointImpedanceControllerCfg.damping_ratio` and always using
  critical damping. A ``damping_ratio`` other than 1.0 now changes the velocity gains in this mode.
* Fixed :class:`~isaaclab.controllers.operational_space.OperationalSpaceController` synchronizing with the GPU on
  every :meth:`~isaaclab.controllers.operational_space.OperationalSpaceController.set_command` call in the
  ``"variable_kp"`` impedance mode.
* Fixed PhysX asset views mapping view index ``i`` to a different environment when a multi-asset spawner
  placed prototypes outside ``env_0``. :class:`~isaaclab.cloner.UsdReplicateContext` now orders the
  environment prims by index, so resets no longer move tables and objects of ``Isaac-Lift-Franka`` into
  other environments.
* Fixed precision loss when converting mixed Python sequences to an explicit integer dtype.
  Sequence and scalar conversion now follows PyTorch construction rules directly, including
  rejecting overflowing integers and unsupported scalar element types instead of converting through NumPy.
* Fixed repeated references to a frozen dataclass or container retaining unwrapped callable strings
  during configuration construction. References now reuse the transformed value within the same declaring module context.
* Fixed :func:`~isaaclab.sim.utils.find_global_fixed_joint_prim` missing an MJCF fixed-base joint whose world
  endpoint targets the asset's non-rigid Xform, so ``fix_root_link=True`` no longer adds a second world joint.
* Fixed ``fix_root_link=True`` raising ``RuntimeError`` in :func:`~isaaclab.sim.schemas.modify_articulation_root_properties`
  when the root link's ``NewtonArticulationRootAPI`` properties come from a referenced layer. The former root's
  properties are removed, and blocked when a referenced layer still provides them.
* Fixed :func:`~isaaclab.sim.utils.resolve_matching_prims_from_source` traversing the whole stage without a clone
  plan. A concrete path is looked up directly, and an expression walks only its source instance.
* Relaxed :meth:`~isaaclab.sim.SimulationContext.set_camera_view` type hints to accept any float sequence.
* Fixed startup activity labels staying active when a :class:`~isaaclab.utils.timer.Timer` fails to start or stop.
* Fixed :func:`~isaaclab.utils.logger.configure_logging` truncating the log file when reconfigured within the
  same second.
* Unified legacy and backend articulation-root relocation so local and referenced properties moved completely
  without leaving values, connections or relationship targets on the former root.
* Fixed :class:`~isaaclab.utils.buffers.CircularBuffer` silently broadcasting appended frames whose shape differs
  from the first append, and reads with keys that are not one integer index per batch.
* Fixed :meth:`~isaaclab.utils.buffers.DelayBuffer.set_time_lag` broadcasting a lag tensor that does not have one
  entry per selected batch.
* Fixed :func:`~isaaclab.utils.array.index_fill_` broadcasting Boolean masks that do not match the selected
  dimension and truncating floating-point or complex indices.
* Fixed :func:`~isaaclab.utils.array.convert_to_torch` losing precision when converting Python sequences to an
  explicit integer or double-precision dtype.
* Fixed :func:`~isaaclab.utils.images.normalize_depth` accepting ``max_depth`` or ``tanh_scale`` values that are
  not positive and finite.
* Fixed :class:`~isaaclab.utils.noise.NoiseModelWithAdditiveBias` failing on component-valued bias parameters when
  reset before its first observation.
* Fixed :class:`~isaaclab.utils.tensor_processors.DigitalFilter` with an empty feedback coefficient list ``A``
  (FIR filters), and rejected an empty input coefficient list ``B``.
* Fixed :func:`~isaaclab.utils.tensor_processors.clip` failing when both bounds are None.
* Fixed :func:`~isaaclab.utils.dict.update_class_from_dict` failing on frozen dataclass members, which are now
  rebuilt, and dropping values given as one-shot iterators.
* Fixed :func:`~isaaclab.utils.dict.class_to_dict` and :func:`~isaaclab.utils.dict.update_class_from_dict` failing on
  non-string dictionary keys.
* Fixed :func:`~isaaclab.utils.dict.convert_dict_to_backend` ignoring an iterator ``array_types`` in nested dictionaries.
* Fixed :func:`~isaaclab.utils.dict.update_dict` failing when a nested mapping replaces a non-mapping or read-only value.
* Fixed :func:`~isaaclab.utils.string.callable_to_string` truncating lambdas at the first comma or line end, and
  serializing callables nested under classes, such as ``collections:Counter.update`` or an inherited classmethod,
  to a reference that does not resolve.
* Fixed :func:`~isaaclab.utils.string.string_to_callable` and config strings not resolving dotted references
  such as ``module:Outer.Inner``.
* Fixed :func:`~isaaclab.utils.string.string_to_slice` rejecting ``repr`` output such as ``slice(None, -3, None)``
  and accepting trailing text.
* Fixed :func:`~isaaclab.utils.string.find_root_prim_path_from_regex` missing regex metacharacters such as
  ``.``, ``+`` and ``\d``.
* Fixed config construction failing on frozen dataclass members that hold callable strings. They are now rebuilt
  with the wrapped value instead of assigned in place.
* Fixed failed HDF5 opens retaining files and preventing handler reuse.
* Fixed failed episode writes leaving partial data and blocking retries. Successful writes, including custom
  IDs, advance the episode count; automatic IDs start there and skip occupied names consistently across reopen.
* Quaternion conversion now preserves dataset attributes and compression settings while materializing all datasets
  in the output, including external and virtual data. Source files remain unchanged and are not needed to read the output.
  Scale-offset filtering and file-local dimension-scale links are omitted to avoid further value quantization and dangling
  references; axis labels are retained.
* Fixed :class:`~isaaclab.utils.datasets.EpisodeData` sample getters raising IndexError for negative indices
  past the first sample instead of returning None.
* Fixed ``scripts/tools/merge_hdf5_datasets.py`` and ``scripts/tools/mp4_to_hdf5.py`` dropping the dataset
  ``format_version``, which made current XYZW datasets load as legacy ones. Merging datasets with different
  versions now raises; inputs without version metadata require an explicit ordering declaration rather than
  assuming they are legacy. Both tools recompute sample totals from stored actions, including episodes
  without sample-count attributes. Merging empty inputs produces a valid dataset that can be appended to.


49.0.0 (2026-12-04)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab.utils.warp.kernels.initialize_rng_state`, which seeds one Warp random number generator
  state per environment for kernels that draw per-environment random numbers.
* Added :func:`~isaaclab.utils.io.load_onnx_model`, which retrieves an ONNX model file to a local path, and
  :func:`~isaaclab.utils.io.export_torchscript_to_onnx`, which exports a TorchScript module to an ONNX model in memory.

Changed
^^^^^^^

* Changed :class:`~isaaclab.actuators.ActuatorNetLSTM` and :class:`~isaaclab.actuators.ActuatorNetMLP` to reset by a
  Warp kernel when given an environment mask, so a CUDA graph can record the reset.
* Changed :class:`~isaaclab.actuators.ActuatorNetLSTM` and :class:`~isaaclab.actuators.ActuatorNetMLP` to run their
  networks with Warp-NN, a new dependency. The network file may be an ONNX model whose inputs and outputs carry the
  names the actuator looks up (the LSTM's ``input``, ``h0`` and ``c0``, and ``torque``, ``h1`` and ``c1``; the MLP's
  single input and output under any names), or a TorchScript module, which is exported to ONNX when the actuator
  loads. Warp kernels write the network input (for the MLP, after updating the joint history) and scale the torque
  and clip it to the DC motor limits; the LSTM's hidden and cell states carry over in Warp buffers, whose Torch views
  keep the ``sea_*`` attributes. A Warp graph alone can therefore record the whole torque computation, and both
  actuators are now :attr:`~isaaclab.actuators.ActuatorBase.capturable`.
* **Breaking:** Changed ``network`` of :class:`~isaaclab.actuators.ActuatorNetLSTM` and
  :class:`~isaaclab.actuators.ActuatorNetMLP` to the Warp-NN runtime instead of the TorchScript module, unless Torch
  runs the network (below). To call the TorchScript module directly, load the network file with :func:`torch.jit.load`.
* Changed the network actuators to run a TorchScript network that uses an operator Warp-NN does not support with
  Torch, as before, with a warning that names the network file and the operator; such an actuator is not
  :attr:`~isaaclab.actuators.ActuatorBase.capturable`. An ONNX network file with such an operator fails to load with
  that error. A common case is an LSTM head that takes its time step by indexing, ``out[:, -1]``, which exports to
  ``Gather``: take the step with ``out.squeeze(1)`` and save the network again.
* Changed :class:`~isaaclab.actuators.DCMotor` to clip its effort in the Warp kernel that the network actuators use;
  its ``applied_effort`` is now a view of a preallocated buffer that every step writes in place.
* Changed the ray-caster drift resampling on reset to draw from per-environment Warp random states, so a reset
  recorded in a CUDA graph resamples the drift of the selected environments on every replay. The states are seeded
  once, when the sensor initializes, from the environment seed and the sensor's prim path and offset: ray casters on
  one prim at different offsets draw different drift, and a sensor draws the same drift in every process with the
  same seed. A later ``env.reset(seed=...)`` does not restart the drift sequence. Drift no longer draws from Torch's
  generator. The drift ranges are unchanged; the drawn values differ.
* **Breaking:** Changed ``BaseRenderer.create_render_data(spec)`` to return a stable, absolute data path.
  Custom renderers choose how to resolve that path. Camera continued to forward legacy handles with a
  migration warning. Legacy handles and ``cleanup(None)`` were deprecated for removal in a subsequent major release.
  Call ``cleanup(path)`` only after a capture has been registered.
* Updated ``mujoco-usd-converter`` to 0.11.0 for native MuJoCo 4.1 support and removed the
  temporary ``solmix`` compatibility patch from MJCF conversion.

Deprecated
^^^^^^^^^^

* Deprecated running :class:`~isaaclab.actuators.ActuatorNetLSTM` and :class:`~isaaclab.actuators.ActuatorNetMLP`
  networks with Torch, which the actuators fall back to when Warp-NN does not support an operator of a TorchScript
  network. Rewrite the operation and export the network again so Warp-NN runs it.

Fixed
^^^^^

* Fixed :func:`~isaaclab.utils.configclass` on Python 3.14, where lazily evaluated annotations (PEP 649) are not
  stored in the class ``__dict__`` and config classes with fields failed with an annotation count mismatch.
* Fixed :func:`~isaaclab.utils.configclass` failing to construct a subclass whose base class defines a read-only
  property. Properties are no longer evaluated or assigned while copying members at construction.
* Fixed static type inference for :func:`~isaaclab.utils.configclass` by declaring it with
  :func:`typing.dataclass_transform`.
* Fixed :func:`~isaaclab.utils.math.quat_box_plus` enlarging rotations smaller than ``eps``,
  :func:`~isaaclab.utils.math.apply_delta_pose` dropping rotations at or below ``eps``, and
  :func:`~isaaclab.utils.math.quat_mul` losing small components to cancellation near the identity.
* Fixed non-finite gradients of :func:`~isaaclab.utils.math.axis_angle_from_quat` at the identity rotation and of
  :class:`~isaaclab.utils.interpolation.LinearInterpolation` for queries outside the sampled range.
* Fixed :class:`~isaaclab.utils.interpolation.LinearInterpolation` rejecting non-contiguous sample tensors.
* Fixed :func:`~isaaclab.utils.math.sample_gaussian` rejecting integer mean or standard deviation.
* Fixed :func:`~isaaclab.utils.math.create_rotation_matrix_from_view` raising a dtype mismatch for ``float64`` inputs.
* Fixed :func:`~isaaclab.utils.math.interpolate_poses` never perturbing the last intermediate position.


48.0.0 (2026-12-03)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab.sensors.camera.CameraCfg.render_on_demand`, which keeps a camera out of eager sensor updates so it renders only when its data is read. The visualizer's OVRTX viewer camera uses it.
* Added :attr:`~isaaclab.cloner.InclusionSet.sample_by` with explicit ``"entry"`` (default) and
  ``"category"`` sampling modes. Category mode samples a ``category`` semantic tag value before a variant
  within that category. Nested candidate groups stay factorized until clone planning selects concrete
  worlds, so large categories do not dominate small ones and category combinations need not be enumerated.
* Added batched mesh variant selection for rigid object collections, with one choice per environment and slot.
* Added the Conveyor controller API for batched speed commands and selected-environment resets.
* Added :class:`~isaaclab.actuators.DelayedImplicitActuator` and its configuration to delay solver-side
  position, velocity, and feed-forward effort targets by a per-environment number of physics steps sampled at reset.
* Added :func:`~isaaclab.utils.images.display_channels` and :func:`~isaaclab.utils.images.resolve_display_channels`
  to name the channels a camera sensor can show. Visualizers now list a scene camera that lacks the requested channels
  with its own channel, and color images such as ``albedo`` and the simple shading outputs display as RGB.
* Added ``CameraCfg.exposure`` and :class:`~isaaclab.sensors.ExposureCfg`. With ``mode="neutral"``, camera
  construction disables RTX automatic exposure and authors unit exposure on the camera prims before the scene is
  cloned, so color outputs keep the scene's linear radiance. ``"default"`` keeps the authored exposure.
* Added an optional ``prepare_camera`` class method to camera tensor processors, which camera construction calls
  before the scene is cloned or exported to resolve the processor configuration or remove the processor.
* Added :meth:`~isaaclab.sim.views.BaseFrameView.get_world_transforms`, which returns the world poses of a view
  as one view-owned ``wp.transformf`` array, refreshed in place without allocating.
* Added :meth:`~isaaclab.cloner.path.get_root_worlds` to resolve the environments an environment-root
  expression names, with one error for an expression that names none of the cloned environments.
* Added the ``foveated-camera`` example (``isaaclab example foveated-camera``, ``fovi`` extra), which explores a
  cluttered scene through the experimental foveated camera, with keyboard gaze control and a panel showing the gaze
  on the fisheye's viewing sphere.
* Added :attr:`~isaaclab.cloner.InclusionSet.match_tags` to declare variant compatibility using
  existing semantic tags, including multiple acceptable values. Matching groups stayed factorized
  until the scene's clone strategy selected concrete worlds, avoiding exhaustive combination
  expansion without inclusion callbacks, separate variant labels, or inclusion-owned sampling settings.
* Added :func:`~isaaclab.utils.assets.search_simready_usd_paths` to find SimReady USD assets through the
  SimReady search service by description, bounding-box size along every axis, authored mass, and SimReady
  features. Other request fields of the service pass through unchanged.
* Added :class:`~isaaclab.sim.spawners.wrappers.SimReadyUsdFileCfg` to spawn the USD files found by a SimReady
  search. The search result is cached in a JSON file, which is rewritten when the search changes, and each
  file's rigid body is moved onto the spawned prim by default.
* Added :attr:`~isaaclab.sim.spawners.from_files.UsdFileCfg.move_rigid_body_to_root` and
  :func:`~isaaclab.sim.utils.move_rigid_body_to_root` to move a file's single nested rigid body onto
  the spawned prim, so that files nesting their bodies at different paths can be spawned together
  through :class:`~isaaclab.sim.spawners.wrappers.MultiAssetSpawnerCfg`. A body offset from the prim
  keeps its geometry in place, and its pose is read at the prim.
* Added scoped registration for renderers that consume visualization-marker state without an ordinary visualizer.
* Added optional physical successor observations on every step in manager-based, direct single-agent and direct multi-agent environments for learned dynamics, captured before resets and interval events.
* Added configurable read-only CSV motion loading and in-memory resampling, with named joint columns, unit and world-frame conversion, and optional supplied velocities.
* Added a shared read-only motion library with clip boundaries, sharding, and native quaternion storage for compact pose datasets.
* Allowed a single local motion file as the input to the shared motion library.
* Validated NPZ reference quaternion norms and reordered named joints to the articulation order.
* Accepted pose-only NPZ/CSV/NPY references in the shared motion loader with in-memory forward kinematics and per-clip boundaries.
* Added reset-time rigid-object selection with ``static=False`` on multi-asset spawners. Static choice remained
  the default; unsupported selection operations raised ``NotImplementedError``.
* Added a base configuration and batched return buffers for rendered lidar sensors.
* Added callbacks after physics steps for consumers that advance independently of visualization and observation reads.
* Added Warp-native ``ResetStateBuffer`` and ``ResetStateSampler`` in ``isaaclab.envs.reset``
  with preallocated masked replay, explicit catalog IDs, deterministic recent-outcome tracking,
  and CUDA graph capture. Buffers supported empty state trees and broadcasting one default state.
* Added metric-based sampling scores with a unit-peak Beta kernel and
  uniform coverage. Torch inputs and environment IDs were boundary shims into native arrays and masks.
* Added device-preserving BHWC resizing with nearest rounding for uint8 pixels and an explicit output storage ownership contract.
* Added an OVRTX viewer camera that the launcher declares in the scene for Newton GL windows, so the window can switch
  its main view to OVRTX rendering. The window size is fitted to the display so the camera and the window share an
  aspect ratio.
* The viewer camera is opt-in with ``--viz newton_rtx``, ``NewtonGLBackendCfg(rtx_camera=True)`` or
  ``initial_renderer="rtx"``, because the OVRTX renderer adds startup time and keeps a background thread busy. Without
  it, the HUD shows the Renderer toggle greyed out with the option to use. ``newton_rtx`` stays a supported
  ``--viz`` name that opens the Newton window in RTX, so it is not deprecated.
* Added a scene-owned surface-gripper API with native commands, selected resets and backend dispatch. Existing PhysX configuration imports, positional arguments and cfg-only extension constructors remained supported.
* Added :attr:`~isaaclab.actuators.ActuatorBase.capturable`, which says whether a CUDA graph can replay an actuator's
  compute and masked reset with Torch work inside it: the implicit, ideal PD, and DC motor actuators. The delayed
  actuators, whose masked resets draw from Torch's generator, and the network actuators are not capturable.
* Added :meth:`~isaaclab.physics.PhysicsManager.supports_step_capture` and
  :meth:`~isaaclab.physics.PhysicsManager.capture`, with which environments that replay their steps as CUDA graphs
  record them as the physics backend records its own step, and :meth:`~isaaclab.sim.SimulationContext.after_replay`,
  which does the host work of the physics steps that a replayed graph ran, such as counting them.
* Added an optional ``rng`` argument to :meth:`~isaaclab.envs.reset.ResetStateSampler.reset` so that callers'
  per-environment int32 seeds, such as MDP2's random streams, drive the draws.
* Added :meth:`~isaaclab.envs.reset.ResetStateBuffer.set_state`, the inverse of ``get_state``, to replace stored states
  while running, and :meth:`~isaaclab.envs.reset.ResetStateSampler.forget` to clear the outcomes of replaced entries.
* Added ``sample_unrequested`` to :meth:`~isaaclab.envs.reset.ResetStateSampler.reset`, with which a ``state_ids``
  request of -1 draws from the scores for that environment, so that one captured reset can replay some environments
  and sample the others.
* Added explicit per-camera RTX render modes and named Minimal shading modes, with validated output compatibility.
  Simple-shading output shortcuts overrode the configured render mode and shading level.
* Added ``apply_render_mode`` and ``apply_minimal_shading_mode`` methods on the RTX renderer configuration classes for per-camera render-product
  attributes, allowing different modes to share one renderer without RTX fields on its configuration.

Changed
^^^^^^^

* **Breaking:** Changed Newton-native actuator authoring to write an explicit actuator configuration onto
  a joint's USD ``NewtonActuator`` prim with the same drive instead of replacing it, so values left unset
  keep the asset's value instead of code defaults such as zero gains. Set a value explicitly to restore the
  previous result; see "Unset values in explicit actuator configurations" in the migration guide.
* **Breaking:** Changed the :attr:`~isaaclab.actuators.DelayedPDActuatorCfg.max_delay` default from 0 to
  None, which keeps a USD actuator's delay with native actuators. Set ``max_delay=0`` to remove it.
* **Breaking:** Changed the :class:`~isaaclab.actuators.BamActuatorCfg` and :class:`~isaaclab.actuators.BamMotorCfg`
  fields to default to None, which keeps the USD BAM actuator's value, and stopped resetting its runtime
  scales, sag gain, and delay seed, which now start from the asset's values. Set a field explicitly to
  restore its previous default.
* **Breaking:** Changed Newton-native actuator authoring to resolve ``saturation_effort`` and
  ``actuator_velocity_limit`` mappings strictly: unmatched and overlapping patterns now raise ValueError.
  A joint that a ``saturation_effort`` mapping skips no longer gets 0; it keeps its USD actuator's value, or
  raises ValueError when no USD DC motor clamp provides one. Give every joint of the group a value.
* Changed :attr:`~isaaclab.actuators.DCMotorCfg.saturation_effort`, remotized PD lookup tables, and neural
  checkpoints with their MLP settings to accept None, which keeps a USD actuator's value with native
  actuators. New components and Isaac Lab execution still require them.
* **Breaking:** Renamed the ``newton_gl`` visualizer selector to ``newton``. ``newton_gl`` still selects it, and
  ``newton_rtx`` stays a supported selector that launches ``newton`` with ``initial_renderer="rtx"``, so the window
  opens in RTX rendering with the Renderer toggle available. ``viz:<type>`` video sources select ``newton`` with the
  default OpenGL renderer.
* Used the shared RSL-RL runner factory in training and playback benchmarks and mapped loaded
  checkpoints to the selected agent device.
* Read the ``Performance/*`` and ``Training/*`` TensorBoard tags written by the pinned RSL-RL logger in the
  RSL-RL training benchmark.
* Changed :attr:`~isaaclab.visualizers.VisualizerCfg.cameras` to accept at most one
  :class:`~isaaclab.visualizers.PerspectiveCameraCfg`, the viewer's interactive camera. A second one raises a
  ``ValueError``; scene and tracking cameras are not limited.
* **Breaking:** Updated the optional LEAPP integration from 0.7.2 to 0.8.1. New bundles used
  quantity kinds and per-dimension ``axes`` instead of ``element_names``. Isaac Lab deployment
  retained support for reading legacy bundles.
* Retained ``element_names``, ``element_names_resolver``, and the list-returning label helpers.
  Added optional ``axes`` and ``axes_resolver`` for detailed layouts, taking precedence over simple
  labels. Converted simple labels to LEAPP axes during export without requiring LEAPP objects in
  command configurations. Accepted legacy velocity component spellings for built-in velocity kinds.
* Labeled environment dimensions as ``AxisKind.SYSTEM`` while preserving tensor shapes,
  explicit user layouts, element ordering, and raw recurrent feedback.
* Standardized velocity and twist components as ``x``, ``y``, ``z``, ``angular_x``, ``angular_y``,
  and ``angular_z``. Used released quantity helpers for built-in inputs, commands, and PD gains,
  including planar twist setpoints with the subset ``x``, ``y``, and ``angular_z``.
* Added contact-duration kinds, cable and joint-wrench axis labels, and constant metadata
  for the deprecated default root state.
  Used built-in quantities for cable pose/velocity and world-frame ray-caster pose inputs.
* Reduced export adapters to session-scoped RGB normalization and tensor-broadcasting patches.
  Traced original action processing and destination writes while retaining explicit recurrent,
  history, and EMA feedback state, including the clone needed to preserve EMA state inputs.

Deprecated
^^^^^^^^^^

* **Breaking:** Deprecated ``isaaclab.sim.schemas.schemas_actuators.resolve_per_dof`` and retained a
  functional wrapper using strict joint-name pattern resolution. Unmatched and overlapping patterns
  now raise ValueError. For regex mappings, migrate to
  :func:`~isaaclab.utils.string.resolve_matching_names_values`; handle None as an empty mapping and
  broadcast scalars directly.
* Deprecated the Kit visualizer; see :class:`~isaaclab_visualizers.kit.KitBackendCfg`. Livestreaming and XR still
  start Kit, so the Kit visualizer that they add or that is already configured does not emit the deprecation
  warning.
* Deprecated the ``isaacsim_physx`` and ``isaacsim_rtx`` selectors, which run on Isaac Sim (Kit). Selecting them by
  ``physics=``, ``renderer=`` or ``presets=`` still works but emits a :class:`FutureWarning` naming the Kit-free
  alternatives (``ovphysx`` or ``newton_mjwarp``, and ``ovrtx`` or ``newton_renderer``).
* Deprecated running on Isaac Sim (Kit). :func:`~isaaclab.app.launch_simulation` emits a :class:`FutureWarning` that
  lists why Kit is needed, except for livestreaming and XR, which have no replacement yet.
* Deprecated ``CameraCfg.isp_cfg`` in favor of ``isaaclab_ppisp.PpispProcessorCfg`` in
  ``CameraCfg.tensor_processors``. Camera construction moves a set value to that processor, sets neutral camera
  exposure with Isaac RTX and OVRTX, and issues a ``FutureWarning``.

Removed
^^^^^^^

* Removed the unreleased ``final_obs_every_step`` option of manager-based, direct and multi-agent environments.
  Learned dynamics in ``rsl-rl-lib-extras`` 6.0.0.2 takes successors from ``extras["final_obs"]`` of finished
  episodes, so environments only capture final observations before resets.
* **Breaking:** Removed the deprecated ``"controller"`` actuator component alias. Use ``"drive"``
  with ``read_group_parameter`` and ``write_group_parameter`` instead.
* Removed the unreleased internal binding-event plumbing from asset and sensor initialization.
  Public ``PhysicsEvent.PHYSICS_READY`` subscriptions and callback priorities remained unchanged.

Fixed
^^^^^

* Fixed Newton-native actuator authoring leaving a joint's ``NewtonActuator`` prims deactivated when a
  configuration was rejected partway through authoring.
* Fixed Newton-native actuator authoring deactivating actuator prims whose first ``newton:targets`` target
  was not covered by a configuration. Newton drives only the first target.
* Fixed the visual-color randomization example to enable Newton per-shape color events only with Newton physics.
* Corrected packaged example dependencies and standalone tutorial scene declarations for the OvPhysX/Newton RTX defaults.
* Preserved camera palettes, legacy RTX settings and shared renderer references when automatically selecting the
  renderer required by the physics runtime.
* Fixed :func:`~isaaclab.utils.dict.class_to_dict` failing on a callable object without a ``__name__``, such as a
  configured reset state source; it is now serialized as its type, under ``_type``, and its fields, so
  ``params/env.yaml`` can be saved. :func:`~isaaclab.utils.dict.update_class_from_dict` reads such a dump back into
  the instance, and rejects a ``_type`` that is not the instance's.
* Fixed :func:`~isaaclab.utils.io.dump_yaml` pickling tensors, which :func:`~isaaclab.utils.io.load_yaml` cannot read
  back; tensors are written as their shape and dtype.
* Fixed digital filter dtype mismatches when coefficients are specified using integer literals.
* Fixed the ``foveated-camera`` example crashing while Kit started with ``renderer=isaacsim_rtx``: its top-level
  imports loaded USD before Kit, whose own USD then failed to load. It now imports USD once the simulation has
  launched.
* Fixed ``extras["final_obs"]`` missing when a reset requested from the viewer ends episodes on a step without an
  automatic reset, in manager-based, direct and multi-agent environments with ``compute_final_obs`` enabled.
* Fixed ``extras["final_obs"]`` persisting into later steps without resets and into explicit :meth:`reset` and :meth:`reset_to` calls in
  manager-based, direct and multi-agent environments; it now only holds terminal observations captured in the current
  step.
* Fixed terminal observations of direct and multi-agent environments aliasing task buffers that the following
  reset could overwrite; they are now copied before the reset.
* Fixed the RSL-RL training benchmark to resolve ``--checkpoint`` like the training entrypoint, so distillation
  benchmarks initialize their teacher from an explicit checkpoint instead of searching the student experiment's runs.
* Fixed overlapping regular expressions going undetected when the first matching pattern was empty.
* Fixed identity-pose checks rejecting the negative unit quaternion, which represents the same identity rotation.
* Fixed startup loading-screen summaries failing when redirected consoles cannot encode their text or greeting artwork.
  Unrepresentable characters are replaced while encodable text and the console's encoding settings are preserved.
* Fixed image-plane depth for missed rays to remain infinite before applying the configured clipping policy.
* Fixed OVPhysX and Newton ray-caster mount tracking to use frame views with borrowed Warp transforms.
* Fixed camera pose reads to preserve frame-view strides, keeping cloned cameras aligned with their mounts.
* Fixed uniform, triangular and log-uniform sampling for scalar tensor shapes.
* **Breaking:** Fixed YAML loading to detect UTF-8 and BOM-marked UTF-16 streams and saving to use UTF-8,
  independently of the system encoding. Convert legacy locale-encoded YAML files to UTF-8 before loading.
* Recompute derived physics state after automatic RL environment resets and before observations are evaluated.
* Fixed :class:`~isaaclab.controllers.pink_ik.PinkIKController` raising ``FileNotFoundError`` when
  :attr:`~isaaclab.controllers.pink_ik.PinkIKControllerCfg.mesh_path` points to a local mesh directory.
* Fixed :class:`~isaaclab.controllers.pink_ik.PinkIKController` raising ``ValueError: 'floating_base' is not in list``
  for floating-base robots, loaded from ``usd_path`` or from a URDF with the floating root joint the URDF exporter
  writes. Pink IK locks that root at the model origin, so the robot base sits there as for a fixed-base robot; a
  floating root joint with a non-zero origin is rejected.
* Fixed ``--- Logging error ---`` / ``I/O operation on closed file`` tracebacks on Windows and macOS when a
  logging handler created during the loading screen wrote after startup finished. The loading screen now
  points such handlers back at the real ``sys.stdout`` / ``sys.stderr`` when it restores the console.
* Fixed the Cartpole, floating-cube, and quadruped manager-based tutorials to run with OvPhysX and
  Newton RTX without Kit, including portable startup color randomization for the cube.
* Fixed explicit ``newton_gl`` visualization selection to override an existing Newton RTX renderer default.
* Updated native actuator delays to Newton command interfaces and specialized reset-state copying by array
  rank for Warp's compile-time checks, preserving masked writes and strided output views.
* Kept MJCF-to-USD conversion working with MuJoCo 4.1 by supplying the released converter's legacy
  equal mixing weight only during conversion, then restoring MuJoCo's interface.
* Fixed perspective-depth conversion for camera intrinsic matrices with nonzero skew.
* Fixed :class:`~isaaclab.envs.mdp.randomize_visual_shape` raising on Newton physics when the Newton visualizer
  declares its OVRTX viewer camera.
* Improved the error for motion references missing root/joint NPZ fields to explain the supported directory layout
  and how to load a single full-body NPZ file.
* Fixed :class:`~isaaclab.sim.UsdFileCfg` skipping its ``visual_material`` when Kit is not running, which left
  visualization markers in kitless renderers such as OVRTX with the asset's own color instead of the configured one.
* Fixed CUDA misaligned-address faults in the Fabric hierarchy update after Fabric frame views were recreated
  repeatedly. Their Fabric index attributes are now named after the selected prim paths instead of after each
  instance, so a rebuilt view no longer adds a new Fabric bucket type, and views over the same prims share them.
* Labeled contact-sensor pose, force, and contact-point element axes with the resolved sensor
  order, including history and filtered-force layouts. Preserved known component axes when
  body or target-frame names were unavailable.
* Kept shared PVA storage compatible with LEAPP 0.8.1 by inheriting quantity annotations from
  its base data interface.
* Kept OSC task-space gains internal to exported effort computation instead of labeling them
  as joint gains.


47.2.0 (2026-11-19)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``CameraCfg.tensor_processors``, which compute camera outputs from render outputs and earlier
  processor outputs after each capture, and reset and close with the camera.
* Camera processors accept an ``env_mask`` keyword identifying the environments due for each capture.
  Asynchronous rendering passes ``env_mask=None`` because the current capture mask does not describe the
  published image.
* Extended ``randomize_rigid_body_material`` with optional contact stiffness [N/m] and damping [N*s/m] ranges. Zero stiffness was rejected because it selects different contact models across engines; use a custom event for that behavior.
* Added :func:`~isaaclab.sim.utils.newton_model_utils.resolve_display_color`, which returns the display color of a
  prim's bound visual material.
* Added a reusable self-collision reward that counts physics frames with filtered
  robot-to-robot contact forces above a threshold.
* Added :class:`~isaaclab.utils.datasets.MotionLoader` for named NPZ reference motions,
  with local and server-hosted files, joint/body reordering and data validation.

Fixed
^^^^^

* Applied configured visual materials when spawning USD assets without Isaac Sim.
* Fixed :func:`~isaaclab.utils.configclass` validation recursing forever on objects held by a config that refer back
  to themselves, such as the module of a Warp function in an MDP2 task.


47.1.0 (2026-11-18)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added optional reference bounds to shared camera display normalization, with default display
  behavior used when explicit bounds were invalid.
* Added :meth:`~isaaclab.scene.InteractiveScene.export_to_usd` and
  :attr:`~isaaclab.scene.InteractiveSceneCfg.export_usd_path` to export one initialized environment as USD.
  The file keeps assets as references to their source files and writes every physics value of the
  active backend that an import of the USD would not reproduce, such as actuator gains, armature and the
  initial state of articulation joints and volume deformables. Explicit PD
  actuators, which run outside the physics engine, are written as joint drive gains. Files the run
  wrote to the temporary directory, such as re-saved actuator networks, are copied next to the export.
  On PhysX and OvPhysX, exporting needs ``export_usd_path`` set when the scene is created.

Fixed
^^^^^

* Fixed crashes and hangs in ``fork()`` when several threads fork at once by raising the ``scipy``
  dependency floor to 1.18.0 and overriding the ``scipy==1.17.0`` pin from Isaac Sim 6.2. The OpenBLAS
  bundled with SciPy 1.17.0 could run its pre-fork thread-pool shutdown concurrently and join freed threads.
* Fixed collision properties being skipped on converted meshes nested beneath importer-created transforms.
  Regenerate previously converted assets with ``force_usd_conversion=True`` to apply the corrected collider properties.


47.0.0 (2026-11-17)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added body-tilt and absolute joint-target penalties, and a linear scalar schedule for
  ``modify_term_cfg`` curricula.

Changed
^^^^^^^

* **Breaking:** :attr:`~isaaclab.managers.ActionTermCfg.clip` keys for
  :class:`~isaaclab.envs.mdp.actions.RMPFlowAction` and :class:`~isaaclab.envs.mdp.actions.NonHolonomicAction`
  that name joints now raise a :class:`ValueError`. Use the action names instead: ``pos_x``, ``pos_y``,
  ``pos_z`` and ``rot_x``, ``rot_y``, ``rot_z`` for RMPFlow, and ``lin_vel_x``, ``ang_vel_z`` for the
  non-holonomic action.

Fixed
^^^^^

* Fixed :attr:`~isaaclab.managers.ActionTermCfg.clip` for :class:`~isaaclab.envs.mdp.actions.RMPFlowAction`
  and :class:`~isaaclab.envs.mdp.actions.NonHolonomicAction`. Both resolved the ranges against joint names
  and indexed the action vector with joint indices (an index error, or joint ranges applied to the wrong
  action components). They now match the keys against
  :attr:`~isaaclab.envs.mdp.actions.RMPFlowAction.action_names` (``pos_x``, ``rot_x``, ``quat_x``, ...) and
  :attr:`~isaaclab.envs.mdp.actions.NonHolonomicAction.action_names` (``lin_vel_x``, ``ang_vel_z``).
  RMPFlow also rejects keys that match a quaternion component.


46.1.1 (2026-11-16)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Excluded automatic cyclic garbage collection from timed asset benchmark samples and restored its previous state on success and failure.
* Added missing packed root and body state readers to articulation and rigid-object benchmarks, with untimed pose and velocity preparation.


46.1.0 (2026-11-14)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab.utils.warp.memory.resolve_ids`, which resolves an index selection given as ids or as a
  boolean mask to ids on a device, as :func:`~isaaclab.utils.warp.memory.resolve_1d_mask` does to a mask.
* Added :func:`~isaaclab.utils.warp.memory.write_2d_with_mask`, which writes 2-D data or one scalar into a Warp array
  where a row mask and a column mask are both true, launching over the mask lengths.
* Added ``PhysicsManager.binding_init_event`` and ``SensorBase.initialize_event`` attributes
  so assets and backend sensors could select their initialization phase through documented interfaces.

Changed
^^^^^^^

* Changed the env selection helpers of :class:`~isaaclab.utils.wrench_composer.WrenchComposer` and
  :class:`~isaaclab.sensors.Camera` to resolve ``env_ids`` and ``env_mask`` through
  :func:`~isaaclab.utils.warp.memory.resolve_ids` and :func:`~isaaclab.utils.warp.memory.resolve_1d_mask`.
  Any integer sequence and slices with a negative step are accepted, ids on another device are moved to the owner's
  device, and a :class:`~isaaclab.utils.warp.ProxyArray` is rejected with a :class:`TypeError`. The
  :class:`~isaaclab.sensors.Camera` now rejects floating-point ``env_ids`` with a :class:`TypeError` and
  multi-dimensional ``env_ids`` with a :class:`ValueError` instead of casting and flattening them.
* Changed :class:`~isaaclab.utils.wrench_composer.WrenchComposer` to resolve ``body_ids`` through
  :func:`~isaaclab.utils.warp.memory.resolve_ids` as well, so slices other than ``slice(None)`` are accepted.
* Changed :func:`~isaaclab.utils.warp.memory.resolve_1d_mask` to make ``scratch_mask`` optional for callers that never
  pass ids. Their masks are returned as given. Ids without a ``scratch_mask`` raise a :class:`ValueError`, and so
  does a mask longer than ``all_mask``.
* Changed :func:`~isaaclab.utils.warp.memory.resolve_ids` to use given ids over a mask: the mask is converted to ids
  only when no ids (or ``slice(None)``) are given. When both ``env_ids`` and ``env_mask`` are given, PhysX assets now
  use the ids, which their views take without a host synchronization; mask-native consumers still use the mask.

Fixed
^^^^^

* Fixed the ``write_nodal_*_to_sim_mask`` methods of :class:`~isaaclab.assets.BaseDeformableObject`, which the
  OVPhysX deformable object inherits, raising a :class:`RuntimeError` whenever ``env_mask`` was given.
* Fixed :meth:`~isaaclab.sensors.Camera.reset` with an ``env_mask`` on another device than the camera: the camera
  poses are now updated through the mask resolved on the camera's device, like the timestamps and buffers.
* Enabled physics backends to initialize asset and contact bindings before public readiness callbacks,
  so shared OVStage render copies complete before startup gravity edits and camera preparation,
  while preserving callback priority order when early binding is unnecessary.


46.0.1 (2026-11-13)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed CPU graph capture of actuator target writes with Torch values and index
  selectors, preserving shared storage so replay observes updated commands.


46.0.0 (2026-11-11)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``env_mask`` to :meth:`~isaaclab.actuators.ActuatorCollection.reset`,
  :meth:`~isaaclab.actuators.newton.NewtonActuatorAdapter.reset`, the stateful tensor processors and
  :class:`~isaaclab.utils.noise.NoiseModelWithAdditiveBias`. A mask resets only the selected environments and does
  not synchronize the device.
* Added boolean-mask support to the ``batch_ids`` of :meth:`~isaaclab.utils.buffers.DelayBuffer.reset`: a Torch
  boolean tensor resets the selected batches without synchronizing the device.

Changed
^^^^^^^

* **Breaking:** :meth:`~isaaclab.assets.AssetBase.reset`, :meth:`~isaaclab.actuators.ActuatorBase.reset`,
  :meth:`~isaaclab.utils.tensor_processors.TensorProcessor.reset` and
  :meth:`~isaaclab.utils.noise.NoiseModel.reset` now take ``env_ids=None, env_mask=None``. Subclasses must accept
  ``env_mask`` (a ``wp.bool`` array of shape ``(num_envs,)``), let it take precedence over ``env_ids`` and leave
  the unselected environments unchanged without synchronizing the device.
* Changed :meth:`~isaaclab.scene.InteractiveScene.reset` to take ``env_mask`` and pass ``env_ids`` and
  ``env_mask`` to every asset and sensor.
* Changed ray-caster drift resampling to select environments with the reset mask instead of compacting it into
  indices on the host.

Fixed
^^^^^

* Recognized Newton Steel in runtime benchmark metadata so its task results could be compared with MJWarp.
* Fixed articulation resets with only ``env_mask`` resetting the actuator state of every environment.


45.1.0 (2026-11-10)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`PhysicsManager.handle_actions <isaaclab.physics.PhysicsManager.handle_actions>`, which let a physics
  backend run the environment's actions and asset writes inside its step. :class:`~isaaclab.envs.ManagerBasedEnv`
  called it on its first step, unless its render interval was not a multiple of the decimation, a recorder term
  recorded after every physics step, or a sensor sampled at times other than whole environment steps, and skipped the
  actions and asset writes that the step ran.
* Added :attr:`RecorderManager.records_physics_steps <isaaclab.managers.RecorderManager.records_physics_steps>`.
* Added ``is_graphable`` to :class:`~isaaclab.managers.ActionTerm`,
  :class:`~isaaclab.managers.ActionManager`, :class:`~isaaclab.assets.AssetBase`,
  :class:`~isaaclab.actuators.ActuatorCollection` and :class:`~isaaclab.scene.InteractiveScene`. Joint, joint-to-limits
  and binary joint action terms set it. A subclass that overrode :meth:`~isaaclab.managers.ActionTerm.process_actions`
  or :meth:`~isaaclab.managers.ActionTerm.apply_actions` did not inherit it. Setting
  :attr:`ActionManager.is_graphable <isaaclab.managers.ActionManager.is_graphable>` to False before the first step
  kept the actions in the environment's loop, as LEAPP export did for its wrapped ``apply_action``.
* Added :attr:`WrenchComposer.pending <isaaclab.utils.wrench_composer.WrenchComposer.pending>` and the
  ``on_first_use`` argument of :class:`~isaaclab.utils.wrench_composer.WrenchComposer`, called at the first force
  write or :meth:`~isaaclab.utils.wrench_composer.WrenchComposer.add_raw_buffers_from` merge. Once forces were written,
  wrench work recorded into a CUDA graph no longer depended on host flags.

Changed
^^^^^^^

* Changed joint, joint-to-limits and binary joint action terms to write their processed actions in place, so a
  recorded :meth:`~isaaclab.managers.ActionTerm.apply_actions` read the current actions. A reference to
  :attr:`~isaaclab.managers.ActionTerm.processed_actions` now saw later commands; code that kept the previous
  command cloned it or copied it into its own buffer before the next
  :meth:`~isaaclab.managers.ActionTerm.process_actions`.
* Changed :class:`~isaaclab.envs.ManagerBasedEnv` to set the physics decimation after loading its managers.
* Changed benchmark capture to label couplers from :mod:`isaaclab_newton.physics.coupling`.


45.0.1 (2026-11-09)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :func:`~isaaclab.utils.math.convert_camera_frame_orientation_convention` returning NaN for the ``"world"``
  convention when TF32 matmuls are enabled. The constant rotation is a signed column permutation and is now applied
  without a matmul, so the result no longer depends on matmul precision.


45.0.0 (2026-11-07)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added server-scheduled seasonal loading greetings from a Hugging Face catalog with offline defaults,
  validated caching, consistent artwork when resizing the terminal, and an option to disable remote
  greetings.

Changed
^^^^^^^

* **Breaking:** Changed remote asset access in :mod:`isaaclab.utils.assets` from ``omni.client`` to
  `OVStorage <https://github.com/NVIDIA-Omniverse/ovstorage>`__, which replaces the ``omniverseclient``
  dependency. Scripts that import ``omni.client`` directly must install ``omniverseclient`` themselves.
  Each asset region profile's object storage is now read through its CDN, and previously cached
  assets are downloaded again once.

Deprecated
^^^^^^^^^^

* Deprecated :func:`~isaaclab.utils.assets.configure_storage_profile` and
  :func:`~isaaclab.utils.assets.configure_asset_region_profile`, which configured ``omni.client`` routing.
  They now have no effect, because Isaac Lab's asset helpers apply the selected profile themselves.

Removed
^^^^^^^

* **Breaking:** Removed the actuator limit aliases deprecated in Isaac Lab 3.0 for removal in 3.1,
  including configuration fields, constructor arguments, and runtime properties. Use
  ``actuator_effort_limit`` and ``actuator_velocity_limit`` for model limits, and
  ``joint_effort_limit`` and ``joint_velocity_limit`` for solver limits. For implicit actuator
  constructors, replace ``effort_limit`` with ``joint_effort_limit``. For implicit configurations
  that previously supplied only ``effort_limit``, set both ``actuator_effort_limit`` and
  ``joint_effort_limit`` to preserve both limits; replace a lone ``velocity_limit_sim`` with both
  ``joint_velocity_limit`` and ``actuator_velocity_limit`` to preserve the solver and soft limits.

Fixed
^^^^^

* Fixed :attr:`~isaaclab.managers.ActionTermCfg.clip` for the task-space action terms.
  :class:`~isaaclab.envs.mdp.actions.DifferentialInverseKinematicsAction` resolved the ranges against
  the joint names and indexed the task-space action vector with joint indices (an index error, or joint
  limits applied to pose components), and :class:`~isaaclab.envs.mdp.actions.OperationalSpaceControllerAction`
  ignored the setting. Both now match the keys against task-space action names (``pos_x``, ``rot_x``,
  ``force_x``, ``stiffness_x``, ...), exposed as :attr:`action_names`, and reject keys that match nothing or
  a quaternion component.
* Fixed :func:`~isaaclab.terrains.height_field.utils.height_field_to_mesh` raising an unrelated
  ``ValueError: too many values to unpack`` when a height-field generator returns only the height field. It now
  raises a :class:`TypeError` that names the generator and the ``(height_field, origin)`` return contract, and it
  restores the terrain size it changed for the generator when generation fails.
* Request Newton's deprecated unsafe Torch-checkpoint import only for USD actuators that reference Torch checkpoints.


44.0.1 (2026-11-06)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Removed the no-op process-wide Gaussian skip-tonemapping setting and warning for OVRTX in
  :class:`~isaaclab.sensors.Camera`; the OVRTX renderer now authors the setting on its render product.
* Delegated Isaac RTX rendering policy from camera construction to the renderer.


44.0.0 (2026-11-05)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added capability-aware shared PVA output storage and generated optional-output kernels.
* Construct and compile optional PVA updates on demand through cached factories. Using one feature subset or resetting a sensor does not construct or compile unused update variants.
* Shared PVA output storage across backend data classes. Pose and spatial components now share storage; initialize/reset/STOP use common valid defaults.
* Reused core IMU, frame-transformer, and sensor-reset operations while retaining backend-native acquisition.

Deprecated
^^^^^^^^^^

* Marked direct use of BasePvaData as deprecated in its API documentation. Imports remain available without warnings; read measurements through the sensor's data property.

Fixed
^^^^^

* Fixed :func:`~isaaclab.sensors.camera.utils.create_pointcloud_from_depth` and
  :func:`~isaaclab.sensors.camera.utils.create_pointcloud_from_rgbd` keeping pixels with zero depth as points at
  the camera position when invalid points are removed. Zero depth now counts as invalid, as documented, and the
  colors from :func:`~isaaclab.sensors.camera.utils.create_pointcloud_from_rgbd` stay aligned with the kept points.
* Fixed :class:`~isaaclab.utils.datasets.HDF5DatasetFileHandler` dataset files staying locked after closing when a
  child process was started while they were open, which made reopening them fail with ``BlockingIOError``.


43.0.1 (2026-11-04)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Reduced ray-caster memory use and ray-transform bandwidth by sharing the fixed local ray pattern
  across sensor instances. The local ``ray_starts`` and ``ray_directions`` arrays became read-only
  broadcast views; patterns should be configured through ``pattern_cfg`` before initialization.

Fixed
^^^^^

* Fixed the first reset with PhysX physics taking many minutes on a machine without cached GPU kernels. Capturing the
  Newton actuator graphs forced Warp to load and compile every imported module; it now loads only the kernels it
  records.


43.0.0 (2026-11-03)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added shared joint-deviation, body angular-velocity, downward root-speed and terrain-clearance
  MDP terms, together with a curriculum callback that updates parameters after a step threshold.

Changed
^^^^^^^

* Replaced per-world recorder episode containers with batched field allocations and
  independent insertion indices, reusing storage across resets and growing without dropping samples.
* Added :meth:`~isaaclab.managers.RecorderManager.get_term` for direct access to captured batches.
* Preserve slices through recorder reset callbacks and normalize Python sequences to lists so tuple
  environment indices work for capture, reset and success updates.
* **Breaking:** Removed the implicit observation computation before RL post-step recorder callbacks.
  Physical capture no longer consumes extra observation noise. Custom terms needing observations
  of the completed transition must call ``env.observation_manager.compute_group(name, update_history=False)``
  explicitly; ``env.obs_buf`` still contains the preceding policy input. Use a noiseless group without
  history or delay for current measurements that do not consume policy noise draws.
* **Breaking:** Changed :meth:`~isaaclab.managers.RecorderManager.get_episode` to return an owned
  snapshot with tensor leaves. To update live recording, use ``add_to_episodes`` and
  ``set_success_to_episodes``; do not mutate the snapshot. Set ``buffer_initial_capacity``
  to control the initial allocation per field.
* **Breaking:** Removed ``EpisodeData.add()`` and ``pre_export()``. Collection now belongs to
  ``RecorderManager.add_to_episodes()``; assign nested tensors with leading sample dimensions
  to ``EpisodeData.data`` when constructing an episode directly. Playback and HDF5 loading remain supported.
* **Breaking:** Removed the unused ``RecorderTerm.close(file_path)`` hook. Dataset handlers own
  file finalization; applications must explicitly close any additional resources they own.

* Documented independent capture, retention and export choices, with task-selected schemas and
  consumer-owned processing. Core recorder storage remains independent of task and learning packages.

Fixed
^^^^^

* Kept retained recorder allocations writable after leaving PyTorch inference mode, including
  grown buffers and schema changes, so subsequent reset and export can finalize those episodes.


42.3.2 (2026-11-01)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`~isaaclab.envs.mdp.events.reset_joints_within_limits_range` clamping every joint with the soft
  limits of the listed joints, which moved unlisted joints off their defaults, failed for joint subsets and applied
  the wrong limits for out-of-order keys. Empty range dictionaries no longer raise an ``IndexError``.


42.3.1 (2026-10-31)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``fix_root_link=True`` raising ``NotImplementedError`` for an articulation rooted at the fixed joint that
  attaches it to the world when the joint's ``body0`` targets the asset prim, a fixed-base layout that UsdPhysics
  allows. It now enables that joint instead of raising. A fixed joint between two bodies, between a body and a static
  collider, or between two prims that are not rigid bodies still raises the error.
  ``fix_root_link=False`` is not supported for an articulation rooted at its fixed world joint; it now logs a warning
  and leaves the joint enabled. :func:`~isaaclab.sim.utils.find_global_fixed_joint_prim` returns that joint when
  called on it.
* Fixed :class:`~isaaclab.utils.noise.NoiseModelWithAdditiveBias` accumulating the bias across resets when
  ``bias_noise_cfg.operation`` is ``"add"`` (the default). Each reset now samples a fresh bias as documented, which
  matches the ``"abs"`` operation; configurations that use ``"abs"`` or ``"scale"`` are unchanged.


42.3.0 (2026-10-30)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Centralized Warp wrench composition with on-demand writer/reset kernels and one host owner for destination selection.

Deprecated
^^^^^^^^^^

* Deprecated the wrench entry points in ``isaaclab.utils.warp.kernels`` for removal in Isaac Lab 3.2. Existing imports and launch signatures remain supported with a ``DeprecationWarning``; use ``WrenchComposer`` or ``isaaclab.utils.warp.wrench`` instead. The new writer factory takes selected force/torque destinations rather than five buffers and ``is_global``.

Fixed
^^^^^

* Fixed ``configclass`` raising ``FrozenInstanceError`` when a field holds a frozen dataclass with no callable
  strings to wrap.


42.2.0 (2026-10-29)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed ``isaaclab teleop`` to call :func:`isaaclab_teleop.entrypoints.run_cli` in process, like
  ``isaaclab train``, instead of launching the scripts under ``scripts/``.
* Reused native Warp views/copy/fill for ordinary data movement. Shared memory utilities own selector normalization, component views, boolean-masked updates, and fused packing/splitting. Callers supply layouts and own simulator row-ID bookkeeping. Custom kernels and articulation ordering use cached concrete factories without enumerating unused variants. Warm the execution path before graph capture.
* Added tiled component concatenation through ``memory.concat(first, second, result)``. The operation owns scalar views and launch dimensions, preserves strided layouts, and supports native recorded launches without rebuilding views on each read.


42.1.0 (2026-10-28)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab.managers.ObservationTermCfg.history_newest_first` and
  :attr:`~isaaclab.managers.ObservationGroupCfg.history_newest_first` to place the current step first along the
  history dimension for policies whose deployment runtime builds observation history in that order.

Fixed
^^^^^

* Fixed ``--checkpoint latest`` in the skrl and rl_games benchmark play entrypoints loading the best-reward
  checkpoint instead of the newest one, matching the fix in the training and play entrypoints.
* Fixed :func:`~isaaclab.utils.math.sample_triangle` sampling a V-shaped distribution with the least density at the
  midpoint and the most at the bounds. It now samples the documented symmetric triangular distribution, with its mode
  at the midpoint of ``lower`` and ``upper``.
* Preserved tuple containers when serializing and restoring nested ``slice`` values in dictionary utilities.


42.0.0 (2026-10-27)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab.visualizers.add_key_callbacks` for script hotkeys through explicit visualizer
  windows, without constructing a teleop device or requiring Isaac Capture.
* Extended ``TensorProcessor`` and ``TensorProcessorCfg`` to support tensors, ``ProxyArray`` values,
  and nested lists, tuples, and dictionaries through the shared ``TensorProcessorData`` type.
  Added optional named input/output metadata and lifecycle hooks while preserving single-tensor
  observation processing. Added manager resolution of nested scene entities and manager terms
  in processor parameters.

Changed
^^^^^^^

* Changed the Newton dependency pin from ``71eeba16`` to the latest upstream ``main`` revision, ``42f7def1``.
* Preserved trusted Torch actuator checkpoint loading across Newton's new explicit USD import opt-in.
* Added shared Warp quaternion, rigid-body, interval, and Jacobian mathematics with predeclared rank specializations and numerical convention tests.
* Named shared math entry points by operation without ``_kernel`` suffixes; rank variants use ``quat_rotate_inv[rank]`` and ``heading[rank]``.
* Used Warp's ``map`` to predeclare elementwise math launches without allocating arrays, replacing the custom mapping factory.
* **Breaking:** :class:`~isaaclab.physics.PhysicsManager` takes its physics configuration at construction, and
  :class:`~isaaclab.sim.SimulationContext` builds the manager with ``instantiate(cfg.physics)``. Subclasses accept
  ``cfg`` in ``__init__`` and pass it to ``super().__init__(cfg)``; ``initialize()`` no longer sets ``_cfg``.

Deprecated
^^^^^^^^^^

* Deprecated the ``Se2/Se3KeyboardCfg``, ``Se2/Se3GamepadCfg`` and ``Se2/Se3SpaceMouseCfg``
  configuration records in Isaac Lab 3.2. Existing declarations continue to translate into
  Isaac Capture configs before device creation. Use the :mod:`isaaclab_teleop` pipeline builders
  for new configurations; see :ref:`isaac-teleop-keyboard` for migration.
* Deprecated ``ObservationTermCfg.modifiers`` in favor of ``ObservationTermCfg.tensor_processors``.
  Retained the legacy field with a targeted warning and forwarding during manager initialization.
  Setting both fields now raises ``ValueError`` to prevent silently overriding either pipeline.
* Deprecated ``isaaclab.utils.modifiers``, ``ModifierBase``, and ``ModifierCfg`` in favor of
  ``isaaclab.utils.tensor_processors``, ``TensorProcessor``, and ``TensorProcessorCfg``. Preserved
  legacy imports and serialized callable paths with an import-time deprecation warning.

Removed
^^^^^^^

* **Breaking:** Removed the ``Se2/Se3Keyboard``, ``Se2/Se3Gamepad`` and ``Se2/Se3SpaceMouse`` input
  implementations and their HID helpers. Existing configuration records remain available and
  translate to Isaac Capture configs before launch. Replace direct constructors with the
  :mod:`isaaclab_teleop` pipeline builders and :func:`~isaaclab_teleop.create_isaac_teleop_device`;
  see :ref:`isaac-teleop-keyboard` for migration and standalone session setup.

Fixed
^^^^^

* Fixed :func:`~isaaclab.utils.configure_logging` leaving the root-logger handlers it replaces open. It now
  closes them, as :func:`logging.basicConfig` does with ``force=True``, so a log file opened by an earlier
  call is released and can be deleted on Windows.
* Fixed conversion of legacy HDF5 datasets with an explicit version 0 attribute so the output was marked as XYZW
  and was not converted again when loaded.


41.1.0 (2026-10-25)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab.visualizers.BaseVisualizer.key_event_source` and
  :class:`~isaaclab.visualizers.KeyEventSource`, keyboard input from a focused visualizer window.
  :meth:`~isaaclab.visualizers.KeyEventSource.add_key_listener` returns a
  :class:`~isaaclab.visualizers.KeyboardSubscription` that receives each key press and release as a
  W3C ``KeyboardEvent.code`` string, and a focus loss when the window stops delivering keys.
  Visualizers without a local window that can report keys return ``None``, the default.
* Added :meth:`~isaaclab.visualizers.BaseVisualizer.set_camera_keys_enabled`, which turns a
  visualizer's keyboard camera movement off while a keyboard consumer uses those keys.

Changed
^^^^^^^

* Simplified keyboard sources to listener registration and event forwarding; native window hooks
  were initialized and closed by visualizers instead of changing with listener counts.
* Centralized the optional keyboard source and teardown in the base visualizer and removed
  redundant subscription state.

Fixed
^^^^^

* Fixed Kit marker environment ownership for scenes with custom clone namespaces.
* Fixed scene camera discovery and visualizer camera selection to use declared clone paths.


41.0.3 (2026-10-24)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Kept cleared sensor outputs valid after reset and refreshed them on the first update,
  without delaying the first measurement by the sensor update period. Derived-query
  sensors explicitly invalidate their cached poses, ray hits, or images.
* Kept sensor environment rows owned by the shared scheduler and rejected incomplete
  native bindings before indexed updates or resets.


41.0.2 (2026-10-23)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Triangulated USD polygon faces before Warp ray-caster mesh creation, preventing
  quad faces from producing artificial interior intersections or missing surfaces.
* Rejected mismatched ray-start and direction shapes before native ray queries.
* Fixed a startup regression of about 4 s on the first articulation spawn by importing the TorchScript
  actuator-network converter only when a checkpoint is converted.
* Fixed multi-mesh ray-cast target tracking when several meshes shared one rigid body
  by binding each mesh to its exact body in the shared scene-data provider.
* Rejected ray-caster mounts missing from some environments during initialization,
  before indexed resets or updates could address the wrong sensor rows.
* Initialized only missing Fabric frame matrices from USD, preserving live physics transforms when a new view was bound.


41.0.1 (2026-10-22)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed shared scene assets ignoring explicit physics cloning overrides while preserving implicit physics
  participation for shared terrain.


41.0.0 (2026-10-21)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed projects generated by ``isaaclab --new`` from an installed wheel to require a compatible Isaac Lab release
  (``isaaclab~=X.Y.Z``) instead of the exact installed version (``isaaclab==X.Y.Z``), so they keep resolving after a
  patch release. A local build label of the installed version is dropped.
* Separated shared view, camera, window, and visibility settings in ``VisualizerCfg`` from backend-only
  ``*BackendCfg`` options. Kept the old combined ``*VisualizerCfg`` declarations and
  ``SimulationCfg.default_visualizer_cfg`` as inputs deprecated in Isaac Lab 3.2, translated once before launch.
  Migrate to ``VisualizerCfg(..., backend=NewtonGLBackendCfg(...))`` or a task-owned
  ``MultiBackendVisualizerCfg``. Old Kit declarations retained their 720p default; new shared
  declarations used the common 1080p default. Explicit per-view settings retained precedence.
* Kept multiple view declarations independent: two views with ``--viz=newton_gl,newton_rtx`` opened
  four windows, preserving each view's camera and window settings. Direct simulation construction
  also accepted a list of backend configurations.
* **Breaking:** Restricted the teapot-fill demo and its Rizon wrapper to Newton GL and removed their Kit/RTX viewer setup.
  Omit ``--visualizer`` or use ``--visualizer newton_gl``; use the surface-reconstruction tutorial for RTX rendering.

Fixed
^^^^^

* Fixed one broken ``isaaclab.tasks`` entry point stopping ``isaaclab train``, ``play``, ``list_envs``, and the other
  task workflows. A package that fails to import is now reported with a warning that names its distribution and
  shows the error, and discovery continues with the other packages.
* Fixed ``isaaclab --new`` silently leaving a repository without commits when a git command fails, for example
  ``git commit`` without a configured git identity. The generator now warns and prints the commands left to run.
* Fixed cameras moving to their env-local pose after an environment reset when Kit runs without the Fabric Scene
  Delegate. Fabric frame views now run the Fabric Hierarchy update once after they seed their transforms.
* Used one shared visualizer configuration in the MPM examples, applying their declared camera
  focal length to every selected backend while preserving particle and RTX backend options.


40.0.1 (2026-10-20)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the multi-version documentation root redirect default to ``main``.

Fixed
^^^^^

* Fixed the tablecloth demo importing Newton and OpenUSD before the Kit runtime started.
* Fixed direct scene prototype placement so fixed-base robots aligned with their cloned environments.
* Fixed RTX camera declarations in the tablecloth and teapot demos, and improved tablecloth interior lighting.
* Fixed :class:`~isaaclab.sensors.MultiMeshRayCaster` and :class:`~isaaclab.sensors.MultiMeshRayCasterCamera` giving
  every environment the source environment's copy of a static environment-local target
  (``track_mesh_transforms=False``) on kitless backends, which author only the source on the USD stage. Static
  targets now resolve through the clone plan like tracked targets: each environment holds its own copy, and in a
  heterogeneous scene only the targets of its own prototype.
  A static target that names one environment's prim, such as ``/World/envs/env_0/Crate``, now belongs to that
  environment only, as a tracked target does; it used to be given to every environment.
* Fixed interactive startup prompts being hidden by the console loading screen by restoring the console and showing captured output before reading input.
* Fixed Kit startup for the teapot pouring example by deferring Newton and USD imports until after the application launches.
* Fixed ``isaaclab --docs_multi`` builds to pin historical 2.x links and clone commands to their release tags.


40.0.0 (2026-10-19)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Removed ``scan`` and ``Scan``; runtime selection was shared by ``validate_launch`` and ``launch_simulation``.
  Read selected physics, renderer, and visualizer configs inside the launch context. Pass the same
  ``SimulationCfg`` to launch and simulation construction instead of transferring viewer names through settings.
* Ran concrete ``SimulationCfg.visualizer_cfgs`` as declared when no CLI selection was supplied.
  Used ``--viz none`` or an empty configuration list to disable viewers.
* **Breaking:** :class:`~isaaclab.physics.PhysicsManager` runtime methods and state are per instance.
  :class:`~isaaclab.sim.SimulationContext` constructs the manager selected by ``cfg.physics.class_type`` and owns it
  as :attr:`~isaaclab.sim.SimulationContext.backend_manager`. Call runtime methods on the instance, for example
  ``sim.backend_manager.get_physics_sim_view()`` instead of ``PhysxManager.get_physics_sim_view()``; assets and
  sensors use ``self._backend_manager``. Comparing ``sim.physics_manager`` with a manager class (``is``, ``==``,
  ``__name__``) no longer works; use :func:`isinstance` or :attr:`~isaaclab.physics.PhysicsManager.backend_name`.
* **Breaking:** Backend factories select implementations with
  :attr:`~isaaclab.physics.PhysicsManager.backend_name` instead of the manager class name, and
  :attr:`~isaaclab.physics.PhysicsManager.views` is keyed by prim path per manager instead of
  ``(manager class, path)``.
* **Breaking:** ``InteractiveScene.physics_backend`` is the backend key (``"physx"``,
  ``"ovphysx"``, ``"newton"``) instead of the lowercased manager class name (for example ``"newtonmjwarpmanager"``).

Deprecated
^^^^^^^^^^

* Deprecated class-level access to :class:`~isaaclab.physics.PhysicsManager` runtime methods and state, such as
  ``PhysxManager.get_physics_sim_view()``. It forwards to the active simulation's manager with a
  :class:`DeprecationWarning`.
* Deprecated :attr:`~isaaclab.sim.SimulationContext.physics_manager` in favor of
  :attr:`~isaaclab.sim.SimulationContext.backend_manager`.
* Deprecated the ``physics_manager`` argument of :meth:`~isaaclab.physics.PhysicsManager.safe_callback_invoke` in
  favor of ``backend_manager``.
* Deprecated passing a manager class or lazy class reference to
  :func:`~isaaclab.benchmark.stepping.profile_physics_steps`; pass the manager instance.

Fixed
^^^^^

* Preserved shared renderer references and unchanged named tuples during launch.
* Applied distributed and runtime-selected devices to the ``SimulationCfg`` found in the config tree,
  including standalone configs and configs nested in dictionaries or lists, in ``launch_simulation``.
* Reused each recorded perspective producer across multiple recorders and enabled streaming views requested by video sources.


39.0.0 (2026-10-18)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* ``randomize_rigid_body_scale`` now rejects multi-environment rigid bodies because their per-environment
  USD scale edits do not reach replicated physics. Declare size variants with ``MultiAssetSpawnerCfg``.
* Resolved ``CameraCfg.isp_cfg`` and authored RTX exposure overrides during camera construction, before
  scene cloning or native import, including cameras with ``spawn=None``. Authored PPISP settings must be
  present before constructing the sensor. Renderers now consumed the prepared configuration and retained
  their normal runtime initialization; registry-owned renderers remained available across sensor resets.
* **Breaking:** Removed the redundant ``BaseRenderer.prepare_cameras`` phase. Custom renderers should perform per-camera
  runtime setup in ``create_render_data`` and access the authored stage through ``self._sim.stage``.

Removed
^^^^^^^

* **Breaking:** Removed the non-replicated clone path. The ``replicate_physics`` argument remains accepted by
  scene and clone configurations, ``cloner.replicate``, ``ReplicateSession``, and multi-asset spawners, but
  now warns and is ignored. Use ``CloneCfg.clone_combinations`` for heterogeneous environments; assets such
  as PhysX deformables can select a USD clone context when native physics replication is unsupported.
* Removed the unused ``clone_in_fabric`` scene and multi-asset spawner arguments. PhysX replication continues
  to use ``useFabricForReplication=False``.


38.0.0 (2026-10-17)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.actuators.BamActuatorCfg` and :class:`~isaaclab.actuators.BamMotorCfg` for
  identified voltage-domain servos with supply sag, command delay, and load-dependent gearbox friction.
  BAM required Newton-native actuators with the MJWarp solver.
* Added :attr:`~isaaclab.actuators.BamActuatorCfg.backlash_joint_template` for BAM servos whose
  position feedback included a passive gearbox-play hinge, while motor velocity and effort
  remained on the servo joint.
* Added a static MicroDuck Warehouse demo that loads from the configured Isaac Lab asset root with renderer, output, and camera presets.
  Enabled minimal-shading and instance-segmentation camera outputs in the existing viewer.
* Added a standalone ten-part NIST assembly demo that downloaded a pretrained TorchScript policy,
  selected fixed asset identities at startup, and randomized independent board resets without a trainer.
* Registered the Rizon–Sharpa coffee demonstration with ``isaaclab demo`` and packaged
  its runner under ``examples/demos/``. The licensed robot assets remain external.
* Added an experimental Rizon--Sharpa teapot example with a physical index-finger grasp and one-way MPM collider synchronization.
* Added ``isaaclab demo sonic`` and ``isaaclab example g1-terrain`` commands for pretrained G1
  traversals over platforms, ramps, gravel, and sand with Newton or PhysX.
* Added :func:`~isaaclab.app.validate_launch` to check whether a configuration's physics, renderer and
  visualizer combination can launch, without starting a runtime. :func:`~isaaclab.app.launch_simulation`
  runs it first.
* Added ``isaaclab example sharpa-rj45``
  for continuous scripted cable insertion and extraction with standard video recording.

Changed
^^^^^^^

* Resolved clone-context routes during preparation, before native resource initialization.
* Removed environment transform and destination-root authoring from ``InteractiveScene`` construction.
  Clone backends applied plan placement to their own representation; direct tasks retained an untransformed
  ``env_0`` container for regex spawning. Read planned world offsets from ``scene.env_origins`` before replication.
* Expanded deformable metadata from the authored source origin, including prototypes with no environment transform.
* Read the scene-data environment count from the clone plan instead of counting authored USD prototypes.
* Prepared late-registered rendering consumers before initialization, retaining the simulation's selected clone path.
* Exposed clone preparation and read-only backend lookup through public interfaces, keeping registry ownership in
  ``SimulationContext``.
* Expanded RTX perspective declarations into ordinary scene cameras during launch configuration. Scripts without a scene configuration must declare assets through ``ReplicateSession``, call ``instantiate(camera_cfg)``, and select the camera with ``SceneCameraCfg``. Set initial pose and resolution on the visualizer configuration instead of deprecated ``env_cfg.viewer``. Removed the Newton-model requirement for RTX visualization.
* Supported global cameras outside replicated environments, including partial scene resets and direct camera discovery. Added ``CameraCfg.render_settings`` for per-camera OVRTX product attributes.
* Preserved renderer stage preparation across physics resets while rebuilding physics-dependent resources and material writers.
* Preserved the perspective field of view when expanding visualizer declarations into scene cameras.
* Moved global-camera reset handling into the camera lifecycle. Reset IDs and masks remained selective for replicated cameras and refreshed global cameras as a whole. Invalidated camera images after intrinsic updates.
* Passed the owning simulation explicitly to renderer constructors instead of discovering it through the simulation singleton.
* Updated the ``tablecloth`` example with the Cloth Pull Challenge cantina from the configured
  Isaac Lab asset root, a closer camera, three default pull speeds, and Kit RTX
  launch instructions while preserving the existing manipulation and physics.
* Changed ``isaaclab list_envs --show_presets`` to list the preset combinations each task can launch headless,
  one per line with the default marked, instead of the preset names it declares.
* **Breaking:** Required clone contexts to derive from :class:`~isaaclab.cloner.ReplicateContext`.
  Replaced optional method discovery with explicit preparation before construction and dispatch.
  Custom contexts must inherit the base class and implement ``replicate``; contexts changing routes
  may override the static ``prepare`` method. Context implementations access their simulation through
  ``self._sim``, including ``self._sim.stage`` for the USD stage.

Deprecated
^^^^^^^^^^

* Deprecated the ``"controller"`` component of :func:`~isaaclab.actuators.newton.read_group_parameter` and
  :func:`~isaaclab.actuators.newton.write_group_parameter` in favor of ``"drive"``, following the Newton 1.6
  drive API. The old name still resolves to the drive and emits a ``DeprecationWarning``; it is scheduled for
  removal in 3.2.

Removed
^^^^^^^

* Removed the unused ``CameraImageBase.default_data_type`` class attribute. Custom camera image terms
  declare their default in the ``data_type`` argument of ``__call__`` instead.

Fixed
^^^^^

* Fixed Newton-native actuator authoring leaving a replacement ``NewtonActuator`` prim inactive when it reused
  the path of an actuator prim deactivated during the same call, which left the joint without an actuator.
* Fixed ``image_normals`` raising ``KeyError: 'data_type'`` when constructed through the observation manager.
* Fixed height-field terrains dropping a pixel or a vertical step when a length is a multiple of its scale but does
  not divide exactly in floating point, such as a 9.7 m size, a 0.3 m border or step width, or a 0.145 m step
  height. This also fixed the shape-mismatch ``ValueError`` raised for a 10 m terrain with a 0.1 m horizontal scale
  and a 0.4 m border. Terrains generated from such values changed; clear the terrain cache to regenerate them.
* **Breaking:** Fixed the ``"physx"`` convention to mean the OVPhysX order on every backend: breadth-first from
  the root PhysX elects, visiting child links by joint type, then joint prim path. ``"physx"`` on Newton changes for
  the joints of Digit and for the bodies of Go2, G1, Galbot and the Franka mimic asset, and now resolves when
  ``articulation_root_prim_path`` is a pattern. It roots at the ``ArticulationRootAPI`` body before any world joint,
  and raises instead of guessing when a floating articulation rooted on a container prim has a tied graph center, as
  Humanoid-AMP does, nested bodies or loop-closing joints.
* Fixed the Haply teleoperation example instantiating its robot before the simulation stage was created.
* Removed the obsolete Cubric requirement warning from Kit video recording with Newton physics,
  which uses the native Fabric transform hierarchy.
* Fixed missing live LEAPP inputs for camera pose and intrinsics, joint wrenches, cable state, and articulation dynamics.
* Corrected the actuator control documentation to identify OVPhysX dynamic joint friction as a force/torque effort.
* Raised the PyJWT minimum to 2.15.1 for the Isaac Sim extra and the virtualenv minimum to 21.7.13
  for the RLInf extra to select upstream security fixes in source and wheel installations.
* Updated the SONIC demo to honor ``--viz`` and default to offscreen Kit/RTX recording with Newton.
  Explicit visualizer selections and PhysX record only when ``--video`` is passed.
* Restored anisotropic water surface reconstruction and mesh smoothing in the teapot example
  to avoid a granular appearance in the reconstructed stream and bowl.
* Improved water flow with P1d strain, quadratic velocity interpolation, and PIC transfer in the robot
  teapot example, increased particle contact coverage, and used a fixed 42-degree target for the rising pour.
* Blended pickup into the gentle 25 cm rising pour, aligned grasp feedback with the initial lift,
  and returned the teapot upright before the demonstration ends.
* Restored the robot teapot example's receiving bowl to its original SimReady asset scale.
* Loaded the shared kitchen visuals in Newton GL as well as Kit and Newton RTX.
* Downloaded and verified the pinned Rizon/Sharpa robot bundle automatically on first use.
* Fixed the ``newton-dominoes`` example failing to initialize before simulation startup.
* Fixed the G1 terrain example to honor ``--viz``, use a backend-appropriate default visualizer,
  and support kitless Newton launches.


37.2.0 (2026-10-14)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the GPU-controlled ``tablecloth`` five-speed comparison with H2 Plus / SHARPA hands to the Isaac Lab example catalog and standalone launch smoke coverage.
* Added the packaged ``mpm-g1-coupling`` example for comparing one-way and two-way G1--MPM interaction.

Changed
^^^^^^^

* Updated Isaac Lab to use Isaac Sim 6.2, including the pip wheel, standalone importer,
  container image, and China storage profile.
* Raised the ``aiohttp`` and ``urllib3`` dependency floors to versions that address
  GHSA-cq5v-8q36-5273 and GHSA-vxq7-64xx-v4gw.
* Raised the ``GitPython`` security floor to 3.1.60 and refreshed the locked ``fsspec``
  and ``hydra-core`` releases used by the default environment.

Fixed
^^^^^

* Fixed multi-minute stalls on Windows in the first CUDA graph capture after the renderer's first frame,
  seen with Newton physics under OVRTX and under Kit. :class:`~isaaclab.sim.SimulationContext` now reserves
  CUDA graph memory when it is created, before the CUDA driver's address placement can be blocked.
* Fixed lazy MJCF and URDF conversion returning an older USD after the importer wrote a changed asset to a numbered
  folder. The cache now records the generated file and reuses only the most recent matching conversion. Old
  hash-only cache records cause one conversion because they do not identify the generated file.
* Fixed aggregate wheel uploads to PyPI by keeping the PyTorch dependencies index-resolvable while preserving
  CUDA PyTorch selection for direct ``uvx`` use, generated projects, and standalone installations.


37.1.0 (2026-10-13)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Exposed ``isaaclab.cli.load_external_tasks()`` for launchers to discover installed downstream task registrations.

Fixed
^^^^^

* Fixed Ctrl+C being lost when Kit dispatched a Python event callback during a visualizer update.
* Fixed manual joint-velocity termination to detect non-finite values.
* Fixed manual demonstration success evaluation by keeping inert termination terms
  registered for dependent rewards, while preserving curricula needed by reset events.
* Fixed explicit rendering deadlocking while a visualizer had paused training.
* Documented preservation of compliant-contact stiffness during material randomization on PhysX and OVPhysX.


37.0.0 (2026-10-12)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added ``ImageViewCfg`` support to ``VideoRecorderCfg.source`` to share a view with visualizer windows.
  Pass the shared declaration as ``VideoRecorderCfg(source=view)``.
  Recording reused the composed device frame and host readback, replacing duplicate CPU colorization.
  Existing ``sensor:<name>`` and ``viz:<type>[:streaming_view]`` source strings remained supported.
* Selected display and recording producers together during launch. Headless recording retained the
  configured perspective producer, including when multiple viewers used the same backend.
* **Breaking:** Invalid recording sources and channel selections raised errors during recorder
  construction instead of silently disabling recording. Configure a declared sensor or a capture-capable
  visualizer with the requested outputs. Empty warmup frames continued to be skipped.
* Detected physics configuration subclasses by type during launch, preserving runtime compatibility
  checks independently of the configuration class name.
* Preserved automatic recording frame rates for non-Gym environments and used shared image composition
  for renderer gallery captures after removing the CPU colorizer.
* Bound recorder capture functions after the initial simulation reset, removing deferred source discovery
  from frame capture while preserving recordings that followed the window's camera selection.
* **Breaking:** Propagated original import errors from ``string_to_callable`` and visualizer loading. Code handling
  missing modules should catch ``ModuleNotFoundError`` instead of the former ``ValueError`` wrapper.
* Added shared ``ImageViewCfg`` selections for scene cameras and perspective renders.
  Windows reused one composed device image and retained native sensor dimensions.
  Configurations used ``NewtonGLVisualizerCfg(view=view, window=WindowCfg(...))`` or the RTX equivalent;
  legacy camera configurations remained supported. The existing simulation resource registry owned views.
  Rejected mismatched channel batches, resolutions, and devices before GPU composition.
* Bound camera references during simulation initialization and removed unused environment camera helpers.
  Kept image composition and channel selection in the shared image utilities.

Fixed
^^^^^

* Fixed LEAPP export of EMA joint position actions by preserving the previous target as feedback state.


36.0.0 (2026-10-10)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``ArticulationData.body_joint_wrench`` in public body order,
  using the child-side joint frame and joint anchor for force and torque.
  Newton reporting can be requested before startup with ``ArticulationCfg.enable_joint_wrench``.
* Added compiled device-image layouts with reusable RGBA output and
  ``BaseVisualizer.render_tiled_rgba()``. Kept ``render_tiled_rgb_array()`` as the explicit CPU
  readback boundary for recording and web clients.
* Added LEAPP input semantics for deformable nodal and root state.
* Added renderer-owned perspective camera requests and per-product render settings to
  ``CameraRenderSpec``. Added ``BaseRenderer.resize_render_product()`` for resizable views
  with independent output buffers; scene camera sensors retained their configured resolution.
* Added ``Camera.get_world_poses`` to query current camera poses without capturing images or changing
  cached measurement poses.
* Added ``required=False`` to ``sensor_key_for_gt_type`` for non-raising output compatibility checks.
* Added Stubbed initial content to the project generator, with task-specific implementation placeholders for direct, manager-based, and AMP workflows.
* Added ``mesh_collision_props`` to rigid-object spawners, so the deprecated
  ``CollisionBaseCfg.mesh_collision_property`` can be replaced with mesh-collision fragments.
  The slot tunes existing colliders and rejects deformable bodies.

Changed
^^^^^^^

* Changed the RSL-RL, RL-Games, and Stable-Baselines3 benchmark workflows to set up their agent configuration with
  the same shared overrides as the training and play workflows, including the device the simulation runs on.
* Changed the default rough-terrain configuration to use mesh collision, preserving vertical stair faces.
  Newton heightfield collision can be enabled by setting ``convert_to_heightfield=True`` for every sub-terrain.
* **Breaking:** Required visualizer streaming cameras to be declared in the scene before cloning.
  Moved camera pose, renderer, and lifetime ownership out of visualizers. Replaced
  ``streaming_cam_target_prim_path``, ``streaming_cam_eye``, and ``streaming_cam_renderer_cfg``
  with a scene ``CameraCfg`` and ``streaming_sensor_prim_path`` selection. Removed the corresponding
  deprecated ``tiled_cam_*`` aliases and generated-camera helpers in
  ``isaaclab.envs.utils.camera_view``. Declared streaming channels must exist on the selected camera.
* Shared device-image composition across visualizers and restricted host transfers to consumers
  requesting the composed RGB image. Cached environment indices and depth colors directly in the visualizer
  and composed explicit device arrays with ``isaaclab.utils.images.compose_image``.
  Specialized RGB, depth, normals, and segmentation kernels at compilation instead of branching on the
  display channel inside each kernel launch.
* Added ``PerspectiveCameraCfg`` and ``SceneCameraCfg`` for selecting visualizer display sources.
* **Breaking:** Shared ``VisualizerCfg.cameras`` across visualizers, retaining ``SceneCameraCfg`` as a reference
  to an existing sensor. Resolved camera references before visualizer initialization;
  custom visualizers must accept the ``cameras`` and ``stage`` keyword arguments and pass them
  to ``super().initialize()``. Passed borrowed camera objects rather than cloning plans.
* Resolved the final visible environment selection in ``BaseVisualizer.initialize()`` so
  ``get_visualized_env_ids()`` returned the same selection used by viewers, markers, and camera tiles.
* **Breaking:** Removed the deprecated ``tiled_cam_view``, ``tiled_cam_num``, ``tiled_cam_env_indices``, and
  ``tiled_cam_prim_path`` aliases. Use ``streaming_view``, ``streaming_envs`` (count or list), and
  ``streaming_sensor_prim_path`` or ``cameras=[SceneCameraCfg(...)]`` instead.
* **Breaking:** Added a float64 ``_elapsed_since_update`` buffer to the timing state of
  :class:`~isaaclab.sensors.SensorBase` and passed it to the ``update_timestamp_kernel``,
  ``update_outdated_envs_kernel`` and ``reset_envs_kernel`` kernels in place of the float32 timestamps
  they used to subtract. The timing buffers are now allocated by ``SensorBase._create_timing_buffers()``.
  Sensors that allocate or resize these private buffers themselves, for example after changing
  ``_num_envs``, must call ``_create_timing_buffers()`` instead.
* Changed :class:`~isaaclab.sim.spawners.DeformableObjectSpawnerCfg` so that setting the deprecated
  ``deformable_props`` field together with ``volume_deformable_props`` or
  ``surface_deformable_props`` no longer raises a ``ValueError``: the legacy field takes precedence
  and the slot is ignored with a warning. This keeps configs that override ``deformable_props`` on
  a preset with a filled slot working. Move the legacy settings into the slot as deformable-body
  fragments and unset ``deformable_props``. Setting both slots still raises a ``ValueError``.
* **Breaking:** Changed ``VisualizerCfg.background_color`` to default to ``None``, preserving the scene HDR in
  Kit and Newton RTX or the procedural sky in Newton GL. Set ``background_color=(0.3, 0.55, 0.82)``
  to retain the previous solid sky-blue background.
* **Breaking:** Changed custom visualizer initialization to ``initialize(sim, *, cameras)``.
  Call ``super().initialize(sim, cameras=cameras)`` to retain the simulation owner as ``self._sim`` and bind scene inputs.
  Resolve backend resources inside the visualizer; keep ``reset(soft=False)`` backend-independent.
* **Breaking:** Moved native window dimensions into shared ``WindowCfg(size=(width, height))``
  on ``VisualizerCfg.window``. Replaced Newton's simulation-frame ``update_frequency`` with
  ``WindowCfg.fps`` (30 by default); headless on-demand capture retained its independent cadence.
  Renamed the GPU array API to ``render_tiled_rgba_array()`` for consistency with ``render_tiled_rgb_array()``.
* Merged window defaults per field without sharing mutable state between visualizers or the task template.
* Updated ``usd-exchange`` to 3.0.1 and ``usd-optimize`` to 1.3.1, which must move together. On Windows,
  ``usd-exchange`` now ships versioned MaterialX DLLs that no longer share names with those of ``ovrtx``.

Deprecated
^^^^^^^^^^

* Deprecated :class:`~isaaclab.sim.schemas.DeformableBodyPropertiesBaseCfg` in favor of the
  deformable-body schema fragments. It now raises a ``DeprecationWarning`` on instantiation and
  will be removed in 3.2. The class carries no fields: pass
  :class:`~isaaclab.sim.schemas.DeformableBodyFragment` subclasses such as
  :class:`~isaaclab.sim.schemas.OmniPhysicsDeformableBodyCfg` in the spawner's
  ``volume_deformable_props`` or ``surface_deformable_props`` slot, and subclass
  :class:`~isaaclab.sim.schemas.DeformableBodyFragment` for a custom deformable-body cfg.
* Deprecated the ``deformable_props`` field of :class:`~isaaclab.sim.spawners.DeformableObjectSpawnerCfg`
  in favor of ``volume_deformable_props`` and ``surface_deformable_props``; it will be removed in
  3.2. The legacy field authors a surface deformable when ``physics_material`` is a
  :class:`~isaaclab.sim.spawners.materials.SurfaceDeformableBodyMaterialBaseCfg` and a volume
  deformable otherwise, so move its fragments to the matching slot. The field raises no warning of
  its own; the legacy cfgs it takes and the writers it calls do.
* Deprecated :func:`~isaaclab.sim.schemas.define_deformable_body_properties` and
  :func:`~isaaclab.sim.schemas.modify_deformable_body_properties` in favor of
  :func:`~isaaclab.sim.schemas.apply_volume_deformable_properties` and
  :func:`~isaaclab.sim.schemas.apply_surface_deformable_properties`, which take a prim-path
  expression and a list of fragments. Pick the writer that matches the deformable type and pass
  ``create_if_missing=True`` to replace ``define_deformable_body_properties``. Each legacy writer
  now raises a ``DeprecationWarning`` when called and will be removed in 3.2.
  :func:`~isaaclab.sim.schemas.define_deformable_curve_properties` is not deprecated.

Removed
^^^^^^^

* Removed Git LFS from the base, cuRobo, and kit-less container images, because scanners flag the Go modules
  embedded in its upstream binary. ``git`` is still installed; install Git LFS in a derived image to
  work with Git LFS repositories inside a container.
* **Breaking:** Removed the unused ``RayCasterCfg.spawn``, ``SensorFrameCfg``, and
  ``spawn_sensor_frame`` APIs. Ray casters track existing bodies or frames; author
  a separate USD Xform explicitly when an attachment frame is needed.
* Removed the unused ``torchaudio`` dependency. Isaac Sim installations still provide it.

Fixed
^^^^^

* Fixed runs on hosts without CUDA, such as macOS, failing inside PyTorch when the resolved device was a CUDA
  device. :func:`~isaaclab.app.launch_simulation` now raises a clear error that asks for ``--device cpu``.
* Expand deformable geometry through every imported ancestor source when world compositions select different nested assets.
* Fixed the Pink IK action
  (:class:`~isaaclab.envs.mdp.actions.pink_task_space_actions.PinkInverseKinematicsAction`) applying zero
  joint-effort targets instead of the gravity compensation forces on fixed-base articulations when
  ``enable_gravity_compensation`` is enabled.
* Fixed terminal environment listings to show supported RL libraries.
* Fixed aggregate wheel installations selecting CPU-only PyTorch on Windows by preserving the
  locked CUDA wheel URLs in package metadata for each supported platform.
* Fixed :class:`~isaaclab.envs.mdp.events.randomize_fixed_tendon_parameters` drifting tendon values across resets.
  It now randomizes from the values read when the term is created and ignores values written afterwards by other code.
* Fixed visualization marker updates to use the simulation's configured device for all inputs,
  including host arrays and partial updates with Python prototype-index lists.
* Preserved TorchScript actuator checkpoint support with the updated Newton runtime by exporting
  dynamic-batch checkpoints during USD authoring. Existing ``ActuatorNetMLPCfg`` and
  ``ActuatorNetLSTMCfg`` configurations require no changes.
* Fixed native actuator parameter access on PhysX and OVPhysX with Newton's cached DOF mappings.
* Removed obsolete actuator-state rebinding; hard resets already recreated the actuator collection.
* Fixed RGB view selection and rendering to accept RGBA camera outputs.
* Invalidated camera images after explicit pose writes so lazy reads refreshed pixels even without
  advancing simulation time.
* Fixed :class:`~isaaclab.sensors.SensorBase` refreshing sensors later than their ``update_period`` once the
  sensor clock had run for some seconds. Whether a sensor is due was decided by subtracting two float32
  timestamps that grow with the episode, and their rounding error exceeded the ``1e-6`` tolerance, so sensors
  with ``update_period`` set to a multiple of the physics time step skipped refreshes (for example, the height
  scanner of the locomotion tasks from 16 s into an episode, and sensors with long update periods at small
  time steps within the first second). The time since the last refresh is now accumulated in float64.
* Fixed per-joint clipping for binary joint actions when one binary input controls multiple joints.
* Preserved ``Box``, ``Discrete``, and ``MultiDiscrete`` dtypes and ``Discrete``/``MultiDiscrete`` start offsets when serializing Gymnasium spaces.
* Allowed :class:`LinearInterpolation` to evaluate non-contiguous query tensors while preserving their original shape.
* Fixed constant and default color handling in ``create_pointcloud_from_rgbd`` so tuple/list colors and the black fallback construct valid tensors on the point-cloud device, including inferred CUDA/Warp depth devices.
* Fixed generated registration tests to expect the custom environment entry point for manager-based AMP tasks.
* Fixed project generation to reject unsupported manager-based multi-agent workflows before writing task files.
* Fixed debug visualization markers missing from headless video recordings.
* Fixed :class:`~isaaclab.sim.RigidBodyMaterialBaseCfg` not being importable from
  :mod:`isaaclab.sim`, although the deprecation warning of
  :class:`~isaaclab.sim.RigidBodyMaterialCfg` names it as a replacement.
* Pinned PyTorch 2.11 and torchvision 0.26 with CUDA 13.0 on all platforms, matching Isaac Sim 6.1, so multi-GPU
  training with an RTX renderer no longer fails NCCL initialization on Blackwell GPUs.


35.2.0 (2026-10-06)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added LEAPP input semantics and deployment wiring for individual camera output buffers.
* Added traceable Torch preprocessing for RGB observations during LEAPP export.
* Added optional file paths to ``isaaclab --format`` for focused formatting and lint checks.

Changed
^^^^^^^

* Changed :func:`~isaaclab.app.launch_simulation` to warn when it runs on the CPU because ``--device`` was not
  given on macOS.
* Reduced task-space body-offset Jacobian overhead by using batched cross products instead of skew matrices.
* **Breaking:** ``isaaclab --format`` now runs pre-commit once and returns a nonzero exit status when hooks fail or modify files.
  Callers that relied on automatic retries must inspect and accept the edits, then explicitly rerun the command.
* Changed the Newton dependency from the ``release-1.6`` Git branch to the ``1.6.1`` PyPI release.

Fixed
^^^^^

* Fixed :func:`~isaaclab.app.launch_simulation` failing while resolving the default simulation device.
* Fixed LEAPP export of camera frame stacks and observation history with configured storage layouts, including first-frame backfill.


35.1.0 (2026-10-05)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``FileCfg.visual_material_path=None`` to apply material inputs to connected surface shaders
  without replacing textures or bindings. Fields set to ``None`` were left unchanged.
* Added OmniPBR metallic and texture-influence settings to ``PbrMdlCfg`` and shared a private input
  writer between material creation and prototype overrides.


35.0.0 (2026-10-03)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``configure_console_logging``, ``ensure_console_handlers``, and ``resolve_python_logging_level`` to
  ``isaaclab.app.logging_utils`` so command-line entry points and kitless launches print Isaac Lab INFO
  records and warnings the same way as Kit launches.
* Added active solver and coupling metadata to benchmark schema 1.5 and the run configuration builder.

Changed
^^^^^^^

* Changed warnings from the multi-GPU launcher, ``deploy`` command, editor setup, and benchmark entry points
  to use :mod:`logging` instead of ``print``, so they follow ``--verbose`` / ``--info`` and log handlers.
* Changed ``[INFO]`` and ``[ERROR]`` messages printed by environments, the command-line interface, and
  benchmark entry points to ``logger.info`` and ``logger.error``. They still print as ``[INFO]: <message>``
  by default.
* Changed the deprecation notice for legacy ``<workflow>-multigpu`` benchmark workflow names to a ``FutureWarning``.
* Changed the deprecated ``max_height_noise`` warning of
  :class:`~isaaclab.terrains.trimesh.mesh_terrains_cfg.MeshRepeatedObjectsTerrainCfg` to a ``FutureWarning``.
* Installation CI uses isolated uv environments shared by import and runtime probes, with
  GPU training enabled explicitly. Source builds and containers retain local Kit runtime setup.

Removed
^^^^^^^

* **Breaking:** Removed :func:`~isaaclab.utils.assets.retrieve_git_asset_path`,
  ``isaaclab.utils.assets.NEWTON_ASSET_REPO_URL``, and ``isaaclab.utils.assets.GIT_ASSET_CACHE_DIR``. Pass
  ``f"{NEWTON_ASSET_DIR}/<path>"`` to :func:`~isaaclab.utils.assets.retrieve_file_path` or to a spawner's
  ``usd_path`` instead: :data:`~isaaclab.utils.assets.NEWTON_ASSET_DIR` now points at the Newton asset
  repository over HTTPS, which downloads only the files an asset references instead of cloning the repository.
* Removed Unique Set Size (USS) collection from :class:`~isaaclab.benchmark.recorders.MemoryInfoRecorder`.
  ``psutil.Process.memory_full_info()`` walks the process page tables on every call, and the recorder ran it
  once per second from the :class:`~isaaclab.benchmark.BenchmarkMonitor` thread while the benchmark was being
  timed, perturbing the workload being measured. The ``System Memory USS``, ``System Memory USS std``,
  ``System Memory USS peak`` and ``System Memory USS n`` measurements are no longer emitted. Resident Set Size
  and Virtual Memory Size are unchanged and are read from cheap kernel counters.
* **Breaking:** Removed the shell and batch launchers, the install CLI, and environment-creation
  commands and their unused retry support. Use ``uv sync`` to install a checkout,
  ``uv run --extra <name> isaaclab ...`` to select integrations, and ``uv pip install``
  for released wheels. uv now owns Python and
  dependency selection; conda and downloaded Isaac Sim installation guides are removed.

Fixed
^^^^^

* Fixed benchmark metadata capture for composite Newton physics configurations such as
  ``newton_mjwarp_vbd_proxy``.
* Fixed standalone Isaac Sim launches loading the bundled Warp instead of the active environment's
  version by redirecting the ``omni.warp.core`` package alongside the pip prebundles.
* Preserved Kit's shared CUDA 12 libraries while redirecting CUDA 13, cuDNN, and NCCL dependencies
  to the active environment, preventing standalone RTX and Torch startup failures.
* Rejected legacy whole-namespace NVIDIA links with recovery guidance to prevent stale libraries
  and missing Kit CUDA 12 libraries during CUDA 13 upgrades.
* Fixed manager term configuration type annotations to accept class-based terms derived from
  :class:`~isaaclab.managers.ManagerTermBase`.
* Stopped simulations and released their resources before shutting down the enclosing runtime,
  preserving failure exit codes and contexts owned by an outer launch scope.
* Fixed ``NoiseModelWithAdditiveBias`` broadcasting environment bias along the wrong axis for multidimensional
  observations, allowing scalar and per-component bias to preserve arbitrary observation shapes.
* Fixed the simulator CLI command to propagate simulator process failures.
* Updated CLI help and Isaac Sim discovery errors for the uv installation workflow.
* Added source-checkout guidance for development commands invoked from a wheel installation.
* Included teleoperation scripts and short Python command aliases in aggregate wheels.


34.0.0 (2026-10-02)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab.envs.utils.video_recorder_cfg.parse_video_source`, which validates and splits a
  :attr:`~isaaclab.envs.utils.video_recorder_cfg.VideoRecorderCfg.source`.
* Added an ``offset`` to ``DifferentialInverseKinematicsActionCfg`` so normalized policies can use
  an affine task-space action transform. The default is zero and preserves existing configurations.

Changed
^^^^^^^

* **Breaking:** Without ``--visualizer``, :func:`~isaaclab.app.launch_simulation` runs no visualizer, even if
  :attr:`~isaaclab.sim.SimulationCfg.visualizer_cfgs` lists some. ``--visualizer`` selects which visualizers
  run and the configured ones only supply the settings of the selected types: each selected type uses the
  configured visualizer of that type, or else its default config. Configured visualizers no longer start Kit,
  OVRTX, or cameras unless selected. To keep running a visualizer your config lists, pass
  ``--visualizer <type>`` (or ``launch_simulation(cfg, {"visualizer": "<type>"})``). A
  :class:`~isaaclab.sim.SimulationContext` built without a launch still runs the configured visualizers as given.
* **Breaking:** Tasks, ``run_cartpole_rl_env.py``, ``lift_franka_soft.py`` and ``check_keyboard.py`` no longer
  open a visualizer by default. Pass ``--visualizer`` (for example ``--visualizer kit`` or
  ``--visualizer newton_gl``) to open one. Demos, examples and visualizer tutorials keep their default visualizer
  through ``parser.set_defaults(visualizer=[...])``; ``--visualizer`` replaces it.
* **Breaking:** ``--visualizer`` accepts only lower-case type names; ``--visualizer Kit`` is rejected with the list
  of valid names.
* **Breaking:** :attr:`~isaaclab.envs.utils.video_recorder_cfg.VideoRecorderCfg.source` takes ``viz``,
  ``viz:<type>``, ``viz:<type>:streaming_view`` or ``sensor:<name>[:<channel>]`` and defaults to ``"viz"``.
  :func:`~isaaclab.app.launch_simulation` resolves the recorder sources once: ``viz`` records from the first
  capture-capable visualizer ``--visualizer`` selects, else from ``newton_gl``, and a ``viz:<type>`` that
  ``--visualizer`` does not select is added to :attr:`~isaaclab.sim.SimulationCfg.visualizer_cfgs` headless,
  from the configured visualizer of that type or its default config, only for the recording. The source is
  rewritten to the concrete ``viz:<type>``. Recording from ``viz:rerun`` or ``viz:viser`` raises a
  :class:`ValueError`, as streaming visualizers have no frame capture. ``visualizer`` is accepted as the
  long form of the ``viz`` prefix; the ``newton`` type is a deprecated alias of ``newton_gl``.
* Accepted bare visualizer types in :attr:`~isaaclab.envs.utils.video_recorder_cfg.VideoRecorderCfg.source`
  as shorthand for ``viz:<type>``, with the same recording capability checks.
* The benchmark play entry points take ``--video [SOURCE]`` and ``--video_interval`` like the training entry
  points.
* :meth:`~isaaclab.sim.SimulationContext.can_render_rgb_array` counts headless visualizers, so a Newton model
  imports its visual shapes when only a headless visualizer, e.g. one a video records from, draws it.
* **Breaking:** Isaac Sim / Kit runs windowed only when ``--visualizer`` selects ``kit``, and never with
  ``HEADLESS=1`` or livestreaming; a Kit visualizer only a video records from runs headless.
* The ``h1-locomotion`` demo and the ``visual-color-randomization`` and ``multi-mesh-ray-caster`` examples default
  to the Kit visualizer with ``--physics isaacsim_physx``, as the Newton GL visualizer cannot build its model from
  their PhysX scenes, and keep ``newton_gl`` on Newton physics.
* **Breaking:** Changed ``load_torchscript_model`` to raise ``RuntimeError`` when TorchScript loading fails instead
  of returning ``None``. Callers that previously checked for a ``None`` return should catch ``RuntimeError`` at
  the load call instead.

Removed
^^^^^^^

* **Breaking:** Removed the ``headless`` launcher argument of :func:`~isaaclab.app.launch_simulation`, which the
  video helpers set internally; the ``--visualizer`` selection, ``HEADLESS=1`` and livestreaming decide whether
  Kit opens a window.
* **Breaking:** Removed the ``visualizer_intent`` launcher argument of :func:`~isaaclab.app.launch_simulation`
  and the ``kit_visualizer`` launcher argument it wrote. Pass ``visualizer="kit"`` to request the Kit
  visualizer.

Fixed
^^^^^

* Fixed Newton-native actuators driving only the first asset of a multi-asset scene. ``NewtonActuator`` prims
  were authored on the first prim matching the articulation path, so every other spawned asset
  imported into the Newton model without actuators and its joints received no torque. They are now authored on
  every matching articulation.
* Avoided loading MoviePy's unrelated editing dependencies when importing the video recorder.
* Fixed CLI runs on Linux aarch64 from a virtual environment exiting at ``isaacsim`` import with
  the ``LD_PRELOAD`` banner. The CLI now preloads the system ``libgomp.so.1`` by its full path,
  which is the form Isaac Sim's check accepts.
* Fixed ``CircularBuffer.buffer`` raising an implementation-level PyTorch error when accessed before the first
  ``append()`` by reporting a clear ``RuntimeError`` instead.
* Fixed ``configure_seed`` so ``torch_deterministic=False`` actively disables PyTorch deterministic algorithms enabled by an earlier call.


33.0.0 (2026-10-01)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab.visualizers.visualizer_cfg.parse_visualizer_csv` and
  :func:`~isaaclab.visualizers.visualizer_cfg.resolve_visualizer_cfgs`, which parse a ``--visualizer`` selection
  and apply it to a list of visualizer configs, and
  :data:`~isaaclab.visualizers.visualizer_cfg.VISUALIZER_TYPES`, which maps each visualizer type to its default
  config class.
* Added a cross-platform CLI command for building multi-version documentation with uv using ``isaaclab --docs_multi``.
* Added :func:`~isaaclab.utils.math.sample_uniform_from_ranges` to sample named components with
  shared, bounded caching of device bounds. Core and Lift event terms now use this sampler instead
  of maintaining separate tensor-cache helpers.

Changed
^^^^^^^

* :func:`~isaaclab.app.launch_simulation` decides the run's visualizers and device once and writes them to the
  :class:`~isaaclab.sim.SimulationCfg` of the launched config: ``visualizer_cfgs`` holds exactly the visualizers
  that run (``--visualizer`` and ``--max_visible_envs`` applied) and ``device`` holds the resolved device
  (``--device``, the per-rank GPU when distributed, the runtime's refinement, with ``cuda`` pinned to an index).
  A launch without ``--device`` starts the runtime on the config's device.
* :class:`~isaaclab.sim.SimulationContext` creates the visualizers of
  :attr:`~isaaclab.sim.SimulationCfg.visualizer_cfgs` as given, and
  :meth:`~isaaclab.sim.SimulationContext.has_active_visualizers` counts configured non-headless visualizers.
* :class:`~isaaclab.sim.SimulationContext` normalizes :attr:`~isaaclab.sim.SimulationCfg.visualizer_cfgs` to a
  list, so a single config becomes a one-element list and None becomes ``[]``.
* **Breaking:** Height-field sub-terrains now retain non-None ``horizontal_scale``, ``vertical_scale``,
  and ``slope_threshold`` values instead of being overwritten by ``TerrainGeneratorCfg``.
  Set child fields to None to inherit the corresponding generator value. Child scale defaults
  remained 0.1 m horizontally and 0.005 m vertically. To disable slope correction for inheriting
  children, set the generator's ``slope_threshold`` to None.
* **Breaking:** Required noise functions and models configured through
  :class:`~isaaclab.utils.noise.NoiseCfg` and :class:`~isaaclab.utils.noise.NoiseModelCfg`
  to leave their input unchanged. :class:`~isaaclab.managers.ObservationManager` now calls
  them without a defensive input copy. Custom callbacks using in-place operations must
  clone their input first (for example, ``data.clone().add_(bias)``) or use out-of-place
  operations (``data + bias``). Returning the unchanged input or a view remains supported;
  the manager still protects borrowed outputs during subsequent processing.

* Changed episode logging in :class:`~isaaclab.managers.CommandTerm`,
  :class:`~isaaclab.managers.TerminationManager`, :class:`~isaaclab.managers.CurriculumManager`,
  :class:`~isaaclab.envs.mdp.UniformPoseCommand`, :class:`~isaaclab.envs.mdp.UniformPose2dCommand` and
  :class:`~isaaclab.envs.mdp.survival_success_rate` to report 0-d device tensors instead of Python floats,
  matching :class:`~isaaclab.managers.RewardManager`, so resets no longer synchronize the stream. Code that
  reads these ``extras["log"]`` entries as floats should call ``float()`` or ``.item()`` on them.
* Removed per-step host synchronizations from the heading control of
  :class:`~isaaclab.envs.mdp.UniformVelocityCommand` and from
  :class:`~isaaclab.envs.mdp.actions.task_space_actions.DifferentialInverseKinematicsAction`.
* Cached the device range tensors of the root-state, nodal-state, push and center-of-mass event terms by
  value instead of uploading them on every call.
* Batched the per-term updates of :class:`~isaaclab.managers.RewardManager`, and skipped the defensive copy
  before noise callbacks and after delay buffers in :class:`~isaaclab.managers.ObservationManager`.
* Shifted :class:`~isaaclab.utils.buffers.CircularBuffer` histories of small frames in two kernels
  regardless of the history length.
* Changed :meth:`~isaaclab.utils.wrench_composer.WrenchComposer.reset` to return without launching work
  when the composer is inactive, removing the per-step buffer clears for rigid objects and collections
  that apply no external wrench.
* Changed sensors with ``debug_vis=True`` to refresh their buffers lazily from the debug
  visualization callback instead of on every :meth:`~isaaclab.sensors.SensorBase.update`.
  Custom sensors must refresh outdated buffers (for example through ``data``) in their
  ``_debug_vis_callback`` before reading internal data.
* Skipped ray-caster drift sampling on reset when ``drift_range`` and ``ray_cast_drift_range``
  are zero, and uploaded the ray-cast drift ranges to the device only when they change.
* Changed :meth:`~isaaclab.markers.VisualizationMarkers.visualize` to return without validating
  or processing inputs when no visualizer backend is active, such as in headless runs.
* Changed the Newton dependency from the ``1.6.0`` PyPI release to the ``release-1.6`` Git branch.
  Existing uv installations update automatically.

Removed
^^^^^^^

* **Breaking:** Removed the ``/isaaclab/visualizer/explicit`` and ``/isaaclab/visualizer/disable_all`` settings,
  and ``/isaaclab/visualizer/types`` and ``/isaaclab/visualizer/max_visible_envs`` are only set when the launched
  config holds no :class:`~isaaclab.sim.SimulationCfg` (``types`` is then a comma-separated selection, ``none``
  for ``--visualizer none``). Read :attr:`~isaaclab.sim.SimulationCfg.visualizer_cfgs` or
  :meth:`~isaaclab.sim.SimulationContext.resolve_visualizer_types` instead.
* **Breaking:** Removed the ``visualizers`` argument of :func:`~isaaclab.sim.build_simulation_context`, which only
  set a setting and never created the visualizers. Set :attr:`~isaaclab.sim.SimulationCfg.visualizer_cfgs` on
  the ``sim_cfg`` you pass instead.
* **Breaking:** Removed the ``has_kit_streaming_view`` key of the ``visualizer_intent`` launcher argument of
  :func:`~isaaclab.app.launch_simulation`; only ``has_kit_visualizer`` is read.

Fixed
^^^^^

* Fixed :func:`~isaaclab.app.launch_simulation` rejecting ``--visualizer kit`` for a config that lists a
  ``newton_rtx`` visualizer: an explicit ``--visualizer`` selection drops it, so it no longer starts OVRTX.
* Fixed a Kit visualizer that an explicit ``--visualizer`` selection drops still auto-enabling cameras for its
  ``streaming_view``.
* Removed stray debug output from action IO descriptor export.
* Fixed ``dump_yaml()`` to preserve existing ``.yml`` and case-insensitive YAML file extensions instead of appending
  ``.yaml``.
* Populated omitted manager term parameters from callable defaults before construction and scene resolution,
  copying mutable defaults per term and preserving explicit values.
* Fixed Gaussian randomization parameters being interpreted as ordered bounds, and rejected non-finite
  parameters and non-positive log-uniform bounds for mass, inertia, actuator, joint and tendon randomization.
* Fixed the Windows documentation instructions to use the uv-backed CLI instead of the batch build script.
* Reused the repository environment for documentation dependencies to avoid a second full installation.
* Cleared current documentation output and its Sphinx cache before building to avoid stale pages and warnings.
* Reported a missing multi-version redirect target as a CLI error with recovery guidance.
* Fixed installation of the source checkout's ``mimic`` extra with CMake 4 by applying the
  compatibility policy required to build ``egl-probe`` from source.
* Fixed :attr:`~isaaclab.sim.converters.UrdfConverterCfg.merge_mesh` leaving meshes unmerged in
  kit-less installs. The ``importers`` extra now resolves ``usd-optimize`` 1.3.0, its first build
  for OpenUSD 26.08.
* Fixed :class:`~isaaclab.envs.mdp.reset_root_state_uniform` ignoring the ``pose_range`` and ``velocity_range``
  passed at call time, including curriculum updates, in favor of the ranges present at construction.
* Cleared previously sampled ray-caster drift on reset when its configured range was changed to zero.


32.1.0 (2026-09-30)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Attached capture poses, calibration, and frame indices to delayed OVRTX images through
  ``CameraData.info[output_name]["capture"]`` while preserving the live camera fields.
* Added :meth:`~isaaclab.renderers.BaseRenderer.prepare_capture` and
  :meth:`~isaaclab.renderers.BaseRenderer.reset` hooks for delayed camera observations.
  Asynchronous renderers can publish matching image metadata through ``CameraData.info`` and
  discard pending observations on reset without changing live camera fields.

Fixed
^^^^^

* Fixed :func:`~isaaclab.envs.mdp.rewards.base_height_l2` returning an infinite reward for any
  environment whose own height scan contained a missed ray, since ``ray_hits_w`` reports ``inf``
  for a ray that finds nothing within its ``max_distance`` rather than a clamped value. Now only
  finite ray hits are averaged into the terrain-adjusted target height.


32.0.0 (2026-09-29)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the deformable-body fragment families: :class:`~isaaclab.sim.schemas.DeformableBodyFragment`
  and :class:`~isaaclab.sim.schemas.OmniPhysicsDeformableBodyCfg` with the expression-targeted
  writers :func:`~isaaclab.sim.schemas.apply_volume_deformable_properties` and
  :func:`~isaaclab.sim.schemas.apply_surface_deformable_properties`.
* Added deformable material fragments
  (:class:`~isaaclab.sim.spawners.materials.OmniPhysicsDeformableMaterialCfg`,
  :class:`~isaaclab.sim.spawners.materials.OmniPhysicsSurfaceDeformableMaterialCfg`) under the new
  :class:`~isaaclab.sim.spawners.materials.DeformableMaterialFragment` marker, accepted by the
  ``physics_material`` spawner fields.
* Added ``volume_deformable_props`` and ``surface_deformable_props`` mappings to
  :class:`~isaaclab.sim.spawners.DeformableObjectSpawnerCfg`, applying deformable fragments by
  target pattern relative to the spawn prim. A bare fragment or list is shorthand for the spawn
  prim itself. Alongside either slot, ``collision_props`` must be given as collision fragments; a
  legacy collision cfg raises, since it cannot reach the simulation mesh.
* Added :meth:`~isaaclab.physics.PhysicsManager.setup_deformable_body` so each physics backend
  applies its own deformable anchor schemas.
* Added ``tetrahedralization_edge_length_fac`` to
  :func:`~isaaclab.sim.schemas.apply_volume_deformable_properties`, so the volume fragment writer
  controls the automatic tetrahedralization target edge length like
  :func:`~isaaclab.sim.schemas.define_deformable_body_properties` does.
* Added ``launcher_type`` to :class:`~isaaclab.physics.PhysicsCfg` and :class:`~isaaclab.renderers.RendererCfg`,
  defaulting to ``None`` for configs whose runtime needs no launcher.

Changed
^^^^^^^

* Changed every script, example, tutorial, and benchmark to start the simulation runtime with
  :func:`~isaaclab.app.launch_simulation` and to construct runtime objects from their configs with
  :func:`~isaaclab.utils.instantiate`.
* Changed the ``convert_mesh``, ``convert_urdf``, and ``convert_mjcf`` tools to preview the converted asset in the
  visualizer selected with ``--viz`` (including ``kit``) instead of a Kit-only viewport.
* Changed the ``run_usd_camera`` and ``run_ray_caster_camera`` tutorials to save images as PNG files with
  :func:`~isaaclab.utils.save_images_to_file` instead of Replicator writers.
* Changed ``pick_and_place.py`` to use :class:`~isaaclab.devices.Se3Keyboard`.
* Changed :func:`~isaaclab.app.launch_simulation` to end the process with the status of a ``sys.exit(n)`` raised in
  its block; Kit previously exited with 0.
* Changed the ``run_usd_camera`` tutorial to also save floating-point outputs, such as depth and normals, as NumPy
  ``.npy`` files when ``--save`` is passed.
* Changed :attr:`~isaaclab.sim.spawners.meshes.MeshCfg.edge_refinement` to apply to the
  ``volume_deformable_props`` and ``surface_deformable_props`` slots as well, not only the legacy
  ``deformable_props`` field.
* Changed physics-material fragment lists to allow mixing rigid-body and deformable material
  fragments on one material prim; the ``UsdPhysics.MaterialAPI`` anchor is applied only when a
  rigid-body fragment is present. The writer is now named
  :func:`~isaaclab.sim.spawners.materials.spawn_physics_material_from_fragments` accordingly.
* Changed :func:`~isaaclab.sim.schemas.apply_volume_deformable_properties` and
  :func:`~isaaclab.sim.schemas.apply_surface_deformable_properties` to skip matched prims that are
  already authored as the other deformable type. Such a prim is reported with a warning and drags
  the return value to ``False`` instead of receiving a family it does not simulate with. Target the
  prim through the writer matching its authored type.
* **Breaking:** Changed ``--viz none`` to parse to an empty list instead of ``None``, so ``args_cli.visualizer is None``
  means no ``--viz`` was passed and ``[]`` means all visualizers are disabled. The ``visualizer_explicit`` and
  ``visualizer_disable_all`` launcher arguments are removed; check ``args_cli.visualizer`` instead.
* Changed :func:`~isaaclab.app.launch_simulation` to also detect a ``newton_rtx`` visualizer listed in
  ``visualizer_cfgs``, so the OVRTX runtime starts and the Kit conflict check applies.
* **Breaking:** Changed the pinned standalone OpenUSD provider from ``usd-exchange`` 2.3.0 to
  3.0.0. In kit-less installs ``pxr`` is now OpenUSD **26.08** instead of 25.05. Environments
  that pin Isaac Lab against OpenUSD 25.05 outside Kit must re-resolve, and any code compiled
  or generated against the 25.05 ``pxr`` ABI must be rebuilt against 26.08. Kit-backed runs are
  unaffected: Kit serves its own OpenUSD from its extension roots.
* :meth:`~isaaclab.sim.SimulationContext.initialize_visualizers` accepts an optional ``config_filter``
  selecting which pending visualizers to initialize.
* :meth:`~isaaclab.sim.SimulationContext.get_physics_dt` returns :attr:`~isaaclab.sim.SimulationCfg.dt`
  directly.
* :class:`~isaaclab.sim.SimulationContext` expects canonical visualizer names in the
  ``/isaaclab/visualizer/types`` setting. The deprecated ``newton`` name is still accepted by ``--visualizer``
  and by :func:`~isaaclab.sim.build_simulation_context`, which map it to ``newton_gl``.

Deprecated
^^^^^^^^^^

* Deprecated :func:`~isaaclab.sim.spawners.materials.spawn_rigid_body_material_from_fragments` in
  favor of :func:`~isaaclab.sim.spawners.materials.spawn_physics_material_from_fragments`, which
  also accepts deformable material fragments. The old name still forwards to the new writer and
  emits a ``DeprecationWarning``; it is scheduled for removal in 3.2.

Removed
^^^^^^^

* **Breaking:** Reduced the deprecated ``isaaclab.app.AppLauncher`` to a shim for scripts that still use it.
  ``AppLauncher(args).app`` still starts Isaac Sim / Kit through :func:`~isaaclab.app.launch_simulation` and
  ``app.close(exit_code=n)`` ends the process with ``n``, and
  ``AppLauncher.add_app_launcher_args`` still adds the launcher arguments. ``is_available``, ``has_gui``,
  ``has_window``, and ``device`` were removed: use ``isaaclab_physx.app.KitLauncher.is_available()``,
  :attr:`~isaaclab.sim.SimulationContext.has_gui`, and the simulation config's ``device``.
* Removed the ``check_*`` scripts under the core and PhysX test folders, which duplicated pytest coverage.
* **Breaking:** Renamed ``SimulationContext.is_headless_or_exist_active_visualizer`` to
  :meth:`~isaaclab.sim.SimulationContext.is_running`, which also returns False once every started visualizer is
  closed instead of treating the emptied visualizer list as a headless run. Replace the calls.
* **Breaking:** Removed ``SettingsManager.instance()``. Use :func:`~isaaclab.app.get_settings_manager`.
* **Breaking:** Removed ``SettingsManager.set_bool``, ``set_int``, ``set_float``, and ``set_string``. Use
  :meth:`~isaaclab.app.SettingsManager.set`, which dispatches on the value type.
* **Breaking:** Removed ``isaaclab.app.make_physics_cfg``. Select the backend with the ``physics`` launcher
  argument of :func:`~isaaclab.app.launch_simulation`, or construct the physics config directly.
* **Breaking:** Removed ``isaaclab.app.logging_utils.resolve_python_logging_level``.
  :func:`~isaaclab.app.launch_simulation` applies the ``--verbose`` / ``--info`` level itself.
* **Breaking:** Removed ``isaaclab.sim.simulation_context.SettingsHelper``. Use
  :meth:`~isaaclab.sim.SimulationContext.set_setting` and :meth:`~isaaclab.sim.SimulationContext.get_setting`,
  or :func:`~isaaclab.app.get_settings_manager`.
* Removed the Isaac Sim < 5.0 no-op fallback of :func:`~isaaclab.sim.utils.use_stage`.

Fixed
^^^^^

* Fixed :func:`~isaaclab.app.launch_simulation` passing a successful exit status to runtime launchers
  after an unhandled Ctrl+C; it now passed exit status 130.


31.0.0 (2026-09-28)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``ObservationGroupCfg.history_order="time"`` to flatten concatenated observation histories
  in time-step order. The default ``"term"`` order preserved existing policy inputs.
* Added ``isaaclab.utils.index_fill_`` for in-place scalar fills with slices or integer indices,
  avoiding scalar uploads and CUDA synchronization when indices are already on the device.
* Added ``isaaclab.utils.instantiate(cfg, *args, **kwargs)`` for configuration-selected
  construction. Migrated call sites from ``cfg.class_type(cfg, ...)``; the configuration
  and constructor arguments are forwarded unchanged.
* Added ``clone(cfg)``, ``replace(cfg, **changes)``, ``validate(cfg)``, ``to_dict(cfg)``, and
  ``update_from_dict(cfg, values)``. Promoted function-style configuration operations across
  maintained callers. Existing configuration methods, ``class_to_dict``, ``update_class_from_dict``,
  and direct ``cfg.class_type(cfg, ...)`` construction remained supported without deprecation.
* Added :meth:`~isaaclab.managers.SceneEntityCfg.finalize` to move resolved index selections to the device
  as ``torch.long`` tensors.
* Added :class:`~isaaclab.app.SimulationLauncher` for backend runtimes and
  :func:`isaaclab.test.utils.launch_test_simulation` to start Kit in test modules.
* Added ``class_type`` to :class:`~isaaclab.envs.ManagerBasedEnvCfg` and :class:`~isaaclab.envs.ManagerBasedRLEnvCfg`,
  so ``instantiate(env_cfg)`` constructs the environment without importing its class.

Changed
^^^^^^^

* Moved physics randomization implementations into backend ``envs.mdp.events`` modules.
  The shared ``isaaclab.envs.mdp`` terms kept their API and selected the backend internally.
* Moved Replicator color and texture implementations into the Isaac Sim backend while
  preserving the shared terms and their material and RNG attributes. Selection remained
  independent of physics; kitless runtimes reported the Kit requirement at construction.
* Removed the ``carb.Float3`` conversion from PhysX gravity randomization.
* Bound deformable visual geometry during native import, leaving runtime publication to
  attach native point buffers without re-reading the stage.
* Used the shared fill operation in environment, manager, sensor, actuator, and buffer resets.
* **Breaking:** Managers finalized resolved ``SceneEntityCfg`` selections after constructing all terms, so
  term calls received device tensors instead of host lists, avoiding index uploads and CUDA synchronization.
  Slices remained slices, and class-based terms still read host lists in ``__init__``. In term calls, replace
  scalar reads such as ``data[:, cfg.body_ids[0]]`` with ``data[:, cfg.body_ids][:, 0]``, replace
  ``torch.tensor(cfg.body_ids)`` with ``cfg.body_ids``, and replace ``isinstance(ids, list)``
  checks with ``isinstance(ids, slice)``.
* Changed :class:`~isaaclab.controllers.pink_ik.PinkIKController` to report IK solver failures through the module
  logger at ``WARNING`` level instead of printing to standard output, when ``show_ik_warnings`` is enabled.
* Changed :class:`~isaaclab.controllers.rmp_flow.RmpFlowController` to log the loaded URDF path at ``INFO`` level
  instead of printing it to standard output.
* **Breaking:** Removed stored-value type checks for scalar replacements in ``update_from_dict``
  (``update_class_from_dict`` and ``configclass.from_dict``), allowing overrides such as ``None`` to
  ``int`` and ``int`` to ``str``. Callers relying on rejected scalar type mismatches must enforce
  their constraints explicitly, for example in ``validate_config`` hooks followed by ``validate``.
  Field annotations were not enforced automatically.
* Extended ``SimulationContext.get_or_create_backend(cfg)`` to own Python resources as well as native
  backends. Resources declared through ``BackendCfg`` implemented ``close()``; plain construction cfgs
  shared Python-owned data released with the registry reference.
  Resource construction used ``instantiate(cfg)`` without backend-specific context fields.
* Reused SDP transform mappings for matching source and destination layouts, allowing independent
  consumers to share converted buffers without retaining SDP bindings on a native backend. Matching
  unique native and consumer paths needed no index-map allocation. Binding rejected duplicate named
  paths and destinations without native publications, including when the publication was empty.
* Added ``RayCasterCfg.use_cuda_graph`` for Newton query execution independently of physics capture.
  Set it to ``False`` to execute Newton ray casts eagerly.
* **Breaking:** Replaced ``VisualizerCfg.streaming_cam_renderer`` and its deprecated
  ``tiled_cam_renderer`` alias with ``streaming_cam_renderer_cfg``. Pass a renderer configuration,
  such as ``NewtonWarpRendererCfg()`` or ``OVRTXRendererCfg()``, instead of a renderer nickname.
  Its ``class_type`` accepted either an implementation class or a resolvable string.
* Changed :func:`~isaaclab.app.launch_simulation` to start each runtime through the launcher its resolved
  config names in ``launcher_type``, and Isaac Sim / Kit for Kit needs no config names, such as ``--viz kit``.
* Changed Kit exit handling: an unhandled exception exits with 1 and ``SIGINT`` raises
  :class:`KeyboardInterrupt`; ``SIGTERM``, ``SIGABRT``, and ``SIGSEGV`` keep their default actions.
* Changed ``seed()`` of the environments to no longer seed Replicator, so core modules no longer import
  ``omni.replicator``. The Replicator event terms seed it with ``env.cfg.seed`` instead; call
  ``omni.replicator.core.set_global_seed`` directly to reseed Replicator after the environment is created.
* Changed :class:`~isaaclab.sim.SimulationContext` to attach its stage to Kit's USD context through the
  :class:`~isaaclab_physx.app.KitStageBackendCfg` backend, which closes it with the simulation.
  :func:`~isaaclab.sim.utils.clear_stage` and :func:`~isaaclab.sim.utils.close_stage` no longer run Kit app
  updates or close Kit's USD context themselves.
* Changed :meth:`~isaaclab.sim.SimulationContext.clear_instance` to close native backends newest first, so a
  backend closes before the backends it was created on top of.
* Removed a per-step host synchronization from termination tracking and moved marker ID validation
  to the backend that consumes the IDs.
* Skipped the camera mask device-to-host copy when ``update_period`` is zero, since every step
  marks all cameras outdated.
* Changed uniform ``add`` noise with a zero-width range to return its input without drawing samples.
* Cached :class:`~isaaclab.managers.ActionManager` term dimensions instead of recomputing them on every
  action step.
* Changed the tests to start the simulation runtime with :func:`isaaclab.test.utils.launch_test_simulation`,
  and made the core ``isaaclab`` tests backend-agnostic; tests of Kit, PhysX, or Isaac Sim behavior moved to
  ``isaaclab_physx``.
* **Breaking:** Changed :func:`isaaclab.test.utils.launch_test_simulation` to take an optional simulation
  config and start the runtime that config needs (default :class:`~isaaclab.sim.SimulationCfg`) instead of
  always requiring Kit, and to return ``None`` instead of the Kit application. Pass ``require_kit=True`` to
  keep requiring Kit, and use ``omni.kit.app.get_app()`` where a test needs the Kit application.

Deprecated
^^^^^^^^^^

* Deprecated ``isaaclab.app.AppLauncher``; it now starts Isaac Sim / Kit through
  :func:`~isaaclab.app.launch_simulation`. Migrate to :func:`~isaaclab.app.add_launcher_args` plus
  ``with launch_simulation(cfg, args_cli):``.

Removed
^^^^^^^

* **Breaking:** Removed ``SceneDataProvider.usd_stage`` and ``SceneDataProvider.get_usd_stage()``; use
  ``SimulationContext.instance().stage``.
* **Breaking:** Removed ``isaaclab.sim.utils.is_current_stage_in_memory``; compare the current stage against
  :attr:`~isaaclab.sim.SimulationContext.stage` instead.
* **Breaking:** Removed ``isaaclab.sim.utils.update_stage``. The simulation's reset, step, and render process
  stage changes; remove the calls.
* **Breaking:** Removed ``isaaclab.sim.utils.show_stage_in_viewport``; use
  :func:`isaaclab_physx.app.show_stage_in_viewport`, which requires a running Kit app.
* **Breaking:** Removed ``SettingsManager.initialize_carb_settings``, the module-level
  ``initialize_carb_settings``, and ``SettingsManager.is_omniverse_mode``. The Kit launcher sets the
  ``carb.settings`` backend through :meth:`~isaaclab.app.SettingsManager.set_backend`; use
  :func:`~isaaclab.utils.version.has_kit` to check for Kit.
* **Breaking:** Removed the hidden ``--cpu`` launcher argument; use ``--device cpu``.

Fixed
^^^^^

* Fixed :class:`~isaaclab.terrains.TerrainGenerator` raising a ``UFuncTypeError`` when every sub-terrain
  ``proportion`` is an integer. The proportions are now normalized as floats.
* Fixed :func:`~isaaclab.terrains.trimesh.utils.make_box`, :func:`~isaaclab.terrains.trimesh.utils.make_cylinder`
  and :func:`~isaaclab.terrains.trimesh.utils.make_cone` ignoring the ``max_yx_angle`` limit when it is given in
  radians (``degrees=False``). The random tilt could exceed the limit by a factor of pi, so objects capped at 30
  degrees could tip over by up to about 94 degrees.
* Fixed :class:`~isaaclab.controllers.joint_impedance.JointImpedanceController` construction failing when
  ``damping_ratio`` was omitted by defaulting it to 1.0 in the configuration. Explicit ``None``
  remains unsupported; omit the field or set a numeric damping ratio instead.
* Fixed failed retrieval leaving an empty prim, dependencies resolving outside the destination stage's resolver
  context, and Windows drive paths being treated as URLs.

* Removed stale resolved-tree reuse so newly available dependencies and changed search-path precedence were
  respected. Downloads remained cached; failed metadata queries became retryable and forced retrieval refreshed
  remote revision metadata.

* Preserved source anchors for unresolved USD references, MDL modules, and UDIM textures instead of rejecting
  unselected variants or redirecting materials to incomplete local mirrors. Material dependency loading remained
  with the renderer, including Kit's built-in MDL module names. Standalone ``retrieve_file_path`` callers using
  search paths must bind their resolver context. ``add_usd_reference`` and ``create_prim`` bind the destination
  stage's context automatically.
* Fixed :class:`~isaaclab.sensors.SensorBase` raising ``AttributeError`` on teardown when ``__init__`` failed
  before its simulation callbacks were registered.
* Fixed :class:`~isaaclab.devices.Se2SpaceMouse` raising on deletion when its listener thread was never started.
* Changed :class:`~isaaclab.devices.HaplyDevice` to report WebSocket receive errors through the module logger instead of printing them.
* Released rendering bindings on physics stop so a hard reset reinitialized consumers against
  the replacement native resource.
* Preserved each visualizer's default streaming renderer when applying camera settings from
  another visualizer configuration.
* Fixed ``{DIR}`` in an inherited ``class_type`` resolving against the module of a config subclass that is
  missing ``@configclass``, which made ``instantiate(cfg)`` fail with ``ModuleNotFoundError``.


30.0.0 (2026-09-27)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the per-modality camera observation terms :class:`~isaaclab.envs.mdp.observations.image_rgb`,
  :class:`~isaaclab.envs.mdp.observations.image_depth`,
  :class:`~isaaclab.envs.mdp.observations.image_normals` and
  :class:`~isaaclab.envs.mdp.observations.image_segmentation`. Each supports ``channel_first`` and
  ``frame_stack``, and works with :class:`~isaaclab.sensors.Camera` and
  :class:`~isaaclab.sensors.RayCasterCamera` outputs.
* Added :func:`~isaaclab.utils.images.normalize_rgb`, :func:`~isaaclab.utils.images.normalize_depth`,
  :func:`~isaaclab.utils.images.normalize_normals` and
  :func:`~isaaclab.utils.images.normalize_segmentation`. ``normalize_rgb`` accepts a constant
  ``mean``, and ``normalize_depth`` supports ``invalid_value``, ``max_depth`` and ``tanh_scale``.
* Added :class:`~isaaclab.utils.images.CameraFrameStack`, the shared layout, frame-stacking and
  deferred-normalization pipeline for camera observations in manager-based and direct environments.
* Added the optional keyword-only ``out=None`` callable contract for manager-allocated observation outputs.
  RGB observations used this interface automatically to avoid copying normalized uint8 images,
  including stacked frames, while preserving independent observation snapshots.
* Added explicit synchronization boundaries and an optional device scope to :class:`~isaaclab.utils.timer.Timer`.
  Existing calls retained stop-only synchronization across all devices. CPU-only measurements can use
  ``synchronize="none"``; measurements excluding previously queued GPU work can use
  ``synchronize="both", device="cuda:0"``.

Changed
^^^^^^^

* **Breaking:** Changed ``ManagerBasedEnv.reset`` / ``reset_to`` to accept positive-step slices or device-resident
  one-dimensional ``torch.int32`` / ``torch.int64`` indices, defaulting to ``slice(None)``. ``None`` is still
  accepted for all environments and is normalized to ``slice(None)`` on entry. Callers are responsible for supplying a supported selector with the
  correct dtype and device; reset methods do not validate or transfer index tensors.
* Made the selector the first positional argument of ``ManagerBasedEnv.reset``. Pass the seed and Gymnasium
  options by keyword, for example ``env.reset(seed=42)``.
* Preserved slices through scene, manager, event, curriculum, and command resets. Custom callbacks must
  accept slices as well as device indices: index buffers directly and use selected data shapes or
  ``len(range(env.num_envs)[env_ids])`` for slice counts. Indexed backend operations use views of cached
  device indices; mask consumers fill slices directly without uploading host indices.
  ``EventManager.reset()`` defaults to ``slice(None)``; it and ``EventManager.apply(mode="reset", ...)``
  normalize ``None`` to ``slice(None)``. Recorders expand slices on the host for per-episode records.
* Moved the fused uint8 normalization kernels from :mod:`isaaclab.utils.warp.kernels` into
  :mod:`isaaclab.utils.images`, so all camera-image normalization lives in one module.
* Changed depth normalization in :func:`~isaaclab.utils.images.normalize_camera_image` to also replace
  NaN and negative infinity with zero, and to return a new tensor instead of modifying the camera
  buffer in place.
* **Breaking:** Removed ``TimestampedBufferWarp``. Pass caller-owned storage to ``TimestampedBuffer(data)``
  instead. Use ``wp.empty`` or ``torch.empty`` for fully overwritten caches; retain zeros where initial values matter.
* **Breaking:** Renamed ``SceneDataBackend.transforms_version`` to ``transforms_timestamp``.
  Update custom scene-data producers and consumers to use the new name.
* Unified asset and SDP cache timestamps, keeping pending-work dirty flags separate from
  cached-value timestamps.
* Unified SDP geometry conversion paths and released cached mappings with their caller-owned destinations.
* Replaced sensor host-side generation counters with a pending-work dirty flag while preserving
  per-environment sampling periods, partial resets, and CUDA graph replay.
* **Breaking:** Replaced the clone-plan source/environment matrix with ``plan.topology``,
  a ``PrototypeWorldTopology`` holding the asset-prototype count, packed
  ``world_prototypes`` and ``world_prototype_starts``, and
  one world-prototype index per ``world_prototype_layout`` entry. Repeated memberships now represented
  repeated asset instances. Shared assets occupied the leading world ``-1`` slice.
  Use ``make_clone_plan(asset_cfgs, world_prototypes, num_worlds, shared_assets=...)``
  to construct a plan, or let ``InteractiveScene`` manage planning and replication.
  Kept host declarations, naming, and placement on ``plan.asset_cfgs``, ``plan.env_template``,
  and ``plan.positions``, outside numeric topology. Pass ``env_template=...`` and
  ``positions=...`` when constructing a plan.
* **Breaking:** Removed consumer access to USD clone contexts. Read authored paths with
  ``cloner.path.get_asset_prototype_paths(plan)`` and destination templates with
  ``cloner.path.get_world_prototype_asset_templates(plan)``. The latter returned templates
  aligned with world memberships and the existing ``world_prototype_starts`` array;
  ``include_world_indices=True`` also returned destination IDs and their per-prototype starts.
  ``cloner.path.get_asset_prototypes(plan, path_expr=None)`` and
  ``cloner.path.get_world_prototypes(plan, path_expr=None)``
  returned prototype IDs as 1-D NumPy ``int32`` arrays, optionally filtered by declared cfg paths.
  Read cfgs and world memberships from the plan instead of unpacking topology-query results.
  Added ``get_asset_prototype_world_index(plan.topology, asset_prototype)`` returning
  ``(world_indices, world_starts)`` with one entry per instance and shared-world-first offsets.
  Use ``get_asset_prototype_unique_world_index(plan.topology, asset_prototype)`` or
  ``get_world_prototype_world_index(plan.topology, world_prototype)`` for unique destination world indices.
  All three accepted numeric IDs only and returned flat ``int32`` indices with ``int64``
  boundaries shaped ``[num_queries, num_worlds + 2]``. Resolve expressions with ``cloner.path``
  before querying. Repeated input IDs retained separate results; a scalar formed a one-query batch.
  Removed ``iter_sources``, ``path_env_ids``, ``path_to_clone``, and ``path_to_source`` from ``cloner.query``;
  compose topology queries and ``cloner.path`` primitives for authored paths and destination
  names. Moved subtree-copy policy into clone backends; ``cloner.path.get_parent_indices(paths)``
  supplied strict ancestry without copying policy. Removed ``under``, ``relativize``, and ``split``;
  use ``relative_to(...) is not None``, ``match(...).suffix``, and ``template.partition("{}")``.
  Consolidated ``path`` and ``query`` into stateless namespaces in ``clone_plan.py``.
  Import them from ``isaaclab.cloner``; calls through ``cloner.path`` and ``cloner.query`` stayed unchanged.
  Removed cached configuration/context routing maps. Raw USD and native backend replication
  functions retained their path-based inputs.
  Clone contexts consumed destination world IDs directly without allocating dense masks.
* Added explicit ``cloner.to_warp(plan.topology, device)`` materialization of ``PrototypeWorldTopology``.
  Kept asset cfg references on the host plan and materialized only the three numeric arrays.
  NumPy planning remained on the host; Warp queries used preallocated outputs and supported
  CUDA graph replay without implicit uploads or readbacks. Materialize once during initialization
  and share the returned topology; no automatic device cache or mutable mirror was introduced.
* **Breaking:** Changed clone strategies to select world-prototype indices from relative
  weights. The sequential strategy allocated contiguous world groups; use the random
  strategy for independent sampling. ``ReplicateSession`` accepted ragged
  ``world_prototypes`` and ``weights`` instead of ``valid_set``.
* Made observation copying automatic without task-level settings or producer annotations. Clipping
  and scaling established independent storage when needed; term and custom callback outputs were
  handled conservatively. Single-term groups avoided the concatenation copy, and dictionary and
  history outputs became independent snapshots.
* Created ``image_features`` normalization statistics once instead of on every inference call.

Deprecated
^^^^^^^^^^

* Deprecated :class:`~isaaclab.envs.mdp.observations.stacked_image`. Use the ``frame_stack`` parameter
  of the per-modality image terms.
* Deprecated :func:`isaaclab.utils.warp.ops.normalize_image_uint8`. Use
  :func:`~isaaclab.utils.images.normalize_rgb`, which takes the same arguments.

Removed
^^^^^^^

* **Breaking:** Removed ``isaaclab.envs.mdp.image``. Use ``image_rgb``, ``image_depth``,
  ``image_normals`` or ``image_segmentation`` in observation term configs; replace ``permute=True``
  with ``channel_first=True`` and remove ``clone``. For direct tensor processing, use the
  normalizers and ``CameraFrameStack`` in :mod:`isaaclab.utils.images`. The new terms return
  independent tensors; ``image_rgb`` drops alpha channels.

Fixed
^^^^^

* Fixed :func:`~isaaclab.utils.math.project_points` returning the wrong rank. Unbatched ``(P, 3)`` points now
  return ``(P, 3)`` instead of ``(1, P, 3)``, and a single-item ``(1, P, 3)`` batch keeps its batch dimension.
* Fixed ``uv run`` failing before launch when an Isaac Sim kernel required ``aiohttp==3.14.3`` by
  replacing the RL-Games exact pin with a compatible security floor.
* Fixed :func:`~isaaclab.sim.utils.resolve_matching_prims_from_source` returning duplicate
  prims when a path expression matched overlapping ancestor subtrees. Descendant matches
  were deduplicated by full prim path before validating the match count, preserving their
  first-match order and destination expressions for all asset and sensor callers.
* Enabled full and partial slices in observation history and moving-average joint-action resets.
* Converted int64 environment indices to the native CPU int32 representation when writing PhysX rigid-body
  material properties.
* Preserved int32/int64 device indices when resetting native actuator state without scalar host-to-device uploads.
* Kept Newton's global-world gravity unchanged when randomizing environment gravity with slices.
* Fixed ``raycast_mesh`` distance and face-id outputs to preserve the leading shape of the input rays.
* Fixed :func:`~isaaclab.utils.math.convert_camera_frame_orientation_convention` for orientations with a shape
  other than ``(N, 4)`` when converting to or from the ``"ros"`` convention. Inputs with several leading
  dimensions were flipped along the wrong axis and returned a wrong rotation, and a single ``(4,)`` quaternion
  raised an ``IndexError``.
* Preserved Newton actuator PID and delay history across graph replays with odd decimation by
  copying the final actuator state back into the graph's input buffers.
* Fixed :func:`~isaaclab.utils.math.interpolate_poses` with ``num_steps=0`` returning separate position and
  rotation tensors plus the step count. It now returns the ``(2, 4, 4)`` start and end poses and ``0``, matching
  the documented ``(poses, num_steps)`` return value.
* Fixed Gaussian sampling with tensor parameters to honor the requested shape and draw independent
  samples. Sampling now uses the requested device's random number generator; seeded CUDA results
  previously generated on the CPU may differ.
* Fixed non-finite gradients when applying a pose delta with zero rotation.
* Stopped wrench-composer construction from reading body poses before a wrench required them.
* Preserved observation snapshots and modifier state during post-processing, and removed redundant
  history allocations.
* Restored LEAPP action tracing while retaining in-place joint-action offset and clipping operations.
* Fixed circular-buffer lookups beyond retained history to return the oldest stored sample after overflow,
  instead of returning newer samples or raising an index error.
* Fixed USD cone mesh conversion to respect its authored axis and point the apex along the positive axis.
* Fixed mixed configuration sequence updates to apply scalar replacements while preserving nested objects
  in both lists and tuples.
* Fixed ray-caster diagnostic timings to synchronize the simulation device before and after sensor updates,
  excluding previously queued simulation work. Consolidated synchronized benchmark boundaries through
  :class:`~isaaclab.utils.timer.Timer` while preserving Torch-device synchronization.


29.1.0 (2026-09-26)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.terrains.MeshFileTerrainCfg` to load a sub-terrain from a mesh file in any
  format supported by ``trimesh``, such as OBJ, STL, or PLY.
* Added ``output_channel_dim`` to :func:`~isaaclab.utils.images.normalize_camera_image` and
  :func:`~isaaclab.utils.warp.ops.normalize_image_uint8` to convert between BHWC and BCHW while
  normalizing.

Changed
^^^^^^^

* Changed :func:`~isaaclab.utils.warp.ops.normalize_image_uint8` to accept strided input, such as
  the RGB view of an RGBA camera buffer, and to write its output in coalesced order, so camera
  images use the fused normalization kernel instead of a multi-pass PyTorch fallback.
* Changed :func:`~isaaclab.envs.mdp.observations.image` and the Cartpole camera observations to
  permute normalized images to channel-first inside the normalization kernel.

Fixed
^^^^^

* Resolved deformable geometry from declared prototypes during backend import, preserving
  custom namespaces and partial environment coverage without storing geometry on ``ClonePlan``.
* Added versioned SDP geometry publications for deformables, particles, and cables, with native
  point views or one fused interpolation and layout conversion. Replaced internal flat-node queries
  with ``get_geometry_points`` using visual prim paths.
* Removed the renderer's geometry step gate so native position writes between renders remain visible.
* Released cached destination bindings with their consumer-owned buffers instead of retaining them
  for the simulation's lifetime.
* Fixed :class:`~isaaclab.envs.mdp.events.randomize_fixed_tendon_parameters` raising ``NotImplementedError``
  for limit stiffness, rest length, and offset on the PhysX and OVPhysX backends. The term
  no longer checks the physics backend; it calls the asset setters, and a backend that does not support a
  property raises ``NotImplementedError`` itself.
* Fixed :class:`~isaaclab.envs.mdp.events.randomize_fixed_tendon_parameters` passing tensors with an extra
  dimension to the fixed tendon setters when all tendons are selected.
* Fixed :class:`~isaaclab.envs.mdp.curriculums.modify_env_param` failing on addresses that index into a
  dictionary value, such as ``"params.ranges[1].high"``.
* Fixed :class:`~isaaclab.managers.EventManager` not calling :meth:`~isaaclab.managers.ManagerTermBase.reset`
  on class-based event terms when the manager is created while the simulation is playing. Class-based
  ``"prestartup"`` terms are now also reset with the manager.
* Fixed :class:`~isaaclab.envs.mdp.events.randomize_joint_parameters` choosing the friction write path by the
  physics manager name. It now randomizes dynamic friction whenever the asset exposes it, which also covers
  OVPhysX explicitly, and its invalid-operation error names the right term.
* Fixed :class:`~isaaclab.envs.mdp.events.randomize_rigid_body_com` choosing the center of mass layout by the
  physics manager name; it passes poses to every backend.
* Fixed :func:`~isaaclab.envs.mdp.events.randomize_rigid_body_scale` detecting articulations by class name
  instead of :class:`~isaaclab.assets.BaseArticulation`.
* Extended the default visual ground plane 50 m beyond the outermost environment
  origins so locomotion robots did not immediately leave the visible floor in
  large batches. Preserved metric texture tiling and the infinite collision plane.
* Followed USD dependencies through both local layers and remote assets before adding references, resolving nested remote references in working copies without editing authored layers or raw downloads. Preserved renderer-provided MDL identifiers and self-contained USDZ packages. Completed local trees skipped repeated traversal until their files changed or disappeared.
* Fixed concurrent Pink IK controller initialization corrupting shared USD-to-URDF exports by locking
  the output directory through conversion and model loading.
* Fixed :class:`~isaaclab.actuators.ActuatorNetLSTM` clipping its output with a zero joint velocity. The DC-motor
  torque-speed limits now use the current joint velocity, as :class:`~isaaclab.actuators.ActuatorNetMLP` does.
* Passed measured joint velocity directly into DC-motor clipping, removing the cached velocity and its redundant
  copies. The base ``_clip_effort`` accepts ``(effort, *args, **kwargs)``; custom overrides used by explicit PD and
  neural-network actuators must accept ``(effort, joint_vel)``. Implicit actuator clipping still takes only effort.
* Fixed :func:`~isaaclab.utils.math.quat_apply` and :func:`~isaaclab.utils.math.quat_apply_inverse` to broadcast
  leading dimensions following NumPy rules. This fixed :func:`~isaaclab.envs.mdp.observations.body_projected_gravity_b`
  for multiple selected bodies. **Breaking change:** results retain the broadcast batch shape, including singleton
  dimensions. Use a quaternion of shape ``(4,)`` for an unbatched vector result of shape ``(3,)``. Incompatible batch
  shapes now raise an error even when their element counts match; callers relying on flattened pairing must explicitly
  reshape their inputs to matching batch shapes. Outputs may be noncontiguous for transposed inputs; use ``reshape``
  instead of ``view`` when flattening these results.
* Fixed :func:`~isaaclab.utils.warp.math_ops.transform_to_vec_quat` raising a Warp ``RuntimeError`` instead of its
  documented ``ValueError`` for 4D transform arrays.
* Fixed :meth:`~isaaclab.benchmark.measurements.TestPhase.from_json` raising ``TypeError`` for phases
  serialized with :class:`~isaaclab.benchmark.measurements.TestPhaseEncoder` that have measurements, and
  dropping the metadata of phases without measurements. This also affected
  :meth:`~isaaclab.benchmark.measurements.TestPhase.aggregate_json_files`.
* Fixed :meth:`~isaaclab.benchmark.recorders.record_cpu_info.CPUInfoRecorder.get_data` raising ``KeyError``
  when called before the first :meth:`~isaaclab.benchmark.recorders.record_cpu_info.CPUInfoRecorder.update`.
* Fixed :func:`~isaaclab.envs.mdp.observations.image` passing the sensor's ``ProxyArray`` to the
  image normalization, which left colorized semantic segmentation unscaled in ``[0, 255]`` and
  skipped the fused normalization kernel.
* **Breaking:** Fixed height-field terrain origins to use the location chosen by each generator. Inverted pyramid
  slopes now place the origin on the center platform for any platform width. Height-field generator
  functions wrapped with :func:`~isaaclab.terrains.height_field.utils.height_field_to_mesh` now return
  ``(height_field, origin)``; custom generators must return their local origin [m] as a three-element
  array alongside the discretized height field.


29.0.0 (2026-09-25)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a configurable ``OpenCvFisheyeDistortionCfg.max_fov`` angular domain for Newton,
  preserving the existing 180-degree default. Documented that RTX/OVRTX's native OpenCV
  schema does not consume this setting and can clip rectangular sensor corners to its image circle.
* Added ``BaseRenderer.render_batch()`` with a default loop over the existing single-camera
  ``render()`` interface, allowing renderers to optimize multiple camera captures.
* Added ``SensorBase.supports_batch_update`` to opt sensors into eager scene batching and
  ``SensorBase.update_batch()`` for standalone updates of batch-capable sensors.
* Added ``RenderContext.render_into_cameras()`` to group prepared captures by renderer and
  batch due cameras during eager scene updates. Preserved per-camera lazy reads, update
  periods, and reset state.
* Added curated showcases through ``isaaclab demo <name>`` and focused standalone programs through
  ``isaaclab example <name>``. Both catalogs are included in the released wheel and can be run with ``uvx``.
* Added the ``zoo`` demo, which animates several robot families and rigid objects in one deterministic scene.
* Added a Newton GL program selector that puts curated demos ahead of focused examples.
* Reused the Isaac Lab terminal startup screen for packaged demos and examples.
* Added ``--max_steps`` to the ``arl-robot-1``, ``bin-packing``, ``deformables``, ``markers``, ``multi-asset``,
  ``procedural-terrain``, ``multi-mesh-ray-caster``, and ``visual-color-randomization`` examples so every packaged
  program can stop after a fixed number of steps.
* Added :meth:`~isaaclab.sim.SimulationContext.add_reset_callback` and
  :meth:`~isaaclab.sim.SimulationContext.remove_reset_callback` for callbacks that must be registered before a
  script creates its simulation context.

Changed
^^^^^^^

* **Breaking:** Moved maintained programs from ``scripts/demos`` into the repository-level ``examples`` directory,
  with showcases in ``examples/demos`` and focused programs in topic directories such as ``examples/mpm``. Use
  ``isaaclab demo <name>`` or ``isaaclab example <name>`` instead of direct script paths.
* **Breaking:** Reclassified the following technical programs as examples without changing their public names:
  ``arl-robot-1``, ``bin-packing``, ``cables``, ``deformables``, ``haply-teleoperation``, ``heterogeneous-scene``,
  ``markers``, ``multi-asset``, ``newton-dominoes``, ``procedural-terrain``, ``visual-color-randomization``,
  ``mpm-granular``, ``mpm-two-way-coupling``, ``camera``, ``contact-sensor``, ``frame-transformer``, ``imu``,
  ``multi-mesh-ray-caster``, ``multi-mesh-ray-caster-camera``, ``ppisp-camera``, ``pva``, ``ray-caster``, and
  ``tactile-sensor``. Replace direct ``scripts/demos`` invocations with ``isaaclab example <name>``.
* Changed ``isaaclab demo h1-locomotion`` to run on Newton with the Newton GL viewer by default. Robots are driven
  with I/J/K/L, selected with N, and followed with C. Pass ``--physics isaacsim_physx`` for PhysX.
* Changed ``isaaclab demo`` and ``isaaclab example`` to compile Warp kernels without backward passes, since
  packaged programs only run inference.
* **Breaking:** Consolidated ``scripts/demos/sensors/newton_raycast_heightfield.py`` and
  ``scripts/demos/sensors/newton_raycast_moving_geometry.py`` as
  ``isaaclab example newton-raycast --scene {heightfield,moving-geometry}``.
* Improved :meth:`~isaaclab.controllers.OperationalSpaceController.set_command` performance by reusing a
  preallocated identity task frame and rotating the gains and selection matrices into the root frame in one
  batched step. The cost no longer grows with the number of environments. No migration is needed.

Removed
^^^^^^^

* **Breaking:** Replaced the separate ``scripts/demos/arms.py``, ``bipeds.py``, ``hands.py``, ``quadcopter.py``, and
  ``quadrupeds.py`` galleries with ``isaaclab demo zoo``.
* **Breaking:** Removed the temporary ``ppisp_camera_ovrtx.py`` QA script. Use
  ``isaaclab example ppisp-camera --renderer newton_renderer`` instead.

Fixed
^^^^^

* Fixed the body-offset Jacobian correction in :class:`~isaaclab.envs.mdp.actions.DifferentialInverseKinematicsAction`
  and :class:`~isaaclab.envs.mdp.actions.OperationalSpaceControllerAction`. The offset is now rotated into the root
  frame by the body orientation before shifting the translational rows, and the angular rows are no longer rotated by
  the offset rotation, matching the offset frame's pose and velocity. Tasks that set ``body_offset`` (for example, the
  Franka IK tasks) now receive the Jacobian of the offset frame instead of an approximation.
* Applied configured observation noise to explicit resets in ``DirectRLEnv`` and
  ``DirectMARLEnv``, matching the observation-noise behavior of ``step()``.
* Fixed variable joint-impedance gain clamping for robot batches with more than two joints.
* Fixed batched joint-impedance inertia compensation when the robot and joint counts differed.
* Fixed the differential IK SVD solver for position-only and under-actuated tasks.
* Fixed differential IK joint-limit avoidance failing when joint limits were given as float64.


28.0.0 (2026-09-24)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab.benchmark.stepping.profile_physics_steps` and
  :func:`~isaaclab.benchmark.stepping.profile_renderers` context managers for synchronized
  runtime benchmark timings. Wrappers recorded complete calls after warmup and restored
  the original methods when measurement ended, including on failure.
* Added :class:`~isaaclab.sim.MeshFileCfg` and :func:`~isaaclab.sim.spawn_from_mesh` to spawn a mesh from a
  mesh file (e.g. ``.obj``, ``.stl``, ``.fbx``) or from in-memory triangle data
  (:class:`~isaaclab.sim.MeshFileCfg.TriangleMeshCfg` or a :class:`trimesh.Trimesh` through
  :class:`~isaaclab.sim.MeshFileCfg.TrimeshObjectCfg`), with optional collision, mesh collision
  approximation, rigid body, mass, and material properties.
* Added :meth:`~isaaclab.utils.wrench_composer.WrenchComposer.get_forces_and_torques`, which returns the
  cheapest representation of the buffered external wrench a consumer can accept, along with an
  ``is_global`` boolean matching the asset API. Consumers that can apply a world-frame wrench at the
  center of mass opt in with the new ``supports_world_at_com``
  constructor argument. Wrenches that are already local-frame, or already global-frame at the center of
  mass, are now submitted without composing them through the body poses.
* Added ``delay_min_lag`` and ``delay_max_lag`` to ``ObservationTermCfg``. Lags were sampled per environment
  at initialization and reset, then held for the episode by default, matching the delayed PD actuator's lag policy.
* Added ``delay_hold_prob`` for optional per-sample lag resampling. ``DelayBuffer`` owned the sampling;
  retaining a lag kept latency constant as frames advanced. The default of 1.0 preserved the existing policy.
* Applied delay after observation modifiers, noise, clipping, and scaling, before history. Recorded samples
  advanced only with ``update_history=True``; extra reads left delay history unchanged.
* Shared ``DelayBuffer`` between observations and existing delayed actuators, retaining the actuator API and
  physics-step behavior. Added optional non-recording reads and replaced history shifting with device-indexed
  ring storage, including CUDA graph replay and isolated partial resets.

Changed
^^^^^^^

* Restricted scope capture to tasks with a non-``None`` ``benchmark_mode``. To collect timings,
  enable ``ISAACLAB_PHYSICS_PROFILE=1`` or ``ISAACLAB_RENDER_PROFILE=1`` for such a task.
  Other tasks continued to produce standard runtime reports without scope profiling.

* Included scalar physics and render profiling summaries in ``BenchmarkResult.bundle.extra``
  without changing schema version 1.4. Schema and OmniPerf output included each scope's mean,
  standard deviation, maximum time per call [ms], and call count. Consumers should read
  ``physics_mean_ms``, ``physics_std_ms``, ``physics_max_ms``, ``physics_calls``, and the
  corresponding ``render_*`` keys for these summaries. Raw ordered samples remained in
  ``<output_path>/profile_timings.json`` as ``timings_ms`` pairs for local analysis instead
  of parsing printed timer lines; use ``--output_path`` to select the output directory.

* **Breaking:** Moved render profiling into the runtime benchmark through
  :func:`~isaaclab.benchmark.stepping.profile_renderers`. To collect render timings with
  ``ISAACLAB_RENDER_PROFILE=1``, use the runtime benchmark; normal simulation runs no longer
  allocate render timers. Scene updates and output readback remained outside the timed scope.
* Changed ``isaaclab benchmark training_multigpu`` to accept ``--check_success`` for RSL-RL and RL-Games.
  The success metric is now summed across ranks before each convergence check, so every rank stops at
  the same iteration.
* Changed :func:`~isaaclab.terrains.utils.create_prim_from_mesh` to spawn the terrain mesh with
  :class:`~isaaclab.sim.MeshFileCfg`. The authored USD is unchanged, except that the ``translation`` and
  ``orientation`` keyword arguments now apply to the root prim instead of its ``mesh`` child prim; the
  resulting world pose is the same.
* **Breaking:** Added ``transforms_version`` to scene-data backends. Custom backends must initialize
  it to zero and increment it after native pose writes or buffer swaps. SDP reads the existing
  ``transforms`` property through ``get_transforms(output_format)`` without resetting the version. Backends
  publishing multiple native formats may override that method and ``native_transform_formats``.
  ``SceneDataProvider.get_transforms`` bound shared,
  read-only arrays by default: matching layouts aliased native data and other layouts converted
  once per publication. Callers requiring their own writable or preallocated arrays must pass
  ``allow_passthrough=False``; this wrote directly into the supplied arrays without a staging copy.
* Routed rigid Fabric conversion through SDP while the Kit rendering integration owned destination binding and
  GPU hierarchy propagation, preserving native PhysX publication and authored scale. Converted rigid destinations
  became Fabric-only reset-stack roots so nested bodies retained their absolute physics poses.
  Transform freshness no longer depended on the physics-step counter;
  ``RenderContext.reset_scene_state_cadence`` remained available for geometry updates.
  ``SimulationContext.fabric_cfg`` declared the shared native Fabric stage/device without allocating bindings.
* Used native Warp structs for Fabric transform bindings, relying on the project-managed Warp
  dependency selected by Isaac Lab's Kit launch configuration.

Deprecated
^^^^^^^^^^

* Deprecated ``isaaclab.renderers.render_context.RENDER_PROFILE_SCOPE``; use
  :data:`~isaaclab.benchmark.stepping.RENDER_PROFILE_SCOPE` instead.

Removed
^^^^^^^

* **Breaking:** Removed ``CameraRenderSpec.camera_path_relative_to_env_0``. Remove this argument
  from render-spec constructors and use the absolute paths in ``camera_prim_paths`` instead.
  OVRTX derived cloned camera paths from the authored source camera internally.

Fixed
^^^^^

* Fixed ``--visualizer newton`` (the deprecated alias for ``newton_gl``) always raising
  ``RuntimeError: Explicitly requested visualizer(s) [...] could not be configured`` even though it
  resolved successfully. :meth:`SimulationContext._resolve_visualizer_cfgs` compared the raw,
  possibly-aliased CLI string against the resolved config's canonical ``visualizer_type``, which
  never matched for an aliased request.
* Fixed :func:`~isaaclab.utils.math.unproject_depth` building homogeneous pixel coordinates as
  ``(1, u, v)`` instead of ``(u, v, 1)``, which returned wrong points and turned the first image row
  into ``inf``/``nan``. This also affected :func:`~isaaclab.sensors.camera.utils.create_pointcloud_from_depth`
  and :func:`~isaaclab.sensors.camera.utils.create_pointcloud_from_rgbd`.
* Fixed :func:`~isaaclab.sensors.camera.utils.create_pointcloud_from_rgbd` raising a ``TypeError`` when
  ``rgb`` is a color tuple or ``None``.
* Fixed :func:`~isaaclab.utils.math.quat_slerp` negating the caller's ``q2`` tensor in place when
  taking the shorter arc.
* Fixed :func:`~isaaclab.utils.sensors.convert_camera_intrinsics_to_usd` not warning about aperture
  offsets when the principal point is left of or above the image center.
* Fixed :meth:`~isaaclab.utils.datasets.HDF5DatasetFileHandler.create` failing when ``file_path`` is a
  bare file name without a directory.
* Fixed the built-in :class:`~isaaclab.terrains.MeshRepeatedBoxesTerrainCfg`,
  :class:`~isaaclab.terrains.MeshRepeatedCylindersTerrainCfg`, and
  :class:`~isaaclab.terrains.MeshRepeatedPyramidsTerrainCfg` raising ``ValueError`` with their default
  ``object_type``. The resolvable ``"module:function"`` default was looked up as ``make_<object_type>``
  instead of being called.
* Fixed :func:`~isaaclab.sim.schemas.modify_articulation_root_properties` looking up the existing fixed
  joint on the current stage instead of the ``stage`` argument when ``fix_root_link`` is set.
* Fixed :func:`~isaaclab.sim.utils.queries.find_global_fixed_joint_prim` raising ``AttributeError`` for an
  :class:`pxr.Sdf.Path` argument.
* Fixed :class:`~isaaclab.sim.converters.MeshConverter` raising ``ValueError`` for mesh file names with
  more than one dot.
* Fixed ``DelayBuffer.set_time_lag`` subset updates to accept both supported integer dtypes.


27.0.1 (2026-09-23)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``DelayBuffer.set_time_lag`` leaving invalid per-batch delays in the buffer by validating requested
  values before assignment, without cloning the live lag tensor.
* Fixed ``isaaclab --editor`` failing or writing invalid JSON when the interpreter path contained
  backslashes. The interpreter path in ``.vscode/settings.json`` was JSON-encoded.
* Removed the deprecated Black, Flake8, and Jedi settings from the fallback VS Code settings
  generated by ``isaaclab --editor`` in favor of Ruff.
* Fixed :class:`~isaaclab.envs.utils.video_recorder_cfg.VideoRecorderCfg` accepting clip schedules the
  recorder cannot honor. Environment config validation now rejects a non-positive ``video_length`` or
  ``frame_stride`` and a negative ``video_interval`` or ``step_offset`` instead of silently writing
  one-frame clips, dividing by zero, or recording nothing.


27.0.0 (2026-09-22)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``isaaclab list_envs`` to list registered environments and optional presets. From a downstream project,
  the command automatically limits its output to tasks declared by the nearest ``pyproject.toml``; pass ``--all``
  to list every installed task or ``--keyword`` to select task ids explicitly.
* Added a ``Blank`` initial-content option to the external project generator. Blank projects contain packaging,
  task discovery, tests, and development tooling without the cart-pole example files.
* Added a package-relative asset directory and path constant to external projects so project-owned USD files can be
  referenced consistently from editable checkouts and installed wheels.
* Added an opt-in ``--non_interactive`` template-generator mode with validated arguments for project metadata, initial
  content, workflows, RL libraries, algorithms, and the optional Isaac Sim UI extension.
* Added declarative ``cloning_contexts`` to renderer and visualizer configurations and routed their representations
  through the shared clone plan. Visualizers were constructed before cloning and initialized after physics was ready.

Changed
^^^^^^^

* **Breaking:** Changed :class:`~isaaclab.sim.SimulationContext` to reject construction while a
  context already exists, instead of returning it and discarding the requested configuration.
  This includes no-argument construction and reusing the same configuration. Use
  :meth:`~isaaclab.sim.SimulationContext.instance` to retrieve the live context, or call
  :meth:`~isaaclab.sim.SimulationContext.clear_instance` before constructing a replacement.
* Required ``newton-usd-schemas>=0.5.0`` and exposed the Newton schemas before
  OpenUSD initializes its schema registry.
* **Breaking:** Made camera intrinsic setters update runtime device buffers without authoring USD.
  USD calibration was imported once at initialization; active calibration became independent of USD
  edit targets and layer composition. To persist calibration, configure
  ``PinholeCameraCfg.from_intrinsic_matrix`` when spawning cameras instead of exporting runtime USD.
* Added ``BaseRenderer.update_camera_intrinsics`` for device calibration updates independently of
  pose updates. Custom renderers must implement this method to support runtime calibration changes.
* Built initial calibration with NumPy and uploaded it without compiling runtime calibration
  kernels. Isolated those kernels from pose initialization so compilation occurred only on the
  first runtime update. Subsequent conversion, selection, and duplicate-index handling reused
  Warp kernels on the camera device without matrix or index batch readbacks. Accepted NumPy,
  Torch, and Warp matrices; host inputs were uploaded before runtime updates. OpenCV calibration,
  synchronous scalar validation, and the centered, square-pixel projection were preserved.

Removed
^^^^^^^

* **Breaking:** Removed ``RenderContext.get_renderer`` and consolidated renderer ownership in the simulation backend
  registry. Replace ``sim.render_context.get_renderer(renderer_cfg)`` with
  ``sim.get_or_create_backend(renderer_cfg)``. ``RendererCfg`` extended ``BackendCfg``; ``RenderContext`` retained
  rendering lifecycle coordination without a separate renderer cache or ownership. Use ``sim.render_context``
  instead of constructing a standalone ``RenderContext()``, whose constructor now requires the simulation registry.

Fixed
^^^^^

* Fixed external projects to forward the complete set of optional extras from the active Isaac Lab package, including
  visualizer extras such as ``rerun`` and ``viser`` and the aggregate ``all`` extra.
* Fixed mixed single-agent and multi-agent generation to include compatible agent configurations for both workflows.
* Fixed project environment discovery for entry-point references that use ``module:object`` syntax.
* Rejected intrinsic matrix shape, batch-cardinality, and index errors before changing any camera.
  Repeated camera indices retained the last matrix in the batch.


26.0.0 (2026-09-21)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.envs.mdp.rewards.survival_success_rate`, :func:`~isaaclab.envs.mdp.rewards.terminated_penalty`
  and :func:`~isaaclab.envs.mdp.rewards.joint_pos_target_l2` reward terms, previously duplicated across the cartpole,
  locomotion and DR-legs task packages.
* Added :class:`~isaaclab.envs.mdp.curriculums.DifficultyScheduler` and
  :func:`~isaaclab.envs.mdp.curriculums.initial_final_interpolate_fn` for adaptive domain randomization curricula,
  previously local to the lift task package. The scheduler reads the success flag from the reward term named by the new
  ``success_term_name`` parameter (default ``"success"``).
* Added ``RendererCfg.supported_output_types()`` and recursive configclass validation so every ``CameraCfg`` detects
  renderer/data-type incompatibilities without task-specific guards, starting the simulator, or importing renderer
  implementations.

Changed
^^^^^^^

* **Breaking:** Simplified native resource registration to ``sim.get_or_create_backend(backend_cfg)``.
  Move constructor inputs into a ``BackendCfg`` whose ``class_type`` constructs the resource from cfg;
  equal configurations of the same concrete type shared one resource. Registered cfgs were retained
  without copying; finalize them before registration and treat them as read-only. Release a resource
  with ``sim.close_backend(backend)`` using its object identity, not its configuration.
  Replace resource ``clear()`` methods with ``close()``.
* **Breaking:** Separated clone contexts from native ownership. Replace clone-context registration
  through ``get_or_create_backend(Context, ...)`` with ``sim.clone_contexts[Context] = Context(...)``.
* Added ``field(metadata={"copy": False})`` support to ``configclass`` for borrowed native inputs.
  Construction, ``copy()``, and ``replace()`` preserved these references without changing the
  independent copying of ordinary configuration fields.

Fixed
^^^^^

* Clarified that binary joint and surface-gripper actions use ``True`` or non-negative values to open
  and ``False`` or negative values to close.
* Fixed :func:`~isaaclab.envs.multi_agent_to_single_agent` to expose the terminal observations that
  :class:`~isaaclab.envs.DirectMARLEnv` captures per agent (``extras[agent]["final_obs"]``, see
  :attr:`~isaaclab.envs.DirectMARLEnvCfg.compute_final_obs`) as the concatenated single-agent
  ``extras["final_obs"]`` entry, so single-agent RL wrappers bootstrap time-outs of converted multi-agent tasks
  correctly. The converted environment now also exposes :attr:`extras` like :class:`~isaaclab.envs.DirectRLEnv`.
* Fixed the ``-t``, ``--new``, and ``--docker`` CLI commands exiting with code 0 when their
  underlying Python command failed.


25.0.0 (2026-09-20)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Changed :class:`~isaaclab.assets.AssetBaseCfg` to construct an authoring-only
  :class:`~isaaclab.assets.Asset` by default, so every asset cfg now uses ``cfg.class_type(cfg)``.
  :attr:`~isaaclab.scene.InteractiveScene.extras` now contains these assets instead of their cfgs;
  access the original configuration through ``asset.cfg`` and the spawned prim through ``asset.prim``.
* **Breaking:** Changed :func:`~isaaclab.cloner.clone_plan_from_env_0` to accept a
  :class:`~isaaclab.cloner.CloneCfg` and a flat asset-cfg sequence, publish the plan before asset
  construction, and require :func:`~isaaclab.cloner.replicate` to dispatch that active plan.
  ``REPLICATION_QUEUE`` and ``queue_replication`` were removed; pass the declared clone cfg and
  complete flat asset/sensor manifest. Use :class:`~isaaclab.cloner.ReplicateSession` for heterogeneous layouts.
* Changed Direct environments to construct ``cfg.scene.class_type(cfg.scene)`` before the optional
  ``_setup_scene`` hook. Declare normal Direct-workflow assets and sensors on ``cfg.scene`` so
  :class:`~isaaclab.scene.InteractiveScene` owns their construction and clone lifecycle.
* Changed the core package's own physics-schema configuration call sites to the composable schema
  fragments (:class:`~isaaclab.sim.schemas.UsdPhysicsRigidBodyCfg`,
  :class:`~isaaclab.sim.schemas.UsdPhysicsCollisionCfg`, :class:`~isaaclab.sim.schemas.MassCfg`, and
  the ``isaaclab_physx`` counterparts) instead of the inheritance-based ``*PropertiesCfg`` classes.
  The legacy classes continue to work, so no configuration written against them needs to change.
* Changed the announced removal release in deprecation warnings, docstrings and forwarding-shim
  messages to ``3.1``, so every deprecated symbol names the same release. Some notices said
  ``4.0`` and others ``5.0``, leftovers from earlier numbering, so a deprecated class and the
  shim or alias forwarding to it could advertise different removals. No symbol was added,
  renamed or removed.
* Updated PyTorch to 2.12 and torchvision to 0.27. This includes PyTorch's fix for CUDA device
  enumeration during lazy initialization when the CUDA runtime exposes fewer devices than NVML. All supported
  platforms use CUDA 13.0 wheels to support Blackwell GPUs. This requires NVIDIA driver 580.65.06 or newer on
  Linux, or 580.88 or newer on Windows. The cuRobo image build uses CUDA 13.0 and accommodates PyTorch 2.12's
  C++20 extension toolchain.

Deprecated
^^^^^^^^^^

* Deprecated IO descriptor APIs. They remain available for compatibility and
  will be removed in Isaac Lab 3.2. Use the LEAPP export workflow for supported
  RSL-RL/PyTorch deployments.
* Deprecated the inheritance-based schema cfg classes in favor of the single-namespace schema
  fragments. Each class now raises a ``DeprecationWarning`` on instantiation and will be removed in
  3.2. The warning names *every* fragment the class's fields need, so following it does not drop
  authored properties. Replace :class:`~isaaclab.sim.schemas.MassPropertiesCfg` with
  :class:`~isaaclab.sim.schemas.MassCfg`; :class:`~isaaclab.sim.schemas.RigidBodyBaseCfg` with
  ``[UsdPhysicsRigidBodyCfg(...), PhysxRigidBodyCfg(...)]``;
  :class:`~isaaclab.sim.schemas.CollisionBaseCfg` with
  ``[UsdPhysicsCollisionCfg(...), PhysxCollisionCfg(...)]``;
  :class:`~isaaclab.sim.schemas.JointDriveBaseCfg` with
  ``[UsdPhysicsDriveCfg(...), PhysxJointCfg(...)]``;
  :class:`~isaaclab.sim.schemas.ArticulationRootBaseCfg` with
  :class:`~isaaclab_physx.sim.schemas.PhysxArticulationCfg`; and
  :class:`~isaaclab.sim.schemas.MeshCollisionBaseCfg`,
  :class:`~isaaclab.sim.schemas.BoundingCubePropertiesCfg` and
  :class:`~isaaclab.sim.schemas.BoundingSpherePropertiesCfg` with
  :class:`~isaaclab.sim.schemas.UsdPhysicsMeshCollisionCfg`. Spawner slots accept fragments
  directly, so ``rigid_props=RigidBodyBaseCfg(...)`` becomes
  ``rigid_props=[UsdPhysicsRigidBodyCfg(...), PhysxRigidBodyCfg(...)]``. Three legacy fields have no
  fragment and move to the spawner cfg instead: ``fix_root_link``, ``ensure_drives_exist`` (both
  also forwarded as arguments of
  :func:`~isaaclab.sim.schemas.apply_articulation_root_properties` and
  :func:`~isaaclab.sim.schemas.apply_joint_drive_properties`) and ``mesh_collision_property``, which
  becomes the spawner's ``mesh_collision_props`` slot. Deformable cfgs are unaffected.
* Deprecated the ``define_*`` and ``modify_*`` schema writers in favor of the fragment-based
  ``apply_*`` writers, which take a prim-path expression and a list of fragments. Each writer now
  raises a ``DeprecationWarning`` when called and will be removed in 3.2. Replace
  ``define_rigid_body_properties`` / ``modify_rigid_body_properties`` with
  :func:`~isaaclab.sim.schemas.apply_rigid_body_properties`, and likewise for the collision, mass,
  articulation-root, joint-drive, mesh-collision and tendon families. Internal delegation bypasses
  the warning wrapper so each public call warns once. Use ``inspect.unwrap(writer)`` to access the
  raw per-prim writer; ``modify_*.__wrapped__`` now retains subtree traversal. The deformable writers
  are unaffected.
* Reworded the deprecation notices on the previously deprecated ``*PropertiesCfg`` schema aliases
  to point at the new fragment replacements instead of the intermediate split classes, so the
  whole legacy schema cfg surface is documented to be removed in the same release as the classes
  it forwards to. The material and tendon aliases are unaffected.

Fixed
^^^^^

* Fixed the ``isaaclab -d`` / ``./isaaclab.sh -d`` documentation build failing with
  ``No module named sphinx``. The command resolved its environment from the ``test`` extra,
  which does not provide the Sphinx toolchain; it now uses the ``dev`` extra that declares it.
* Fixed excessive operational-space controller efforts near kinematic singularities by selectively damping
  poorly conditioned task-inertia directions and using the same damping for full-inertia posture control.
  Added ``inertia_conditioning_thresholds`` to configure this transition. Actuator effort limits still
  need to be enforced separately.
  Avoided explicit inertia inverses and full-inertia posture projectors, and skipped eigendecomposition
  for task inertias whose conditioning was certified by a shifted Cholesky factorization.
* Fixed zero-dimensional Direct MARL state-space configuration to disable centralized state.


24.2.4 (2026-09-18)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed operational-space controller velocity feedback to use the same link origins as the end-effector pose and
  Jacobian in the action term and integration tests.


24.2.3 (2026-09-17)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the pinned Newton version from ``1.6.0rc1`` to the final ``1.6.0`` release. No user
  action is required; new environments now resolve the stable release instead of the release candidate.

Fixed
^^^^^

* Updated Starlette to 1.3.1 or newer to address current security advisories and aligned aiohttp with the
  Isaac Sim 6.1 dependency selection. No migration is required.
* Pinned the PyTorch stack in the published package dependencies so downstream projects no
  longer selected newer, untested builds when installing the Isaac Lab wheel.


24.2.2 (2026-09-16)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated Transformers to 5.10.4 and preserved Theia feature-model loading under Transformers 5.
* Removed the RL-Games extra and the Robomimic dependency from the published Isaac Lab wheel
  metadata because their pinned versions do not provide package-index wheels. Install Isaac Lab
  from a source checkout to use the ``rl-games`` or ``mimic`` source extras for these integrations.
* Restricted Newton actuator metadata authoring to TorchScript network archives. Convert legacy pickled actuator
  checkpoints to TorchScript before using them with ``ActuatorNetMLPCfg`` or ``ActuatorNetLSTMCfg``.

Deprecated
^^^^^^^^^^

* Deprecated ``isaaclab.sh``. It will be removed in Isaac Lab 3.1; use ``uv run isaaclab`` instead.

Fixed
^^^^^

* Updated the GitPython, Pillow and PyArrow dependency selections and the
  container Git LFS executable to address security findings.
* Fixed ``--video`` training continuously updating PhysX Fabric and the capture-only Kit visualizer
  between recording windows. Physics transforms are now synchronized on demand before each captured frame.


24.2.1 (2026-09-12)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a synchronized timer around the renderer call inside
  :meth:`~isaaclab.renderers.render_context.RenderContext.render_into_camera`, gated by the ``ISAACLAB_RENDER_PROFILE``
  environment variable, so any rendering backend can be profiled through the same scope name
  (:data:`~isaaclab.renderers.render_context.RENDER_PROFILE_SCOPE`). When enabled, each render prints its elapsed
  time to the log.

Changed
^^^^^^^

* Allowed the shared generalized-force ordering kernel to omit direction signs for backends that already returned
  forces in the public joint basis. Callers supplying direction signs retained their existing behavior.


24.2.0 (2026-09-11)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``isaaclab leapp export`` as the unified LEAPP policy export entry point.
* Added ``isaaclab leapp deploy`` as the installed LEAPP deployment entry point.

Changed
^^^^^^^

* Updated the default ground plane to a metric off-white and grey checker with NVIDIA-green landmarks every 2 m,
  with its roughness map authored for renderers that support PBR textures.
* Added the shared ``VisualizerCfg.background_color`` setting with a solid sky-blue default.
* **Breaking:** Removed ``scripts/reinforcement_learning/leapp/deploy.py``. Use
  ``isaaclab leapp deploy --task <TASK> --pipeline <PIPELINE_YAML>``; the old
  ``--leapp_model`` option was replaced by ``--pipeline``.
* Changed :attr:`~isaaclab.sim.SimulationCfg.use_newton_actuators` to ``True`` by default so
  supported explicit actuator models use the native Newton actuator path. Set it to ``False``
  to restore the deprecated Isaac Lab execution path.

Fixed
^^^^^

* Fixed benign ``[omni.rtx] FindAppliedAPIPrimDefinition(...) returned nothing`` /
  ``Could not find UsdPrimDefinition for 'OmniRtx...API'`` error logs printed the first time
  the ``newton_rtx`` visualizer opens its render product with ``physics=ovphysx`` by registering
  the OVRTX schemas before physics initializes USD.
* Disabled Kit's overlapping editor grid and camera axis by default so they do not obscure the ground-plane material.
* Fixed play benchmarks failing on ``DirectMARLEnv`` tasks by creating and converting environments
  with the same backend-specific rules as training.


24.1.2 (2026-09-10)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed SKRL training and playback benchmarks to use the canonical task config and report its ``agent.class``.
* Updated the Isaac Sim and standalone asset converter dependencies, Docker image default, and
  installation guidance to 6.1. Recreate or resynchronize environments that install the
  ``isaacsim`` or ``importers`` extras.

Fixed
^^^^^

* Fixed ``SceneDataProvider`` allocating transform and geometry buffers on Warp's process-global
  default device. Allocations now follow the device of the publication they consume.
* Selected the configured PyTorch and Warp process device in ``SimulationContext`` before
  constructing physics, rendering, and visualization backends.
* Fixed ``uv run`` inside the kit-less Docker image resolving its own environment at
  ``/workspace/isaaclab/.venv`` instead of the one the image ships. Commands such as
  ``uv run isaaclab train ...`` reinstalled the entire locked dependency set and, when the
  source tree was mounted from the host, failed with
  ``could not create '<package>.egg-info': Permission denied``.
* Initialized an already-imported PyTorch CUDA runtime before Kit startup so deferred capability checks do not retain
  stale device indices when Kit filters the GPUs available to its Vulkan backend.
* Fixed :class:`~isaaclab.controllers.OperationalSpaceController` using ``pose_abs`` target quaternions
  without normalizing them. Unnormalized policy outputs scaled the orientation error and the commanded
  efforts by the quaternion norm. Targets are now normalized, and degenerate (zero or non-finite)
  quaternions fall back to the current end-effector orientation, matching the absolute-pose handling of
  :class:`~isaaclab.controllers.DifferentialIKController`.
* Fixed ``isaaclab.utils.configclass`` resolving to either the sub-module or the
  :func:`~isaaclab.utils.configclass.configclass` decorator depending on which one happened to be
  imported first. ``from isaaclab.utils import configclass`` could return the sub-module, making
  ``@configclass`` fail with ``TypeError: 'module' object is not callable``, and resolving the
  decorator first left the sub-module unreachable as an attribute of :mod:`isaaclab.utils`. The
  sub-module is now callable, so the decorator, ``import isaaclab.utils.configclass as ...`` and
  dotted attribute access all work regardless of import order. No migration is needed.


24.1.1 (2026-09-09)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the ``reshape_tiled_image`` Warp kernel to index the tiled image buffer as a 3D array
  of shape (num_tiles_y * image_height, num_tiles_x * image_width, num_channels) instead of a
  flattened 1D array. This keeps every array dimension within Warp's per-dimension size limit, so
  large environment counts and camera resolutions no longer overflow a single flattened dimension.

Fixed
^^^^^

* Fixed VS Code and Cursor import resolution for source, editable, wheel, and Isaac Sim binaries installations.
  Replaced ``isaaclab --vscode`` and ``python -m isaaclab --generate-vscode-settings`` with
  ``uv run isaaclab --editor``.
* Flattened multi-dimensional frozen-encoder outputs so they satisfy the observation-term contract and can be used
  by MLP policies such as the Cartpole Theia-Tiny feature policy.
* Fixed the :class:`~isaaclab.envs.utils.video_recorder.VideoRecorder` Kit/Newton cubric
  warning being logged on every captured frame, which flooded the terminal during
  ``--video`` runs (roughly one line per frame for the whole clip). The warned-about
  condition is fixed configuration state, so the message is now emitted once per
  recorder, matching the existing once-only behavior of the frame-capture error path.
* Documented ``"normals"`` as a valid value for
  :attr:`~isaaclab.visualizers.VisualizerCfg.streaming_gt_types`. It was already accepted by
  :data:`~isaaclab.envs.utils.camera_colorizer.SUPPORTED_GT_TYPES` and advertised on the
  visualization docs page, but missing from the field's own docstring.


24.1.0 (2026-09-08)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the ``rsl_rl``, ``rl_games`` and ``sb3`` benchmark train and play entrypoints not passing
  ``agent_library`` to :func:`~isaaclab_tasks.utils.setup_preset_cli`, which disabled preset-based
  ``--agent`` selection and the registered-agent help listing for those backends. Only the ``skrl``
  entrypoints wired it.
* Fixed :meth:`~isaaclab.sensors.contact_sensor.BaseContactSensor.compute_first_contact` and
  :meth:`~isaaclab.sensors.contact_sensor.BaseContactSensor.compute_first_air` silently missing
  touchdowns and lift-offs once the simulation had run for a few seconds (issue #7283). Their
  ``abs_tol`` argument now defaults to ``None``, which resolves to half the sensor update interval
  instead of a fixed ``1e-8``. The old value was around 100x smaller than the float32 rounding
  error of the sensor clock, so most transitions were dropped. Callers that relied on the previous
  behavior can pass ``abs_tol=1e-8`` explicitly.
  Both methods now also refresh outdated sensor buffers before comparing, so a sensor with
  ``history_length=0`` no longer reports the previous step's transitions when it is queried before
  its data is read.
* Fixed ``Se3SpaceMouse`` cleanup raising an exception when device initialization failed before
  starting its listener thread.


24.0.0 (2026-09-07)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Published :class:`~isaaclab.cloner.ReplicateSession` plans on entry and dispatched
  them on exit. Empty :class:`~isaaclab.scene.InteractiveScene` configurations now author only
  ``env_0``; direct workflows must finish setup with :func:`~isaaclab.cloner.clone_plan_from_env_0`
  and :func:`~isaaclab.cloner.replicate`.


23.1.0 (2026-09-06)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.envs.mdp.actions.FixedTendonPositionAction`, an action term that commands
  an articulation's fixed tendons. Tendons have their own index space, so a joint action term cannot
  reach them; pair the two terms to cover a robot whose motors drive both.

* Added :meth:`~isaaclab.assets.articulation.BaseArticulation.set_fixed_tendon_position_target_index`,
  so a tendon position target can be commanded without the caller knowing which physics engine is
  running.

Fixed
^^^^^

* Fixed :class:`~isaaclab.devices.Se2SpaceMouse` and :class:`~isaaclab.devices.Se3SpaceMouse` failing with
  ``No device found by SpaceMouse`` when a supported 3Dconnexion device was connected. Detection matched the
  HID product string exactly, which the ``libusb`` backend bundled in the ``hidapi`` wheels leaves empty
  unless the process may open the USB node. Directly attached devices are now matched by their USB vendor
  and product ids, with the product string kept as a fallback, and the errors raised when a device cannot be
  found or opened name the enumerated devices and the required permissions.
* Fixed SpaceMouse discovery giving up when the first supported device could not be opened. Discovery now
  continues to the remaining devices and only reports the open failures if none of them could be opened.
* Added the USB identifier of the 3Dconnexion SpaceNavigator, so the device added in :github:`7544` is also
  detected when the HID backend cannot read its product string.
* Fixed the ``us`` Asset Region Profile and all shipped Kit experiences to share the production asset root.
* Restored :class:`~isaaclab.envs.LeappDeploymentEnv` as a public ``isaaclab.envs`` export.


23.0.0 (2026-09-05)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``MeshCfg.edge_refinement``, defaulting to ``4.0``, to control surface mesh resolution for deformable
  primitives and the automatically generated tetrahedral mesh resolution for closed volume deformables. It is ignored
  when ``deformable_props`` is None, since rigid primitive collision approximations are invariant to surface
  subdivision.
* Added OVPhysX backend support to :class:`~isaaclab.envs.mdp.events.randomize_rigid_body_collider_offsets`.
  The term previously fell through to the PhysX implementation on OVPhysX and raised ``AttributeError``
  during environment construction, because :class:`~isaaclab_ov.sim.views.OvPhysxView` has none of the
  PhysX ``root_view`` offset accessors. Rest and contact offsets are now written per collision shape through
  the asset's view. An unrecognised physics manager now raises ``ValueError`` naming the backend instead of
  silently selecting the PhysX implementation.
* Added the ``us`` asset region profile and ``configure_asset_region_profile()`` initializer.

Changed
^^^^^^^

* **Breaking:** Routed clone backends through one :class:`~isaaclab.cloner.ClonePlan` using its
  ``context_rows`` mapping. Replace ``UsdReplicateContext.queue(...)`` or
  ``queue_mapping(...)`` followed by ``replicate()`` with
  ``UsdReplicateContext.replicate(plan)``. Standalone callers can use
  :func:`~isaaclab.cloner.usd_replicate`. Removed the former ``stage`` argument from
  :func:`~isaaclab.cloner.replicate` and :class:`~isaaclab.cloner.ReplicateSession`.
  Custom ``cloning_contexts`` must be registered with
  ``sim.get_or_create_backend(ContextType, ...)`` before dispatch; built-in physics managers
  register their own context. Changed clone-plan arrays, grid transforms, and clone strategies
  to NumPy and removed their ``device`` arguments, including ``CloneCfg.device``. Changed
  :func:`~isaaclab.cloner.usd_replicate` to accept NumPy arrays instead of tensors. Convert an
  array to a runtime tensor only where its consuming component requires one.
* Changed ``MeshCuboidCfg.edge_refinement``, added in 15.6.0 and now generalized to ``MeshCfg.edge_refinement``, to
  apply only when ``deformable_props`` is set. Rigid primitives are no longer subdivided; their surface and collision
  approximation are unaffected, since subdivision only inserted coplanar vertices. Callers relying on a denser rigid
  visual mesh must supply their own mesh asset.
* Changed generated projects to use the Newton backend without Isaac Sim by default. Use the ``isaacsim``, ``ov``,
  ``ovphysx``, or ``ovrtx`` uv extra when running a generated project that needs the corresponding optional backend.
* Added pytest and the standard test-marker configuration to generated projects, and allowed lazy-export ``.pyi``
  files in their Ruff configuration.
* Prioritized the manager-based workflow, RSL-RL, and PPO as the first applicable template generator choices.
* Aligned external projects with the canonical single-project uv ``src`` layout, separated package, task-family, and
  robot configuration names, added a registration test, and made Isaac Sim UI extension files opt-in.
* Changed :attr:`~isaaclab.actuators.DCMotorCfg.saturation_effort` to accept a joint-name-pattern
  dictionary in addition to a scalar. Joints in one actuator group that sit behind different gear
  reductions can now be given their own stall torque, which previously required splitting them into
  separate actuator groups. Existing scalar configurations are unaffected.
* Changed the pinned Newton version from ``1.5.1`` to ``1.6.0rc1``, the first release carrying
  `newton#4017 <https://github.com/newton-physics/newton/pull/4017>`_, which makes
  ``ArticulationView`` generic over custom frequencies. Reading a MuJoCo actuator attribute such
  as ``mujoco.actuator_trntype`` through an articulation view previously raised *"has custom
  frequency 'mujoco:actuator' which is not supported by ArticulationView"*.
* Changed ``warp-lang`` from ``1.16.0`` to ``1.17.0`` and ``mujoco``/``mujoco-warp`` from
  ``3.11.0`` to ``3.12.0``, which Newton ``1.6.0rc1`` requires.
* Renamed the China profile selector from ``ISAACSIM_STORAGE_PROFILE`` to
  ``ISAACSIM_ASSET_REGION_PROFILE``.

Removed
^^^^^^^

* Removed ``MeshRectangleCfg.resolution``. Deformable callers must use ``MeshCfg.edge_refinement`` to bound surface
  edge length relative to the bounding-box diagonal. Rigid rectangles are now spawned as two triangles.

Fixed
^^^^^

* Fixed Docker installs leaving dangling package links in expanded Isaac Sim prebundles.
* Fixed function and class-based observation modifiers failing after a configuration dictionary round-trip.
* Fixed :attr:`~isaaclab.envs.mimic_env_cfg.DataGenConfig.max_num_failures` being ignored. The field
  documented a cap on failed generation attempts but was never read, so a run with
  :attr:`~isaaclab.envs.mimic_env_cfg.DataGenConfig.generation_guarantee` enabled retried without
  bound on a task with a low success rate. Its default is now ``None`` (no limit) and setting it to
  an integer stops generation once that many attempts have failed.
* Fixed the new project template generator in uv environments that do not include the ``pip`` module by declaring
  Jinja as an Isaac Lab dependency and using the existing Rich dependency for interactive prompts.
* Fixed :func:`isaaclab.utils.images.normalize_camera_image` returning non-colorized
  ``"semantic_segmentation"`` unchanged. Such output is an ``int32`` label map on every renderer,
  and feeding it to a convolution raised ``Input type (int) and bias type (float) should be the
  same``. It is now cast to ``float32``; label ids carry no scale, so they are not rescaled.
  Colorized (``uint8`` RGBA) segmentation keeps its existing ``(x / 255) - mean`` normalization.
* Fixed the :class:`~isaaclab.sensors.BasePva` documentation stating that accelerations may be
  computed by numerically differentiating velocities and that accuracy depends on the physics
  timestep. Every backend now reads accelerations directly from the solver.
* Fixed detection of legacy 3Dconnexion SpaceNavigator devices in the SpaceMouse interface.
* Fixed ``--anim_recording_enabled`` silently running forever without saving an animation when the active
  physics backend is not PhysX. The OVD Recorder now raises a clear error at simulation startup naming the
  active backend and instructing the user to select the PhysX backend (for example, by appending
  ``physics=isaacsim_physx`` to the command line).


22.1.0 (2026-09-04)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a PEP 517 build target under ``tools/wheel_builder`` so package managers can install the aggregate Isaac Lab
  package directly from a Git source without duplicating Isaac Lab's dependency list downstream.
* Added ``net_forces_w`` as the total contact force (normal + friction), with matching history
  and filtered-matrix properties. PhysX and OVPhysX cannot compute a total force, so they
  return the corresponding normal-force quantity and warn.
* Added ``friction_forces_w`` as the aggregate friction force. PhysX and OVPhysX only provide
  filtered friction, so they return ``friction_force_matrix_w`` and warn.
* Added explicit aggregate and filtered normal and friction force contracts, including
  ``net_friction_forces_w_history`` and ``friction_force_matrix_w_history``.

Changed
^^^^^^^

* Changed the cuRobo Docker image to install from ``uv.lock`` into the virtual environment at
  ``/opt/isaaclab-venv``, matching the base image. Isaac Sim's site-packages is left untouched,
  so the image no longer deletes the prebundled torch, re-bootstraps ``pip`` afterwards, or
  uninstalls ``quadprog``. cuRobo itself is still built from its pinned commit against the
  environment's torch.
* Changed the Docker images to install from ``uv.lock`` into a virtual environment at
  ``/opt/isaaclab-venv`` instead of into Isaac Sim's own site-packages, leaving the shipped
  Isaac Sim environment untouched and applying ``[tool.uv] override-dependencies``.
* Changed the ``teleop`` extra to carry only the teleop stack; Isaac Sim is no longer bundled
  with it. Environments that already provide Kit, such as the container images, no longer
  install a second copy of it. Install ``--extra teleop,isaacsim`` to get the Isaac Sim wheel
  as before.
* Renamed the ``test`` extra to ``dev``, which still carries the test suite plus the
  documentation toolchain. Use ``--extra dev`` where ``--extra test`` was used to build docs.
* Changed the ``test`` extra to carry the test suite alone, without the documentation
  toolchain, so the container images can install it without shipping Sphinx and its
  GPL-3.0-or-later ``docutils`` dependency.
* Extended :func:`~isaaclab.sim.schemas.apply_fixed_tendon_properties` to target both
  ``PhysxTendonAxisRootAPI`` and ``PhysxTendonAxisAPI`` instances, allowing backend fragments to
  configure whole fixed tendons and their individual joint-axis contributions separately.

Fixed
^^^^^

* Fixed ``isaaclab.sh`` and the ``isaaclab`` CLI rejecting a virtual environment that was created on
  a downloaded Isaac Sim package's own Python. Such an environment reuses that interpreter, so Kit's
  extension modules load exactly as they do under the bundled Python; only environments supplying
  their own interpreter, such as conda, are still refused. Create one with
  ``uv venv --python _isaac_sim/kit/python/bin/python3``.
* Fixed :func:`~isaaclab.terrains.trimesh.mesh_terrains.star_terrain` failing with
  ``AttributeError: module 'numpy' has no attribute 'math'``. The function used the ``np.math``
  alias, which was removed in NumPy 2.0, and now uses the standard library ``math`` module instead.
* Fixed the Isaac Lab wheel to install core modules in a flat ``isaaclab`` package instead of
  exposing a nested source package through a modified package search path.
* Fixed the legacy fixed- and spatial-tendon writers authoring properties under the applied API
  type name. They now use the schema-owned ``physxTendon:<instance>:*`` namespace that PhysX reads.


22.0.0 (2026-09-03)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab.physics.PhysicsCfg.deterministic`, a backend-agnostic request for
  reproducible physics. Each physics manager translates it into its own settings when the
  simulation starts and raises when its configuration cannot provide the guarantee. A
  backend-specific determinism attribute set explicitly takes precedence.

Changed
^^^^^^^

* Changed the default ground plane to a warm-white hosted asset with NVIDIA-green 1 m grid lines.
  Its metric UVs now follow the requested plane size, and plane terrains bound the visual mesh to the
  environment grid while retaining an infinite collision plane.
  Set :attr:`isaaclab.sim.spawners.from_files.from_files_cfg.GroundPlaneCfg.color` to tint its
  diffuse component, or provide a custom USD path to replace the authored appearance. Existing
  generated terrains retain their dark material by default; explicitly set
  :attr:`isaaclab.terrains.terrain_importer_cfg.TerrainImporterCfg.visual_material` to ``None`` to
  leave a generated terrain without a bound visual material.
* Updated the China storage profile to the Isaac Sim 6.1 asset set. Check the 6.1 availability
  manifest before using mirrored assets.
* **Breaking:** Prevented downloaded Isaac Sim packages linked as ``_isaac_sim`` from running with conda, ``uv``,
  or ``venv`` environments. Use the Python bundled with the downloaded package, install Isaac Sim from pip in the
  virtual environment, or rerun ``uv run isaaclab --isaacsim_source PATH_TO_ISAAC_SIM`` for a live source build.

Fixed
^^^^^

* Fixed operational-space inertial decoupling failing when an environment had a singular task-space mass matrix.
* Fixed :func:`~isaaclab.sim.utils.resolve_paths` rewriting search-path asset identifiers, such as
  the MDL module ``OmniPBR.mdl``, into paths relative to the process working directory. Assets
  converted with ``--make-instanceable`` referenced a non-existent MDL module, so the renderer
  logged ``MDLC comp error: C120 could not find module`` and left their materials unresolved.
* Fixed the :class:`~isaaclab.envs.ManagerBasedEnv`, :class:`~isaaclab.envs.DirectRLEnv` and
  :class:`~isaaclab.envs.DirectMARLEnv` destructors emitting a spurious ``AttributeError: '...'
  object has no attribute '_is_closed'`` traceback when environment construction failed before
  initialization completed. The traceback was printed ahead of the real construction error.
* Fixed video recording overwriting existing clips when a new process writes to a non-empty output directory.
* Fixed :class:`~isaaclab.sim.views.UsdFrameView` rejecting legal ``float3``-typed
  ``xformOp:scale`` values while initializing a Fabric frame view.


21.0.1 (2026-09-02)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed interrupted and concurrent Git asset downloads leaving incomplete cache checkouts.


21.0.0 (2026-09-01)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Replaced ``SimulationContext.services`` and ``ServiceLocator`` with
  ``SimulationContext.get_or_create_backend()``, keyed by backend type. Backend integrations should
  construct or retrieve native resources with ``sim.get_or_create_backend(BackendType, ...)`` and
  may implement ``clear()`` for simulation-owned teardown; ``close()`` is not called by the registry.
* Standardized multi-GPU benchmark commands on the underscore suffix. Replace
  ``startup-multigpu``, ``runtime-multigpu``, and ``training-multigpu`` with
  ``startup_multigpu``, ``runtime_multigpu``, and ``training_multigpu``. The hyphenated forms
  remain available as deprecated aliases.

Fixed
^^^^^

* Fixed :attr:`~isaaclab.actuators.ActuatorBaseCfg.friction`,
  :attr:`~isaaclab.actuators.ActuatorBaseCfg.dynamic_friction`, and
  :attr:`~isaaclab.actuators.ActuatorBaseCfg.viscous_friction` docstrings describing the obsolete
  Isaac Sim 4.5 unitless-coefficient model. The fields are documented as efforts
  [N or N·m, depending on joint type] (coefficient [N·s/m or N·m·s/rad] for viscous friction),
  matching measured solver behavior, with a note on the PhysX hard-hold vs Newton soft-constraint
  difference.
* Fixed the Kit renderer not being restricted to a single GPU under ``--xr`` when a CUDA
  device is selected. The ``--/renderer/multiGpu/activeCudaGpus`` setting was only applied
  when ``multi_gpu`` was ``False``, which is set for distributed runs alone, so an XR session
  started with ``--device cuda:<n>`` left the renderer spanning every visible GPU while
  physics ran on the selected device. XR streams a single stereo swapchain that the CloudXR
  compositor imports, so the renderer is now pinned to the simulation device in that case.
  ``--xr`` without an explicit device still resolves to ``cpu`` and leaves the renderer
  selection to Kit, as before.
* Fixed environment arguments being overwritten after reopening an HDF5 dataset and leaking between datasets when
  reusing a file handler.


20.0.1 (2026-08-31)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed duplicate ``mjcPhysics`` schema registration during Kit visualizer startup while preserving
  schema discovery for both installed and source Isaac Sim runtimes.


20.0.0 (2026-08-30)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``create_if_missing`` to the fragment schema writers and matching spawner
  configuration flags (``mass_props_create_if_missing``,
  ``articulation_props_create_if_missing``, ``joint_drive_props_create_if_missing``)
  to apply a defining USD API to matched prims that do not carry it.

Changed
^^^^^^^

* **Breaking:** Changed the fragment schema writers (e.g.
  :func:`~isaaclab.sim.schemas.apply_rigid_body_properties`) to take a prim path
  expression instead of traversing the subtree of the input prim. A bare prim path now
  matches only that prim; pass ``f"{prim_path}(/.*)?"`` to recover the previous
  subtree-wide behavior. Zero matched targets now log a warning and return ``False``
  instead of raising ``ValueError`` on an invalid path.
* **Breaking:** Changed the spawner configuration fragment fields
  (e.g. :attr:`~isaaclab.sim.spawners.RigidObjectSpawnerCfg.rigid_props`,
  :attr:`~isaaclab.sim.spawners.from_files.FileCfg.articulation_props`) to take a
  mapping from target pattern to fragment list instead of a bare fragment or fragment
  list. Keys are regular-expression suffixes appended to the spawn prim, so a key
  carries its own leading ``/`` when it targets descendants: ``""`` is the spawn prim
  itself, ``"/[^/]+"`` its direct children, ``"/.*"`` all descendants, and ``"(/.*)?"``
  the spawn prim together with its descendants. Entries apply in insertion order, so on
  overlapping targets later entries override earlier ones per attribute. Pass
  ``{"(/.*)?": [...]}`` to recover the previous fragment-list behavior. A bare fragment or
  list of fragments is accepted as shorthand: on the shape and mesh spawners it targets the
  anchor prim, and on the file spawners it targets the spawn prim together with its
  descendants, keeping the reach the legacy nested writers had.
  Legacy single-cfg values are unaffected.
* **Breaking:** Changed the fragment schema writers to no longer apply their defining
  USD API implicitly on bare prims; pass ``create_if_missing=True`` instead. The file
  spawners keep doing so on the user's behalf for the bare-fragment shorthand when the
  spawn prim's subtree carries no prim with the family's defining API, so pointing
  :class:`~isaaclab.sim.spawners.from_files.UsdFileCfg` at an art asset that ships without
  physics schemas still turns it into a single body. For
  articulation roots, anchoring on the spawn prim needs an entry targeting it in
  :attr:`~isaaclab.sim.spawners.from_files.FileCfg.articulation_props` together with
  ``articulation_props_create_if_missing=True`` on the spawner configuration.
* **Breaking:** Changed :func:`~isaaclab.sim.schemas.apply_articulation_root_properties`
  to author on every matched articulation root, warning when they nest, instead of
  silently pruning nested roots; asset validity is the author's responsibility.

Removed
^^^^^^^

* **Breaking:** Removed the ``Renderer`` and ``Visualizer`` factory classes and
  ``VisualizerCfg.create_visualizer``. Concrete renderer and visualizer configs now declare
  ``class_type``; construct custom implementations as ``cfg.class_type(cfg)`` and acquire camera
  renderers through ``SimulationContext.render_context.get_renderer(cfg)``. Replaced the removed
  ``VisualizerCfg.get_visualizer_type()`` accessor with the ``visualizer_type`` field.

Fixed
^^^^^

* Fixed backend applied schemas being stranded on the former root link when a backend relocates
  an articulation root. Relocation resolved schemas through the USD schema registry, which cannot
  describe a schema a backend ships as an unregistered token, so the schema and its attributes were
  left behind. Backends now declare the pairing through
  :func:`~isaaclab.sim.schemas.register_articulation_root_companion`.

* Fixed :func:`~isaaclab.sim.schemas.apply_rigid_body_properties` and
  :func:`~isaaclab.sim.schemas.apply_mass_properties` only reaching the outermost
  schema-bearing prim on assets with nested rigid-body hierarchies (child links authored
  under their parent link prims, as produced by the URDF importer in Isaac Sim 6.0 and
  later). A whole-subtree target pattern (``{"/.*": [...]}``) reaches every carrier.


19.1.0 (2026-08-29)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Enabled the installed ``isaaclab`` command to run training, playback, dummy-agent, benchmark, and multi-GPU
  workflows without requiring an Isaac Lab source checkout, and added automatic discovery of downstream task packages.
* Updated the project generator to create task IDs without the legacy ``-v0`` suffix.
* Organized generated environments as task families with robot-specific configuration packages.

Changed
^^^^^^^

* Changed the Newton dependency pin from the ``release-1.5`` Git branch to the published
  ``newton[sim]==1.5.1`` PyPI release. Existing installations update automatically.

Fixed
^^^^^

* Fixed :meth:`~isaaclab.sensors.Camera.set_world_poses` and
  :meth:`~isaaclab.sensors.Camera.set_world_poses_from_view` leaving the camera data buffers
  (:attr:`~isaaclab.sensors.CameraData.pos_w` and orientation fields) stale when
  :attr:`~isaaclab.sensors.CameraCfg.update_latest_camera_pose` is disabled. Explicitly set poses
  are now written through to the data buffers; the flag continues to govern pose refresh for
  cameras moved by other means.


19.0.2 (2026-08-28)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``uv run --extra isaacsim,mimic`` Mimic annotation failing because the
  ``isaaclab-teleop`` package was missing from the ``mimic`` extra.


19.0.1 (2026-08-26)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added multi-GPU troubleshooting guidance for CUDA device ordering and NCCL P2P topology.
* Added kitless asset-root and CDN routing for the ``ISAACSIM_STORAGE_PROFILE=china`` profile.

Fixed
^^^^^

* Fixed ``LIVESTREAM=2`` (private WebRTC) failing to start the stream server on
  Windows 11 with ``NVST_R_INTERNAL_ERROR`` / ``NVST_R_INVALID_OPERATION``.
  ``AppLauncher`` now passes the required ``signalPort``, ``streamPort``, and
  ``streamType`` arguments when enabling ``omni.kit.livestream.app``, matching
  the configuration in ``isaacsim.exp.full.streaming.kit``.
* Fixed ``NVST_R_BUSY`` errors emitted after a WebRTC client connects when the
  OS resizes the application window. ``allowDynamicResize=true`` is now set for
  both ``LIVESTREAM=1`` and ``LIVESTREAM=2`` so the stream adapts to resolution
  changes instead of failing.


19.0.0 (2026-08-25)
~~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* **Breaking:** Removed late task-preset resolution from environment construction and the
  :func:`isaaclab.utils.resolve_cfg_presets` helper. Compose registered tasks with
  :func:`isaaclab_tasks.utils.resolve_task_config` or :func:`isaaclab_tasks.utils.parse_env_cfg`
  before constructing an environment.
* **Breaking:** Replaced ``run_config_from_presets`` with ``run_config_from_env_cfg`` in benchmark
  capture. Pass the concrete composed environment configuration instead of inferring backends from
  selector strings.


18.0.1 (2026-08-24)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed backend factory resolution raising before simulator initialization by using the team-confirmed ``newton``
  fallback when no ``SimulationContext`` exists.
* Fixed scene gravity randomization to honor configured distributions with PhysX and OvPhysX.


18.0.0 (2026-08-23)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab.cloner.ClonePlan.global_paths` to identify scene assets shared by every environment
  without representing them as replication rows.

Changed
^^^^^^^

* Changed :func:`~isaaclab.cloner.make_clone_plan`, :func:`~isaaclab.cloner.clone_plan_from_env_0`, and
  :class:`~isaaclab.cloner.ReplicateSession` to accept explicit ``global_paths`` tuples.

Fixed
^^^^^

* Fixed camera depth display normalization producing ``NaN`` values and suppressing finite depth contrast when
  no-hit pixels contain ``inf`` or ``NaN`` values.


17.0.0 (2026-08-22)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added scene-declared :class:`~isaaclab.assets.VisualMaterial` assets with shared or
  per-environment cloning, numeric GPU channel randomization, and part-level material bindings.
* Added kitless USD authoring for Preview Surface, OmniPBR, and OmniGlass materials.
* Added the ``--isaacsim_source`` CLI option, which incrementally builds Isaac Sim from a source checkout,
  links its live release tree into the repository as ``_isaac_sim``, and runs Python commands with
  the active environment through Isaac Sim's generated launcher. This avoided rebuilding and
  installing Python wheels after every incremental native build and left ``pyproject.toml`` and
  ``uv.lock`` unchanged.
* Added static Isaac Lab 3 and NVIDIA greetings to the loading screen, selected at random for each run.

Changed
^^^^^^^

* Changed the loading screen's wide layout to start at 130 columns rather than 120, giving the
  Isaac Lab 3 wordmark room to fit. Terminals between 120 and 129 columns now use the 80-column layout.
* **Breaking:** Changed the ``isaaclab[all]`` extra to exclude Isaac Sim. Install
  ``isaaclab[isaacsim]`` with the documented resolver overrides when Isaac Sim is required.
* **Breaking:** Moved the standalone URDF/MJCF importers from the base wheel to the
  ``isaaclab[importers]`` extra. Use the documented override command when installing it.

Fixed
^^^^^

* Fixed Newton actuator imports with the minimum Newton versions supported by the wheel.
* Fixed :func:`isaaclab.envs.mdp.image` so colorized semantic-segmentation observations are
  converted to normalized ``float32`` tensors when ``normalize=True``.


16.4.1 (2026-08-21)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added video recording to the RSL-RL, RL-Games, SKRL, and SB3 play benchmark adapters and populated
  :attr:`~isaaclab.benchmark.schema.PlayBundle.video_path` with the recording directory.

Changed
^^^^^^^

* **Breaking:** Camera configurations now raise an error when the active renderer cannot produce a requested
  data type, rather than silently omitting it. Remove unsupported types from ``CameraCfg.data_types`` or select
  a renderer that supports them.

Fixed
^^^^^

* Fixed the deprecated :class:`~isaaclab_physx.sim.schemas.ArticulationRootPropertiesCfg` /
  :class:`~isaaclab_physx.sim.schemas.PhysxArticulationRootPropertiesCfg` ``enabled_self_collisions``
  field silently no-oping under Newton. The legacy writer only authored
  ``physxArticulation:enabledSelfCollisions`` (via ``PhysxArticulationAPI``); Newton's schema
  resolver checks the native ``newton:selfCollisionEnabled`` attribute first and only falls back to
  the PhysX one when it is unauthored, so the value never reached Newton simulations.
  :meth:`~isaaclab.sim.schemas.modify_articulation_root_properties` now also mirrors
  ``enabled_self_collisions`` onto ``newton:selfCollisionEnabled`` (applying
  ``NewtonArticulationRootAPI``), so the deprecated cfg controls self-collisions on both backends.
  The mirror is authored after root-link relocation so ``fix_root_link=True`` leaves a single
  articulation root.
* Fixed ``./isaaclab.sh -i`` and the CI Docker install failing with ``No matching distribution
  found for isaaclab_physx`` because ``CORE_ISAACLAB_SUBMODULES`` installed ``isaaclab_assets``
  before ``isaaclab_newton``/``isaaclab_physx``, which it now depends on. Reordered the submodule
  list so the backend packages install first.
* Stopped :class:`~isaaclab.sensors.SensorBase` and :class:`~isaaclab.sensors.camera.Camera`
  destructors from running cleanup after interpreter shutdown. Previously, an abort that left a
  camera alive could raise ``ImportError: sys.meta_path is None`` from a lazy ``isaaclab.sim``
  import in ``__del__``, which then masked the original exception in logs.
* Fixed play benchmarks running environment actions outside inference mode.
* Fixed play benchmark metadata to report the resolved physics backend; ``isaacsim_physx`` play runs now report ``physx`` in ``run.config.physics_backend``.
* Fixed scene gravity randomization dispatch for the kitless OvPhysX backend.
* Fixed OVPhysX material randomization to use CPU-native shape material bindings.
* Made preview-surface and MDL visual materials author and bind standard OpenUSD shader networks without requiring Kit.
* Fixed ``dump_yaml`` failing when the output filename has no directory component, allowing YAML files to be
  written directly into the current working directory.
* Fixed the ``add_new_robot.py`` tutorial mutating the Dofbot's stored default joint positions through a
  zero-copy Torch view while constructing its wave command.
* Fixed ``convert_dict_to_backend(..., backend="warp")`` rejecting NumPy arrays because the
  conversion registry used the ``np.array`` constructor instead of the ``np.ndarray`` type.
* Fixed ``convert_dict_to_backend`` resetting nested dictionaries to the default NumPy backend instead
  of preserving the backend and source array types requested by the caller.


16.4.0 (2026-08-20)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added an ``environment_ids`` argument to
  :meth:`~isaaclab.markers.VisualizationMarkers.visualize` for assigning marker
  instances to renderer scene partitions.
* Added :class:`~isaaclab.actuators.ActuatorCollection` as the runtime
  actuator API, with separate target-command, output-command, and telemetry
  views (:attr:`~isaaclab.actuators.ActuatorCollection.target_command` and
  :attr:`~isaaclab.actuators.ActuatorCollection.output_command`).
* Added execution aggregation for disjoint implicit actuator groups while
  preserving named group configuration and access. Explicit actuator groups
  execute one group at a time.
* Added ``actuator_effort_limit`` as the explicit actuator-model clipping
  limit, alongside the canonical ``joint_effort_limit`` and
  ``joint_velocity_limit`` joint-property overrides.
* Added ``isaaclab.actuators.newton`` hosting the Newton actuator adapter,
  host runtime, and kernels shared by every backend's native execution path.
* Added :func:`~isaaclab.actuators.resolve_joint_parameter` as the public
  joint-parameter resolution function shared by actuator models and the
  collection.
* Added :func:`~isaaclab.actuators.newton.read_group_parameter`
  and :func:`~isaaclab.actuators.newton.write_group_parameter`
  as the single group-addressed access to Newton actuator parameters (for
  example ``("controller", "kp")`` or ``("clamping", "max_effort")``),
  implemented on Newton's selection API on every backend.

Changed
^^^^^^^

* Moved renderer backend creation into :meth:`~isaaclab.sensors.camera.Camera.__init__`, which runs
  during scene construction. A backend's ``__init__`` is its pre-physics phase and must complete
  before :meth:`~isaaclab.sim.SimulationContext.reset`, whereas sensor initialization only runs on
  ``PhysicsEvent.PHYSICS_READY``. Backend construction order still follows sensor registration
  order, and configs that compare equal still share one backend.
* Changed per-environment Isaac RTX scene partitioning to be enabled by default
  through ``IsaacRtxRendererCfg.enable_scene_partitioning``. The legacy
  ``ISAAC_LAB_ENABLE_ISAAC_RTX_PER_ENV_SCENE_PARTITION`` environment variable
  still supplies the construction default and now accepts only ``0`` or ``1``.
  Set ``IsaacRtxRendererCfg(enable_scene_partitioning=False)`` to preserve the
  previous unpartitioned behavior. OVRTX remains always-on.
* Changed :class:`~isaaclab.app.AppLauncher` to initialize the all-environment
  spectator view when the Kit viewport is enabled or Kit visualization, recording,
  livestreaming, or XR is requested. Regular headless training and camera-sensor
  runs retain partition isolation.
* Changed :meth:`~isaaclab.markers.VisualizationMarkers.visualize` to reject
  per-marker input arrays with differing first dimensions. Pass one entry per
  marker in every supplied array.
* Changed :class:`~isaaclab.actuators.ActuatorCollection` so named groups retain
  their configuration and access identity while disjoint implicit groups can
  share execution.
* Changed :attr:`~isaaclab.actuators.ImplicitActuatorCfg.velocity_limit` to
  populate the actuator soft velocity-limit view. Use ``joint_velocity_limit``
  to configure the solver velocity clamp.
* Changed actuator joint-property overrides to write articulation-owned runtime
  state. Read live limits, armature, and friction through
  :class:`~isaaclab.assets.ArticulationData`; ordinary actuator groups retain
  only actuator-model state.
* **Breaking:** Changed actuator collection membership to be fixed at
  construction. Configure groups through
  :attr:`~isaaclab.assets.ArticulationCfg.actuators` before constructing the
  articulation; runtime assignment to or deletion from
  :attr:`~isaaclab.assets.Articulation.actuators` raises :class:`TypeError`.
* **Breaking:** Rejected actuator configurations that assign a joint to more
  than one group. Use disjoint joint-name expressions so each joint belongs to
  at most one actuator group.
* **Breaking:** Changed explicit actuator groups to keep the authored solver
  effort limit instead of widening it to ``1.0e9``. Effort submitted by an
  explicit model is now also clipped by the solver's ``joint_effort_limit``;
  configure it at least as large as ``actuator_effort_limit`` when the model
  should be the only clip.

Deprecated
^^^^^^^^^^

* Deprecated articulation-level actuator command setters and command and
  torque-telemetry properties on articulation data. Use the ``target_command``
  view and ``computed_effort`` or ``applied_effort`` views on
  :attr:`~isaaclab.assets.Articulation.actuators` instead.
* Deprecated Isaac Lab execution of explicit actuator models. Enable
  :attr:`~isaaclab.sim.SimulationCfg.use_newton_actuators` to execute these
  models through the native actuator path.
* Deprecated the actuator configuration aliases ``effort_limit``,
  ``effort_limit_sim``, and ``velocity_limit_sim``, and the runtime group
  property ``effort_limit``. Use
  ``actuator_effort_limit`` for the rated actuator-model limit and
  ``joint_effort_limit`` or ``joint_velocity_limit`` for solver limits.
  Implicit groups may configure both to keep distinct rated and solver
  effort limits. The aliases remain available through Isaac Lab 3.x and
  will be removed in 4.0.
* Deprecated ``write_actuator_stiffness_to_sim`` and
  ``write_actuator_damping_to_sim``. These backend-specific writers remain
  available through 3.x; use
  :func:`~isaaclab.envs.mdp.events.randomize_actuator_gains` for managed
  randomization or
  :func:`~isaaclab.actuators.newton.write_group_parameter`
  for direct controller writes.

Removed
^^^^^^^

* **Breaking:** Removed ``InteractiveScene.initialize_renderers``. It only pre-created the backends
  that each camera now creates for itself, and its return value was unused. Delete the call; no
  replacement is needed.
* **Breaking:** Removed group-level ``effort_limit_sim``, ``velocity_limit_sim``,
  ``armature``, ``friction``, ``dynamic_friction``, and ``viscous_friction``
  accessors. Read the corresponding :class:`~isaaclab.assets.ArticulationData`
  joint property and use the articulation's ``write_joint_*_to_sim_index``
  writer instead.
* **Breaking:** Removed the protected helper ``ActuatorBase._parse_joint_parameter``.
  Custom actuator subclasses should call
  :func:`~isaaclab.actuators.resolve_joint_parameter` with the group's joint
  names, environment count, and device instead.
* **Breaking:** Removed ``ArticulationData.gear_ratio`` and its backing buffers.
  The property was legacy :class:`~isaaclab.actuators.DCMotor` telemetry that
  was no longer updated by any execution path and always read one. Gear ratios
  are an actuator configuration input; read them from your actuator
  configuration instead.

Fixed
^^^^^

* Fixed built-in pose and velocity command-marker instances appearing across
  environment scene partitions.
* Fixed runtime, play, and startup benchmarks to step environments under
  PyTorch inference mode.
* Fixed Newton neural actuators failing to load actuator-network checkpoints
  from remote paths.
* ``isaaclab benchmark training`` and ``isaaclab benchmark play`` for skrl now
  automatically resolve the correct agent entry point when a preset is active,
  matching the behaviour of ``isaaclab train``. The ``_parse_args`` functions in
  :mod:`~isaaclab.benchmark.entrypoints.backends.skrl` now pass
  ``agent_library="skrl"`` to :func:`~isaaclab_tasks.utils.setup_preset_cli`.
* Fixed RL-Games and SKRL training benchmark bundles to report the saved checkpoint path.
* Fixed concurrent remote USD cache initialization during distributed startup.
* Fixed :class:`~isaaclab.markers.VisualizationMarkers` creating an unpumped Kit/USD marker
  backend for non-Kit-pumping visualizers (e.g. ``newton_gl``). The Kit backend's raw USD marker
  writes were never digested by Fabric without a Kit ``app.update()`` pump, desyncing the
  point-instancer prototype table (``FabricManager::initializePointInstancer mismatched
  prototypes``) and crashing the next PhysX GPU articulation step with ``CUDA error: unspecified
  launch failure``. Backend selection now checks for an active GUI, RTX sensor rendering, XR, or
  offscreen capture directly instead of the broader :attr:`~isaaclab.sim.SimulationContext.is_rendering`,
  which is also true for visualizers that never pump Kit.
* Fixed ``HEADLESS=1`` combined with ``--visualizer kit`` aborting with
  ``AttributeError: module 'usdrt' has no attribute 'hierarchy'`` when the Newton backend set up its
  USD/Fabric sync. The headless experience now declares ``omni.hydra.usdrt_delegate``, which every
  other experience receives implicitly from the RTX renderer.
* Raised an error when ``--export_method`` is used to export a direct RL environment with LEAPP.
* Fixed the Newton Shadow Hand demo failing at startup after inheriting the reorientation task's
  prototype spawn path.


16.3.0 (2026-08-19)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Replaced the ``SceneDataRequirement`` dataclass and its resolution helpers with two
  public boolean attributes on :class:`~isaaclab.sim.SimulationContext`,
  ``requires_usd_stage`` and ``requires_newton_model``, and with the
  ``REQUIRES_STAGE_AND_MODEL`` mapping exported from
  :mod:`isaaclab.scene_data`. Read a requirement with ``sim.requires_newton_model`` instead of
  ``sim.get_scene_data_requirements().requires_newton_model``, and publish one by OR-ing the flags
  directly, for example::

      requires_stage, requires_model = REQUIRES_STAGE_AND_MODEL["newton_warp"]
      sim.requires_usd_stage |= requires_stage
      sim.requires_newton_model |= requires_model

Removed
^^^^^^^

* **Breaking:** Removed the ``isaaclab.physics.scene_data_requirements`` module, including
  ``SceneDataRequirement``, ``resolve_scene_data_requirements``, ``aggregate_requirements``, and the
  per-type requirement lookups, along with ``SimulationContext.get_scene_data_requirements`` and
  ``SimulationContext.update_scene_data_requirements``. Use the attributes and mapping described
  above instead.

Fixed
^^^^^

* Fixed the USD camera tutorial after camera launcher flags were removed and prim paths adopted full regular-expression matching.
* Retried transient package download failures at both the HTTP request and install-command levels during
  ``isaaclab install``.


16.2.3 (2026-08-18)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed RL benchmark playback to resolve pretrained checkpoints for the selected
  physics and rendering backends.


16.2.2 (2026-08-16)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed rendering failing to start when ``CUDA_VISIBLE_DEVICES`` selects GPUs that do not begin at
  zero, such as ``CUDA_VISIBLE_DEVICES=1,2``. Such runs aborted with ``CUDA error 700`` after
  ``omni.gpu_foundation_factory`` reported "Failed to create any GPU devices". The renderer device
  is now selected through ``/renderer/multiGpu/activeCudaGpus``, which takes a CUDA device index,
  instead of ``/renderer/activeGpu``, which indexes the graphics device list that
  ``CUDA_VISIBLE_DEVICES`` does not filter. Runs whose visible devices already begin at zero are
  unaffected.


16.2.1 (2026-08-15)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the ``newton_vbd`` launcher backend to use
  :class:`~isaaclab_newton.physics.VBDSolverCfg` from core. Custom launchers
  should import the solver configuration from ``isaaclab_newton.physics``
  instead of ``isaaclab_contrib.deformable``.


16.2.0 (2026-08-14)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab.utils.warp.sample_particles_in_mesh` and
  :func:`~isaaclab.utils.warp.sample_particles_in_cavity` for sampling
  particle lattices inside solid meshes and hollow shell cavities.
* Added ``visualizer:newton_rtx`` as a native video recorder source.
* Added :attr:`~isaaclab.cloner.CloneCfg.clone_template` for the replicated environment prim path,
  with ``{}`` marking the environment index. It replaces ``CloneCfg.clone_regex``, whose value is
  now ``clone_template.format("[^/]+")``.
* Added an ``env_template`` argument to :func:`~isaaclab.cloner.make_clone_plan` and
  :class:`~isaaclab.cloner.ReplicateSession`.
* Added :func:`~isaaclab.sim.utils.path_expr_to_glob` and
  :func:`~isaaclab.sim.utils.split_path_expr`, for converting a prim path expression to the glob
  the physics engines accept and for splitting one without cutting a character class in half.
* Added :func:`~isaaclab.cloner.expand_env_regex_ns`, and applied it when an asset or a sensor is
  constructed. ``{ENV_REGEX_NS}`` previously only resolved for assets a
  :class:`~isaaclab.scene.InteractiveScene` collected, so a direct environment -- which builds its
  own -- had to spell the namespace out. Either kind may now use the macro, and no configuration
  has to name the wildcard that selects one environment.
* Added :func:`~isaaclab.utils.assets.unmirror_file_path`, which maps a locally cached asset copy
  written by :func:`~isaaclab.utils.assets.retrieve_file_path` back to the URL it was downloaded
  from. Exports of a stage that references cached copies can use it to name the source assets
  instead of machine-specific cache paths.

Changed
^^^^^^^

* **Breaking:** Changed :func:`~isaaclab.sim.utils.find_matching_prims` to match the whole prim
  path as a plain regular expression instead of one token per path segment. ``.`` now matches
  ``/``, so ``/World/Robot/.*`` selects descendants at any depth; use ``[^/]+`` for a single
  segment. Unscoped queries test every authored prim, including inactive and undefined prims and
  instance proxies, without inferring a traversal root or depth limit from the expression.
  Clone-aware discovery instead rebases the expression through the active clone plan and searches
  only its concrete source subtree, never every cloned destination environment.
* Changed :func:`~isaaclab.sim.utils.find_first_matching_prim` to delegate to
  :func:`~isaaclab.sim.utils.find_matching_prims`, so both read an expression the same way.
* Changed the environment namespace to spell its slot ``[^/]+`` rather than ``.*``, so
  ``{ENV_REGEX_NS}/Robot`` no longer also selects a ``Robot`` nested deeper under an environment.
* Changed :func:`~isaaclab.cloner.path.match` to accept a character class in the clone slot, so a
  segment-safe namespace resolves against a destination template.

* Changed prim path expressions throughout the repository to spell a single path segment
  ``[^/]`` rather than ``.``, so each pattern selects what it selected before now that ``.``
  matches ``/``.
* **Breaking:** Changed the effort-limit semantics of implicit actuators.
  :attr:`~isaaclab.actuators.ActuatorBaseCfg.effort_limit` now describes the actuator's
  rated force or torque reflected at the joint, while
  :attr:`~isaaclab.actuators.ActuatorBaseCfg.effort_limit_sim` remains the solver-level
  clamp. Setting both to different values is now valid instead of raising ``ValueError``.
  Configurations that set only one field, set equal values, or set neither behave as before.
* Changed :meth:`~isaaclab.envs.DirectRLEnv.set_debug_vis` and
  :meth:`~isaaclab.envs.DirectMARLEnv.set_debug_vis`, and the
  :class:`~isaaclab.ui.widgets.ManagerLiveVisualizer` debug visualization toggles, to register
  their callbacks through the simulation context's visualization marker registry instead of the
  deprecated Kit ``IApp.get_post_update_event_stream`` API. This matches how assets, sensors and
  the managers already register. Debug visualization callbacks now run when a visualizer
  dispatches them, rather than on every Kit post-update tick, so they no longer run when nothing
  is consuming them.

Removed
^^^^^^^

* Removed the legacy glob-wildcard rewrite from prim path expressions. A bare ``*`` is a regular
  expression quantifier and is no longer rewritten to ``.*``; the rewrite could not tell a glob
  star from a quantifier and corrupted ``[^/]*`` into ``[^/].*``. Patterns relying on ``*`` as a
  standalone wildcard should spell it ``.*`` (any depth) or ``[^/]*`` (one path segment).

Fixed
^^^^^

* Fixed Stable-Baselines3 LEAPP policy export emitting spurious traced-tensor boolean-context errors during deterministic PPO inference.
* Fixed :func:`~isaaclab.app.sim_launcher.launch_simulation` not auto-enabling camera
  rendering when a :class:`~isaaclab_visualizers.kit.KitVisualizerCfg` with
  ``streaming_view=True`` is present. The Kit streaming camera panel was silently
  skipped without ``--enable_cameras`` because the auto-created camera is not part of
  the scene config tree. The launcher now detects this case and enables cameras
  automatically.
* Fixed :func:`~isaaclab.cloner.make_clone_plan` raising ``IndexError`` for a prim path holding
  more than one wildcard, and ignoring a non-default environment namespace.
* Fixed :class:`~isaaclab.sensors.MultiMeshRayCaster` expanding ``{ENV_REGEX_NS}`` with a
  hardcoded namespace instead of the shared default.
* Fixed callers that split a prim path expression on ``/`` cutting a ``[^/]`` character class in
  half, which raised ``re.error: unterminated character set`` or produced a truncated body name.
* Fixed :func:`~isaaclab.sim.spawn_multi_asset` rejecting an index slot spelled ``[^/]*``; the
  slot is now any segment wildcard rather than a literal ``.*``.
* Fixed callers that substituted a concrete environment index into a path expression by matching
  one spelling of the environment slot, so a namespace written with a different quantifier was
  left unresolved: the visualizer camera view, and the deformable render bindings.
* Fixed :func:`~isaaclab.cloner.query.path_to_source` reporting its destination as a glob, which
  matched nothing when a caller used it as the path expression its name promises.
* Fixed debug visualization failing in kitless mode. Enabling it raised
  ``NameError: name 'omni' is not defined`` because ``omni.kit.app`` is imported only when Kit is
  present but was used unconditionally. The registry path has no Kit dependency.

* Fixed live-plot panels never updating when the active visualizer had markers disabled and live
  plots enabled. Marker callbacks and live-plot panels share one registry, but dispatch was gated
  on marker support alone even though the two visualizer flags are independent.

* Fixed a visualization marker callback whose owner had been garbage collected aborting the whole
  dispatch with ``ReferenceError``. Stale callbacks are now dropped instead.
* Fixed Isaac Sim detection and installation when the installed ``isaacsim`` package did not expose ``SimulationApp``.
* Fixed ``isaaclab -i`` aborting on transient package index errors by raising uv's HTTP retry
  budget from its default of 3 retries to 6. Set ``UV_HTTP_RETRIES`` to override.


16.1.0 (2026-08-13)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the standalone URDF and MJCF importers as base dependencies, so conversion works without
  Isaac Sim and without an extra install step.

* Added :attr:`~isaaclab.sim.converters.AssetConverterBaseCfg.physics_variant` to choose which
  ``"Physics"`` variant the URDF and MJCF converters select.

Changed
^^^^^^^

* Changed :func:`~isaaclab.utils.images.normalize_camera_output_for_display` motion-vector
  visualization to clamp UV channels to ``[-1, 1]`` instead of scaling by peak magnitude.
  Absolute motion stays comparable across frames; values outside ``[-1, 1]`` are saturated.
* Changed :meth:`~isaaclab.sim.utils.select_usd_variants` to raise when a variant set exists on the
  prim but does not offer the requested variant, which includes
  :attr:`~isaaclab.sim.UsdFileCfg.variants` at spawn time. USD accepts such a selection and composes
  the prim as if nothing were selected, so the asset used to spawn silently without what the variant
  carries. A variant set the prim does not have is still skipped with a warning. Set a variant the
  asset offers, or drop the entry.

Fixed
^^^^^

* Fixed the live startup screen on Windows and macOS by preserving console file descriptors while startup output is captured.
* Fixed asset destruction after partial initialization so constructor errors are not masked by callback cleanup.
* Fixed relative deformable nodal positions in :class:`~isaaclab.scene.InteractiveScene` state snapshots.
* Fixed ``scripts/tools/convert_urdf.py`` and ``scripts/tools/convert_mjcf.py`` crashing when the
  converted asset was previewed with a kitless visualizer (``--viz newton``, ``--viz rerun``, or
  ``--viz viser``), by selecting the physics backend that matches the runtime.

* Fixed URDF and MJCF conversion producing assets with no joints, articulation roots, or mass
  properties.

* Fixed MJCF conversion failing with ``Cannot find a valid schema for 'MjcSceneAPI'``.

* Fixed installation failures caused by overlapping standalone USD providers by using
  ``usd-exchange`` on all supported platforms and installing required Newton mesh-processing
  packages directly.

* Fixed :meth:`~isaaclab.utils.dict.class_to_dict` expanding enum values into their internal
  members.


16.0.1 (2026-08-12)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :func:`~isaaclab.app.scan` to request the Kit visualizer for livestreamed runs itself,
  instead of relying on :func:`~isaaclab.app.launch_simulation` to do so beforehand. Callers that
  scan a config directly now resolve the ``rtx`` renderer preset the same way the launcher does.

Fixed
^^^^^

* Fixed :attr:`~isaaclab.envs.ManagerBasedRLEnv.reset_buf` not existing until the first
  call to :meth:`~isaaclab.envs.ManagerBasedRLEnv.step`, so manager terms that run during
  the initial reset could not read it.
* Fixed OmniHub failing to launch in the Isaac Sim based containers, which emitted a burst of
  ``Hub failed to launch`` warnings and stalled Kit startup by roughly ten seconds. The Isaac Sim
  image forbids OmniHub from starting, so asset downloads are no longer cached and every Kit
  startup retried the launch until it gave up.


16.0.0 (2026-08-11)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab.sim.spawners.from_files.from_files_cfg.UsdFileCfg.make_uninstanceable` to disable
  USD instancing below a spawned prim before overrides are applied. Recursive overrides such as
  :attr:`~isaaclab.sim.spawners.from_files.from_files_cfg.FileCfg.physics_material` can then author
  properties on descendants of an instanceable asset, which are otherwise read-only instance proxies.
* Added multi-GPU benchmark workflows. ``isaaclab benchmark startup-multigpu``,
  ``runtime-multigpu``, and ``training-multigpu`` launch one rank per GPU with ``torchrun`` and
  accept the same ``--num_gpus``, ``--nnodes``, and rendezvous options as ``train_multigpu``.
  ``--num_envs`` is per rank, and only global rank 0 writes a bundle.
* Added :mod:`isaaclab.benchmark.distributed`, whose :class:`~isaaclab.benchmark.distributed.DistributedContext`
  carries the rank layout, scales one rank's workload to the global workload, and records the
  measurement scope of a distributed bundle in ``extra``.
* Added :mod:`isaaclab.cli.multigpu`, the shared ``torchrun`` launcher used by both the training
  and the benchmark multi-GPU commands.
* Added ``Resources.devices`` to the benchmark schema (version 1.4), reporting utilisation and
  memory for every CUDA device visible to the run rather than only the device it used.

Changed
^^^^^^^

* Changed the RSL-RL, RL-Games, and skrl training benchmark adapters to accept ``--distributed``
  instead of rejecting it. A distributed run reports global throughput and workload counts with
  rank-0 timing, learning curves, and resource usage; video recording, environment sensor capture,
  and success-based early stopping are rejected because they are not rank-safe.

Removed
^^^^^^^

* Removed the unused ``PhysicsManager.provides_implicit_damping`` and
  ``BaseRenderer.provides_temporal_camera_data`` capability methods. Code relying on either method
  should remove the capability check.

Fixed
^^^^^

* Fixed :class:`~isaaclab.benchmark.BaseIsaacLabBenchmark` to tolerate concurrent processes creating
  the same output directory, which previously failed when several ranks shared ``--output_path``.


15.6.0 (2026-08-09)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added OVPhysX and the Viser and Rerun visualizers to the kit-less Docker image. ``physics=ovphysx``
  and ``--viz newton,viser,rerun`` now work in that image without any additional installation.
* Added :class:`~isaaclab.sim.spawners.meshes.MeshRectangleCfg` to spawn 2D surface deformable meshes.
* Added :attr:`~isaaclab.sim.spawners.meshes.MeshCuboidCfg.edge_refinement` to control cuboid surface
  mesh refinement.

Changed
^^^^^^^

* Changed :meth:`~isaaclab.physics.PhysicsManager.close` to report stored STOP
  listener failures after all listeners run and shared state is cleared. Callers
  that intentionally ignore teardown failures should catch ``RuntimeError``.
* Removed the last entries from ``[tool.uv].conflicts``, so no extra is forked any more.
  ``isaacsim``, ``teleop``, ``ov``, ``ovphysx``, and ``ovrtx`` now resolve into a single
  environment, and commands such as ``uv run --extra isaacsim --extra ov`` work. The
  ``ovphysx`` split was already reconciled by the ``packaging>=20,<27`` override; ``ovrtx``
  declares no Python dependencies, so it never had a resolution conflict to begin with.
* **Breaking:** Redefined the aggregate ``all`` extra as every backend, RL library, and
  visualizer -- ``isaacsim``, ``ov``, ``rl-games``, ``sb3``, ``skrl``, ``rsl-rl``,
  ``rerun``, and ``viser``. It gains the backends, which it previously could not carry,
  and drops ``mimic`` and ``rlinf``. Installs of ``isaaclab[all]`` therefore pull in Isaac
  Sim and both OV backends and are larger than before. The specialized extras (``rlinf``,
  ``mimic``, ``teleop``, ``tetrahedralization``, ``video``, ``leapp``) and the developer
  ``test`` tooling stay opt-in: request them by name, for example
  ``uv pip install "isaaclab[all,mimic]"``. See :ref:`installation-optional-extras` for
  the full extras table.
* Restored sensors to skip explicit USD replication now that source-only camera views expand from
  the clone plan.

Fixed
^^^^^

* Added :attr:`~isaaclab.envs.mdp.commands.UniformVelocityCommandCfg.marker_pos_offset` to
  :class:`~isaaclab.envs.mdp.commands.UniformVelocityCommandCfg` so the velocity visualization
  markers can be repositioned per robot. The default ``(0.0, 0.0, 0.5)`` preserves existing
  behavior; humanoid configs override this to avoid arrows clipping through the robot torso.
* Fixed ``docker/container.py`` reporting success when a Docker command failed. A failing build,
  start, stop, or config printed ``Finished building...`` and exited ``0``; it now reports the failing
  command and exits non-zero.
* Fixed the kit-less Docker image missing ``libxrender1``, which made ``--viz newton`` fail with
  ``AttributeError: 'NoneType' object has no attribute 'XRenderFindVisualFormat'``.
* Fixed dead weakly referenced listeners to become no-ops instead of raising
  during lifecycle event dispatch.
* Fixed :meth:`~isaaclab.sim.SimulationContext.clear_instance` to finish cleanup
  before reporting STOP-listener failures.


15.5.0 (2026-08-08)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab.sim.views.BaseFrameView.close` to release backend state
  authored by a frame view. Backends also release best-effort on garbage
  collection, but only an explicit close is deterministic.
* Added ``newton_gl`` and ``newton_rtx`` as canonical ``--viz`` / ``--visualizer`` CLI values,
  replacing the old ``newton`` alias (which now emits a deprecation warning and resolves to
  ``newton_gl``).
* Added :class:`~isaaclab.visualizers.VisualizerCfg` streaming camera fields
  (``streaming_view``, ``streaming_gt_types``, ``streaming_envs``,
  ``streaming_cam_target_prim_path``, ``streaming_cam_eye``, ``streaming_cam_renderer``,
  ``streaming_sensor_prim_path``, ``streaming_depth_min``, ``streaming_depth_max``)
  replacing the removed ``tiled_cam_*`` fields.
* Added :mod:`~isaaclab.envs.utils.camera_colorizer` with
  :class:`~isaaclab.envs.utils.camera_colorizer.CameraFrameColorizer` for converting raw
  depth, segmentation, and normals tensors into displayable RGB frames.
* Added :func:`~isaaclab.envs.utils.camera_view.camera_gt_batch`,
  :func:`~isaaclab.envs.utils.camera_view.compose_streaming_grid`,
  :func:`~isaaclab.envs.utils.camera_view.resolve_streaming_envs`, and
  :func:`~isaaclab.envs.utils.camera_view.create_visualizer_camera` to
  :mod:`~isaaclab.envs.utils.camera_view`.
* Added console summaries printed at the end of the startup, runtime, and training benchmark
  workflows: per-phase wall clock (including the timers that ran during environment creation)
  for startup, and throughput, resources, and learning curves for runtime and training. The
  full result remains in the JSON output.
* Added :class:`~isaaclab.app.LoadingScreen`, a greeting, run summary panel, and percentage progress
  bar that replaces the startup log wall on an interactive console. Each stage owns an equal slice of
  the bar and the steps reported within it advance through that slice. Startup output is spooled
  while the screen is open and replayed only when startup fails; pass ``--info`` or ``--verbose`` to
  see it on a successful run. The summary wraps at 50 columns, logos adapt to the available width,
  and the display reflows when the terminal is resized.
* Added :func:`~isaaclab.app.report_activity`, which names the startup step currently running so the
  loading screen can show it while it happens. Reports nest, so a long step keeps its label while
  its sub-steps come and go.
* Added XPBD domino, VBD block-and-tackle, and coupled rigid-box/MPM demos for Newton viewer dragging.

Changed
^^^^^^^

* :class:`~isaaclab.envs.utils.video_recorder.VideoRecorder` ``source`` field now accepts
  ``"visualizer:newton"`` as an alias for ``"visualizer:newton_gl"`` to ease migration.
* :func:`~isaaclab.envs.utils.camera_view.compose_streaming_grid` now prioritises balanced
  grid rows (minimal empty cells in the last row) over aspect-ratio optimisation, preventing
  ragged layouts such as 3+1 for 4 environments.
* :meth:`~isaaclab.sim.SimulationContext._apply_default_visualizer_cfg` now only propagates
  fields that were explicitly set in ``default_visualizer_cfg`` (i.e. differ from the base
  :class:`~isaaclab.visualizers.VisualizerCfg` defaults), preventing base-class defaults such
  as ``streaming_view=False`` from overriding backend-specific defaults like
  :attr:`~isaaclab_visualizers.newton.NewtonGLVisualizerCfg.streaming_view` ``= True``.
* **Breaking:** Removed :class:`~isaaclab.envs.common.ViewerCfg` and the ``viewer`` field from
  :class:`~isaaclab.envs.ManagerBasedEnvCfg`, :class:`~isaaclab.envs.DirectRLEnvCfg`, and
  :class:`~isaaclab.envs.DirectMARLEnvCfg`. Configure the viewport camera via
  :class:`~isaaclab_visualizers.kit.KitVisualizerCfg` on ``cfg.sim.visualizer_cfgs`` instead.
  Migration guide:

  * ``eye`` / ``lookat`` → same fields on :class:`~isaaclab_visualizers.kit.KitVisualizerCfg`.
  * ``env_index`` → ``origin_env_index``.
  * ``origin_type="world"`` / ``"env"`` → same values on ``KitVisualizerCfg``.
  * ``origin_type="asset_root"``, ``asset_name="robot"`` → ``origin_type="asset"``,
    ``origin_track_path="robot"``.
  * ``origin_type="asset_body"``, ``asset_name="robot"``, ``body_name="hand"`` →
    ``origin_type="asset"``, ``origin_track_path="robot/hand"``.

* **Breaking:** Removed :class:`~isaaclab.envs.ui.ViewportCameraController`. Camera tracking is
  now handled directly by :class:`~isaaclab_visualizers.kit.KitVisualizer` via
  ``origin_type`` and ``origin_track_path`` on :class:`~isaaclab_visualizers.kit.KitVisualizerCfg`.

* **Breaking:** Removed ``isaaclab.envs.utils.recording_hooks`` module. Physics-backend recording
  hooks are now registered via :meth:`~isaaclab.sim.SimulationContext.add_render_callback`.

* Added :meth:`~isaaclab.sim.SimulationContext.add_render_callback` and
  :meth:`~isaaclab.sim.SimulationContext.remove_render_callback` to register ordered callbacks
  that fire after every :meth:`~isaaclab.sim.SimulationContext.render` step.

* Removed ``eye`` and ``lookat`` fields from
  :class:`~isaaclab.envs.utils.VideoRecorderCfg`. The recorder is now passive: it records
  whatever the active visualizer or physics backend renders without repositioning the camera.

* When Newton is the active physics backend, ``source="visualizer:kit"`` logs an error and
  captures no frames — Kit Replicator cannot read Newton Fabric scene transforms.
  Use ``source="visualizer:newton"`` instead.  Kit recording continues to work with PhysX.
* Changed the benchmark entrypoints to disable Warp adjoint code generation
  (``warp.config.enable_backward``), matching the training and play scripts. This reduces
  cold-start kernel build time.
* Changed the startup benchmark output filename prefix from ``startup_<task>`` to
  ``benchmark_startup_<task>``, matching the runtime, training, and play workflows. Update
  any tooling that globs ``startup_*.json`` to use ``benchmark_startup_*.json``.
* Changed the pinned Newton revision, Warp version, and Newton USD schemas floor. Run ``uv sync``
  to update existing environments.
* Changed :class:`~isaaclab.utils.timer.Timer` to accept an ``activity`` description, reported to the
  loading screen for the duration of the timed block.
* Widened the ``packaging`` override to ``>=20,<27`` and removed the ``ovphysx``
  conflicts with ``isaacsim`` and ``teleop``, so those extras now resolve into a
  single environment.

Deprecated
^^^^^^^^^^

* ``--viz newton`` is deprecated; use ``--viz newton_gl`` instead.
* :class:`~isaaclab.envs.common.ViewerCfg` is deprecated; configure visualizers via
  :class:`~isaaclab.visualizers.VisualizerCfg` in ``SimulationCfg.visualizer_cfgs`` instead.
* ``tiled_cam_*`` fields on :class:`~isaaclab.visualizers.VisualizerCfg` are deprecated;
  they now emit :class:`DeprecationWarning` and forward to the equivalent ``streaming_*``
  field for one release before removal.

Fixed
^^^^^

* Fixed :class:`~isaaclab.scene_data.SceneDataProvider` transform mapping stalling
  at high rigid-body counts, which delayed setup by minutes in scenes with
  thousands of environments.
* Fixed the startup profiling whitelist in ``scripts/benchmarks/startup_whitelist.yaml``,
  whose patterns were written with an ``isaaclab.`` package prefix that profile labels do
  not carry. Every listed pattern silently reported zero time; patterns are now matched
  against the labels the profiler emits.
* Fixed :attr:`~isaaclab.app.AppLauncher.has_window` being accidentally removed in
  `#6658 <https://github.com/isaac-sim/IsaacLab/pull/6658>`_, which caused an
  ``AttributeError`` in ``teleop_se3_agent.py`` and ``record_demos.py`` on every
  IsaacTeleop run.
* Fixed XR sessions without an explicit windowed visualizer no longer forcing headless
  mode, caused by the same PR renaming ``_xr_implies_headless`` to ``_xr_auto_start``
  without updating the enforcement block in ``_resolve_headless_settings``.
* Fixed intermittent ``pxr`` import failures by overriding ``usd-exchange`` to
  aarch64 only. It and ``usd-core`` each vendor a complete ``pxr`` runtime, and
  ``newton[importers]`` pulled usd-exchange onto x86_64 unmarked.


15.4.0 (2026-08-07)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab.sim.schemas.CollisionBaseCfg.mesh_collision_property` so a
  spawner config can author the collision approximation of a file-spawned USD asset,
  which otherwise exposes no approximation knob.
* Added the ``isaaclab teleop`` CLI command, which groups the teleoperation workflows as
  subcommands: ``isaaclab teleop run`` for a live session
  (``scripts/environments/teleoperation/teleop_se3_agent.py``), ``isaaclab teleop record``
  for demonstration capture (``scripts/tools/record_demos.py``), and
  ``isaaclab teleop replay`` for playback (``scripts/tools/replay_demos.py``). This mirrors
  the existing ``isaaclab benchmark`` subcommand grouping, so teleoperation and
  imitation-learning workflows follow the same paradigm as reinforcement learning.

Changed
^^^^^^^

* Changed the ``teleop`` install extra to bundle Isaac Sim, so ``uv run --extra teleop``
  installs everything the XR teleoperation workflow needs in one flag. Previously the extra
  carried only the Isaac Teleop stack and could not be combined with ``isaacsim`` at all.
  Because it now pulls Isaac Sim in, ``teleop`` conflicts with ``ov`` and ``ovphysx``;
  install those runtimes separately.

Fixed
^^^^^

* Fixed :class:`~isaaclab.envs.mdp.randomize_rigid_body_material` rejecting articulation body
  subsets with the OvPhysX backend.
* Fixed kitless sensor cloning to avoid implicit USD replication contexts while preserving explicit
  :attr:`~isaaclab.sensors.SensorBaseCfg.cloning_contexts` overrides.
* Fixed the ``uv`` resolution conflict that made Isaac Sim and Isaac Teleop impossible to
  install together. Isaac Sim 6.0 pins ``websockets``, ``coverage``, and
  ``typing-extensions`` exactly, so ``[tool.uv].override-dependencies`` relaxes all three
  and ``isaacteleop[cloudxr]``, the ``test`` extra, and the Newton viewer stack co-resolve
  with Isaac Sim. Isaac Sim 6.1 declares them as ranges, so the overrides can be dropped
  once it is published.
* Fixed ``--extra test`` being unusable with Isaac Sim, so
  ``uv run --extra teleop --extra test`` can run the teleop test suite.
* Fixed the imitation-learning training scripts being unrunnable under ``uv``. The
  ``isaacsim``/``mimic``, ``teleop``/``mimic``, ``teleop``/``all``, and ``isaacsim``/``all``
  conflicts were all stale -- ``robomimic`` no longer constrains ``lxml``, so those extras
  co-resolve and only the genuine ``packaging`` split with the OV runtimes remains. ``scripts/imitation_learning/robomimic/train.py``, ``play.py``,
  and ``robust_eval.py`` need both ``robomimic`` and the Kit runtime, and now run via
  ``uv run --extra isaacsim --extra mimic``.
* Fixed ``ModuleNotFoundError: No module named 'isaaclab_mimic'`` when recording
  demonstrations from a teleop-only environment. ``scripts/tools/record_demos.py`` imports
  ``isaaclab_mimic`` at module level, so the ``teleop`` extra now installs the
  ``isaaclab-mimic`` package. ``robomimic`` stays in the ``mimic`` extra, since its
  ``lxml<5.0.0`` pin is what clashes with ``dex-retargeting``.
* Fixed :attr:`~isaaclab.sensors.SensorBaseCfg.cloning_contexts` not requesting
  :class:`~isaaclab.cloner.UsdReplicateContext`, which left sensor prims in ``env_0`` only on
  kitless backends.


15.3.0 (2026-08-05)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab.renderers.BaseRenderer.close` and
  :meth:`~isaaclab.renderers.RenderContext.close` to release the resources a renderer owns itself,
  which are shared by every camera that resolves to it and so cannot be released from
  :meth:`~isaaclab.renderers.BaseRenderer.cleanup`. Renderers are now closed when the simulation is
  torn down, while the stage is still alive, instead of at garbage collection. The default
  :meth:`~isaaclab.renderers.BaseRenderer.close` is a no-op, so backends that keep no state of
  their own need no change.
* Added :attr:`~isaaclab.app.AppLauncher.has_window` so scripts can query whether a window
  exists to render UI and receive input, replacing reads of the ``--headless`` CLI flag removed
  in 3.0. Unlike the headless state it is ``True`` when livestreaming, which runs the host
  headless but still presents an interactive window.

Changed
^^^^^^^

* **Breaking:** Removed :class:`~isaaclab.envs.common.ViewerCfg` and the ``viewer`` field from
  :class:`~isaaclab.envs.ManagerBasedEnvCfg`, :class:`~isaaclab.envs.DirectRLEnvCfg`, and
  :class:`~isaaclab.envs.DirectMARLEnvCfg`. Configure the viewport camera via
  :class:`~isaaclab_visualizers.kit.KitVisualizerCfg` on ``cfg.sim.visualizer_cfgs`` instead.
  Migration guide:

  * ``eye`` / ``lookat`` → same fields on :class:`~isaaclab_visualizers.kit.KitVisualizerCfg`.
  * ``env_index`` → ``origin_env_index``.
  * ``origin_type="world"`` / ``"env"`` → same values on ``KitVisualizerCfg``.
  * ``origin_type="asset_root"``, ``asset_name="robot"`` → ``origin_type="asset"``,
    ``origin_track_path="robot"``.
  * ``origin_type="asset_body"``, ``asset_name="robot"``, ``body_name="hand"`` →
    ``origin_type="asset"``, ``origin_track_path="robot/hand"``.

* **Breaking:** Removed :class:`~isaaclab.envs.ui.ViewportCameraController`. Camera tracking is
  now handled directly by :class:`~isaaclab_visualizers.kit.KitVisualizer` via
  ``origin_type`` and ``origin_track_path`` on :class:`~isaaclab_visualizers.kit.KitVisualizerCfg`.

* **Breaking:** Removed ``isaaclab.envs.utils.recording_hooks`` module. Physics-backend recording
  hooks are now registered via :meth:`~isaaclab.sim.SimulationContext.add_render_callback`.

* Added :meth:`~isaaclab.sim.SimulationContext.add_render_callback` and
  :meth:`~isaaclab.sim.SimulationContext.remove_render_callback` to register ordered callbacks
  that fire after every :meth:`~isaaclab.sim.SimulationContext.render` step.

* Removed ``eye`` and ``lookat`` fields from
  :class:`~isaaclab.envs.utils.VideoRecorderCfg`. The recorder is now passive: it records
  whatever the active visualizer or physics backend renders without repositioning the camera.

* When Newton is the active physics backend, ``source="visualizer:kit"`` logs an error and
  captures no frames — Kit Replicator cannot read Newton Fabric scene transforms.
  Use ``source="visualizer:newton"`` instead.  Kit recording continues to work with PhysX.
* Changed ``train_multigpu`` to restrict console output to local rank 0 on each node by default, since
  every rank otherwise repeats the same startup, warning, and model-summary output once per GPU. Pass
  ``--log_all_ranks`` to restore output from every rank, or ``--tee 3 --log_dir <dir>`` to keep
  per-rank logs on disk while the console stays clean. Does not apply to skrl with
  ``--ml_framework jax``, whose launcher does not support rank filtering.

Fixed
^^^^^

* Fixed ``PhysicsEvent.STOP`` never being dispatched. A physics config may declare its manager
  lazily as a ``"module:Class"`` string, which proxies attribute access but is a ``str``, so the
  active-manager identity check in :meth:`~isaaclab.physics.PhysicsManager.close` never matched
  and every sensor and asset was left unnotified at shutdown. The check now accepts the lazily
  declared form as well as the class. With the Newton MJWarp backend this had left camera render
  products registered at stage teardown, crashing the process with ``SIGSEGV`` after a camera
  task finished training.
* Fixed distributed training failures on non-zero ranks being reported as a bare exit code with no
  traceback. The training entry point now records the failing rank's traceback so ``torchrun``
  reports it as the root cause.
* Fixed wheel installation overrides to resolve the configured Newton and MuJoCo versions.
* Fixed XR teleoperation aborting at startup with ``Exiting app because of dependency solver
  failure`` wherever the Kit extension registry was unreachable. The XR experience depended on
  the ``omni.kit.xr.bundle.generic`` meta-extension, which Isaac Sim does not ship, so it
  resolved only by downloading from the registry. It now depends on the XR extensions shipped
  on disk, and starts with no registry access.
* Fixed ``--xr`` running non-headless when the task configuration declared a windowed
  visualizer. Enabling XR without explicitly requesting one now always runs headless and
  auto-starts the XR session, since there is no viewport to start it from.
* Fixed ``AttributeError: 'Namespace' object has no attribute 'headless'`` in the teleoperation
  and demo recording scripts, which still read the ``--headless`` flag removed in 3.0.
* Fixed the RSL-RL benchmark runner to honor the configured
  ``init_at_random_ep_len`` value.
* Fixed ``[INFO]: Created new renderer for simulation`` and ``[INFO]: Using renderer`` log lines
  being silenced when running with kitless physics backends (Newton, OvPhysX).


15.2.0 (2026-08-04)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a ``require_kit`` launcher argument, read by :func:`~isaaclab.app.launch_simulation`
  alongside ``physics``, so a tool can declare that it needs Kit for a reason its config cannot
  express, such as reaching a Kit-only extension API. The override is additive: it can turn a
  kitless launch into a Kit one, never the reverse.
* Added :class:`~isaaclab.assets.CableObject`, :class:`~isaaclab.sim.CableCfg`, and
  :class:`~isaaclab.sim.CableMaterialCfg` for managing, authoring, and restoring cable asset state.
* Added the ``Using Cables`` guide to the Newton backend documentation covering authoring, materials,
  collision, runtime state, and USD import.
* Added :attr:`~isaaclab.sim.CableMaterialCfg.shear_stiffness` and
  :attr:`~isaaclab.sim.CableMaterialCfg.twist_stiffness` so cable shear and torsion can be tuned
  independently of stretch and bend.

Changed
^^^^^^^

* Changed ``scripts/tools/convert_urdf.py`` and ``scripts/tools/convert_mjcf.py`` to bootstrap
  through :func:`~isaaclab.app.add_launcher_args` and :func:`~isaaclab.app.launch_simulation`, like
  the other tool and demo scripts. Both scripts accept the full launcher argument set again,
  including ``--device``, ``--livestream``, ``--experience``, and the comma-separated
  ``--viz kit,newton`` spelling.

Fixed
^^^^^

* Fixed :meth:`~isaaclab.app.AppLauncher.add_app_launcher_args` taking the parser down when the
  script declares required positional arguments and is invoked with ``--help``. The launcher
  arguments now appear in the help output of ``scripts/tools/convert_mesh.py``,
  ``convert_urdf.py``, and ``convert_mjcf.py`` instead of an "arguments are required" error.
* Changed the URDF and MJCF converters to prefer the standalone ``isaacsim-asset-isolated``
  importer wheel whenever it is installed, rather than always launching Kit when Isaac Sim is
  present. Kit is now launched only when the wheel is absent or a Kit preview is requested.
* **Breaking:** Removed the converter-local ``--viz`` flag in favor of the launcher's
  ``--visualizer`` / ``--viz`` argument that every other script already uses. ``--viz auto`` and a
  bare ``--viz`` are no longer accepted; name the backend explicitly, for example ``--viz kit`` or
  ``--viz newton``.
* Forwarded the ``limit_cpu_threads`` option from :class:`isaaclab.app.AppLauncher` to
  :class:`isaacsim.simulation_app.SimulationApp`.
* Fixed PhysX lifecycle conflicts with newer Isaac Sim versions by disabling
  their default simulation manager callbacks before extension startup.
* Fixed visualizer runtime errors to recommend valid uv-managed commands.
* Fixed demonstration replay stepping once after all episodes completed.
* Fixed :meth:`~isaaclab.controllers.DifferentialIKController.set_command` handling of
  unnormalizable absolute-pose quaternions, which produced a NaN target orientation. Such
  commands now hold the current end-effector orientation, or identity when none is provided.


15.1.1 (2026-08-03)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab.sim.SimulationContext.require_visual_shapes` and
  :attr:`~isaaclab.sim.SimulationContext.visual_shapes_required`, which let a sensor declare
  before cloning that it draws visual-only geometry. :class:`~isaaclab.sensors.Camera` calls it
  for every renderer backend, so a headless run with cameras still imports the geometry those
  cameras render.

Changed
^^^^^^^

* Changed :func:`~isaaclab.utils.assets.read_file` to read remote assets through the local
  download cache instead of re-reading them from the server on every call. This cuts repeated
  downloads of payloads such as actuator networks at startup. Cached copies are validated
  against the server before use: the revision the copy came from (content hash and version when
  the provider reports them, otherwise size and modification time) is recorded alongside it and
  compared on every run, so an asset that changed on the server is downloaded again. Copies
  cached by earlier versions carry no recorded revision and are re-fetched once. When the server
  cannot be reached, or reports no revision metadata at all, the local copy is still used and a
  warning says so. Using a local copy is logged, with one warning per cache directory naming the
  directory and one info message per asset.
* Changed :func:`~isaaclab.cloner.replicate` to drop :class:`~isaaclab.cloner.UsdReplicateContext`
  when Kit is unavailable, since nothing composes or renders the replicated prims in that case.

Fixed
^^^^^

* Fixed LEAPP gain export for Torch, Warp, and list joint selectors without
  changing the selector backend owned by action terms.


15.1.0 (2026-08-02)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for ``collision_props`` alongside ``deformable_props`` on mesh spawners. The collision
  fragments are applied to the deformable's simulation mesh, which is the prim carrying
  ``UsdPhysics.CollisionAPI``. Previously the two could not be combined.

Changed
^^^^^^^

* **Breaking:** Removed ``PhysxDeformableCollisionPropertiesCfg`` from the :mod:`isaaclab.sim.schemas`
  compatibility re-exports, following its removal from :mod:`isaaclab_physx.sim.schemas`. Pass collision
  offsets through the mesh spawner's ``collision_props`` instead.
* Changed joint parameter randomization to include supported Newton viscous
  friction. Existing event configurations require no changes.

Removed
^^^^^^^

* Removed MoviePy and its bundled FFmpeg backend from default installations.
  Run uv commands with ``--extra video`` or install MoviePy explicitly in the
  legacy environment before using ``--video``.

Fixed
^^^^^

* Fixed standalone demo preset selection and visualizer installation guidance.
* Fixed the H1 locomotion demo to resolve its published legacy checkpoint.
* Fixed ``uv run`` resolution when Isaac Sim and Viser extras are selected together.
* Fixed :class:`~isaaclab.envs.mdp.actions.BinaryJointAction` resolving its joint
  indices to a Warp array while every other action term resolves them to a
  :class:`torch.Tensor`, which broke consumers that index tensors with them.
* Fixed LEAPP export failing with ``RuntimeError: Boolean value of Tensor with
  more than one value is ambiguous`` when an action term selects a subset of
  joints.
* Fixed kitless OvPhysX physics and OVRTX renderers accepting some configurations
  that also require Isaac Sim / Kit, then failing during runtime initialization.
  Compatibility validation now reports every component that requires Kit and the
  supported alternatives.


15.0.1 (2026-08-01)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added OvPhysX support to the deformable-object demo and tutorial.
* Added SceneData geometry APIs and deformable discovery helpers so PhysX/OVPhysX
  soft-body and cloth nodal positions can sync into Newton visualization consumers,
  including barycentric volume sim-to-visual remapping when simulation and render
  meshes differ.
* Added the ``as_proxy`` return-mode option to asset finder methods.
  ``as_proxy=False`` is the default and returns the legacy selector
  representation, while ``as_proxy=True`` opts into cached
  :class:`~isaaclab.utils.warp.ProxyArray` selectors with zero-copy ``.torch``
  and ``.warp`` index views. Pass those explicit views to downstream APIs.
* Added a shared asset micro-benchmark grid for Torch and Warp item selectors,
  cold and cached finder calls, and signed 32-bit versus signed 64-bit
  articulation index-kernel timings.

Fixed
^^^^^

* Fixed URDF and MJCF conversion producing assets with no physics, which left spawned
  articulations without joints, articulation roots, or mass properties. The converters now
  select the ``"Physics"`` variant that the importer leaves unset.
* Fixed automatic physics backend initialization so the selected backend can
  register schemas before USD stage creation.
* Fixed :meth:`~isaaclab.envs.LeappDeploymentEnv.reset` to use tensor
  environment indices when resetting the scene and managers.
* Fixed shared articulation ordering and external wrench paths to accept signed
  32-bit and signed 64-bit selectors without allocating Torch conversion tensors.
* Fixed manager entity resolution for sensors with legacy body finder signatures.
* Fixed external wrench composition to consume explicit Warp views of cached
  body selectors without materializing Torch tensors.
* Fixed articulation dynamics reads for reversed USD joint relationships.


15.0.0 (2026-07-31)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added an ``ov`` install extra that pulls both Omniverse backends (``ovphysx`` and ``ovrtx``);
  the per-backend ``ovphysx`` / ``ovrtx`` extras still select one.
* Added per-iteration success-rate curves to schema v1.3 training benchmark
  bundles while preserving the existing summary success rate.
* Added shared declarative asset micro-benchmark suites, lazy backend adapters,
  and the ``isaaclab microbenchmark`` component command.
* Added shared synchronized latency sampling and structured reporting utilities
  for micro-benchmarks.
* Added :meth:`~isaaclab.sim.SimulationContext.request_reset` and
  :meth:`~isaaclab.sim.SimulationContext.consume_reset_request` to
  :class:`~isaaclab.sim.SimulationContext` for routing visualizer-initiated episode resets.
* Added :meth:`~isaaclab.visualizers.BaseVisualizer.is_reset_requested` and
  :meth:`~isaaclab.visualizers.BaseVisualizer.consume_reset_request` to
  :class:`~isaaclab.visualizers.BaseVisualizer` so all backends expose a consistent
  reset-request API.
* Added **Reset Episode** button to the Kit environment window
  (:class:`~isaaclab.envs.ui.BaseEnvWindow`).
* Added :class:`~isaaclab.sim.spawners.sensors.OpenCvPinholeDistortionCfg` and
  :class:`~isaaclab.sim.spawners.sensors.OpenCvFisheyeDistortionCfg` and a ``distortion`` field on
  :class:`~isaaclab.sim.spawners.sensors.PinholeCameraCfg`, letting a camera carry an OpenCV
  ``fx/fy/cx/cy`` + distortion-coefficient calibration. The model is authored on the camera prim as
  the ``omni:lensdistortion:*`` USD API, which the RTX/OVRTX renderer honors natively.
* Added ``Dockerfile.kitless`` and a Compose profile for Newton training without Isaac Sim or Kit,
  with OVRTX rendering and all four core reinforcement-learning frameworks.
* Added publishing of the kit-less image alongside the Isaac Lab image under a ``-kitless`` tag suffix,
  using the same branch tagging scheme, so it can be pulled instead of built locally.
* Added :class:`~isaaclab.physics.PhysxAutoCfg` for explicit launch-time
  selection between configured Isaac Sim PhysX and OvPhysX alternatives.
* Added support for loading URDF and MJCF importer APIs from the standalone
  ``isaacsim-asset-isolated`` package when Isaac Sim is unavailable.
* Added :meth:`~isaaclab.app.AppLauncher.is_available` to report whether the full Isaac Sim
  runtime is importable, i.e. Kit can be launched in the current process.
* Added :meth:`~isaaclab.app.AppLauncher.has_gui` to report whether the resolved app state has
  an interactive GUI (local window, livestream, or XR), wrapping the ``/isaaclab/has_gui``
  setting that AppLauncher publishes.
* Added :func:`~isaaclab.sim.utils.show_stage_in_viewport` to display a USD file in the Kit
  viewport until the window is closed.
* Added kitless ``--viz`` preview backends (``newton``, ``rerun``, ``viser``) to
  ``scripts/tools/convert_urdf.py`` and ``scripts/tools/convert_mjcf.py``, opening the converted
  asset in an Isaac Lab visualizer without Isaac Sim (reusing
  :func:`~isaaclab.app.launch_simulation` and :class:`~isaaclab.sim.SimulationContext`).
  ``--viz kit`` keeps showing the asset in the Isaac Sim viewport and now reports an error when
  selected without a full Isaac Sim installation, instead of being silently unavailable. Passing
  ``--viz`` without a backend selects the one that fits the runtime.
* Added the ``zero_agent`` and ``random_agent`` commands to the Isaac Lab CLI, so the
  checkpoint-free agents can be run with ``isaaclab zero_agent --task <TASK>`` and
  ``isaaclab random_agent --task <TASK>``.
* Extended the visualizer "Reset Episode" button to work in :class:`~isaaclab.envs.DirectRLEnv`
  and :class:`~isaaclab.envs.DirectMARLEnv` (train and play). Previously only
  :class:`~isaaclab.envs.ManagerBasedRLEnv` consumed the reset request from the visualizer.

Changed
^^^^^^^

* Changed the Isaac Sim pin to ``6.0.1.0`` and the Newton commit pin to the matching upstream
  revision. Reinstall the environment (e.g. ``uv sync``) after pulling this change.
* Changed the dependency environment markers to explicit ``platform_machine == '<arch>'``
  comparisons and restricted the uv resolution universe to the supported platforms
  (Linux x86_64, Linux aarch64, Windows AMD64).
* **Breaking:** Renamed ``--num_frames`` and ``--warmup_frames`` to
  ``--num_steps`` and ``--warmup_steps`` for runtime and play benchmarks, and
  renamed the corresponding ``num_frames`` and ``warmup_frames`` typed request
  fields to ``num_steps`` and ``warmup_steps``. Use the step-based names. Pass
  ``0`` warm-up steps to include every step in timing.
* **Breaking:** Changed automatic volume tetrahedralization to require the
  ``tetrahedralization`` optional dependencies. Install them with
  ``uv sync --inexact --extra tetrahedralization``, or with
  ``pip install "isaaclab[tetrahedralization]"`` from a wheel, or
  ``./isaaclab.sh -i tetrahedralization`` with the legacy installer. The optional
  ``pytetwild`` dependency now uses the 0.3 release series, adding Linux aarch64
  support alongside Linux x86_64 and Windows amd64.
* Changed the reconstructed :attr:`~isaaclab.sensors.camera.Camera.data` intrinsic matrices to use the
  authored OpenCV ``fx/fy/cx/cy`` when a lens-distortion model is present, so they reflect a real
  calibration (non-square pixels or an off-center principal point) instead of assuming ``fx == fy`` and
  a centered principal point.
* **Breaking:** Changed the default ``--collision_type`` in ``scripts/tools/convert_mjcf.py`` from
  ``default`` to ``Convex Hull`` and restricted the flag to the collision approximations
  supported by the MJCF importer. Previously accepted free-form values now fail argument
  parsing; pass one of the listed choices instead.
* **Breaking:** Changed ``scripts/tools/convert_urdf.py`` and ``scripts/tools/convert_mjcf.py``
  to accept only converter arguments plus the ``--viz`` preview option.
  :class:`~isaaclab.app.AppLauncher` flags (e.g. ``--headless``, ``--livestream``, ``--device``)
  are no longer accepted; they never affected the conversion output. Use the ``LIVESTREAM``
  environment variable for remote streaming.
* Changed the URDF/MJCF converter CLI to enable the Isaac Sim importer extensions through the
  existing :func:`~isaaclab.sim.utils.enable_extension` helper, guarded by
  :func:`~isaaclab.utils.version.has_kit`, and to resolve them from the standalone importer wheel
  when running kitless.
* Changed the ``scripts/tools/convert_urdf.py`` and ``scripts/tools/convert_mjcf.py`` CLI flags to
  ``snake_case`` (e.g. ``--merge_joints``, ``--merge_mesh``), matching the rest of the repository.
  The hyphenated spellings (``--merge-joints``, ``--merge-mesh``, ...) remain accepted, so existing
  conversion commands keep working.
* Changed ``scripts/tools/convert_mesh.py`` to open its post-conversion preview through the Kit
  USD context (:func:`~isaaclab.sim.utils.show_stage_in_viewport`) so the converted asset is
  visible in the viewport.

Fixed
^^^^^

* Fixed RSL-RL training benchmarks to report their saved checkpoint and startup
  benchmarks to report their effective environment count.
* Fixed :func:`~isaaclab.utils.dict.class_to_dict` silently returning a
  :class:`~isaaclab.utils.string.ResolvableString` instance (rather than a plain :class:`str`)
  when the value appeared inside a tuple or list, causing ``OmegaConf.create`` to raise
  ``UnsupportedValueType`` for fields such as ``cloning_contexts``.
* Fixed ``scripts/tools/convert_urdf.py`` and ``scripts/tools/convert_mjcf.py`` exiting with
  code 0 when the conversion failed, which hid failures from shell scripts and CI pipelines.
* Fixed duplicate "Training Metrics" live-plot checkbox in the Kit visualizer UI. The checkbox
  was created by both :class:`~isaaclab.envs.ui.BaseEnvWindow` and
  :class:`~isaaclab.envs.ui.ManagerBasedRLEnvWindow`; it is now created only by the base window.
* Fixed :class:`~isaaclab.ui.widgets.ManagerLiveVisualizer` and
  :class:`~isaaclab.ui.widgets.DirectScalarLiveVisualizer` raising
  ``UnboundLocalError: cannot access local variable 'omni'`` when a live-plot
  checkbox was toggled a second time. The ``omni.kit.app`` import was inside a
  conditional branch that was skipped on re-entry, leaving ``omni`` unbound when
  ``omni.ui`` was used later in the same function.


14.0.1 (2026-07-30)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``./isaaclab.sh --docs`` to build with the shared documentation dependencies.


14.0.0 (2026-07-29)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :mod:`isaaclab.benchmark` as the public benchmark framework and added
  typed Python requests for runtime, startup, training, and play workflows.
* Added an optional serialized synchronized breakdown of time inside and outside
  simulation calls; the outside-simulation remainder is not classified as
  overhead.
* Added :mod:`isaaclab.cloner.path` and :mod:`isaaclab.cloner.query`, holding the
  segment-boundary-safe prim-path primitives and the clone-plan queries respectively.
* Added exhaustive standalone demo and tutorial smoke-test coverage across
  declared physics, renderer, and visualizer combinations, with the headless
  demo matrix enabled in CI.
* Added optional orientation-threshold tracking to
  :class:`~isaaclab.envs.mdp.UniformPoseCommand` and a shared
  :func:`~isaaclab.envs.mdp.pose_command_success` termination term.

Changed
^^^^^^^

* Changed :class:`~isaaclab.app.AppLauncher` to no longer intercept ``SIGSEGV`` at the
  Python level. A Python handler cannot run for a synchronous segfault on the main
  thread, reported a successful exit for segfaults on worker threads, and replaced the
  carb crash reporter's handler. Native crashes now follow the default signal action,
  so the crash reporter can produce minidumps again.
* **Breaking:** Replaced the internal :mod:`isaaclab.test.benchmark` API and
  removed backend-specific compatibility scripts. Import :mod:`isaaclab.benchmark`
  and use the supported ``scripts/benchmarks/{runtime,startup,training,play}.py``
  launchers, ``isaaclab benchmark``, or
  :func:`~isaaclab.benchmark.run_benchmark` instead.
* **Breaking:** Standardized benchmark warm-up arguments. Runtime and play use
  ``--warmup_frames``, and :class:`~isaaclab.benchmark.BenchmarkPlayRequest` uses
  ``warmup_frames``. Training continues to use ``--warmup_steps``. Pass the
  corresponding option with a value of ``0`` to include every step in timing.
* Changed runtime benchmarks to report effective throughput over the complete
  measured interval and added environment-step host-return rates across runtime,
  play, and training benchmarks.
* **Breaking:** Reorganized the cloner path/plan helpers into the :mod:`isaaclab.cloner.path`
  and :mod:`isaaclab.cloner.query` submodules, accessed module-qualified, and removed the
  ``isaaclab.cloner.cloner_utils`` module. Migrate as follows:

  * ``split_clone_template`` to :func:`isaaclab.cloner.path.split`
  * ``get_suffix`` to :func:`isaaclab.cloner.path.relativize`
  * ``replace_path_prefix`` to :func:`isaaclab.cloner.path.rebase`
  * ``resolve_clone_plan_source(path_expr, plan)`` to
    :func:`isaaclab.cloner.query.path_to_source` with argument order ``(plan, path_expr)``
  * ``iter_clone_plan_matches(plan, path_expr)`` to :func:`isaaclab.cloner.query.iter_sources`
  * ``ClonePlan.from_env_0(...)`` to :func:`isaaclab.cloner.clone_plan_from_env_0`
* **Breaking:** Changed standalone demos that require Isaac Sim PhysX to use
  ``isaacsim_physx`` explicitly. Replace ``--physics physx`` with
  ``--physics isaacsim_physx`` when launching these demos.

Fixed
^^^^^

* Fixed the abort-signal handler of :class:`~isaaclab.app.AppLauncher` re-entering
  ``SimulationApp.close()`` when a signal arrived while the app was already closing.
  The nested calls recursed until the stack overflowed, which prevented distributed
  training workers from shutting down on ``SIGTERM`` (the launcher had to escalate to
  ``SIGKILL``) and masked the failure behind a spurious segmentation fault. A
  re-entrant signal now falls back to the default signal action. The ``atexit`` close
  arms the same guard so a signal during a normal shutdown cannot start a nested
  teardown.
* Fixed signal-terminated processes reporting a successful exit status. Kit fast
  shutdown terminated the process with exit code 0 from inside the graceful close, so
  a ``SIGTERM``-ed worker was recorded as succeeded by distributed launchers. The
  handler now closes the app with the conventional killed-by-signal status
  (``close(exit_code=128 + signum)``; the app performs its full teardown before
  exiting on ``isaacsim.simulation_app`` >= 2.18.5) and re-raises the signal with the
  default action if the close returns.
* Fixed ``Ctrl-C`` terminating the process with exit code 0 before ``finally`` blocks
  or ``KeyboardInterrupt`` handlers in user code could run. ``SIGINT`` is restored to
  Python's default handler; the app is still closed by the ``atexit`` callback.
* Fixed the ``atexit`` close replacing the exit status of an unhandled exception with
  a successful exit code 0 under Kit fast shutdown. The close now passes a failure
  exit code when an exception is pending.
* Fixed OVPhysX rigid-body material randomization to accept explicit selectors
  that contain all bodies.
* Fixed the clone-plan queries treating environment ids as
  :attr:`~isaaclab.cloner.ClonePlan.clone_mask` column indices, so a plan whose
  :attr:`~isaaclab.cloner.ClonePlan.env_ids` are not ``0..num_clones-1`` reported the wrong
  environments and indexed the wrong column, disagreeing with
  :func:`~isaaclab.cloner.replicate`.
* Fixed :func:`isaaclab.cloner.query.iter_sources` (previously ``iter_clone_plan_matches``)
  dropping asset variants in scenes with more than ten environments, because rows were ranked
  by their destination template with the row's first environment id substituted.
* Fixed :func:`isaaclab.cloner.query.path_to_source` resolving a concrete clone path in a
  heterogeneous plan to the first populated variant rather than the one its own environment
  was cloned from.
* Fixed the prototype-side queries picking the first matching plan row where the clone-side
  queries picked the most specific one. Both now resolve to the nearest owning row.
* Fixed :func:`isaaclab.cloner.path.split` accepting a template with more than one ``"{}"``
  slot, and the path primitives not accepting ``"/"`` as a root.
* Fixed the Newton bin-packing demo dropping contacts and constraints when its
  MJWarp buffers overflowed.
* Fixed :meth:`~isaaclab.envs.DirectRLEnv.reset` to store the observation buffer like
  :meth:`~isaaclab.envs.DirectRLEnv.step`, and exposed it on the
  multi-agent-to-single-agent adapter.


13.3.0 (2026-07-28)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab.sensors.camera.CameraCfg.background_color` to
  :class:`~isaaclab.sensors.camera.CameraCfg` as a unified cross-backend way to set the camera
  background to a solid color. Accepts normalized RGB floats ``(r, g, b)`` in ``[0, 1]``;
  defaults to ``None`` (each backend's original default background).

Changed
^^^^^^^

* Bundled ``ovstage`` into the ``ovrtx`` and ``ovphysx`` install extras so it is installed
  automatically alongside either OV runtime. The standalone ``ov[ovstage]`` selector has been
  removed; use ``ov[ovrtx]`` or ``ov[ovphysx]`` (or ``ov[all]``) instead.
* Changed the OmniClient dependency to require ``omniverseclient==2.72.3``
  for compatibility with OVPhysX 0.5.
* **Breaking:** Changed the root ``uv run`` extras from ``ov`` and ``rtx`` to
  ``ovphysx`` and ``ovrtx``. Use ``--extra ovphysx`` and ``--extra ovrtx``.
* Changed the experience-file fallback for the asset root to read
  ``persistent.isaac.asset_root.default`` before the legacy
  ``persistent.isaac.asset_root.cloud``, matching the setting that Isaac Sim resolves.
  Redirecting Isaac Lab assets by editing only ``persistent.isaac.asset_root.cloud`` in an
  experience file therefore no longer has any effect, because the shipped experiences leave
  ``persistent.isaac.asset_root.default`` pointing at the cloud. Set the
  ``ISAACSIM_ASSET_ROOT`` environment variable instead, or edit
  ``persistent.isaac.asset_root.default``.

* Changed the ``isaaclab.python`` and ``isaaclab.python.headless`` experiences to load
  ``isaacsim.storage.native``, so the Isaac Sim asset-root APIs apply
  ``ISAACSIM_ASSET_ROOT`` as well.

Fixed
^^^^^

* Fixed the asset root ignoring the documented ``ISAACSIM_ASSET_ROOT`` environment
  variable, which prevented local, self-hosted, and air-gapped asset roots from being
  used with :attr:`~isaaclab.utils.assets.NUCLEUS_ASSET_ROOT_DIR` and the paths derived
  from it.
* Fixed :class:`~isaaclab.devices.Se3SpaceMouse` and
  :class:`~isaaclab.devices.Se2SpaceMouse` not detecting the 3Dconnexion
  SpaceNavigator.


13.2.1 (2026-07-27)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :meth:`~isaaclab.sim.schemas.modify_articulation_root_properties` to author
  the fixed-root-link world joint directly with USD on every backend instead of calling
  ``omni.physx.scripts.utils.createJoint``. This removes the ``omni.physx`` dependency
  from the spawn path, which previously raised ``ModuleNotFoundError`` when spawning
  fixed-base articulations on kitless backends (e.g. Newton).


13.2.0 (2026-07-26)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a ``newton:heightfield:resolution`` attribute on generated terrain colliders in
  :class:`~isaaclab.terrains.TerrainImporter`, recording the terrain's horizontal grid spacing so
  backends that support heightfield collision can replace the terrain collision mesh with an
  equivalent heightfield. The attribute is inert for backends that do not consume it.
* Added :attr:`~isaaclab.terrains.SubTerrainBaseCfg.convert_to_heightfield` to control whether a
  sub-terrain is converted to a heightfield. Height field sub-terrains
  (:class:`~isaaclab.terrains.height_field.HfTerrainBaseCfg`) default it to True since the conversion
  is exact for them, while mesh sub-terrains default it to False since the conversion is lossy. The
  terrain is only converted when every sub-terrain enables the flag.

Changed
^^^^^^^

* Changed the ``physx`` launcher selector to resolve to Isaac Sim PhysX when a
  Kit renderer or Kit viewer is requested and to OvPhysX otherwise. Use
  ``isaacsim_physx`` to force Isaac Sim PhysX.
* Changed the mesh sub-terrains in ``ROUGH_TERRAINS_CFG`` to enable
  :attr:`~isaaclab.terrains.SubTerrainBaseCfg.convert_to_heightfield`, so the rough locomotion terrain
  is collided against as a heightfield on backends that support it. Set the flag back to False on the
  ``pyramid_stairs``, ``pyramid_stairs_inv``, or ``boxes`` sub-terrains to collide against the original
  mesh instead.

Fixed
^^^^^

* Fixed ``./isaaclab.sh --install`` unnecessarily building ``nlopt==2.6.2`` on
  ARM Linux (e.g. DGX Spark), where it fails with CMake 4.x. The ARM-only
  ``nlopt`` pre-install and its temporary ``swig`` install were removed because
  ``nlopt`` is only pulled in by Linux x86_64 dependencies.

* Fixed unavoidable ARM source builds such as ``egl-probe==1.0.2`` failing when
  CMake 4.x rejects policy compatibility older than 3.5. The installer now
  temporarily sets ``CMAKE_POLICY_VERSION_MINIMUM=3.5`` during ARM dependency
  builds.
* Fixed :class:`~isaaclab.envs.mdp.events.randomize_rigid_body_material` crashing on the Newton
  Kamino solver, which shares contact materials across shapes and environments and rejects
  per-shape overrides. On Kamino it now samples one value per build-time material group and
  broadcasts it to every environment; all other Newton solvers keep per-shape sampling.


13.1.0 (2026-07-25)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Relaxed ``func`` annotation on :class:`~isaaclab.managers.ObservationTermCfg`,
  :class:`~isaaclab.managers.RewardTermCfg`, and
  :class:`~isaaclab.managers.TerminationTermCfg` to ``Callable[..., torch.Tensor | None]``
  so kernel-style ``func(env, out) -> None`` terms type-check alongside the
  existing torch return-tensor form.
* **Breaking:** Renamed the ``"instance_segmentation_fast"`` camera data type to
  ``"instance_segmentation"``. The new name conveys the functionality (requires prims tagged
  with semantic labels) and aligns with the existing ``"semantic_segmentation"`` data type. The
  ``_fast`` suffix leaked an implementation detail (non-stable instance IDs) that is not meaningful
  for Newton, where IDs are always stable.

  Migration: replace ``"instance_segmentation_fast"`` with ``"instance_segmentation"`` in all
  :attr:`~isaaclab.sensors.camera.CameraCfg.data_types` lists and ``camera.data.output`` /
  ``camera.data.info`` key lookups.

  :attr:`~isaaclab.renderers.output_contract.RenderBufferKind.INSTANCE_SEGMENTATION_FAST` has been
  removed; use :attr:`~isaaclab.renderers.output_contract.RenderBufferKind.INSTANCE_SEGMENTATION`
  instead.

Fixed
^^^^^

* Fixed :meth:`~isaaclab.managers.CurriculumManager.get_active_iterable_terms`
  crashing with ``TypeError`` when a curriculum term state is a ``dict``, which
  broke Newton visualizer live plots during training.


13.0.0 (2026-07-24)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a protected direct-environment hook for backend-native device-mask resets.
* Added :attr:`~isaaclab.visualizers.BaseVisualizer.physics_backend` property to
  :class:`~isaaclab.visualizers.BaseVisualizer` to expose the active physics backend
  name at runtime, surfaced in the Kit viewport title, Newton ImGui panel, Rerun
  stream, and Viser label.
* Added ``has_joint_ordering`` and ``has_body_ordering`` properties to the
  articulation data container, reporting whether a non-identity public
  joint or body ordering is active without re-deriving it from the map.
* Added ``stop_on_success`` parameter to the :func:`~isaaclab.sim.utils.apply_nested` decorator to
  control whether the traversal skips a prim's descendants once the wrapped function succeeds on it.
* Added the ``global_world_only`` field to :class:`~isaaclab.sensors.RayCasterCfg`, and the
  ``sensor_shape_prim_expr`` and ``filter_shape_prim_expr`` fields to
  :class:`~isaaclab.sensors.ContactSensorCfg`. These configure Newton-backend behavior and are
  ignored by the PhysX and OvPhysX backends, so a single
  :class:`~isaaclab.sensors.RayCasterCfg` or :class:`~isaaclab.sensors.ContactSensorCfg` selects the
  matching backend implementation automatically without a per-task preset.
* Added :func:`isaaclab.sim.enable_extension`, :func:`isaaclab.sim.disable_extension`, and
  :func:`isaaclab.sim.get_extension_path` for interacting with Kit extensions without Isaac Sim utility dependencies.
* Added support for an optional ``demo_recorder_cfg_entry_point`` Gym registry entry in demonstration collection.
* Added :mod:`isaaclab.renderers.segmentation_colors`, a shared host + Warp implementation of the
  Replicator-compatible segmentation colorization (``random_color_from_id`` / ``color_hash`` /
  ``pack_rgba`` and the reserved ``BACKGROUND`` / ``UNLABELLED`` ids). It provides a single source of
  truth for the color palette used by the OVRTX and Newton Warp renderers so colorized segmentation
  outputs are visually consistent across backends.
* Added :attr:`~isaaclab.cloner.CloneCfg.clone_combinations` support for
  heterogeneous scenes backed by direct clone plans.
* Added :func:`~isaaclab.scene.add` to fold environment-scoped scene
  assets into heterogeneous clone combinations while deduplicating equivalent
  environment definitions.
* Added a direct clone-only demo that composes registered flat PhysX task
  scenes, excludes task scenes whose floor is not at level 0, and replaces
  task lights and floors with one Dome light and one shared ground plane,
  without constructing task environments.
* Added :meth:`~isaaclab.envs.ManagerBasedRLEnvCfg.play_mode`,
  :meth:`~isaaclab.envs.DirectRLEnvCfg.play_mode` and
  :meth:`~isaaclab.envs.DirectMARLEnvCfg.play_mode` to define play-mode overrides on the
  environment configuration. Play scripts call this method after the configuration is loaded.
  The base implementations cap the number of environments at 50 and disable observation
  corruption/noise; task configurations can override the method to customize playback behavior.
* Added :attr:`~isaaclab.cloner.CloneCfg.replicate_physics` as the cloner-side home of the
  policy; :class:`~isaaclab.scene.InteractiveScene` pipes the scene flag into it and
  :func:`~isaaclab.cloner.replicate` applies it.
* Added :attr:`~isaaclab.assets.AssetBaseCfg.cloning_contexts` to override, per asset, the
  physics cloning contexts resolved at replication time; ``None`` uses the active backend's
  default physics context (``isaaclab_<backend>.cloner.PHYSICS_CONTEXT``). USD clones are
  added automatically under Kit and are not authored through this field.
* Added :class:`~isaaclab.ui.live_plots.ManagerLivePlots`, a backend-agnostic data collector
  that samples manager terms each step and feeds them to any visualizer backend.
* Added :meth:`~isaaclab.visualizers.BaseVisualizer.add_live_plots` and
  :meth:`~isaaclab.visualizers.BaseVisualizer._render_live_plots` to
  :class:`~isaaclab.visualizers.BaseVisualizer`, providing a unified entry point for live
  plotting across all visualizer backends.

Changed
^^^^^^^

* **Breaking:** Changed the velocity-limit semantics of implicit actuators.
  :attr:`~isaaclab.actuators.ActuatorBaseCfg.velocity_limit` now describes the joint's peak
  velocity: it populates the articulation data buffers (e.g.
  :attr:`~isaaclab.assets.ArticulationData.soft_joint_vel_limits`, read by velocity-limit
  terminations and rewards) and is not pushed to the physics solver, while
  :attr:`~isaaclab.actuators.ActuatorBaseCfg.velocity_limit_sim` remains the solver-level
  clamp. Setting both on an implicit actuator is now valid (previously a ``ValueError``).
  Configurations that set only ``velocity_limit_sim`` or neither attribute behave exactly as
  before. Configurations that set only ``velocity_limit`` change behavior: the value was
  previously ignored for implicit actuators (with a deprecation warning) and now feeds the
  velocity-limit data buffers, which affects velocity-limit terminations and rewards; a
  warning is emitted at actuator construction in this case. To keep the old behavior, remove
  ``velocity_limit`` from the actuator configuration; to impose a solver-level clamp, use
  ``velocity_limit_sim``.
* **Breaking:** Removed ``ISAACLAB_METADATA`` and ``ISAACLAB_EXT_DIR`` from :mod:`isaaclab`.
  These were populated from the now-deleted ``config/extension.toml`` Kit extension manifest.
  Use :attr:`isaaclab.__version__` for version information instead.
* Updated ``panda_instanceable.usd`` Nucleus path to
  ``Robots/FrankaEmika/Legacy/panda_instanceable.usd`` in doc examples and test files.
* Updated ``omniverseclient`` dependency from ``2.71.1.7015`` to ``2.72.1``
  for compatibility with newer versions of ovrtx (``0.4+``)
* Changed the Newton backend implementations selected by
  :class:`~isaaclab.sensors.RayCasterCamera`, :class:`~isaaclab.sensors.MultiMeshRayCaster`, and
  :class:`~isaaclab.sensors.MultiMeshRayCasterCamera` to their Warp-mesh ``Legacy``-prefixed classes,
  following :class:`~isaaclab.sensors.RayCaster` moving to the Newton scene BVH. These
  backend-dispatching sensors continue to work without configuration changes.
* Changed the runtime benchmark to exclude configurable warmup frames and
  report effective throughput over the complete measured interval, and
  report environment-step host-return rates across runtime, play, and training
  benchmarks. Added ``--warmup_frames`` to play benchmarks and
  ``--warmup_steps`` to training benchmarks to exclude the first N
  ``env.step()`` calls from environment-step timing. The new options default
  to ``1`` to remove cold start. Runtime and play now execute the requested
  warmup frames before the requested number of measured frames; pass
  ``--warmup_frames 0`` to measure the first frame. Added an optional serialized
  synchronized breakdown of time inside and outside simulation calls; the
  outside-simulation remainder is not classified as overhead.
* Changed the stock Kit experiences to stop registering deprecated Isaac Sim extension aliases and deprecated extension
  search paths. Custom Kit experiences should depend on current ``isaacsim.*`` or ``omni.*`` extensions directly.
* **Breaking:** Removed the deprecated command-line render flags. Omit visualizer selection for headless execution,
  use ``--viz kit`` for the Kit visualizer, and launch camera tasks without an additional camera option.
* Changed task-space action docstrings that advised keeping gravity compensation
  disabled on the Newton backend — :attr:`~isaaclab.assets.BaseArticulationData.gravity_compensation_forces`
  is now implemented on Newton, so ``gravity_compensation`` /
  ``enable_gravity_compensation`` may be enabled on both backends.
* Changed the :attr:`~isaaclab.cloner.CloneCfg.clone_strategy` default from
  :func:`~isaaclab.cloner.random` to :func:`~isaaclab.cloner.sequential`,
  matching :func:`~isaaclab.cloner.make_clone_plan` and
  :class:`~isaaclab.cloner.ReplicateSession`. Set
  ``clone_cfg.clone_strategy = random`` explicitly to keep random
  prototype-to-environment assignment.
* **Breaking:** Changed :data:`~isaaclab.cloner.REPLICATION_QUEUE` to hold asset cfgs instead
  of ``(cfg, BackendCtxCls)`` pairs: construction registers *which* cfgs participate via
  :func:`~isaaclab.cloner.queue_replication`, and *how* each is cloned resolves inside
  :func:`~isaaclab.cloner.replicate`. Code appending pairs should register the cfg and direct
  contexts through :attr:`~isaaclab.assets.AssetBaseCfg.cloning_contexts`.
* :attr:`~isaaclab.visualizers.VisualizerCfg.enable_live_plots` now defaults to ``True`` so
  live plots are active without requiring explicit opt-in.
* :meth:`~isaaclab.envs.ManagerBasedEnv.setup_manager_visualizers` now calls
  :meth:`~isaaclab.visualizers.BaseVisualizer.add_live_plots` on all active visualizers and is
  invoked unconditionally (previously only when ``sim.has_gui`` was ``True``), so standalone
  visualizers (Newton, Rerun, Viser) receive live plots in headless training runs.
* :class:`~isaaclab.ui.widgets.ManagerLiveVisualizer` now delegates data collection to
  :class:`~isaaclab.ui.live_plots.ManagerLivePlots` instead of calling
  :meth:`~isaaclab.managers.ManagerBase.get_active_iterable_terms` directly, aligning the Kit
  omni.ui path with the general backend-agnostic interface.
* **Breaking:** Renamed the ``newton`` renderer selector in the PPISP camera
  demo to ``newton_renderer``. Update commands to pass
  ``--renderer newton_renderer``.

Removed
^^^^^^^

* Removed ``config/extension.toml`` Kit extension manifest. Inter-package dependencies are now
  declared via PEP 508 ``file:`` references in ``[project.dependencies]`` of ``pyproject.toml``,
  ensuring standalone pip installs resolve local checkouts without a package index.
* Removed ``queue_usd_replication``: register the cfg with
  :func:`~isaaclab.cloner.queue_replication` and direct contexts through the cfg's
  ``cloning_contexts`` field instead.

Fixed
^^^^^

* Fixed contact sensors with history buffers to update at their configured cadence
  during lazy scene updates.
* Fixed LEAPP export baking zero ``kp``/``kd`` gains into the policy graph for policies trained
  with explicit actuators (e.g. :class:`~isaaclab.actuators.DCMotor`,
  :class:`~isaaclab.actuators.IdealPDActuator`). Such actuators compute their PD term internally
  and apply it as joint effort, leaving the simulation-level joint stiffness/damping at zero, so
  the exporter -- which read ``data.default_joint_stiffness`` / ``data.default_joint_damping`` --
  exported zero gains and the deployed policy was unactuated. The gain outputs are now sourced from
  ``asset.actuators`` so the exported graph carries the real PD gains for every actuator model.
* Fixed :func:`~isaaclab.cloner.usd_replicate` authoring missing intermediate
  ancestors of nested clone destinations (for example the ``Groceries`` scope in
  ``/World/envs/env_{}/Groceries/Object``) as ``over`` prim specs. The copied
  prims composed as undefined, so their references never expanded and renderers
  skipped them in every environment except the source one.
* Fixed :meth:`~isaaclab.sim.schemas.modify_rigid_body_properties` and
  :meth:`~isaaclab.sim.schemas.modify_mass_properties` only modifying the first rigid body on assets
  with nested rigid-body hierarchies (e.g. USD generated by the URDF importer in Isaac Sim 6.0 and
  later). The traversal now continues into the children of successfully handled prims for these
  functions.
* Fixed :func:`~isaaclab.sim.schemas.apply_rigid_body_properties`,
  :func:`~isaaclab.sim.schemas.apply_collision_properties`, and
  :func:`~isaaclab.sim.schemas.apply_mass_properties` force-applying their defining USD API on
  the input prim. They now modify the prims in the subtree that already carry the API, matching
  the legacy nested writers, and only apply a fresh API on the input prim when the subtree
  carries none. Previously, passing a fragment list for ``rigid_props`` on a USD asset whose
  spawn prim carries the articulation root turned the asset's links into nested rigid bodies,
  and the PhysX parser dropped the articulation's joints.
* Fixed :func:`~isaaclab.sim.schemas.apply_collision_properties` unconditionally returning
  ``True``. It now raises ``ValueError`` on an invalid prim path and reports fragment failures
  and skipped instanced prims in its return value, matching
  :func:`~isaaclab.sim.schemas.apply_rigid_body_properties` and
  :func:`~isaaclab.sim.schemas.apply_mass_properties`.
* Fixed training benchmarks to reject warm-up settings that leave no measured
  steps and close environments when training or result processing fails.
* Fixed effective throughput metrics to report the conventional sample standard
  deviation of observed rates.
* Fixed play benchmark environments not closing when policy loading,
  execution, or result processing failed.
* Fixed Pink IK controller initialization when the Isaac Sim experimental utilities extension was unavailable.
* Fixed mesh conversion initialization when the Isaac Sim experimental utilities extension was unavailable.
* Fixed MJCF conversion after removing the bundled Isaac Sim dependency extensions from application startup.
* Fixed GUI camera and XR applications missing the Replicator extension required by camera sensors.
* Fixed the GUI application failing to resolve its window icon path during startup.
* Fixed the documented wheel installation command missing the resolver overrides required by Isaac Sim.
* Fixed benchmark runs requesting OmniPerf output when using a Kit-less simulation preset.
* Fixed remaining scripts and deprecated XR utilities importing removed Isaac Sim extension helpers.
* Fixed pytest verbosity flags, including trailing flags, enabling verbose Kit logging during simulator tests.
* Fixed camera renderers retaining pre-reset transforms when an environment
  resets state without advancing the physics-step counter.
* Fixed :func:`~isaaclab.cloner.resolve_clone_plan_source` raising
  ``NotImplementedError`` for assets cloned into only a subset of envs, which
  blocked heterogeneous scenes where a robot type is present in just one task
  group. Partial-env coverage now resolves to a destination glob spanning only
  the envs that received the asset.
* Fixed static :class:`~isaaclab.assets.AssetBaseCfg` assets (e.g. tables) being
  spawned only into their source env in heterogeneous scenes. They are now queued
  for USD replication so the clone plan spreads them to every env of their group.
* Fixed USD replication double-applying per-env grid origins to assets cloned into
  nested (sub-env) destinations, which offset static assets to the wrong place.
  Env-origin transforms are now authored only on env-root prims; nested assets keep
  their intra-env transform and inherit the origin from their env parent.
* Fixed :attr:`~isaaclab.scene.InteractiveSceneCfg.replicate_physics` being ignored since the
  replication-session refactor: scenes configured with ``replicate_physics=False`` invoked
  native physics replication anyway, silently discarding per-environment USD differences
  (e.g. prestartup scale randomization). Cloning is now USD-only in that case, so the physics
  engine parses each environment's USD prims directly; assets whose only cloning mechanism is
  physics replication are not cloned.
* Fixed the Franka arms demo asset URL and OVRTX camera scene localization.

* Fixed the heterogeneous-scene demo to use the current launcher arguments and
  registered Digit task identifier.


12.0.0 (2026-07-15)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added articulation ordering utilities and optional :class:`~isaaclab.assets.ArticulationCfg`
  fields for public joint/body ordering presets.
* Added :meth:`~isaaclab.assets.Articulation.map_body_ids_to_backend` and
  :meth:`~isaaclab.assets.Articulation.map_joint_ids_to_backend` to translate
  public-order body/joint indices into backend view order for raw-view interop.
* Added the ``__backend_native_orderings__`` class attribute on
  :class:`~isaaclab.assets.BaseArticulation` so backends declare which symbolic
  ordering conventions their native order satisfies, enabling the identity
  fast path without editing the core resolvers.
* Added :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.update_geometries` as a renderer
  lifecycle hook for syncing mutable geometry attributes before rendering.

Changed
^^^^^^^

* Changed custom :class:`~isaaclab.assets.BaseArticulation` backends to expose
  backend joint/body names and ordering maps. Existing backends continue to
  work through deprecated fallbacks; override
  :attr:`~isaaclab.assets.BaseArticulation.backend_joint_names` and
  :attr:`~isaaclab.assets.BaseArticulation.backend_body_names` before these
  properties become abstract in a future release.
* Renamed :meth:`~isaaclab.renderers.render_context.RenderContext.update_transforms` to
  :meth:`~isaaclab.renderers.render_context.RenderContext.update_scene_state`, which invokes
  both :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.update_transforms` and
  :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.update_geometries`.
* Renamed :meth:`~isaaclab.renderers.render_context.RenderContext.reset_transform_cadence` to
  :meth:`~isaaclab.renderers.render_context.RenderContext.reset_scene_state_cadence`.


11.3.0 (2026-07-14)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`isaaclab.test.utils.DeviceScope`,
  :func:`isaaclab.test.utils.test_devices`, and
  :func:`isaaclab.test.utils.resolve_test_sim_device` to parametrize unit tests
  and launch Kit from the same runtime device mask. Composable scopes cover
  common cases, string masks support custom combinations, and multi-GPU CI
  narrows the runtime to one non-default GPU per shard without changing
  single-GPU CI behavior.
* Added :func:`~isaaclab.utils.warp.warp_math.replace_background_depth_wp` to replace non-positive
  (background / beyond-far) depth values with a fill value, for ray tracers that use ``0.0`` rather
  than ``+inf`` as the depth background sentinel.

Changed
^^^^^^^

* **Breaking:** Converted :func:`~isaaclab.envs.mdp.reset_root_state_uniform` and
  :func:`~isaaclab.envs.mdp.joint_vel_out_of_limit` to class-based manager terms that bake
  their range and joint-index tensors at construction, removing a synchronizing
  host-to-device copy per call. Configurations referencing the terms through
  ``func=mdp.<term>`` are unaffected; direct function calls must construct the term first.
* Changed :meth:`~isaaclab.managers.TerminationManager.reset` to move episodic termination
  statistics to the host in one transfer instead of one synchronizing ``.item()`` per term.
* Changed :class:`~isaaclab.envs.mdp.randomize_physics_scene_gravity` to rewrite its baked
  distribution tensors only when the requested ranges change, removing six small
  host-to-device copies per reset batch.

Fixed
^^^^^

* Fixed first runs through the CLI failing out of the box on Linux aarch64 (e.g. DGX Spark):
  python subprocesses now preload the system ``libgomp`` automatically instead of exiting with
  a warning banner that asks the user to export ``LD_PRELOAD`` by hand. Also documented
  ``OMNI_KIT_ACCEPT_EULA=yes`` for non-interactive first launches and the aarch64 build path
  in the source installation guide.
* Fixed deformable-body support being uninstallable on Linux aarch64: ``pytetwild`` was
  platform-gated to x86_64 from when it had no aarch64 wheel, so the deformables demo and
  tutorial failed with ``ModuleNotFoundError`` after a full install. Version 0.3.0 ships
  manylinux aarch64 wheels and is now installed there (with its ``[all]`` extra, since it
  imports ``pyvista`` at import time but only declares it in that extra).


11.2.0 (2026-07-13)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab.sim.utils.has_deformable_body_api` to detect applied deformable body API
  schemas, including schemas authored as unregistered tokens (e.g. by Newton).

Changed
^^^^^^^

* Changed :meth:`~isaaclab.utils.buffers.CircularBuffer.append` to apply the first-push
  backfill branchlessly with :func:`torch.where`, removing a host-synchronizing ``nonzero``
  and a device-scalar branch per append while resets are pending.
* **Breaking:** Changed :func:`~isaaclab.sim.schemas.define_deformable_body_properties` to no longer
  remove a pre-existing deformable body setup before authoring a new one. Clear any previous setup
  before calling it, or use :func:`~isaaclab.sim.schemas.modify_deformable_body_properties` to update
  properties on an existing deformable body.

Fixed
^^^^^

* Fixed ``--video`` recording crashing with ``TypeError: must be real number, not NoneType``
  on fresh installs by bounding ``moviepy`` to ``>=1.0.3,<2.0.0.dev0``. The unbounded dependency
  let prerelease-allowing installs (as the documented Isaac Sim pip install performs) resolve
  the broken ``2.0.0.dev2`` build, whose ``write_videofile`` does not fall back to the clip fps;
  stable 2.x cannot be used because it caps ``pillow`` below the version Isaac Lab requires.
* Fixed Newton kitless deformable mesh spawning to avoid requiring Kit-only PhysX helpers.
* Fixed detection of deformable body API schemas authored as unregistered tokens (e.g. by Newton),
  so such assets are modified in place instead of being re-defined during spawning.


11.1.0 (2026-07-12)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the articulation-root schema-fragment API:
  :class:`~isaaclab.sim.schemas.ArticulationRootFragment` (marker) and
  :func:`~isaaclab.sim.schemas.apply_articulation_root_properties`, which applies a list of
  articulation-root fragments with ``UsdPhysics.ArticulationRootAPI`` as a presence-gated anchor
  and reproduces the legacy ``fix_root_link`` fixed-joint logic via a spawner-level flag.
* Added the :meth:`~isaaclab.physics.PhysicsManager.fix_articulation_root` capability, which fixes an
  articulation base to the world frame and returns the resulting root prim. The base implementation
  authors a backend-neutral fixed joint; backends whose parser relocates the articulation root (e.g.
  PhysX) override it, so :func:`~isaaclab.sim.schemas.apply_articulation_root_properties` applies every
  fragment to the single resulting root regardless of backend.

Changed
^^^^^^^

* Changed the spawner ``articulation_props`` slot
  (:attr:`~isaaclab.sim.spawners.UsdFileCfg.articulation_props`) to also accept a list of
  :class:`~isaaclab.sim.schemas.ArticulationRootFragment` fragments, and added the spawner-level
  :attr:`~isaaclab.sim.spawners.UsdFileCfg.fix_root_link` flag. Legacy single cfgs continue to
  work through a transition bridge in the spawn writer.

Fixed
^^^^^

* Fixed docker installs deleting ``pillow`` from Isaac Sim's
  ``omni.kit.pip_archive`` prebundle by relaxing the exact ``pillow==12.1.1``
  pin to a ``>=12.1.1`` floor. The exact pin forced a downgrade once the Isaac
  Sim base image prebundled a newer pillow, and the deletion dangled the
  per-file symlink farm on aarch64, breaking extension startup.


11.0.0 (2026-07-11)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a ``PlayBundle`` schema type and ``isaaclab benchmark play`` to load a trained checkpoint
  and benchmark policy inference for the RL library selected with ``--rl_library``
  (``rsl_rl``, ``rl_games``, ``skrl``, ``sb3``), emitting the policy's inference throughput plus
  reward / episode-length / success. The checkpoint is taken
  from ``--checkpoint`` (a local path, Nucleus URI, or ``latest``/``best`` selector)
  or, failing that, the published Nucleus checkpoint for the task.

Changed
^^^^^^^

* **Breaking:** Removed the legacy benchmark entry-point scripts now superseded by the unified
  ``runtime.py``, ``startup.py``, and ``training.py`` scripts: ``benchmark_non_rl.py``,
  ``benchmark_startup.py``, ``benchmark_rsl_rl.py``, and ``benchmark_rlgames.py``. The
  ``run_non_rl_benchmarks.sh``, ``run_physx_benchmarks.sh``, and ``run_training_benchmarks.sh``
  runner shells and the obsolete ``scripts/benchmarks/utils.py`` helper module were removed as
  well. Use ``runtime.py``, ``startup.py``, and ``training.py --rl_library <lib>`` instead;
  run the PhysX micro-benchmarks under ``source/isaaclab_physx/benchmark/`` directly. See the
  "Benchmark Scripts" section of the Isaac Lab 3.0 migration guide for the full command mapping.
* Changed the ``--deterministic`` flag of :class:`~isaaclab.app.app_launcher.AppLauncher` to publish
  ``/isaaclab/render/deterministic``. A rendering backend reads this setting on initialization and
  applies its own reproducible-rendering settings; the Isaac RTX backend is the current consumer.

Removed
^^^^^^^

* **Breaking:** Removed the public ``AppLauncher.apply_rtx_determinism_settings()``. To migrate, pass
  ``--deterministic`` to :class:`~isaaclab.app.app_launcher.AppLauncher` (which now publishes
  ``/isaaclab/render/deterministic``), or call
  :func:`isaaclab_physx.renderers.isaac_rtx_renderer_utils.apply_isaac_rtx_determinism_settings` on the
  Isaac RTX backend directly.

Fixed
^^^^^

* Fixed :func:`~isaaclab.utils.configclass.configclass` reordering class attributes when type
  annotations are provided on only some of them. Annotated attributes no longer jump ahead of
  non-annotated ones, so the resulting field order now matches the declaration order. This
  is important for configuration classes where the attribute order is meaningful, such as
  :class:`~isaaclab.scene.InteractiveSceneCfg`.
* Added a defensive fallback in :class:`isaaclab.app.AppLauncher` so it derives
  ``EXP_PATH`` from the installed ``isaacsim`` package when the env var is not
  set. ``isaacsim.bootstrap_kernel`` normally sets ``EXP_PATH`` on first import,
  but the early-return path in its bootstrap (triggered under some pip install
  layouts on aarch64) skips the env-var setup. Previously this caused
  ``KeyError: 'EXP_PATH'`` deep inside ``_resolve_experience_file``; now
  AppLauncher resolves the path from ``isaacsim.__file__`` and stores it back
  into the environment so subsequent code can rely on it.


10.2.0 (2026-07-10)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``isaaclab benchmark training`` to run real training with the library selected by
  ``--rl_library`` (``rsl_rl``, ``rl_games``, ``skrl``, or ``sb3``) and emit
  :class:`~isaaclab.test.benchmark.TrainingBundle` output through ``--benchmark_formatter``.
  The RSL-RL and RL-Games adapters support optional success-metric
  early stopping; physics and rendering backends are selected with ``presets=`` Hydra tokens.
* Added ``run.json`` manifests to benchmark training logs, enabling compatible
  runs to be selected through ``--checkpoint latest`` or ``--checkpoint best``.

Fixed
^^^^^

* Fixed SKRL and Stable-Baselines3 training bundles omitting task success rates
  reported by the environment.
* Fixed training bundles omitting Python-import and task-configuration startup timings.
* Fixed benchmark training help and RL-library adapter dispatch through
  ``isaaclab benchmark training``.
* Fixed RSL-RL training benchmarks failing in environments without Git LFS.
  Benchmark runs now skip RSL-RL source-state archiving while retaining
  TensorBoard metric logging.
* Fixed headless video recording (``--video`` / ``rgb_array``) forcing a Kit ``app.update()``
  on every environment step. :attr:`~isaaclab.sim.SimulationContext.is_rendering` no longer
  reports offscreen rendering as continuous rendering, so Kit is now pumped on demand only when
  a frame is actually requested. GUI, RTX sensor, visualizer, and XR rendering are unaffected.


10.1.0 (2026-07-09)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added physics-backend-agnostic ``runtime.py`` and ``startup.py`` benchmark
  entry points. They emit :class:`~isaaclab.test.benchmark.RuntimeBundle` and
  :class:`~isaaclab.test.benchmark.StartupBundle` outputs and select physics and
  rendering backends with ``presets=`` Hydra tokens.
* Added the ``uv run isaaclab benchmark`` entry point for runtime and startup benchmarks.
* Added OVPhysX backend support to :class:`~isaaclab.envs.mdp.events.randomize_rigid_body_material`.
  OVPhysX runs the PhysX solver, so materials are bucket-sampled (PhysX's 64000-material limit
  applies) and written per shape through the asset's
  :class:`~isaaclab_ovphysx.sim.views.OvPhysxView`. Randomizes all shapes; per-body selection via
  ``asset_cfg.body_ids`` is not supported, as the ovphysx wheel exposes no per-body shape counts.

Changed
^^^^^^^

* **Breaking:** Removed the ``--rendering_mode`` launcher argument. Isaac RTX
  camera rendering now uses the default rendering experience settings; override
  individual RTX settings through
  :class:`~isaaclab_physx.renderers.IsaacRtxRendererGlobalSettingsCfg`.
* Changed the Pink IK force-install stack in the install CLI to derive from the
  root ``pyproject.toml`` pins instead of a hardcoded list, so version bumps are
  made in one place.
* Moved Python logging-level resolution out of :class:`~isaaclab.app.AppLauncher` into the
  backend-agnostic helpers :func:`~isaaclab.app.logging_utils.resolve_python_logging_level` and
  :func:`~isaaclab.app.logging_utils.apply_python_logging_level`, so that ``--verbose`` / ``--info``
  now switch the Python logging level for kitless backends (Newton, OvPhysX) launched via
  :func:`~isaaclab.app.launch_simulation`, not just Kit-based runs.

Fixed
^^^^^

* Fixed benchmark recorder imports in uv environments by declaring the
  ``psutil`` dependency.
* Fixed the runtime benchmark to honor ``--device`` for Kitless physics
  backends.
* Fixed runtime and startup bundle metadata to record resolved task-default
  physics and rendering backends.
* Fixed runtime benchmark output to record Python-import and task-configuration
  startup timings.
* Fixed the startup benchmark total duration to end at the first synchronized
  environment step instead of including profile-report generation.
* Fixed passing a single Kit argument in the space-separated form (e.g.
  ``--kit_args "--ext-folder=/path/to/ext"``) failing with the argparse error
  "argument --kit_args: expected one argument" on every entry point, including the unified
  ``train``/``play`` commands and all ranks of the multi-GPU training launcher.
  :meth:`~isaaclab.app.AppLauncher.add_app_launcher_args` and the unified RL entry point
  dispatcher now normalize such pairs into single ``--kit_args=<value>`` tokens before parsing.
* Fixed duplicate ``L_thumb_distal_joint`` entry in the Fourier left hand DexPilot retargeting config
  (:file:`fourier_hand_left_dexpilot.yml`).
* Fixed docker installs deleting ``packaging`` from Isaac Sim's
  ``omni.isaac.core_archive`` prebundle by removing the ``packaging<24`` bound
  (no consumer requires it). The deletion dangled the symlink farm that
  ``omni.services.pip_archive`` shares with it and broke 13 extensions at
  startup.
* Added a fail-loud post-install check that aborts installation when pip
  operations leave a prebundled Isaac Sim package with a dangling
  ``__init__.py`` (other new dangling symlinks are reported as warnings).
* Fixed the ``isaacsim.robot_motion.pink`` extension failing to load after
  installation by moving the ``pin-pink`` pin from ``3.1.0`` to ``3.3.0``, which
  provides ``pink.exceptions.NoSolutionFound`` while staying below the pink 3.4
  task-API break. Environments installed manually should update with
  ``pip install pin-pink==3.3.0``.


10.0.0 (2026-07-08)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added explicit local/world scale getters
  :meth:`~isaaclab.sim.views.BaseFrameView.get_local_scales` and
  :meth:`~isaaclab.sim.views.BaseFrameView.get_world_scales` to the FrameView
  API, implemented for :class:`~isaaclab.sim.views.UsdFrameView`.  Scale
  writes go through the writer scope (see the ``xform-space-writer``
  fragment).

* Added :func:`~isaaclab.utils.warp.fabric.decompose_indexed_fabric_transforms`,
  :func:`~isaaclab.utils.warp.fabric.compose_indexed_fabric_transforms`,
  :func:`~isaaclab.utils.warp.fabric.update_indexed_local_matrix_from_world`, and
  :func:`~isaaclab.utils.warp.fabric.update_indexed_world_matrix_from_local`
  Warp kernels operating on :class:`wp.indexedfabricarray` for reading and
  writing Fabric ``Matrix4d`` attributes (``omni:fabric:worldMatrix`` /
  ``omni:fabric:localMatrix``).
* Added :class:`~isaaclab.sim.views.FrameViewSpaceWriterBase`, the new context-managed
  write API for ``FrameView``-managed prim transforms.  Open with
  ``view.xform_world_space_writer()`` or ``view.xform_local_space_writer()`` and call
  :meth:`~isaaclab.sim.views.FrameViewSpaceWriterBase.set_poses` /
  :meth:`~isaaclab.sim.views.FrameViewSpaceWriterBase.set_scales` inside the scope;
  the writer's ``__exit__`` derives the opposite-space matrices once and
  synchronizes once.  Only one writer scope may be active per view at a
  time.  View-level getters
  (:meth:`~isaaclab.sim.views.BaseFrameView.get_world_poses` etc.) raise
  :class:`RuntimeError` while a writer scope is active.

* Added the two concrete tag classes
  :class:`~isaaclab.sim.views.FrameViewWorldSpaceWriter` and
  :class:`~isaaclab.sim.views.FrameViewLocalSpaceWriter` returned by
  :meth:`~isaaclab.sim.views.BaseFrameView.xform_world_space_writer` /
  :meth:`~isaaclab.sim.views.BaseFrameView.xform_local_space_writer`.
* Added pytest *level* markers (``unit`` and ``integration``) and a ``rendering`` *flavor* marker
  registered in the repository-root ``pyproject.toml`` and applied per file via a module-level
  ``pytestmark``, so tests can be filtered by kind (e.g. ``pytest -m unit``, ``pytest -m "not unit"``,
  or ``pytest -m "integration and not rendering"``). The repository-root ``conftest.py`` records
  each test's markers into the JUnit XML report for CI to categorize uploaded results.
* Added ``ISAACLAB_FABRIC_USE_GPU_INTEROP`` to override the corresponding PhysX
  Fabric Kit setting without changing renderer multi-GPU behavior. The multi-GPU
  CI override is a temporary workaround to remove after the underlying Kit/PhysX
  problem is fixed.
* Added an ``isaacsim`` extra to the root ``pyproject.toml`` so the PhysX
  backend can be pulled in directly under uv, e.g.
  ``uv run --extra isaacsim isaaclab train --task Isaac-Cartpole-Direct presets=physx``.
  Isaac Sim narrows ``newton`` to its own pinned version, while the base install
  otherwise tracks the latest ``newton[sim]>=1.2.0`` from the package index.
* Added documentation for ``uv run`` workflows with repo-local Isaac Sim source or binary installs.

Changed
^^^^^^^

* Changed the Isaac Lab Kit experiences to use one renderer GPU by default. To
  enable single-process multi-GPU rendering, pass the ``renderer.multiGpu``
  settings explicitly through :class:`~isaaclab.app.AppLauncher`'s ``kit_args``.
* Centralized all Isaac Lab third-party dependencies (required and optional)
  into the root ``pyproject.toml`` as the single source of truth. The wheel
  builder (``tools/wheel_builder/gen_pyproject.py``) and the ``./isaaclab.sh -i``
  install CLI now read the root project's ``dependencies`` and
  ``optional-dependencies`` instead of per-sub-package declarations and
  ``tools/wheel_builder/res/python_packages.toml`` (removed). Sub-package
  ``pyproject.toml`` files no longer declare dependencies. The ``./isaaclab.sh -i``
  token syntax is unchanged.
* **Changed:** Newton (``newton[sim]``) is now a core dependency installed in
  every environment as the default physics engine, rather than an opt-in extra.
  The Newton interactive viewer GUI is also part of the base install, so the
  ``newton`` optional extra has been removed; the ``newton`` install token /
  ``--extra newton`` is now a no-op kept for backward compatibility.
* ``./isaaclab.sh -i`` now force-installs the pinned Newton git build (from
  ``[tool.uv].override-dependencies``) over the older ``newton[sim]`` bundled by
  Isaac Sim, so environments get the Newton version Isaac Lab targets.
* Added the ``[tool.isaaclab.versions]`` table to the root ``pyproject.toml`` as
  the single source of truth for externally-pinned versions (Isaac Sim, the
  torch stack, and the OV renderer/physics wheels). The install CLI, docs, and
  CI read these values; a unit test enforces that the literal pins in the extras
  and ``[tool.uv].override-dependencies`` stay in sync with the table.
* **Changed:** The aggregate ``all`` extra now contains only packages that can
  co-resolve with ``isaacsim`` (the documented ``[all,isaacsim]`` install).
  ``ov`` (OVRTX / OvPhysX), ``viser``, and the mimic USD-to-URDF converter
  (``nvidia-srl-usd-to-urdf``) are no longer pulled in by ``all`` because their
  pins conflict with isaacsim's; install them explicitly with ``--extra ov`` /
  ``--extra viser`` / ``--extra mimic`` when not using isaacsim.
* The Newton interactive viewer GUI (``imgui-bundle``, ``typing-extensions``) is
  now part of the base install, so the viewer's HUD controls work without
  ``--extra newton``. The ``newton`` extra / ``-i newton`` token is retained as a
  backwards-compatible alias.
* The Isaac Sim version is now declared once in the root ``pyproject.toml``
  ``isaacsim`` extra and read from there by the documentation build and the
  license-check CI workflow, instead of being hard-coded in each location.
* **Breaking:** Removed the standalone ``train``, ``play``, and ``train_multigpu``
  console scripts. These are now subcommands of the ``isaaclab`` entry point
  (``isaaclab train`` / ``isaaclab play`` / ``isaaclab train_multigpu``, e.g.
  ``uv run isaaclab train ...``) so they no longer clash with ``train``/``play``
  commands provided by other installed packages.
* Updated the ``launch_simulation`` runtime-compatibility error and help text to
  reference the suffix-less renderer presets ``ovrtx`` and ``isaacsim_rtx``
  instead of ``ovrtx_renderer`` and ``isaacsim_rtx_renderer``.

Fixed
^^^^^

* Fixed repeated sensor data reads re-running backend updates when the cached
  data was already fresh.
* Fixed PyTorch and Warp selecting different CUDA devices during simulation
  initialization.
* Fixed ``./isaaclab.sh -i`` (PhysX path) to install the Isaac Sim requirement
  pinned in the root ``pyproject.toml`` ``isaacsim`` extra, instead of a
  hard-coded ``isaacsim[all]>=6.0.0``. The install CLI now shares the single
  source of truth used by the docs, CI, and ``uv run --extra isaacsim``.
* Fixed a broken ``pxr`` (OpenUSD) runtime on x86_64 caused by co-installing
  ``usd-core`` and ``usd-exchange``. Both wheels vendor a complete ``pxr``
  package at different USD versions, so installing both left a mixed
  installation that raised ``RuntimeError: extension class wrapper for base
  class ... Tf_PyEnumWrapper has not been created yet`` on ``import pxr``.
  ``usd-exchange`` is now installed only on ``aarch64``/``arm64`` (where
  ``usd-core`` has no wheel); x86_64 uses ``usd-core`` as the sole ``pxr``
  provider.

Notes
^^^^^

* :meth:`~isaaclab.sim.views.BaseFrameView.get_scales` and
  :meth:`~isaaclab.sim.views.BaseFrameView.set_scales` remain supported as
  convenience helpers (not deprecated).  For reads where the space matters,
  prefer the explicit ``get_local_scales`` (operates on ``xformOp:scale``) or
  ``get_world_scales`` (composed world-space scale).  For writes that also
  update poses, prefer batching inside one scope:
  ``with view.xform_world_space_writer() as w: w.set_poses(...); w.set_scales(...)``
  (or ``xform_local_space_writer``).
  :class:`~isaaclab.sim.views.UsdFrameView` preserves prior behavior by
  defaulting :meth:`get_scales` / :meth:`set_scales` to local scales.
* :meth:`~isaaclab.sim.views.BaseFrameView.set_world_poses`,
  :meth:`~isaaclab.sim.views.BaseFrameView.set_local_poses`, and
  :meth:`~isaaclab.sim.views.BaseFrameView.set_scales` remain supported as
  convenience helpers (not deprecated).  Each opens a single-statement writer
  scope internally, so updating poses and scales through separate calls derives
  the opposite-space matrices and synchronizes twice.  For best performance,
  update both inside one scope:
  ``with view.xform_world_space_writer() as w: w.set_poses(...); w.set_scales(...)``
  (or :meth:`~isaaclab.sim.views.BaseFrameView.xform_local_space_writer`).
  The bundled examples use the writer scope to get this benefit; callers may
  keep the convenience helpers when code simplicity matters more than shaving
  a redundant derive/sync.


9.0.0 (2026-07-07)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a backend-agnostic benchmark core under :mod:`isaaclab.test.benchmark`,
  including the ``capture``, ``metrics``, ``builders``, ``stepping``,
  and ``profiling`` submodules, for assembling and emitting schema-v1 benchmark
  bundles (``RuntimeBundle`` / ``TrainingBundle`` /
  ``StartupBundle``).
* Added a ``schema`` output formatter that serializes a benchmark bundle through
  :class:`~isaaclab.test.benchmark.BaseIsaacLabBenchmark`, and taught
  ``BaseIsaacLabBenchmark`` to emit several formatters in one run from a
  comma-separated formatter selection and a new ``attach_bundle`` hook.
* Added runtime and package version metadata to schema benchmark bundles,
  including IsaacLab extensions, OVRTX, OVPhysX, MuJoCo, CUDA bindings, and
  USD Core.

Changed
^^^^^^^

* **Breaking:** Renamed the benchmark metrics-formatter module
  ``isaaclab.test.benchmark.backends`` to ``isaaclab.test.benchmark.formatters``, and the
  ``MetricsBackend`` / ``MetricsBackendInterface`` classes to ``MetricsFormatter`` /
  ``MetricsFormatterInterface``. The output formatter classes (``JSONFileMetrics``,
  ``SummaryMetrics``, ``OsmoKPIFile``, ``OmniPerfKPIFile``) are unchanged but now live in the
  ``formatters`` module — update imports from ``isaaclab.test.benchmark.backends`` to
  ``isaaclab.test.benchmark.formatters``. The
  :class:`~isaaclab.test.benchmark.BaseIsaacLabBenchmark` constructor keeps ``backend_type`` as
  an alias for the new ``formatter_type`` argument, so callers that pass ``backend_type=``
  continue to work unchanged.

Fixed
^^^^^

* Fixed multi-phase :class:`~isaaclab.test.benchmark.OsmoKPIFile` output
  overwriting earlier phases by writing one phase-suffixed JSON file per phase.
* Fixed benchmark run metadata to use resolved task defaults for physics and
  rendering backends.
* Fixed simulation launch failures being reported with a zero process exit
  status during Kit fast shutdown.
* Fixed benchmark metadata so Kit-full runs now report Kit and Isaac Sim
  versions while Kitless runs report null.
* Fixed benchmark metadata to report the installed OVPhysX runtime version.
* Fixed benchmark metadata to preserve null values for unavailable OVRTX and
  OVPhysX runtimes.
* Fixed intermittent kitless Newton training startup failures by avoiding overlapping standalone USD package providers on x86.


8.1.2 (2026-07-06)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :func:`~isaaclab.utils.images.normalize_camera_output_for_display` to map the
  ``motion_vectors`` data type, normalizing the per-pixel ``(u, v)`` offsets by their peak
  magnitude and packing them into an RGB image (``u`` -> red, ``v`` -> green) instead of
  scaling by ``255`` and returning a two-channel tensor. Callers that consumed the previous
  two-channel output should update to expect a three-channel ``[0, 1]`` image.


8.1.1 (2026-07-05)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed contact sensor activation for rigid bodies nested below other rigid bodies.


8.1.0 (2026-07-04)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the rigid-body physics-material "fragment" classes
  :class:`~isaaclab.sim.spawners.materials.RigidBodyMaterialFragment` (marker base) and
  :class:`~isaaclab.sim.spawners.materials.UsdPhysicsRigidBodyMaterialCfg` (solver-common
  ``physics:*`` friction/restitution/density), plus the family writer
  :func:`~isaaclab.sim.spawners.materials.spawn_rigid_body_material_from_fragments` and the slot
  dispatcher :func:`~isaaclab.sim.spawners.materials.spawn_physics_material`. Relevant
  ``physics_material`` slots now accept a single fragment or list alongside their legacy cfg form.
  Legacy material cfgs are current-stage-only: the dispatcher raises ``ValueError`` for an explicit
  non-current stage, while fragment-based materials support explicit-stage authoring.

* Added :attr:`~isaaclab.sim.spawners.materials.UsdPhysicsRigidBodyMaterialCfg.density` (writes
  ``physics:density``), completing the fragment's coverage of ``UsdPhysics.MaterialAPI``.
* Added :attr:`~isaaclab.sim.spawners.materials.RigidBodyMaterialBaseCfg.density`, so the legacy
  rigid material base authors every attribute the fragment authors.

Changed
^^^^^^^

* Narrowed :attr:`~isaaclab.sim.spawners.ShapeCfg.physics_material` from the broad
  :class:`~isaaclab.sim.spawners.materials.PhysicsMaterialCfg` to the rigid material base, a single
  rigid-material fragment, or a list of fragments.
* Extended the already rigid-only :attr:`~isaaclab.sim.spawners.GroundPlaneCfg.physics_material`
  and :attr:`~isaaclab.terrains.TerrainImporterCfg.physics_material` slots from the legacy
  :class:`~isaaclab_physx.sim.spawners.materials.RigidBodyMaterialCfg` type to
  :class:`~isaaclab.sim.spawners.materials.RigidBodyMaterialBaseCfg`, a single
  :class:`~isaaclab.sim.spawners.materials.RigidBodyMaterialFragment`, or a list of fragments.
  Deformable materials remain accepted where deformables can spawn
  (:class:`~isaaclab.sim.spawners.FileCfg` and :class:`~isaaclab.sim.spawners.MeshCfg`).
* Changed the generated-terrain material path to use
  :func:`~isaaclab.sim.spawners.materials.spawn_physics_material`, enabling fragment lists there.

Fixed
^^^^^

* Fixed mesh spawners rejecting valid rigid physics materials: the rigid-material check compared
  against the deprecated leaf class, so canonical
  :class:`~isaaclab_physx.sim.spawners.materials.PhysxRigidBodyMaterialCfg` and
  :class:`~isaaclab_newton.sim.schemas.NewtonMaterialPropertiesCfg` instances raised
  ``ValueError`` on rigid meshes. The check now accepts any
  :class:`~isaaclab.sim.spawners.materials.RigidBodyMaterialBaseCfg`.
* Fixed malformed fragment inputs reaching an opaque legacy ``func`` call. Direct and dispatched
  fragment calls now reject empty, mixed, and non-fragment inputs before creating a material prim.


8.0.3 (2026-07-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``latest`` and ``best`` checkpoint selectors to unified reinforcement learning training and play commands.

Fixed
^^^^^

* Fixed depth-only RTX cameras disabling color rendering in the viewport by restoring GUI-state publication from
  :class:`~isaaclab.app.AppLauncher`.


8.0.2 (2026-07-02)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Newton training videos to reuse the active visualizer framebuffer, preserving selected
  environments, the live camera, and markers without a second rendering pass.


8.0.1 (2026-07-01)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the Isaac Lab wheel's ``newton[sim]`` dependency pin to Newton
  commit ``2064e3b79807dcc1679d1eb86ef7efd9ef0f28ee`` and the core
  ``warp-lang`` dependency pin from ``1.14.0`` to
  ``1.15.0.dev20260626``. Projects that install these dependencies separately
  should use the same versions.


8.0.0 (2026-06-30)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Removed ``RenderCfg`` and ``SimulationCfg.render``. Configure
  Isaac RTX quality settings through
  :class:`~isaaclab_physx.renderers.IsaacRtxRendererGlobalSettingsCfg` on
  :attr:`~isaaclab_physx.renderers.IsaacRtxRendererCfg.global_settings` instead.

Fixed
^^^^^

* Fixed a crash (``undefined symbol: ncclDevCommCreate``) when launching the Isaac Sim
  streaming app (e.g. ``isaac-sim.streaming.sh`` / ``runheadless.sh``) from an Isaac Lab
  install against Isaac Sim 6.0. Isaac Sim's deprecated ``omni.isaac.ml_archive`` prebundle
  ships its own PyTorch and NCCL while Isaac Lab installs a different pinned PyTorch; on
  launch paths that do not import Isaac Lab (which otherwise deprioritizes the prebundle on
  ``sys.path``), the two NCCL copies collide and the prebundled torch binds to the wrong
  one. The install step that repoints the prebundle to the active environment now uses
  overlayfs-safe filesystem operations, so it works inside the Docker image build (where it
  previously failed silently with ``EXDEV`` / ``EINVAL``) and fails loudly if a shadowing
  copy remains.


7.5.0 (2026-06-28)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the mesh-collision schema-fragment API: the
  :class:`~isaaclab.sim.schemas.MeshCollisionFragment` marker and
  :class:`~isaaclab.sim.schemas.UsdPhysicsMeshCollisionCfg` (carrying the standard
  ``physics:approximation`` token via ``UsdPhysics.MeshCollisionAPI``).
* Added :func:`~isaaclab.sim.schemas.apply_mesh_collision_properties`, which applies
  ``UsdPhysics.MeshCollisionAPI`` as the implicit anchor, resolves the
  ``physics:approximation`` token from whichever cooking fragment is present (validated against
  :const:`~isaaclab.sim.schemas.MESH_APPROXIMATION_TOKENS`), and dispatches each fragment via its
  ``func``.
* Added the joint-drive schema-fragment API: the
  :class:`~isaaclab.sim.schemas.JointDriveFragment` marker and
  :class:`~isaaclab.sim.schemas.UsdPhysicsDriveCfg` (writing the typed multi-instance
  ``UsdPhysics.DriveAPI`` attributes). The drive fragment overrides its ``func`` with
  :func:`~isaaclab.sim.schemas.apply_drive`, which selects the angular/linear instance, performs
  the radian-to-degree conversion for angular drives, and skips tendon child prims.
* Added :func:`~isaaclab.sim.schemas.apply_joint_drive_properties` (applies a list of joint-drive
  fragments to all joint prims under a path; ``UsdPhysics.DriveAPI`` is presence-gated and applied
  only when a :class:`~isaaclab.sim.schemas.UsdPhysicsDriveCfg` fragment is present).
* Added an opt-in ``compute_final_obs`` flag (default ``False``) to
  :class:`~isaaclab.envs.DirectRLEnvCfg`, :class:`~isaaclab.envs.DirectMARLEnvCfg`, and
  :class:`~isaaclab.envs.ManagerBasedRLEnvCfg` that captures the terminal observation before a
  Same-Step autoreset and exposes it through ``extras["final_obs"]``. The captured observation has
  the same observation noise applied as the returned observation. When the flag is ``False`` the
  previous behavior is preserved (no capture, no extra observation computation).
* Declared the Same-Step autoreset mode in RL environment metadata.

Changed
^^^^^^^

* Changed the mesh-converter ``mesh_collision_props`` slot
  (:attr:`~isaaclab.sim.converters.MeshConverterCfg.mesh_collision_props`) to also accept a list of
  :class:`~isaaclab.sim.schemas.MeshCollisionFragment` fragments. Legacy single cfgs continue to
  work through a transition bridge in the converter.
* Changed the spawner ``joint_drive_props`` slot
  (:attr:`~isaaclab.sim.spawners.FileCfg.joint_drive_props`) to also accept a list of
  :class:`~isaaclab.sim.schemas.JointDriveFragment` fragments. Legacy single cfgs continue to work
  through a transition bridge at the from-files spawn site. Added the spawner-level
  ``ensure_drives_exist`` flag to reproduce the legacy minimal-stiffness behaviour for the fragment
  path.


7.4.0 (2026-06-27)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added an ``"adaptive_dls"`` ``ik_method`` to :class:`~isaaclab.controllers.DifferentialIKController`:
  a manipulability-aware damped least squares whose damping ramps from ``lambda_min`` toward
  ``lambda_max`` as the smallest task-Jacobian singular value drops below ``sigma_thresh``
  (Maciejewski-Klein style), keeping low-DOF / near-singular arms well-conditioned.
* Added an optional per-axis :attr:`~isaaclab.controllers.differential_ik_cfg.DifferentialIKControllerCfg.orientation_weight`
  (scalar or ``(wx, wy, wz)``) that soft-weights the orientation rows of a ``"pose"`` task, so an
  arm that cannot serve a full 6-DOF pose degrades gracefully instead of leaking orientation error
  into position.
* Added null-space joint-limit avoidance to :class:`~isaaclab.controllers.DifferentialIKController`
  via :attr:`~isaaclab.controllers.differential_ik_cfg.DifferentialIKControllerCfg.joint_limit_avoidance_gain` /
  :attr:`~isaaclab.controllers.differential_ik_cfg.DifferentialIKControllerCfg.joint_limit_avoidance_margin` and
  :meth:`~isaaclab.controllers.DifferentialIKController.set_joint_pos_limits`. When enabled, a
  center-seeking bias is projected into the null space of the position rows so it never perturbs
  the commanded end-effector position; :class:`~isaaclab.envs.mdp.actions.task_space_actions.DifferentialInverseKinematicsAction`
  injects the joint limits automatically.
* Added the tendon schema-fragment markers
  :class:`~isaaclab.sim.schemas.FixedTendonFragment` and
  :class:`~isaaclab.sim.schemas.SpatialTendonFragment`, which type the spawner
  ``fixed_tendons_props`` / ``spatial_tendons_props`` slots.
* Added :func:`~isaaclab.sim.schemas.apply_fixed_tendon_properties` and
  :func:`~isaaclab.sim.schemas.apply_spatial_tendon_properties`, the family writers that
  dispatch a list of tendon fragments via each fragment's ``func``. Tendons are a
  *tune-not-apply* family, so the writers tune the existing multi-instance tendon schemas
  without applying a new anchor schema.

Changed
^^^^^^^

* Changed :meth:`~isaaclab.controllers.DifferentialIKController.set_command` to renormalize the
  commanded quaternion for absolute ``"pose"`` commands, hardening the controller against slightly
  non-unit quaternion inputs. Existing unit-quaternion callers are unaffected.
* Changed the spawner ``fixed_tendons_props`` / ``spatial_tendons_props`` slots
  (:attr:`~isaaclab.sim.spawners.from_files.FileCfg.fixed_tendons_props`,
  :attr:`~isaaclab.sim.spawners.from_files.FileCfg.spatial_tendons_props`) to also accept one
  or more tendon fragments. Legacy single cfgs continue to work through a transition bridge in
  the spawn writer.
* :func:`~isaaclab.sim.schemas.apply_fixed_tendon_properties` and
  :func:`~isaaclab.sim.schemas.apply_spatial_tendon_properties` now raise
  ``ValueError`` when the prim at ``prim_path`` does not exist in the stage.
  Callers that previously relied on an implicit no-op for invalid paths must
  either validate the path beforehand or catch ``ValueError``.
  The aggregated return value is now ``False`` whenever any fragment applier
  reports failure; callers must not assume the return is always ``True`` even
  when the prim is valid.

Fixed
^^^^^

* Fixed native (non-Docker) ARM installation failing when ``swig`` is missing.
  The ``nlopt==2.6.2`` source build now installs ``swig`` via apt only for the
  duration of the build and purges it afterwards, so the GPL-licensed ``swig``
  is never left behind — in particular it is never shipped in the Docker image.
* Fixed Linux ARM installation by pre-installing ``nlopt==2.6.2`` before
  Isaac Lab dependencies are resolved, and by keeping ``swig`` available in
  Docker only until dependency installation completes.


7.3.0 (2026-06-26)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the mass schema-fragment API: the :class:`~isaaclab.sim.schemas.MassFragment` marker and
  :class:`~isaaclab.sim.schemas.MassCfg` (writes ``physics:mass`` / ``physics:density`` via
  ``UsdPhysics.MassAPI``). The legacy :class:`~isaaclab.sim.schemas.MassPropertiesCfg` remains the
  canonical name and continues to work unchanged.
* Added :func:`~isaaclab.sim.schemas.apply_mass_properties`, which applies a list of mass fragments
  with ``UsdPhysics.MassAPI`` as the implicit anchor.
* Added the collision schema-fragment API: the
  :class:`~isaaclab.sim.schemas.CollisionFragment` marker and
  :class:`~isaaclab.sim.schemas.UsdPhysicsCollisionCfg` (the ``physics:collisionEnabled``
  single-namespace fragment). Each fragment carries ``_usd_namespace`` / ``_usd_applied_schema``
  metadata and a ``func`` applier so a prim can carry collision properties from multiple USD
  namespaces at once.
* Added :func:`~isaaclab.sim.schemas.apply_collision_properties`, which applies a list of
  collision fragments with ``UsdPhysics.CollisionAPI`` as the implicit anchor.

Changed
^^^^^^^

* Changed automatic ``rtx`` launch-time renderer resolution to support the
  ``renderer=rtx`` selector.
* Changed the spawner ``mass_props`` slot
  (:attr:`~isaaclab.sim.spawners.RigidObjectSpawnerCfg.mass_props`) to also accept a single
  :class:`~isaaclab.sim.schemas.MassFragment` or a list of them. Legacy
  :class:`~isaaclab.sim.schemas.MassPropertiesCfg` cfgs continue to work through a transition bridge
  in the spawn writers.
* Changed the spawner ``collision_props`` slot
  (:attr:`~isaaclab.sim.spawners.RigidObjectSpawnerCfg.collision_props`) and the mesh-converter
  ``collision_props`` slot to also accept a list of
  :class:`~isaaclab.sim.schemas.CollisionFragment` fragments. Legacy single cfgs continue to work
  through a transition bridge in the spawn writers.

Fixed
^^^^^

* Fixed :func:`~isaaclab.sim.schemas.apply_mass_properties` to raise ``ValueError`` on an invalid
  prim path and to aggregate per-fragment results instead of always returning ``True``, matching
  :func:`~isaaclab.sim.schemas.apply_rigid_body_properties`.
* Fixed the spawn writers so an empty ``mass_props`` list is a harmless no-op rather than being
  forwarded to :func:`~isaaclab.sim.schemas.define_mass_properties` as an unexpected list.


7.2.0 (2026-06-25)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab.utils.renderers.isaac_rtx_per_env_scene_partition_enabled` to
  query whether per-environment Isaac RTX scene partitioning is enabled. Set
  ``ISAAC_LAB_ENABLE_ISAAC_RTX_PER_ENV_SCENE_PARTITION=1`` to enable authoring of
  ``primvars:omni:scenePartition`` and ``omni:scenePartition`` on the USD stage.
* Added the single-namespace schema-fragment API: :class:`~isaaclab.sim.schemas.SchemaFragment`,
  the :class:`~isaaclab.sim.schemas.RigidBodyFragment` marker, and
  :class:`~isaaclab.sim.schemas.UsdPhysicsRigidBodyCfg`. Each fragment carries
  ``_usd_namespace`` / ``_usd_applied_schema`` metadata and a ``func`` applier so a prim can
  carry rigid-body properties from multiple USD namespaces at once.
* Added :func:`~isaaclab.sim.schemas.apply_namespaced` (generic fragment writer) and
  :func:`~isaaclab.sim.schemas.apply_rigid_body_properties` (applies a list of rigid-body
  fragments with ``UsdPhysics.RigidBodyAPI`` as the implicit anchor).

Changed
^^^^^^^

* Changed the spawner ``rigid_props`` slot
  (:attr:`~isaaclab.sim.spawners.RigidObjectSpawnerCfg.rigid_props`) to also accept a list of
  :class:`~isaaclab.sim.schemas.RigidBodyFragment` fragments. Legacy single cfgs continue to
  work through a transition bridge in the spawn writers.

Fixed
^^^^^

* Fixed :func:`~isaaclab.sim.save_stage` rewriting URI asset paths, such as
  DomeLight texture URLs, into relative filesystem paths.


7.1.0 (2026-06-24)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the :meth:`~isaaclab.physics.physics_manager.PhysicsManager.provides_implicit_damping` and
  :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.provides_temporal_camera_data` capability
  classmethods on the runtime backend bases, so physics and renderer backends declare whether a
  camera observation carries the temporal information a policy needs to infer velocity (used to
  decide frame stacking). Base defaults: physics has implicit damping (``True``); a renderer
  provides no temporal data (``False``).
* Added :meth:`~isaaclab.renderers.Renderer.resolve_class` to resolve a renderer's implementation
  class from its configuration without instantiating it (so tasks can query the above classmethod
  before a simulation exists).

Fixed
^^^^^

* Fixed a crash where :class:`~isaaclab.envs.mdp.randomize_visual_color` used in ``reset`` mode
  raised ``AttributeError: 'NoneType' object has no attribute 'link_count'`` during environment
  startup on the PhysX backend. The randomizer authored USD (``SetInstanceable`` and material
  binding) on the articulation root prim, which invalidated the PhysX articulation view so that
  the subsequent at-play body-name resolution dereferenced a ``None`` metatype. It now scopes to
  descendant visual prims, mirroring :class:`~isaaclab.envs.mdp.randomize_visual_texture_material`.
* Fixed the wheel-builder ``newton[sim]`` dependency pin to use Newton commit
  ``79e95bf5571d70a0a46c8eaedc80644531d27368``, including the
  RenderContext triangle-mesh construction fix from `newton-physics/newton#3199
  <https://github.com/newton-physics/newton/pull/3199>`_.


7.0.5 (2026-06-23)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added OVPhysX backend dispatch typing for
  :class:`~isaaclab.sensors.FrameTransformer`.


7.0.4 (2026-06-18)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`~isaaclab.sensors.ray_caster.RayCaster`,
  :class:`~isaaclab.sensors.ray_caster.RayCasterCamera`,
  :class:`~isaaclab.sensors.ray_caster.MultiMeshRayCaster`, and
  :class:`~isaaclab.sensors.ray_caster.MultiMeshRayCasterCamera` factory
  dispatch under the OVPhysX backend. Each factory's
  ``_backend_class_names`` now routes ``"ovphysx"`` to the corresponding
  class in :mod:`isaaclab_ovphysx.sensors.ray_caster` instead of raising
  ``ModuleNotFoundError``.


7.0.3 (2026-06-17)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab.utils.assets.retrieve_git_asset_path` to pull assets
  from a git repository into a local cache, and
  :data:`~isaaclab.utils.assets.NEWTON_ASSET_DIR` for Newton asset defaults.
* Added the public v1.0 benchmark schema under :mod:`isaaclab.test.benchmark`
  (``schema`` and ``serialize`` submodules): the JSON contract for benchmark
  bundles produced by the standalone scripts under ``scripts/benchmarks/``.
  Exposes :class:`~isaaclab.test.benchmark.schema.RuntimeBundle`,
  :class:`~isaaclab.test.benchmark.schema.TrainingBundle`, and
  :class:`~isaaclab.test.benchmark.schema.StartupBundle` plus the supporting
  :class:`~isaaclab.test.benchmark.schema.Versions`,
  :class:`~isaaclab.test.benchmark.schema.Hardware`,
  :class:`~isaaclab.test.benchmark.schema.RunConfig`,
  :class:`~isaaclab.test.benchmark.schema.Runtime`,
  :class:`~isaaclab.test.benchmark.schema.Resources`, and
  :class:`~isaaclab.test.benchmark.schema.Learning` records, along with
  :func:`~isaaclab.test.benchmark.serialize.write_bundle_file` for emitting
  schema-compliant JSON atomically.
  Each bundle also carries an optional ``extra`` mapping of free-form scalar
  values for producer-specific data outside the stable contract.
* Added :func:`~isaaclab.sim.utils.newton_model_utils.replace_newton_builder_shape_colors` to
  propagate USD material and ``displayColor`` values into a Newton ``ModelBuilder``'s shape colors
  before clone replication, so cloned environments inherit correct colors without a separate
  post-finalize pass.
* Added a ``skip_forward`` argument to the abstract root, body, and joint state writers of
  :class:`~isaaclab.assets.BaseArticulation`, :class:`~isaaclab.assets.BaseRigidObject`, and
  :class:`~isaaclab.assets.BaseRigidObjectCollection` to defer cached-buffer invalidation when
  several writes are batched before a single forward pass.
* Added :func:`~isaaclab.utils.buffers.reset_timestamps` to invalidate a list of timestamped
  buffers in one call, shared by the backend asset data classes' cache-reset helpers.

Changed
^^^^^^^

* Extended :class:`~isaaclab.test.benchmark.recorders.GPUInfoRecorder` and the
  system memory recorder to also report per-device **peak** memory alongside
  the existing mean/std rows. New rows are ``"GPU Memory Used peak"``
  (``"GPU {i} Memory Used peak"`` for multi-GPU), ``"System Memory RSS peak"``,
  ``"System Memory VMS peak"``, and ``"System Memory USS peak"``. These peak
  rows are always emitted (initialised to ``0.0``) so downstream consumers see
  a consistent key set regardless of whether any sample was recorded.
* **Breaking:** Added abstract ``_reset_pose`` and ``_reset_velocity`` cache-invalidation hooks to
  :class:`~isaaclab.assets.BaseArticulationData`, :class:`~isaaclab.assets.BaseRigidObjectData`,
  and :class:`~isaaclab.assets.BaseRigidObjectCollectionData`. Custom simulation-backend subclasses
  must now implement both methods to remain instantiable: ``_reset_pose`` invalidates the
  pose-derived cached buffers and ``_reset_velocity`` the velocity-derived ones (see the Newton,
  PhysX, and OV PhysX data classes for reference implementations).


7.0.2 (2026-06-16)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated the multi-asset demo to use the shared simulation launcher and multi-backend physics selection path.
* Added shared utilities for resolving source-instance schema roots and matching deleted prim prefixes.

Fixed
^^^^^

* Fixed :class:`~isaaclab.physics.PhysicsManager` shutdown so inactive manager classes do not clear the active simulation context binding.


7.0.1 (2026-06-14)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated the ``newton`` extra installation message to list the Newton GL
  viewer's ``pyglet`` dependency.

Fixed
^^^^^

* Fixed SimulationContext reset ordering so initial visualizers are created before the timeline play event pump can invalidate freshly created PhysX tensor views.
* Fixed Pink IK USD-to-URDF conversion to use Isaac Sim's URDF exporter instead of the unavailable ``nvidia.srl`` package.


7.0.0 (2026-06-13)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the core ``warp-lang`` dependency pin for compatibility with latest Newton.
* Fixed the core ``usd-core`` dependency pin to stay on the Isaac Sim compatible USD ABI.
* Fixed the wheel-builder ``newton[sim]`` dependency pin to use Newton commit
  ``811968bfb7cc7ff4e37b9260a2ba56930a3e605e``.
* Prevented MARL adapter wrappers from raising destructor tracebacks when destroyed by setting their environment lifecycle state explicitly.


6.8.0 (2026-06-12)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.utils.warp.ParticleMeshCounter` for fast, training-time counting of
  particles inside closed (watertight) region meshes via robust winding-number point queries.
  The counter supports multiple, independently posed region meshes per environment, sanitizes
  non-finite particle positions, and returns both per-region counts and the per-particle
  containment mask.
* Added the :func:`~isaaclab.utils.warp.make_box_region_mesh` and
  :func:`~isaaclab.utils.warp.make_frustum_region_mesh` helpers for building watertight,
  outward-oriented region meshes (axis-aligned boxes and capped circular frusta / cup cavities).


6.7.0 (2026-06-11)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.envs.mdp.events.reset_joints_within_limits_range`, an event term that
  resets an articulation's joints to random positions/velocities sampled within absolute or
  scaled joint-limit ranges. Promoted from the in-hand reorientation task so other tasks can reuse it.

Changed
^^^^^^^

* Changed :class:`~isaaclab.controllers.rmp_flow.RmpFlowController` to load RMPFlow directly from the
  ``lula`` library on every backend, instead of going through the Isaac Sim Kit motion-generation
  extension. ``lula`` is importable both under Kit and kitless (e.g. the Newton visualizer), giving a
  single code path. The ``rmp_flow_smoothed`` variant is now available in both modes as well.

Fixed
^^^^^

* Fixed :func:`~isaaclab.controllers.utils.import_lula` failing to locate the ``lula`` module on
  pip-based Isaac Sim installs by extending :func:`~isaaclab.controllers.utils.find_lula_prebundle_dir`
  to also search the ``extscache/<name>-<version>`` and ``extsDeprecated/<name>`` layouts used by pip
  installs (the Isaac Sim 6.0 pip packages ship ``isaacsim.robot_motion.lula`` under
  ``extsDeprecated``, where the Kit resolver reports it as unavailable), in addition to the
  ``exts/<name>`` layout used by binary installs. :func:`~isaaclab.controllers.utils.import_lula` now
  adds the prebundle to ``sys.path`` before attempting to enable the Kit extension, avoiding a spurious
  ``Failed to resolve extension dependencies`` error logged when Kit tries to enable the deprecated
  ``isaacsim.robot_motion.lula`` extension even though ``lula`` itself loads correctly. When ``lula``
  still cannot be found, a clear, actionable :class:`ModuleNotFoundError` is raised instead of the bare
  import error.
* Fixed a quaternion convention bug in :class:`~isaaclab.controllers.rmp_flow.RmpFlowController`
  where the end-effector orientation target was re-converted to ``(x, y, z, w)`` even though
  IsaacLab quaternions are already in that order. The spurious conversion scrambled the target
  orientation handed to RMPFlow, causing the arm to drift away from its commanded pose (e.g. the
  Agibot RMPFlow place tasks no longer hold their reset pose under a zero relative command).
* Fixed :func:`isaaclab.utils.string.string_to_callable` to validate lambda
  expression strings before evaluating them and to evaluate them without
  Python builtins.


6.6.2 (2026-06-10)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed rigid-body ancestor resolution for sensor paths whose terminal child path
  is repeated earlier in the prim path.
* Fixed :func:`isaaclab.sim.build_simulation_context` silently ignoring the
  ``device`` kwarg when ``sim_cfg`` is also provided. Most test callers pass
  both kwargs together; the helper now applies the explicit ``device`` over
  ``sim_cfg.device`` so the caller's choice wins. Without this, warp kernel
  launches in :mod:`isaaclab_newton.assets.articulation` raised device
  mismatch errors on non-default GPUs (``env_ids`` allocated on the test's
  device while the articulation's resolved device came from the untouched
  ``sim_cfg`` default ``cuda:0``).
* Fixed :func:`~isaaclab.cloner.disabled_fabric_change_notifies` to no-op
  when ``usdrt`` is unavailable in kitless runtimes.
* Fixed :func:`~isaaclab.cloner.usd.usd_replicate` authoring environment grid
  positions on nested replicated prims (e.g. cameras), overwriting their local
  transforms.
* Fixed livestream launch handling to reject Isaac Sim full-app experiences
  that depend on ``isaacsim.exp.full`` and to ensure Kit-backed examples open
  a Kit visualizer by default when needed.


6.6.1 (2026-06-09)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the ``isaaclab[all]`` extra to include ``isaaclab_ppisp`` as a peer extension.
* Fixed LEAPP export of :func:`isaaclab.envs.mdp.projected_gravity` to expose
  root orientation as the graph input and compute projected gravity inside the
  exported graph.
* Fixed local asset retrieval for MDL files that import sibling MDL modules, such as Hospital materials importing OmniUe4 modules.
* Prevented environment destructors from emitting cleanup tracebacks after Python import shutdown begins.
* Fixed the ``isaaclab.python.kit`` GUI experience failing to start with a Kit
  dependency-solver error on Isaac Sim builds that do not ship
  ``isaacsim.robot.experimental.wheeled_robots`` or
  ``isaacsim.robot.wheeled_robots.nodes``. These extensions are not imported by
  Isaac Lab and are now declared optional, so the experience loads regardless of
  the Isaac Sim build.


6.6.0 (2026-06-08)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab.scene.InteractiveSceneCfg.class_type` so scene configs
  can instantiate custom scene classes.
* Added :meth:`~isaaclab.sim.SimulationContext.is_headless_or_exist_active_visualizer`
  to let kitless and external-visualizer demos share a visualizer-aware stepping
  condition.
* Added :data:`~isaaclab.cloner.REPLICATION_QUEUE` and the free function
  :func:`~isaaclab.cloner.replicate`, the explicit registry-and-drain pair
  that backends now hook into for replication.
* Added :meth:`~isaaclab.cloner.ClonePlan.from_env_0` for direct envs that
  clone a single env-0 prototype across every env.
* Added :attr:`~isaaclab.cloner.CloneCfg.clone_regex` as the single source
  of truth for the env-namespace convention (default ``"/World/envs/env_.*"``).

Changed
^^^^^^^

* Updated demo scripts to support selectable PhysX or Newton MJWarp physics
  backends and Kit or Newton visualizers.
* **Breaking:** Rewrote :class:`~isaaclab.cloner.ReplicateSession` as a thin
  context manager around :func:`~isaaclab.cloner.make_clone_plan` and
  :func:`~isaaclab.cloner.replicate`. The no-arg form and the cached
  ``plan`` / ``cfg_rows`` / ``replicate_on_exit`` fields are gone. Direct
  envs migrate to ``cloner.replicate(cloner.ClonePlan.from_env_0(...))``.
* **Breaking:** Changed :func:`~isaaclab.cloner.make_clone_plan` to take
  ``cfgs`` and absorb the cfg-driven planning logic previously inside
  :class:`~isaaclab.scene.InteractiveScene`, returning a self-contained
  :class:`~isaaclab.cloner.ClonePlan`.
* **Breaking:** :func:`~isaaclab.cloner.replicate` and
  :class:`~isaaclab.cloner.ReplicateSession` now require an explicit
  ``stage=`` keyword; the :class:`~isaaclab.cloner.ClonePlan` is
  stage-agnostic.
* Changed :attr:`~isaaclab.scene.InteractiveScene.env_origins` to read from
  the published :class:`~isaaclab.cloner.ClonePlan`, making the plan the
  single source of truth for env placement.

Removed
^^^^^^^

* **Breaking:** Removed ``isaaclab.cloner.replicate_session_defaults`` and
  ``isaaclab.cloner.replicate_session``. Use
  :data:`~isaaclab.cloner.REPLICATION_QUEUE` and
  :func:`~isaaclab.cloner.replicate` instead.
* **Breaking:** Removed :meth:`InteractiveScene.clone_environments`; direct
  envs should use ``cloner.replicate(cloner.ClonePlan.from_env_0(...))``.
* **Breaking:** Removed :attr:`InteractiveScene.env_ns` and
  :attr:`InteractiveScene.env_regex_ns`; read
  :attr:`~isaaclab.cloner.CloneCfg.clone_regex` instead.

Fixed
^^^^^

* Fixed remote asset mirroring to include textures referenced by downloaded MDL materials.
* Fixed :data:`~isaaclab.cloner.REPLICATION_QUEUE` leaking stale entries
  when a backend or asset construction raised mid-session.


6.5.0 (2026-06-07)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the pose-tracking reward terms :func:`~isaaclab.envs.mdp.rewards.position_command_error`,
  :func:`~isaaclab.envs.mdp.rewards.position_command_error_tanh` and
  :func:`~isaaclab.envs.mdp.rewards.orientation_command_error` to the shared MDP reward terms. They
  track a body pose against a pose command and complement the existing velocity-tracking terms. The
  reach task previously defined these locally.


6.4.0 (2026-06-06)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :paramref:`~isaaclab.utils.buffers.CircularBuffer.stack_dim` constructor argument
  and :attr:`~isaaclab.utils.buffers.CircularBuffer.stacked` property: when ``stack_dim`` is
  set, the internal storage is rearranged so ``stacked`` returns the ``K`` frames merged
  along the chosen dim as a free contiguous view.
* Added :mod:`isaaclab.utils.images` with :func:`~isaaclab.utils.images.normalize_camera_image`
  and the ``is_rgb_like`` / ``is_depth_like`` / ``is_normals_like`` predicates, shared
  between the DirectRLEnv and ManagerBasedEnv camera observation paths.
* Added :func:`isaaclab.utils.warp.ops.normalize_image_uint8`, a fused Warp-kernel
  implementation of ``(uint8 / 255) - per-image-channel mean`` for RGB-like camera
  observations. Supports both ``(B, H, W, C)`` and ``(B, C, H, W)`` inputs via a
  ``channel_dim`` argument (``-1`` / ``3`` for BHWC, ``-3`` / ``1`` for BCHW); the
  argument is also forwarded by :func:`~isaaclab.utils.images.normalize_camera_image`.
* Added a ``clone`` kwarg to :func:`isaaclab.envs.mdp.observations.image`; callers that
  immediately copy the result into their own storage (e.g. a frame-stack buffer) can pass
  ``clone=False`` to skip the redundant allocation.
* Added a scene-data backend hook for active ``InteractiveScene`` access so
  backends can source scene-owned entity transforms without relying on global
  rigid-body views, and visualizers can discover scene-owned contact sensors.

Changed
^^^^^^^

* Updated the visualizer tiled camera tutorial to show generated Kit cameras and
  existing Newton robot-mounted camera streams with matching documentation figures.
* Changed :class:`~isaaclab.envs.mdp.observations.stacked_image` to use the new ``stack_dim``
  ``CircularBuffer`` layout and defer normalization past the frame-stack buffer for RGB-like
  data types, eliminating a per-frame float32 upcast and large transpose.
* Clarified ``--video`` behavior when multiple video-capable visualizers are active:
  Gymnasium video recording captures one ``env.render()`` stream, with Kit taking
  priority over Newton.

Fixed
^^^^^

* Fixed a memory leak in :meth:`~isaaclab.envs.ManagerBasedEnv.close`,
  :meth:`~isaaclab.envs.DirectRLEnv.close` and :meth:`~isaaclab.envs.DirectMARLEnv.close`
  where the cached observation buffers and the :class:`gym.spaces` observation/action
  spaces were never released, causing host and GPU memory to accumulate on each
  environment construct/teardown cycle.
* Fixed the ``create_cube_base_env`` tutorial crashing at startup with a ``RuntimeError``
  because its prestartup USD-level randomization terms ran while scene replication was enabled.
* Improved visualizer tiled-camera errors when ``tiled_cam_prim_path`` is set but
  the scene has no Isaac Lab ``Camera`` sensors, and clarified the camera-mode
  documentation for Cartpole camera tasks.


6.3.1 (2026-06-05)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed obsolete ``scripts/tools/wrap_warp_to_torch.py`` migration helper. Use
  :attr:`~isaaclab.utils.warp.ProxyArray.torch` when tensor interop is needed.


6.3.0 (2026-06-04)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added shim exports for ``NewtonSDFCollisionPropertiesCfg`` in ``isaaclab.sim`` and ``isaaclab.sim.schemas``.
* Added a ``permute`` argument to :func:`~isaaclab.envs.mdp.image` that returns
  image observations in channel-first ``[num_envs, channel, height, width]``
  layout. Defaults to ``False``, preserving the existing channel-last output.

Fixed
^^^^^

* Fixed compliant-contact USD spawning to use
  :class:`~isaaclab_physx.sim.spawners.materials.PhysxRigidBodyMaterialCfg`
  instead of the deprecated rigid-body material alias.
* Fixed :func:`~isaaclab.cloner.cloner_utils.resolve_clone_plan_source` raising a
  ``ValueError`` when a path expression was owned by nested clone-plan destination
  templates (e.g. a camera cloned under a robot at
  ``/World/envs/env_{}/Robot/ee_link/palm_link/Camera``). It now selects the most
  specific (longest-matching) template, mirroring
  :func:`~isaaclab.cloner.cloner_utils.iter_clone_plan_matches`, and only raises when
  a path is owned by multiple distinct, equally specific templates.


6.2.1 (2026-06-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab.app.sim_launcher.make_physics_cfg` so a script can build a
  physics config for the backend selected via ``--physics``.
* Added a physics config as the value yielded by
  :func:`~isaaclab.app.sim_launcher.launch_simulation`, so callers can write
  ``with launch_simulation(PhysicsCfg(), args) as physics_cfg:`` and reuse the resolved backend.

Changed
^^^^^^^

* **Breaking:** :meth:`~isaaclab.sim.views.BaseFrameView.get_scales` now returns
  a :class:`~isaaclab.utils.warp.ProxyArray` instead of a raw ``wp.array``,
  matching :meth:`~isaaclab.sim.views.BaseFrameView.get_world_poses` and
  :meth:`~isaaclab.sim.views.BaseFrameView.get_local_poses`. Callers that
  passed the return value straight into Warp kernels or ``set_scales`` need to
  extract the underlying array via ``.warp``; callers that read ``.torch`` are
  unaffected.

Fixed
^^^^^

* Fixed missing :mod:`isaaclab.cloner` lazy exports for clone-plan source resolution.
* Enabled RTX scene partitioning in Isaac Lab Kit app files and added top-level scene partitioning regression coverage.


6.2.0 (2026-06-02)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Auto-install ``libgl1-mesa-dev``, ``libopengl-dev``, ``libglx-dev``,
  ``libx11-dev``, ``libxcursor-dev``, ``libxi-dev``, ``libxinerama-dev``,
  and ``libxrandr-dev`` on ARM when sudo is available, so
  ``./isaaclab.sh -i`` can build ``imgui-bundle`` from source without a
  separate provisioning step.
* Added the ``train_multigpu`` entry point for launching distributed RL training with
  ``torch.distributed.run`` or the skrl JAX distributed launcher.
*  Updates tendon randomization events to support newton tendons
*  Adds support to modify MJC usd schema
* Added :func:`~isaaclab.utils.string.compile_template_pattern` to compile a slotted template
  (with ``{}`` slots expanding to a caller-provided regex fragment) into a regular expression.
* Added :func:`~isaaclab.utils.string.strip_templated_prefix` to strip a templated prefix
  (with ``{}`` slots matching one path segment each) from a string and return the remainder.
* Added multi-GPU troubleshooting documentation describing the NCCL hang that can occur when
  ``CUDA_VISIBLE_DEVICES`` selects a subset of a node's GPUs, including the
  ``NCCL_P2P_DISABLE=1`` workaround and an explanation of why it is not needed when all GPUs
  are visible.
* Added the ``expected_num_matches`` argument to
  :func:`~isaaclab.sim.utils.get_all_matching_child_prims` to validate match counts.
* Added the ``raise_if_no_matches`` argument to
  :func:`~isaaclab.sim.utils.resolve_matching_prims_from_source` to allow callers to opt out of
  the default no-match error.
* Added Kit version, kernel version, and git hash logging to :class:`~isaaclab.app.AppLauncher` startup.
* Added :attr:`~isaaclab.managers.EventTermCfg.resample_interval_on_reset` to allow ``"interval"``
  event terms to keep their per-environment timer across resets while still firing asynchronously
  per environment. Defaults to ``True`` to preserve the existing behavior.

Changed
^^^^^^^

* Renamed the ``./isaaclab.sh -i none`` core-only install selector to
  ``./isaaclab.sh -i core`` for clarity (the install still ships the
  core submodules, so ``"core"`` describes the result better than
  ``"none"``).
* ``./isaaclab.sh -i mimic`` now also installs ``isaaclab_teleop`` as an editable
  submodule, since :mod:`isaaclab_mimic` declares it as a required dependency.
* Replaced third-party ``toml`` dependency with stdlib :mod:`tomllib` in
  :class:`~isaaclab.sim.SimulationContext` and its test, removing an undeclared
  runtime dependency.
* Migrated package build declaration from ``setup.py`` to ``pyproject.toml``
  only; no public API changes.
* :data:`~isaaclab.ISAACLAB_EXT_DIR` and :data:`~isaaclab.ISAACLAB_METADATA`
  are preserved; they now read ``config/extension.toml`` via :mod:`tomllib`
  instead of the removed ``toml`` package.
* Moved test dependencies (``pytest``, ``pytest-mock``, ``junitparser``,
  ``flatdict``, ``flaky``) from base ``install_requires`` to the new
  ``test`` optional extra. Install with ``pip install isaaclab[test]``
  to get the full test environment.
* Updated shared visualizer tiled camera defaults for the visualizer integration test coverage.
* Updated installation, quickstart, and pip documentation to match ``./isaaclab.sh -i``
  install tokens and pip wheel extras.
* Regenerated the environments overview table from task configuration metadata.

Fixed
^^^^^

* Fixed ``scripts/tutorials/01_assets/add_new_robot.py`` failing at the Jetbot
  velocity-target setter when the action was a CPU ``torch.Tensor``. The
  tutorial now allocates the wheel-velocity templates on ``sim.device`` and
  uses :meth:`~isaaclab.assets.BaseArticulation.set_joint_velocity_target_index`.
* Restricted the ``pytetwild`` install requirement to x86_64 platforms.
  PyPI ships no aarch64 wheel and the sdist build fails on ARM
  (``-m64`` hardcoded in CMake), which broke the ARM64 docker image
  build.  Tetrahedralization of volume deformables now degrades
  gracefully on ARM64 with the existing "install pytetwild" message
  instead of failing the install outright.
* Made ``./isaaclab.sh -i`` skip the ARM-only swig auto-install when
  ``sudo`` is unavailable instead of crashing with a ``FileNotFoundError``.
  Users on locked-down ARM containers can now run the install and
  pre-provision swig themselves if they need to build nlopt from source.
* Fixed lazy-eval sensors (contact, IMU, PVA, joint-wrench across PhysX and Newton)
  returning stale pre-reset data when :meth:`~isaaclab.scene.InteractiveScene.reset` was
  called inside an environment step without a subsequent physics step (e.g. inside
  :meth:`~isaaclab.envs.ManagerBasedRLEnv._reset_idx`). Each step-dependent sensor's
  update kernel now skips envs whose ``timestamp`` is still ``0`` (the signal that no
  physics step has occurred since the last reset), so the next ``data`` access returns
  the values that the sensor's ``reset()`` populated rather than re-reading a physics
  buffer that holds pre-reset values.
* Fixed ``--viz none`` parsing to use the internal disable-all sentinel.
* Fixed Kit launches hiding Isaac Lab Python ``INFO`` logs, including joint
  wrench sensor initialization messages.
* Fixed translational Jacobian drift in
  :meth:`~isaaclab.envs.mdp.actions.DifferentialInverseKinematicsAction._compute_frame_jacobian`
  when called multiple times per step with non-``None`` ``body_offset``.
* Fixed Hydra space deserialization for direct MARL environment configs so
  per-agent observation and action spaces remain populated for skrl multi-agent
  wrappers.
* Fixed :func:`~isaaclab.envs.mdp.body_projected_gravity_b` to normalize
  ``GRAVITY_VEC_W`` before projecting it into the body frame, so the observation
  stays a unit direction when the Newton backend exposes gravity as a raw
  m/s\ :sup:`2` vector. This is a no-op for the PhysX/OvPhysX backends, whose
  ``GRAVITY_VEC_W`` is already unit length.
* Fixed Newton replicated-scene cloning so source clone plans are available
  before sensor construction and asset USD replication is skipped for Newton
  physics replication.
* Fixed ignored shutdown traceback from environment destructors when Python import
  machinery has already finalized.
* Fixed :class:`~isaaclab.sim.converters.MjcfConverter` to enable the Isaac Sim MJCF importer
  extension before importing MJCF assets.
* Fixed module-import-time ``from pxr import …`` in :mod:`isaaclab.sim.simulation_context`,
  :mod:`isaaclab.assets.asset_base`, :mod:`isaaclab.scene.interactive_scene`,
  :mod:`isaaclab.sim.spawners.from_files.from_files`, :mod:`isaaclab.sim.utils.prims`,
  :mod:`isaaclab.sim.utils.queries`, :mod:`isaaclab.sim.utils.semantics`,
  :mod:`isaaclab.sim.utils.stage`, and :mod:`isaaclab.sim.utils.transforms`.  Previously,
  ``from isaaclab.assets import Articulation`` or ``from isaaclab.sim import SimulationContext``
  forced ``pxr`` (USD) into ``sys.modules`` before :class:`~isaaclab.app.AppLauncher`,
  which broke Kit's USD binding registration with a cascade of
  ``TfNotice`` / ``UsdAPISchemaBase`` / ``GfVec3f`` converter errors during
  ``SimulationApp.startup``.  Kit-less env-cfg parsing followed by ``--visualizer kit``
  now succeeds without any pxr modules preloaded.  Type hints stay under
  ``TYPE_CHECKING``; where pxr is used at runtime, the ``from pxr import …`` is deferred
  into the function body that needs it.
* Fixed the pip wheel build so that extensions promoted to top-level packages
  (e.g. ``isaaclab_assets``, ``isaaclab_tasks``, ``isaaclab_rl``) keep their
  ``config/extension.toml`` under ``isaaclab/source/`` where the bundled Kit
  experience files search for them. Without this, launching a Kit app from the
  wheel failed during dependency resolution with
  ``isaaclab_assets ... (none found)`` before the simulator started.


6.1.0 (2026-05-21)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.sim.ServiceLocator` and exposed it as
  :attr:`~isaaclab.sim.SimulationContext.services`.

  Backend-specific caches can be registered and retrieved using subscript
  syntax (``services[cls] = instance``, ``services[cls]``).  Services with
  a ``close()`` method are automatically closed on ``clear_instance()``.
* Added :class:`~isaaclab.sensors.camera.CameraISPMode` (values ``AUTO_CAMERA`` and ``AUTO_ANY``) and the :attr:`~isaaclab.sensors.camera.CameraCfg.isp_cfg` field to author or auto-discover an ISP cfg (:class:`~isaaclab_ppisp.PpispCfg`) from a USD ``RenderProduct`` bound to the camera (or anywhere on the stage as a fallback).
* Added :attr:`~isaaclab.renderers.RenderBufferKind.RGB_HDR` to the renderer output contract so backends can advertise a 3-channel float HDR AOV.
* Added :meth:`~isaaclab.renderers.BaseRenderer.prepare_cameras` hook so backends can author per-camera USD overrides.
* Added :class:`~isaaclab.renderers.CameraRenderSpec`, an immutable description of a tiled camera passed to render backends so they no longer hold a reference to the camera sensor instance.
* Added shared visualizer defaults for CLI-created visualizer configs.

Changed
^^^^^^^

* Updated the ``usd-core`` dependency to 25.11.0 to match Kit 110.1.1.

Fixed
^^^^^

* Fixed visualizer tiled camera defaults and camera pose helpers so tiled camera views remain opt-in and respect selected environment ids.


6.0.0 (2026-05-20)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab.sim.schemas.define_actuator_properties` to author
  ``NewtonActuator`` USD prims from IsaacLab actuator configs. Lives alongside
  the other ``define_*_properties`` schema writers and is invoked from the
  schema-side post-spawn hook below.
* Added :meth:`~isaaclab.assets.AssetBaseCfg._post_spawn` hook (no-op by
  default) invoked by :class:`~isaaclab.assets.AssetBase` after spawning the
  asset. :class:`~isaaclab.assets.ArticulationCfg` overrides it to author
  Newton-native actuator prims from :attr:`~isaaclab.assets.ArticulationCfg.actuators`.
* Added common deformable property and material base cfgs in :mod:`isaaclab.sim`.
* Added backend-neutral deformable asset APIs, including
  :class:`~isaaclab.assets.DeformableObject`,
  :class:`~isaaclab.assets.DeformableObjectCfg`, and shared base/data classes.
* Added deformable body spawner, schema, and material APIs under
  :mod:`isaaclab.sim`, including
  :class:`~isaaclab.sim.DeformableObjectSpawnerCfg`,
  :class:`~isaaclab.sim.DeformableBodyPropertiesCfg`,
  :func:`~isaaclab.sim.define_deformable_body_properties`,
  :func:`~isaaclab.sim.modify_deformable_body_properties`,
  :class:`~isaaclab.sim.DeformableBodyMaterialCfg`,
  :class:`~isaaclab.sim.SurfaceDeformableBodyMaterialCfg`, and
  :func:`~isaaclab.sim.spawn_deformable_body_material`.
* Added ``pytetwild`` as a package dependency for tetrahedral mesh generation.
* Added deformable API, migration, and tutorial documentation for
  backend-neutral imports and Newton backend selection.
* Added :mod:`isaaclab.scene_data` sub-package consolidating
  :class:`~isaaclab.scene_data.SceneDataProvider`,
  :class:`~isaaclab.scene_data.SceneDataBackend`, and
  :class:`~isaaclab.scene_data.SceneDataFormat` in a single import location.

Changed
^^^^^^^

* :class:`~isaaclab.assets.BaseArticulation` no longer imports
  ``isaaclab_newton`` from its ``__init__``. Newton-native actuator authoring
  now flows through the generic ``_post_spawn`` hook on
  :class:`~isaaclab.assets.AssetBaseCfg`.
* :meth:`~isaaclab.physics.PhysicsManager.set_decimation` now has an explicit
  ``pass`` body so the base class is consistent with the other no-op
  classmethods.
* Removed temporary startup and runtime debug breadcrumbs from core simulation and environment setup logs.
* Changed deformable spawners to accept backend-specific deformable property and
  material cfgs. Use PhysX cfgs from :mod:`isaaclab_physx.sim` or Newton cfgs
  from :mod:`isaaclab_newton.sim`.
* Changed deformable demos and tutorials to use the backend-neutral
  :mod:`isaaclab.assets` and :mod:`isaaclab.sim` APIs with selectable PhysX or
  Newton backends.
* Changed USD spawning to support deformable objects whose USD assets contain
  embedded tetrahedral mesh data.
* **Breaking:** Renamed :class:`~isaaclab.sim.spawners.meshes.MeshSquareCfg`
  to :class:`~isaaclab.sim.spawners.meshes.MeshRectangleCfg` and
  :func:`~isaaclab.sim.spawners.meshes.spawn_mesh_square` to
  :func:`~isaaclab.sim.spawners.meshes.spawn_mesh_rectangle`. The ``size``
  attribute is now a ``tuple[float, float]`` of X- and Y-axis lengths instead
  of a single edge length. Migrate ``MeshSquareCfg(size=s)`` to
  ``MeshRectangleCfg(size=(s, s))``.
* **Breaking:** Moved :class:`~isaaclab.scene_data.SceneDataProvider` from
  :mod:`isaaclab.scene.scene_data_provider` and
  :class:`~isaaclab.scene_data.SceneDataBackend` /
  :class:`~isaaclab.scene_data.SceneDataFormat` from :mod:`isaaclab.physics`
  to the new :mod:`isaaclab.scene_data` sub-package. Update imports::

      # before
      from isaaclab.scene.scene_data_provider import SceneDataProvider
      from isaaclab.physics import SceneDataBackend, SceneDataFormat

      # after
      from isaaclab.scene_data import SceneDataProvider, SceneDataBackend, SceneDataFormat

Deprecated
^^^^^^^^^^

* Deprecated generic deformable property and material cfgs in favor of
  ``PhysxDeformableBodyPropertiesCfg``, ``PhysxDeformableBodyMaterialCfg``,
  ``PhysxSurfaceDeformableBodyMaterialCfg``, ``NewtonDeformableBodyPropertiesCfg``,
  ``NewtonDeformableBodyMaterialCfg``, and ``NewtonSurfaceDeformableBodyMaterialCfg``.

Fixed
^^^^^

* Fixed three places where ``OvPhysxManager`` was misclassified as the
  PhysX backend by a substring/schema match:

  - :meth:`~isaaclab.sensors.SensorBase._register_callbacks` matched
    ``"physx" in physics_mgr_cls.__name__.lower()`` to gate the PhysX
    ``IsaacEvents.PRIM_DELETION`` import — the substring also matches
    ``"OvPhysxManager"``, so the ``isaaclab_physx`` import fired in
    kitless OVPhysX mode and raised
    :exc:`ModuleNotFoundError` because ``omni.physics.tensors`` is not
    loaded.  Switched to an exact ``physics_mgr_cls.__name__ ==
    "PhysxManager"`` match.
  - :meth:`~isaaclab.assets.AssetBase.set_debug_vis` had the same
    substring check guarding an ``import omni.kit.app`` call, which
    would fire for OVPhysX-backed assets and break under
    ``./scripts/run_ovphysx.sh``.  Switched to an exact
    ``"PhysxManager"`` match.
  - :meth:`~isaaclab.physics.SceneDataProvider._get_backend` used
    ``"physx" in manager_name`` to dispatch the backend factory; this
    silently routed ``OvPhysxManager`` to the PhysX scene-data
    provider.  Switched to exact ``"PhysxManager"`` /
    ``"NewtonManager"`` matches and an explicit ``ValueError`` for
    unknown managers.
* Made
  :attr:`~isaaclab.scene.InteractiveScene.physics_scene_path` accept a
  bare :class:`pxr.UsdPhysics.Scene` prim as a fallback when no prim
  with ``PhysxSceneAPI`` applied is on the stage.  Kitless OVPhysX
  does not load the ``omni.physx`` schema, so the auto-created scene
  prim only carries the stock USD type.  PhysX-backed flows continue
  to prefer the ``PhysxSceneAPI`` prim.
* Fixed a per-step performance regression in :func:`~isaaclab.envs.mdp.events.apply_external_force_torque`
  when the event was configured with all-zero ``force_range`` and ``torque_range`` (a common default
  for tasks that declare the event term but apply no disturbance). The event was unconditionally
  sampling zero wrenches and routing them through the dual-buffer ``WrenchComposer`` introduced in
  PR #5265, paying the full per-step compose-and-apply cost in
  :meth:`~isaaclab.assets.Articulation.write_data_to_sim` for what is semantically a no-op. The
  function now returns early when both ranges are exactly zero. This restores the H1, G1, and
  Anymal-C ``Velocity-Rough`` throughput observed prior to PR #5265. Behaviour for non-zero ranges
  is unchanged.
* Fixed visualization marker backend initialization so USD markers remain available during rendering even when standalone visualizers are not launched.
* Fixed :class:`~isaaclab.sim.views.FrameView` dispatch under the OVPhysX
  backend. ``FrameView(...)`` now routes to
  :class:`~isaaclab_ovphysx.sim.views.OvPhysxFrameView` instead of silently
  falling through to ``FabricFrameView``, which returned stale USD spawn
  poses for sensor frames riding on physics bodies.


5.5.1 (2026-05-19)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed a Windows fatal exception (``0xc0000139``) that crashed the process on startup when
  running any :class:`~isaaclab.envs.ManagerBasedRLEnv`-based script (e.g. ``skrl/play.py``)
  on machines where ``h5py``'s native DLL could not be loaded. The ``import h5py`` in
  :class:`~isaaclab.utils.datasets.HDF5DatasetFileHandler` was a top-level statement that
  executed unconditionally at import time. It is now deferred to the individual methods that
  open or create HDF5 files, so the DLL is only loaded when dataset recording is actually used.


5.5.0 (2026-05-18)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the installation model of :meth:`~isaaclab.cli.commands.install.command_install`
  from per-submodule selection to a three-tier system. All core submodules
  (``isaaclab``, ``isaaclab_assets``, ``isaaclab_contrib``, ``isaaclab_experimental``,
  ``isaaclab_newton``, ``isaaclab_ov``, ``isaaclab_ovphysx``, ``isaaclab_physx``,
  ``isaaclab_rl``, ``isaaclab_tasks``, ``isaaclab_tasks_experimental``,
  ``isaaclab_visualizers``)
  are now always installed by ``./isaaclab.sh -i``. Optional submodules
  (``mimic``, ``teleop``) and automatic extra feature sets
  (``newton``, ``rl[...]``, ``visualizer[...]``) are installed by ``./isaaclab.sh -i``
  / ``./isaaclab.sh -i all``.
  Optional dependency extras require selectors, so rlinf dependencies are
  installed with ``contrib[rlinf]`` and the ``ovrtx`` / ``ovphysx`` wheels are installed
  with ``ov[ovrtx]``, ``ov[ovphysx]``, or ``ov[all]``. Old per-submodule tokens (e.g.
  ``assets``, ``tasks``, ``physx``) now emit a warning and are skipped gracefully.
  Migrate using the table below:

  +----------------------------------------------+-------------------------------------------+
  | Old command                                  | New command                               |
  +==============================================+===========================================+
  | ``./isaaclab.sh -i assets,tasks,physx``      | ``./isaaclab.sh -i none``                 |
  +----------------------------------------------+-------------------------------------------+
  | ``./isaaclab.sh -i assets,tasks,ov,rl[...]`` | ``./isaaclab.sh -i ov[all],rl[...]``      |
  +----------------------------------------------+-------------------------------------------+
  | ``./isaaclab.sh -i newton,rl[all]``          | unchanged                                 |
  +----------------------------------------------+-------------------------------------------+
  | ``./isaaclab.sh -i mimic,teleop``            | unchanged                                 |
  +----------------------------------------------+-------------------------------------------+
  | ``uv pip install isaaclab[tasks,rl,assets]`` | ``uv pip install isaaclab[all]``          |
  +----------------------------------------------+-------------------------------------------+

* Simplified :mod:`isaaclab` package extras to ``isaacsim`` and ``all``; removed the old
  per-submodule extras (``tasks``, ``rl``, ``assets``, etc.) from ``pip install isaaclab[...]``.

Removed
^^^^^^^

* Removed :func:`~isaaclab.cloner.cloner_utils.is_homogeneous` because it is an implementation detail.

Fixed
^^^^^

* Fixed the ``isaaclab`` wheel's ``rsl-rl`` optional dependency to install
  ``rsl-rl-lib==5.0.1``, matching the version required by the RSL-RL training
  scripts.
* Fixed the root ``uv run`` workflow by restoring the documented
  ``pyproject.toml`` extras, the IsaacLab-only ``all`` extra, and removing the
  Isaac Sim extra from the development project.
* Fixed ``uv run`` creating ``.venv`` from an active conda Python by requiring
  uv-managed Python for the development project.


5.4.0 (2026-05-17)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.sensors.ray_caster.BaseRayCaster`,
  :class:`~isaaclab.sensors.ray_caster.BaseRayCasterCamera`,
  :class:`~isaaclab.sensors.ray_caster.BaseMultiMeshRayCaster`, and
  :class:`~isaaclab.sensors.ray_caster.BaseMultiMeshRayCasterCamera`
  carrying the backend-agnostic ray-caster logic. Backend subclasses
  override only the body-tracker and target-mesh-tracker hooks.

Changed
^^^^^^^

* **Breaking:** Changed :class:`~isaaclab.sensors.camera.CameraData`
  camera-owned buffers to :class:`~isaaclab.utils.warp.ProxyArray`.
  Access torch tensor operations through the explicit ``.torch`` view.
* :class:`~isaaclab.sensors.ray_caster.RayCaster`,
  :class:`~isaaclab.sensors.ray_caster.RayCasterCamera`,
  :class:`~isaaclab.sensors.ray_caster.MultiMeshRayCaster`, and
  :class:`~isaaclab.sensors.ray_caster.MultiMeshRayCasterCamera` are now
  :class:`~isaaclab.utils.backend_utils.FactoryBase` shims dispatching
  to PhysX / Newton implementations. Cfg surface and runtime semantics
  unchanged.
* Changed ray-caster camera update paths to keep pose, ray, depth, normal,
  and mesh-id buffers Warp-owned internally, while exposing public camera
  outputs through :class:`~isaaclab.utils.warp.ProxyArray`.


5.3.0 (2026-05-16)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added unified ``train`` and ``play`` console-script entry points (``isaaclab.cli:train``
  and ``isaaclab.cli:play``) that dispatch to a library-specific implementation via
  ``--rl_library``. Supported libraries are ``rsl_rl``, ``rl_games``, ``skrl``, ``sb3``,
  and ``rlinf``.
* Added refactored per-library train/play scripts under
  ``scripts/reinforcement_learning/`` with a shared ``common.dispatch_library_entrypoint``
  helper, replacing the previous standalone per-library scripts.
* Added experimental ``uv run`` workflow allowing ``uv run train`` and ``uv run play``
  directly from the repository root without manual environment setup. See
  :ref:`uv-run-training` for usage.
* Added :attr:`~isaaclab.sim.converters.UrdfConverterCfg.ros_package_paths`,
  :attr:`~isaaclab.sim.converters.UrdfConverterCfg.robot_type`,
  :attr:`~isaaclab.sim.converters.UrdfConverterCfg.run_asset_transformer`,
  :attr:`~isaaclab.sim.converters.UrdfConverterCfg.run_multi_physics_conversion`, and
  :attr:`~isaaclab.sim.converters.UrdfConverterCfg.debug_mode` config fields that mirror the
  new :class:`isaacsim.asset.importer.urdf.URDFImporterConfig` options.
* Extended :attr:`~isaaclab.sim.converters.UrdfConverterCfg.collision_type` to accept
  ``"Bounding Sphere"`` and ``"Bounding Cube"`` in addition to the existing ``"Convex Hull"``
  and ``"Convex Decomposition"`` values.
* Added :attr:`~isaaclab.sim.converters.MjcfConverterCfg.fix_base`,
  :attr:`~isaaclab.sim.converters.MjcfConverterCfg.link_density`,
  :attr:`~isaaclab.sim.converters.MjcfConverterCfg.robot_type`,
  :attr:`~isaaclab.sim.converters.MjcfConverterCfg.override_gain_type`,
  :attr:`~isaaclab.sim.converters.MjcfConverterCfg.override_bias_type`,
  :attr:`~isaaclab.sim.converters.MjcfConverterCfg.override_gain_prm`,
  :attr:`~isaaclab.sim.converters.MjcfConverterCfg.override_bias_prm`,
  :attr:`~isaaclab.sim.converters.MjcfConverterCfg.run_asset_transformer`,
  :attr:`~isaaclab.sim.converters.MjcfConverterCfg.run_multi_physics_conversion`, and
  :attr:`~isaaclab.sim.converters.MjcfConverterCfg.debug_mode` config fields that mirror the
  new :class:`isaacsim.asset.importer.mjcf.MJCFImporterConfig` options.
* Added ``--deterministic`` flag to :class:`~isaaclab.app.app_launcher.AppLauncher` so training and
  rendering runs can opt into RTX/RTPT carb settings for more reproducible output after startup.
* Added :func:`~isaaclab.cloner.cloner_utils.is_homogeneous` to detect whether a :class:`~isaaclab.cloner.ClonePlan`
  assigns every environment from every source (a homogeneous clone mask).
* Added :class:`~isaaclab.envs.mdp.observations.stacked_image`, a stateful
  :class:`~isaaclab.managers.ManagerTermBase` that channel-stacks the last ``N`` frames
  from a camera sensor. Manager-based environments can reference it in observation cfg
  to add explicit temporal information for camera-based RL tasks whose renderer doesn't
  supply implicit temporal data (e.g., Newton Warp).

Changed
^^^^^^^

* Refactored :class:`~isaaclab.sim.converters.UrdfConverter` to delegate the full conversion
  pipeline to :class:`isaacsim.asset.importer.urdf.URDFImporter` /
  :class:`isaacsim.asset.importer.urdf.URDFImporterConfig`. The duplicated IsaacLab
  implementations of ``_apply_fix_base``, ``_apply_link_density``, ``_apply_joint_drives``,
  ``_set_drive_type_on_joints``, ``_set_target_type_on_joints``, ``_set_drive_gains_on_joints``,
  and ``_fix_articulation_root_for_fixed_base`` have been removed and replaced with a thin
  translation layer that maps :class:`~isaaclab.sim.converters.UrdfConverterCfg` onto the
  Isaac Sim importer config. All behaviour is preserved.
* Updated :class:`~isaaclab.sim.converters.MjcfConverter` to forward the full set of
  :class:`isaacsim.asset.importer.mjcf.MJCFImporterConfig` options to the Isaac Sim importer.
* Bumped the ``newton[sim]`` pin from ``v1.2.0rc2`` to ``v1.2.0``
  (stable) across :mod:`isaaclab_newton`, :mod:`isaaclab_physx`
  (``[newton]`` extra), :mod:`isaaclab_visualizers` (3×), and
  ``tools/wheel_builder/res/python_packages.toml``. Upstream release
  notes: `newton-physics/newton v1.2.0
  <https://github.com/newton-physics/newton/releases/tag/v1.2.0>`_.
* No IsaacLab-side ``mujoco`` / ``mujoco-warp`` pin change — the
  transitive ``mjwarp`` bump flows in through ``newton[sim]`` since
  `isaac-sim/IsaacLab#5566
  <https://github.com/isaac-sim/IsaacLab/pull/5566>`_ dropped the
  explicit pins.
* Changed Isaac Lab Docker images to run as the non-root ``isaaclab`` user by default. Use an explicit
  container user override when root access is required.
* Changed :class:`~isaaclab.sensors.camera.CameraData` to expose all sensor buffers as
  :class:`~isaaclab.utils.warp.ProxyArray` instead of :class:`torch.Tensor`. The fields
  :attr:`~isaaclab.sensors.camera.CameraData.pos_w` (``wp.vec3f``),
  :attr:`~isaaclab.sensors.camera.CameraData.quat_w_world` (``wp.quatf``),
  :attr:`~isaaclab.sensors.camera.CameraData.intrinsic_matrices` (``wp.mat33f``), and all
  entries in :attr:`~isaaclab.sensors.camera.CameraData.output` are now backed by warp arrays.
  Use ``.torch`` for a zero-copy :class:`torch.Tensor` view or ``.warp`` to pass the array
  directly to a warp kernel. Existing code using these fields as tensors (indexing, arithmetic,
  :func:`torch.testing.assert_close`, etc.) continues to work via the
  :class:`~isaaclab.utils.warp.ProxyArray` deprecation bridge with a one-time
  :class:`DeprecationWarning`.
* Updated :meth:`~isaaclab.renderers.BaseRenderer.set_outputs` and
  :meth:`~isaaclab.renderers.BaseRenderer.update_camera` in :class:`~isaaclab.renderers.BaseRenderer`
  to accept :class:`~isaaclab.utils.warp.ProxyArray` arguments instead of :class:`torch.Tensor`.

Removed
^^^^^^^

* Removed :func:`~isaaclab.sim.converters.urdf_utils.merge_fixed_joints` as it is now handled by the Isaac Sim URDF importer.

Fixed
^^^^^

* Fixed a startup crash in :class:`~isaaclab.app.AppLauncher` when launching with a CUDA device.
  Setting the current torch CUDA device used to happen before ``SimulationApp`` was created, which
  imported ``torch`` (and transitively NumPy/OpenBLAS) prior to Kit's platform-info fork. On systems
  where OpenBLAS's at-fork handlers were not yet safe, that fork could crash. The
  ``torch.cuda.set_device`` call is now deferred until after ``SimulationApp`` starts.
* Fixed ``calculate_rotation_error`` in
  ``source/isaaclab/test/controllers/test_pink_ik.py`` composing rotation matrices
  with element-wise ``*`` instead of matrix multiplication ``@`` — a latent bug
  from `isaac-sim/IsaacLab#3149
  <https://github.com/isaac-sim/IsaacLab/pull/3149>`_ that surfaced as NaN after
  `isaac-sim/IsaacLab#5609
  <https://github.com/isaac-sim/IsaacLab/pull/5609>`_ added the unit-norm guard to
  ``quat_from_matrix``.
* Made ``test_pink_ik`` deterministic by seeding the env (``env_cfg.seed = 42``)
  in ``create_test_env``.
* Loosened the G1 Pink IK rotation tolerance from ``0.030`` rad to ``0.100`` rad
  in ``pink_ik_g1_test_configs.json`` to accommodate G1's intentionally smooth IK
  tuning (slower-converging than GR1T2). GR1T2 tolerance unchanged at ``0.020`` rad.


5.2.1 (2026-05-15)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :func:`~isaaclab.utils.math.create_rotation_matrix_from_view` returning a singular
  matrix when the look-at direction was parallel to the up axis. The function now produces
  a valid orthonormal frame via an alternate reference vector, and fills NaN for rows with
  truly undefined forward direction (``eyes == targets`` or non-finite input). Callers
  detect per-row failure with ``torch.isnan(R).any(dim=(-2, -1))``.
* Fixed :func:`~isaaclab.utils.math.quat_from_matrix` silently returning a non-unit
  quaternion for non-rotation input (singular, reflection, or scale-error matrices).
  Such inputs now return NaN, detectable via :func:`torch.isnan`.
* Fixed :meth:`~isaaclab.sensors.camera.Camera.set_world_poses_from_view` and
  :meth:`~isaaclab.sensors.ray_caster.RayCasterCamera.set_world_poses_from_view` silently
  applying garbage poses when an eye position equaled its target. Degenerate rows are now
  skipped (with a logged warning), and ``ValueError`` is raised if every row in the batch
  is degenerate.


5.2.0 (2026-05-14)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab.assets.BaseArticulationData.body_link_jacobian_w` and
  :attr:`~isaaclab.assets.BaseArticulationData.body_com_jacobian_w` properties,
  exposing the per-body geometric Jacobian referenced at the link origin and
  body center of mass respectively. The pair mirrors the existing
  :attr:`~isaaclab.assets.BaseArticulationData.body_link_pose_w` /
  :attr:`~isaaclab.assets.BaseArticulationData.body_com_pose_w` and
  :attr:`~isaaclab.assets.BaseArticulationData.body_link_vel_w` /
  :attr:`~isaaclab.assets.BaseArticulationData.body_com_vel_w` exposure pattern.
  Backends without a native primitive raise :class:`NotImplementedError`.
* Added :attr:`~isaaclab.assets.BaseArticulationData.mass_matrix` property,
  exposing the joint-space generalized mass matrix ``M(q)``.
* Added :attr:`~isaaclab.assets.BaseArticulationData.gravity_compensation_forces`
  property, exposing the joint-space gravity-loading torque vector ``g(q)``.
* Added :attr:`~isaaclab.assets.BaseArticulation.num_base_dofs` — number of
  free DoFs of the floating base (``0`` for fixed-base, ``6`` for floating-
  base). Use it to map an actuated-joint index ``j`` to its column in the
  Jacobian / mass matrix / gravity vector via ``j + num_base_dofs``.

* The Jacobian / mass-matrix / gravity-comp DoF axis includes the floating-
  base DoFs at the front: shape ``(N, num_jacobi_bodies, 6, num_joints +
  num_base_dofs)`` for the Jacobian and ``(N, num_joints + num_base_dofs,
  num_joints + num_base_dofs)`` for the mass matrix. This matches the
  cross-library industry convention (Pinocchio's ``nv = 6 + n_actuated``,
  Drake's ephemeral floating joint, MuJoCo's ``<freejoint/>``, RBDL's
  ``JointTypeFloatingBase``, OCS2's ``generalizedCoordinatesNum =
  6 + actuatedJointsNum``, iDynTree's ``getFreeFloatingMassMatrix``
  returning ``(6 + dofs, 6 + dofs)``).
* Added :attr:`~isaaclab.scene_data.SceneDataProvider.usd_stage`,
  :attr:`~isaaclab.scene_data.SceneDataProvider.num_envs`, and
  :meth:`~isaaclab.scene_data.SceneDataProvider.get_camera_transforms`
  so visualizers and renderers can pull stage-derived data through the same
  Warp-native provider that already exposes transforms.

Changed
^^^^^^^

* Migrated :class:`~isaaclab.envs.mdp.actions.task_space_actions.DifferentialInverseKinematicsAction`,
  :class:`~isaaclab.envs.mdp.actions.task_space_actions.OperationalSpaceControllerAction`,
  and :class:`~isaaclab.envs.mdp.actions.rmpflow_task_space_actions.RMPFlowAction`
  to fetch dynamic quantities through the new
  :class:`~isaaclab.assets.BaseArticulationData` properties instead of the
  PhysX-only ``root_view``. The OSC action term now also gates the
  per-step mass-matrix and gravity-compensation fetches behind the
  controller cfg's :attr:`inertial_dynamics_decoupling`,
  :attr:`nullspace_control`, and :attr:`gravity_compensation` flags
  so backends without a native primitive are not invoked when the
  controller does not consume the result.
* Action terms (DiffIK / OSC / RMPFlow / Pink) compute their Jacobian
  joint-axis indices via
  ``[j + asset.num_base_dofs for j in joint_ids]``, which is ``0`` for
  fixed-base and ``+6`` for floating-base. Pink IK previously hardcoded
  a private ``_physx_floating_joint_indices_offset = 6``; that was
  removed in favor of the cross-backend property.
* PhysX backend's :attr:`body_link_jacobian_w` applies the COM→origin shift to
  PhysX's natively COM-referenced Jacobian. The previously-exposed
  ``Articulation.get_jacobians()`` was a passthrough that returned the raw
  COM-referenced Jacobian, while IK / OSC consumers also read
  :attr:`body_link_pose_w` as the EE pose setpoint — a frame mismatch that
  produced a ``ω × r_com_w`` per-body bias in tracking. The new property
  reads the same engine buffer and applies the shift so ``J · q_dot`` matches
  ``body_link_lin_vel_w``. Consumers that intentionally want the raw
  COM-referenced form can read :attr:`body_com_jacobian_w`.
* **Breaking:** :class:`~isaaclab.visualizers.base_visualizer.BaseVisualizer`
  subclasses now receive a
  :class:`~isaaclab.scene_data.SceneDataProvider` in
  :meth:`~isaaclab.visualizers.base_visualizer.BaseVisualizer.initialize`
  instead of the removed ``BaseSceneDataProvider``. Read environment count
  from :attr:`~isaaclab.scene_data.SceneDataProvider.num_envs`
  and call
  :meth:`~isaaclab.scene_data.SceneDataProvider.get_camera_transforms`
  on the new provider; both replace the previous ``get_metadata()`` /
  ``get_camera_transforms()`` calls on the legacy interface.

Removed
^^^^^^^

* **Breaking:** Removed ``isaaclab.physics.BaseSceneDataProvider``,
  ``isaaclab.physics.SceneDataProvider`` (the legacy factory),
  ``SimulationContext.initialize_scene_data_provider()``, and
  ``SimulationContext.update_scene_data_provider()``. Use
  :meth:`~isaaclab.sim.simulation_context.SimulationContext.get_scene_data_provider`
  to obtain the new provider; consumers that previously called
  ``get_newton_model()`` / ``get_newton_state()`` should call
  ``NewtonManager.get_model()`` / ``NewtonManager.get_state()`` instead.
* Removed explicit ``mujoco`` and ``mujoco-warp`` dependencies from
  :mod:`isaaclab`. These packages are not used by ``isaaclab`` core and are
  now resolved transitively through Newton's ``[sim]`` extra in
  :mod:`isaaclab_newton`. Users installing only the PhysX or Kit backends no
  longer pull in MuJoCo.

Fixed
^^^^^

* Fixed :class:`~envs.LeappDeploymentEnv` crashing on ``reset()`` with
  ``AttributeError: 'LeappDeploymentEnv' object has no attribute 'extras'``
  by initializing ``self.extras`` in ``__init__``.
* Fixed ``./isaaclab.sh -p -m pip ...`` failing with ``No module named pip``
  in the conda env created from ``environment.yml`` on Linux aarch64
  (e.g. DGX Spark / GB10). The conda-forge solver was not pulling
  ``pip`` in transitively on aarch64, so the resulting ``env_isaaclab``
  had no pip. ``environment.yml`` now lists ``pip`` explicitly so it
  is seeded on every platform.
* Fixed ``pip install isaaclab[isaacsim,all]==3.0.0`` failing with
  ``No solution found`` (UV) or ``error: resolution-too-deep`` (pip) when
  resolving against ``isaacsim==6.0.0.0``. ``viser>=1.0.16`` was a base
  dependency of the built ``isaaclab`` wheel and transitively requires
  ``websockets>=13.1``, but ``isaacsim-kernel==6.0.0.0`` pins
  ``websockets==12.0``. Moved ``viser`` to an opt-in ``viser`` extra in
  ``tools/wheel_builder/res/python_packages.toml`` so the base wheel is
  installable alongside ``isaacsim==6.0.0.0``. Users who want the Viser
  visualizer can request it explicitly with ``isaaclab[viser]``.


5.1.1 (2026-05-13)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed Newton-related dependencies to use MuJoCo 3.8, MuJoCo Warp 3.8.0.2,
  Warp 1.13 or newer, and the packaged Newton 1.2.0 release candidate.

Fixed
^^^^^

* Fixed a spurious ``[Error][carb] Client passed into the framework is nullptr.``
  log emitted from :meth:`~isaaclab.cloner._fabric_notices.FabricNoticeBindings.initialize`
  when an environment imports IsaacLab outside Kit (e.g. remote asset resolution
  via ``omni.client``). The helper was passing ``clientName=None`` as a fallback
  to ``tryAcquireInterfaceWithClient``; Carbonite has rejected null client names
  since 2018, so the call only emitted a misleading error log and never returned
  a valid interface. The fallback has been removed; the helper still fails closed
  when Fabric is unavailable, with no impact on the cloning speedup when Fabric
  is present.


5.1.0 (2026-05-12)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab.scene.InteractiveScene.initialize_renderers` to
  pre-create renderer backends for all scene sensors with a
  ``renderer_cfg`` against the shared
  :class:`~isaaclab.renderers.render_context.RenderContext`. The method is
  idempotent and is now invoked from
  :class:`~isaaclab.envs.DirectRLEnv`,
  :class:`~isaaclab.envs.DirectMARLEnv`,
  :class:`~isaaclab.envs.ManagerBasedEnv`, and
  :class:`~isaaclab.envs.LeappDeploymentEnv` after scene construction so
  that renderer backend creation order is deterministic and front-loaded
  before the first :meth:`~isaaclab.sim.SimulationContext.reset`.
* Added :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.initialize`
  post-physics lifecycle hook (default no-op) that runs once per backend
  after :meth:`~isaaclab.sim.SimulationContext.reset` builds physics
  models. ``__init__`` now defines the pre-physics phase (eagerly invoked
  by :meth:`~isaaclab.scene.InteractiveScene.initialize_renderers`) and
  ``initialize`` defines the post-physics phase, letting backends whose
  setup needs scene data (e.g. a built Newton model) defer that work
  cleanly. Driven by
  :meth:`~isaaclab.renderers.render_context.RenderContext.ensure_initialize`,
  registered on
  :class:`~isaaclab.physics.physics_manager.PhysicsEvent` ``PHYSICS_READY``
  by :class:`~isaaclab.sim.SimulationContext` at ``order=5`` so it fires
  before sensor/asset callbacks (``order=10``). This decouples renderer
  post-physics setup from camera initialization. Backends created lazily
  after PHYSICS_READY are eagerly initialized at
  :meth:`~isaaclab.renderers.render_context.RenderContext.get_renderer`
  time.
* Added forwarding shims on :mod:`isaaclab.sim.schemas` and :mod:`isaaclab.sim` for the
  Newton/MuJoCo cfg classes added in :mod:`isaaclab_newton.sim.schemas`
  (:class:`NewtonRigidBodyPropertiesCfg`, :class:`NewtonJointDrivePropertiesCfg`,
  :class:`NewtonCollisionPropertiesCfg`, :class:`NewtonMeshCollisionPropertiesCfg`,
  :class:`NewtonMaterialPropertiesCfg`, :class:`NewtonArticulationRootPropertiesCfg`,
  :class:`MujocoRigidBodyPropertiesCfg`, :class:`MujocoJointDrivePropertiesCfg`).
  The shims resolve lazily on first access so importing :mod:`isaaclab.sim.schemas`
  does not require :mod:`isaaclab_newton` to be installed.

Fixed
^^^^^

* Fixed extension installation to honor ``pip_upgrade_dependencies`` declared
  in ``config/extension.toml``.


5.0.0 (2026-05-11)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.cloner.ClonePlan` as the flat clone contract shared by
  scene cloning, backend replication, and scene-data providers.
* Added :meth:`~isaaclab.sim.SimulationContext.get_clone_plan` and
  :meth:`~isaaclab.sim.SimulationContext.set_clone_plan` for publishing the
  scene's clone plan.
* Added :attr:`~isaaclab.scene.InteractiveScene.clone_plan` for consumers holding
  a scene reference.
* Added explicit ``spawn_paths`` support to multi-asset spawners so scene
  planning can spawn representative heterogeneous sources directly.

Changed
^^^^^^^

* **Breaking:** Changed scene-data providers to build visualizer backend models
  from :meth:`~isaaclab.sim.SimulationContext.get_clone_plan` instead of a
  clone-time visualizer artifact. Use the published
  :class:`~isaaclab.cloner.ClonePlan` for custom scene-data integrations.
* **Breaking:** Changed :class:`~isaaclab.scene.InteractiveScene` to build clone
  plans directly from asset configuration, spawn representative sources in their
  selected environments, and replicate from those sources instead of spawning and
  discovering prototypes under ``/World/template``.
* **Breaking:** Replaced ``TemplateCloneCfg`` with
  :class:`~isaaclab.cloner.CloneCfg` for clone execution settings.
* **Breaking:** Changed :func:`~isaaclab.cloner.make_clone_plan` to return a
  :class:`~isaaclab.cloner.ClonePlan` object directly.
* **Breaking:** Changed clone plan publication to use
  :meth:`~isaaclab.sim.SimulationContext.get_clone_plan` and
  :meth:`~isaaclab.sim.SimulationContext.set_clone_plan` for the single scene
  clone plan.

Removed
^^^^^^^

* **Breaking:** Removed
  :attr:`~isaaclab.cloner.TemplateCloneCfg.visualizer_clone_fn`,
  :func:`~isaaclab.cloner.resolve_visualizer_clone_fn`, and
  :class:`~isaaclab.physics.scene_data_requirements.VisualizerPrebuiltArtifacts`.
  Use the :class:`~isaaclab.cloner.ClonePlan` published through
  :meth:`~isaaclab.sim.SimulationContext.get_clone_plan` instead.
* **Breaking:** Removed
  :meth:`~isaaclab.sim.SimulationContext.get_scene_data_visualizer_prebuilt_artifact`,
  :meth:`~isaaclab.sim.SimulationContext.set_scene_data_visualizer_prebuilt_artifact`,
  and
  :meth:`~isaaclab.sim.SimulationContext.clear_scene_data_visualizer_prebuilt_artifact`.
  Use :meth:`~isaaclab.sim.SimulationContext.get_clone_plan` /
  :meth:`~isaaclab.sim.SimulationContext.set_clone_plan` instead.
* **Breaking:** Removed :func:`~isaaclab.cloner.clone_from_template`. Use
  :func:`~isaaclab.cloner.make_clone_plan`,
  :func:`~isaaclab.cloner.usd_replicate`, and backend physics replication
  functions for direct cloning workflows.


4.8.2 (2026-05-10)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Pink IK setup checks to reinstall and report the required ``daqp``
  solver when it is missing or incompatible.


4.8.1 (2026-05-09)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the Pink IK task-space action base link frame lookup to read direct
  body link pose data instead of slicing packed body link state. No user
  migration is required.
* Added :mod:`filelock` to ``isaaclab`` install requirements.

Fixed
^^^^^

* Fixed :class:`~isaaclab.assets.Articulation` joint friction API docs to clarify backend-specific semantics.
* Fixed :class:`~isaaclab.envs.mdp.actions.PinkInverseKinematicsAction`
  base link pose reads to avoid deprecated body link state access.
* Fixed the sensor overview documentation to include
  :class:`~isaaclab.sensors.Pva` and
  :class:`~isaaclab.sensors.JointWrenchSensor`.
* Fixed the PVA sensor demo to align front-foot sensor names with their prim
  paths.
* Fixed Sphinx docs build failing due to ``https://nvidia.github.io/warp/objects.inv`` returning 404.
  Pinned the ``warp`` intersphinx mapping to ``/stable/``, which is where the inventory now lives.
* Fixed the sensor prim-deletion callback guard so the OvPhysX backend is not
  treated as the Kit PhysX backend.
* Relaxed the ``starlette`` pin in :mod:`isaaclab` from ``==0.49.1`` to
  ``>=0.46.0,<0.50`` so installs of ``isaaclab[isaacsim,all]==3.0.0``
  alongside ``isaacsim==6.0.0.0`` resolve cleanly. The transitive pin
  from ``isaacsim-kernel`` -> ``fastapi==0.117.1`` requires
  ``starlette<0.49.0``; the previous exact pin was mutually exclusive.
* Fixed :mod:`isaaclab.sim.spawners.from_files` failing to import on Windows
  due to an unconditional ``import fcntl`` (Unix-only). The distributed-rank
  USD spawn lock now uses :class:`filelock.FileLock`, which works on both
  Windows and POSIX.
* Certain functions in test_math were failing non deterministically. This was caused by not setting seed values.


4.8.0 (2026-05-08)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Bumped Newton pin to ``v1.2.0rc2``. Pulls in IsaacLab-relevant fixes from
  `newton-physics/newton#2678 <https://github.com/newton-physics/newton/pull/2678>`_
  and `newton-physics/newton#2720
  <https://github.com/newton-physics/newton/pull/2720>`_ (``SolverKamino``
  reset under ``world_mask``), the upstream tendon-scoping fix from
  `newton-physics/newton#2659
  <https://github.com/newton-physics/newton/pull/2659>`_ ("Scope USD
  custom-frequency parsing"), and a VRAM-leak fix on example reset
  (`newton-physics/newton#2710
  <https://github.com/newton-physics/newton/pull/2710>`_).
* Newton ``v1.2.0rc2`` requires ``warp-lang==1.13.0``, ``mujoco==3.8.0``,
  and ``mujoco-warp==3.8.0.1``. ``warp-lang``/``mujoco``/``mujoco-warp``
  pins live in :mod:`isaaclab` and ``tools/wheel_builder/res/python_packages.toml``;
  the Newton pin is mirrored across :mod:`isaaclab_newton`,
  :mod:`isaaclab_visualizers` (3×), :mod:`isaaclab_physx` (``[newton]``
  extra), and the wheel-builder TOML.
* Updated ``wp.math.transform_to_matrix`` to ``wp.transform_to_matrix`` in
  :mod:`~isaaclab_newton.physics.newton_manager` and
  :mod:`~isaaclab_ov.renderers.ovrtx_renderer_kernels` to match the
  ``warp-lang`` 1.13 API (the ``wp.math`` namespace was removed).


4.7.0 (2026-05-08)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added LEAPP export support for manager-based RSL-RL policies, including
  export-time observation/action annotation, recurrent actor-state handling, and
  deployment through :mod:`scripts.reinforcement_learning.leapp.deploy`.
* Added a Direct workflow LEAPP export tutorial and annotated ANYmal-C example
  script showing how to mark policy inputs, outputs, and persistent state with
  LEAPP annotations. Direct workflow policies can be exported with
  :mod:`scripts.reinforcement_learning.leapp.rsl_rl.export`, but are not yet
  supported by :mod:`scripts.reinforcement_learning.leapp.deploy`.
* Added LEAPP deployment documentation describing the exported-policy validation
  flow and linking the manager-based and Direct workflow export paths.
* Added LEAPP export annotations, proxy utilities, and deployment environment
  support for Isaac Lab assets, sensors, commands, and manager-based environments.
* Added :class:`~isaaclab.renderers.camera_render_spec.CameraRenderSpec` so render backends
  take explicit camera inputs (USD paths, :class:`~isaaclab.sensors.camera.CameraCfg`, device,
  counts) instead of the :class:`~isaaclab.sensors.camera.Camera` instance.
* Added :class:`~isaaclab.renderers.render_context.RenderContext` (accessed as
  :attr:`~isaaclab.sim.simulation_context.SimulationContext.render_context`) to own one or
  more :class:`~isaaclab.renderers.base_renderer.BaseRenderer` instances: configurations that
  compare equal under ``==`` and share the same concrete
  :class:`~isaaclab.renderers.renderer_cfg.RendererCfg` class reuse a backend; distinct
  types (e.g. Isaac RTX and Newton) register separate backends, each with
  :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.prepare_stage` the first time a camera
  with that configuration initializes.
* Added :meth:`~isaaclab.renderers.render_context.RenderContext.render_into_camera` to run
  :meth:`~isaaclab.renderers.render_context.RenderContext.update_transforms` (at most once
  per physics step), then :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.render` and
  :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.read_output`.
* Added :meth:`~isaaclab.sim.simulation_context.SimulationContext.get_physics_step_count`.
* Added :class:`~isaaclab.cloner.ClonePlan` frozen dataclass capturing per-group
  prototype-to-environment mappings (``dest_template``, ``prototype_paths``,
  ``clone_mask``). Lets downstream consumers (scene data providers, mesh samplers)
  read prototype geometry once and scatter to environments via the per-group mask
  instead of walking per-env USD paths.
* Added :meth:`~isaaclab.sim.SimulationContext.get_clone_plans` and
  :meth:`~isaaclab.sim.SimulationContext.set_clone_plans` for publishing and
  consuming the cloner's per-group plan map.
* Added :attr:`~isaaclab.scene.InteractiveScene.clone_plans` property (forwards to
  :meth:`~isaaclab.sim.SimulationContext.get_clone_plans`) so consumers holding a
  scene reference can read the published plans without going through the sim
  context.
* Added backend-agnostic :class:`~isaaclab.markers.VisualizationMarkers` support for
  marker-capable Kit, Newton, Rerun, and Viser visualizers.
* Added :meth:`~isaaclab.utils.backend_utils.get_default_renderer_cfg`. to lazy load the IsaacRtxRendererCfg
* Added :class:`~isaaclab.sim.spawners.materials.RigidBodyMaterialBaseCfg`, the solver-common
  base class for rigid-body physics materials. Carries the ``UsdPhysics.MaterialAPI`` standard
  fields (``static_friction``, ``dynamic_friction``, ``restitution``). The PhysX-specific
  compliant-contact and combine-mode fields moved to
  :class:`~isaaclab_physx.sim.spawners.materials.PhysxRigidBodyMaterialCfg`.
* Added :class:`~isaaclab.sim.schemas.CollisionBaseCfg`, the solver-common base class for
  collision properties. Carries :attr:`collision_enabled` (``UsdPhysics.CollisionAPI``) plus
  :attr:`contact_offset` and :attr:`rest_offset` whose USD attributes are PhysX-namespaced
  but are consumed by Newton's importer via the PhysX bridge resolver
  (``import_usd.py:2104, 2111``).
* Added :class:`~isaaclab.sim.schemas.ArticulationRootBaseCfg`, the solver-common base class
  for articulation root properties (``fix_root_link``, ``articulation_enabled``).
* Added :class:`~isaaclab.sim.schemas.MeshCollisionBaseCfg`, the solver-common base class for
  mesh collision properties carrying ``mesh_approximation_name`` (writes
  ``physics:approximation`` via :class:`UsdPhysics.MeshCollisionAPI`). The class-level
  ``_usd_applied_schema`` metadata replaces the deprecated ``usd_api`` / ``physx_api``
  instance-field dispatch.

Changed
^^^^^^^

* :class:`~isaaclab.sensors.camera.Camera` obtains a backend via
  :meth:`~isaaclab.renderers.render_context.RenderContext.get_renderer` and calls
  :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.create_render_data` with
  a :class:`~isaaclab.renderers.camera_render_spec.CameraRenderSpec` (no
  :class:`~isaaclab.sensors.sensor_base.SensorBase` reference on the public API).
* :class:`~isaaclab.scene.interactive_scene.InteractiveScene` calls
  :meth:`~isaaclab.renderers.render_context.RenderContext.update_transforms` once at the start
  of :meth:`~isaaclab.scene.interactive_scene.InteractiveScene.update` when
  ``lazy_sensor_update`` is false; fetches that render still dedupe the same way via
  ``physics_step_count`` in :class:`~isaaclab.renderers.render_context.RenderContext`.
* **Breaking:** :func:`~isaaclab.cloner.clone_from_template` now returns
  ``dict[str, ClonePlan]`` instead of ``None``. Bind the result and publish it
  through :meth:`~isaaclab.sim.SimulationContext.set_clone_plans` if downstream
  consumers (e.g. the PhysX scene data provider's Newton-visualizer build path)
  need to read the plan.
* Changed :func:`~isaaclab.envs.mdp.body_incoming_wrench` to read from
  :class:`~isaaclab.sensors.JointWrenchSensor`. Pass
  ``sensor_cfg=SceneEntityCfg("joint_wrench", body_names=...)`` instead of an
  articulation asset config.
* Updated :class:`~isaaclab.sensors.camera.Camera` to construct its internal
  :class:`~isaaclab.sim.views.FrameView` without the now-removed
  ``sync_usd_on_fabric_write`` kwarg.  USD attributes on camera prims are
  no longer kept in sync with Fabric writes; read poses through the view's
  getters instead.
* :class:`~isaaclab.sensors.camera.CameraCfg` now defaults its render_cfg to :class:`~isaaclab.renderers.RenderCfg`
  :meth:`~isaaclab.utils.backend_utils.get_default_renderer_cfg` is called during __post_init__ to replace
  the generic RenderCfg with the default config :class:`~isaaclab_physx.renderers.IsaacRtxRendererCfg`
* Cleaned up the schema-cfg base classes to no longer carry PhysX namespace metadata.
  :class:`~isaaclab.sim.schemas.RigidBodyBaseCfg`,
  :class:`~isaaclab.sim.schemas.CollisionBaseCfg`,
  :class:`~isaaclab.sim.schemas.ArticulationRootBaseCfg`, and
  :class:`~isaaclab.sim.schemas.JointDriveBaseCfg` now declare ``_usd_namespace = None`` and
  ``_usd_applied_schema = None``. Per-field PhysX overrides for fields whose only USD path
  today is the ``physx*:*`` namespace (``disable_gravity``, ``contact_offset``,
  ``rest_offset``, ``articulation_enabled``, ``max_velocity``) are declared via a new
  ``_usd_field_exceptions`` mapping ``applied_schema -> (namespace, {cfg_field: usd_attr})``.
  When any listed field is non-None at write time, the writer applies that schema and writes
  the attribute under the exception namespace; otherwise the schema is not stamped onto the
  prim. PhysX subclasses (:class:`PhysxRigidBodyPropertiesCfg`,
  :class:`PhysxCollisionPropertiesCfg`, :class:`PhysxArticulationRootPropertiesCfg`,
  :class:`PhysxJointDrivePropertiesCfg`) now self-declare ``_usd_namespace`` and
  ``_usd_applied_schema`` for their own fields. Observable behavior on standard inputs is
  unchanged.
* Consolidated the per-writer schema-application loop in
  :mod:`isaaclab.sim.schemas` into a single shared helper ``_apply_namespaced_schemas``.
  ``modify_articulation_root_properties``, ``modify_rigid_body_properties``,
  ``modify_collision_properties``, ``modify_joint_drive_properties``,
  ``modify_mesh_collision_properties``, and ``spawn_rigid_body_material`` all delegate to the
  helper after writing their typed-API ``UsdPhysics`` fields. The canonical exception-table
  + main-namespace gating logic now lives in one place instead of being duplicated across
  six call sites.
* Moved the ``max_velocity`` field from :class:`~isaaclab_physx.sim.schemas.PhysxJointDrivePropertiesCfg`
  to :class:`~isaaclab.sim.schemas.JointDriveBaseCfg`. The field is the only USD path to set
  Newton's ``Model.joint_velocity_limit`` and is consumed by Newton's importer. The USD
  attribute written is unchanged (``physxJoint:maxJointVelocity``); existing code using
  ``PhysxJointDrivePropertiesCfg(max_velocity=...)`` continues to work because the field
  is inherited.
* Moved the ``disable_gravity`` field from :class:`~isaaclab_physx.sim.schemas.PhysxRigidBodyPropertiesCfg`
  to :class:`~isaaclab.sim.schemas.RigidBodyBaseCfg`. PhysX honors per-body via
  ``physxRigidBody:disableGravity``; Newton currently honors at scene level (partial),
  documented in the field docstring. Existing code using
  ``PhysxRigidBodyPropertiesCfg(disable_gravity=...)`` continues to work via inheritance.
* Documented :attr:`~isaaclab.sim.schemas.ArticulationRootPropertiesCfg.articulation_enabled`
  and :attr:`~isaaclab.sim.schemas.ArticulationRootPropertiesCfg.enabled_self_collisions`
  to lock their placement for the future :class:`ArticulationRootBaseCfg` /
  ``PhysxArticulationRootPropertiesCfg`` split: ``articulation_enabled`` stays on the base
  (single-namespace USD with verified Newton consumer); ``enabled_self_collisions`` moves
  to the PhysX subclass (dual-namespace USD, with a future Newton sibling cfg owning the
  ``newton:*`` namespace).
* Changed the defaults of :attr:`~isaaclab_physx.sim.spawners.materials.PhysxRigidBodyMaterialCfg.compliant_contact_stiffness`,
  :attr:`compliant_contact_damping`, :attr:`friction_combine_mode`, and
  :attr:`restitution_combine_mode` from concrete values (``0.0``, ``0.0``, ``"average"``,
  ``"average"``) to ``None``. PhysX engine defaults match the previous concrete values, so
  user-observable simulation behavior is unchanged; the difference is that these attributes
  are now authored on the prim only when the user explicitly sets them (consistent with the
  rest of the consumption-gated cfg layer).
* Relocated :class:`RigidBodyMaterialCfg` to :mod:`isaaclab_physx.sim.spawners.materials` and
  split its fields between the new :class:`~isaaclab.sim.spawners.materials.RigidBodyMaterialBaseCfg`
  (UsdPhysics-standard friction/restitution) and
  :class:`~isaaclab_physx.sim.spawners.materials.PhysxRigidBodyMaterialCfg`
  (PhysX-specific compliant-contact and combine-mode fields). A forwarding shim on
  :mod:`isaaclab.sim.spawners.materials` and :mod:`isaaclab.sim` preserves existing imports.
* Refactored :func:`~isaaclab.sim.spawners.materials.spawn_rigid_body_material` to be
  metadata-driven: it reads ``_usd_applied_schema``, ``_usd_namespace``, and
  ``_usd_attr_name_map`` from the cfg class and gates ``PhysxMaterialAPI`` application on
  whether the user authored at least one PhysX-namespaced field with a non-``None`` value.
  Previously, the writer applied ``PhysxMaterialAPI`` unconditionally on every material spawn.
* Relocated :class:`CollisionPropertiesCfg` to :mod:`isaaclab_physx.sim.schemas` and split
  its fields between the new :class:`~isaaclab.sim.schemas.CollisionBaseCfg` (solver-common
  ``collision_enabled`` plus the PhysX-namespaced but Newton-consumed
  ``contact_offset`` / ``rest_offset``) and
  :class:`~isaaclab_physx.sim.schemas.PhysxCollisionPropertiesCfg` (PhysX-only
  ``torsional_patch_radius`` / ``min_torsional_patch_radius``). A forwarding shim on
  :mod:`isaaclab.sim.schemas`, :mod:`isaaclab.sim.schemas.schemas_cfg`, and
  :mod:`isaaclab.sim` preserves existing imports.
* Refactored :func:`~isaaclab.sim.schemas.modify_collision_properties` to be metadata-driven
  and to gate ``PhysxCollisionAPI`` application on whether the user authored at least one
  PhysX-namespaced field with a non-``None`` value. Previously, the writer applied
  ``PhysxCollisionAPI`` unconditionally on every collision prim, stamping the schema onto
  Newton-targeted prims that only set ``collision_enabled``.
* Relocated :class:`ArticulationRootPropertiesCfg` to :mod:`isaaclab_physx.sim.schemas` and
  split its fields between the new :class:`~isaaclab.sim.schemas.ArticulationRootBaseCfg`
  (solver-common ``fix_root_link`` plus the PhysX-namespaced ``articulation_enabled`` which
  is consumed by the IL Newton wrapper as a spawn-time guard) and
  :class:`~isaaclab_physx.sim.schemas.PhysxArticulationRootPropertiesCfg`
  (``enabled_self_collisions`` and PhysX TGS solver iter / sleep / stabilization thresholds).
  A forwarding shim on :mod:`isaaclab.sim.schemas`,
  :mod:`isaaclab.sim.schemas.schemas_cfg`, and :mod:`isaaclab.sim` preserves existing imports.
* Refactored :func:`~isaaclab.sim.schemas.modify_articulation_root_properties` to be
  metadata-driven and to gate ``PhysxArticulationAPI`` application on whether the user
  authored at least one PhysX-namespaced field with a non-``None`` value. Previously, the
  writer applied ``PhysxArticulationAPI`` unconditionally on every articulation root,
  stamping the schema onto Newton-targeted prims that only set ``fix_root_link``.
* Relocated :class:`MeshCollisionPropertiesCfg`, :class:`ConvexHullPropertiesCfg`,
  :class:`ConvexDecompositionPropertiesCfg`, :class:`TriangleMeshPropertiesCfg`,
  :class:`TriangleMeshSimplificationPropertiesCfg`, and :class:`SDFMeshPropertiesCfg` to
  :mod:`isaaclab_physx.sim.schemas`. :class:`BoundingCubePropertiesCfg` and
  :class:`BoundingSpherePropertiesCfg` stay in core because they author no PhysX schema.
  A forwarding shim preserves existing imports.
* Refactored :func:`~isaaclab.sim.schemas.modify_mesh_collision_properties` to be
  metadata-driven. The writer now reads ``_usd_applied_schema`` and ``_usd_namespace`` from
  the cfg class instead of consulting instance-level ``usd_api`` / ``physx_api`` fields.
  The standard :class:`UsdPhysics.MeshCollisionAPI` is always applied; PhysX cooking
  schemas (``PhysxConvexHullCollisionAPI`` etc.) are gated on at least one
  PhysX-namespaced tuning field being set.
* Relocated :class:`FixedTendonPropertiesCfg` and :class:`SpatialTendonPropertiesCfg` to
  :mod:`isaaclab_physx.sim.schemas` as :class:`PhysxFixedTendonPropertiesCfg` and
  :class:`PhysxSpatialTendonPropertiesCfg`. Tendons are a PhysX-only feature; no Newton
  equivalent exists. A forwarding shim on :mod:`isaaclab.sim.schemas`,
  :mod:`isaaclab.sim.schemas.schemas_cfg`, and :mod:`isaaclab.sim` preserves existing
  imports.

Deprecated
^^^^^^^^^^

* Deprecated the ``usd_api`` and ``physx_api`` instance attributes on the mesh-collision
  cfg classes in favor of class-level ``_usd_applied_schema`` metadata. Reading these
  attributes still works through one minor version but emits a ``DeprecationWarning``.
  Scheduled for removal in 5.0.

Removed
^^^^^^^

* **Breaking:** Removed
  :attr:`~isaaclab.cloner.TemplateCloneCfg.visualizer_clone_fn`,
  :func:`~isaaclab.cloner.resolve_visualizer_clone_fn`, and
  :class:`~isaaclab.physics.scene_data_requirements.VisualizerPrebuiltArtifacts`.
  Scene data providers now build backend models from the
  :class:`~isaaclab.cloner.ClonePlan` map via
  :meth:`~isaaclab.sim.SimulationContext.get_clone_plans` instead of receiving a
  prebuilt artifact through a clone-time callback.
* **Breaking:** Removed
  :meth:`~isaaclab.sim.SimulationContext.get_scene_data_visualizer_prebuilt_artifact`,
  :meth:`~isaaclab.sim.SimulationContext.set_scene_data_visualizer_prebuilt_artifact`,
  and
  :meth:`~isaaclab.sim.SimulationContext.clear_scene_data_visualizer_prebuilt_artifact`.
  Use :meth:`~isaaclab.sim.SimulationContext.get_clone_plans` /
  :meth:`~isaaclab.sim.SimulationContext.set_clone_plans` instead.
* Removed ``BaseArticulationData.body_incoming_joint_wrench_b``. Add
  :class:`~isaaclab.sensors.JointWrenchSensorCfg` to the scene and read
  :attr:`~isaaclab.sensors.JointWrenchSensorData.force` and
  :attr:`~isaaclab.sensors.JointWrenchSensorData.torque` instead.

Fixed
^^^^^

* Pinned ``omniverseclient`` to ``2.71.1.7015``.
* Fixed :meth:`~isaaclab.sim.schemas.modify_joint_drive_properties` and
  :meth:`~isaaclab.sim.schemas.modify_rigid_body_properties` so that ``PhysxJointAPI`` and
  ``PhysxRigidBodyAPI`` are applied only when the user authored at least one PhysX-namespaced
  field with a non-``None`` value. Previously, schema application was gated on class-level
  metadata being defined, which caused Newton-targeted prims to receive PhysX schemas even
  when the user only set base ``UsdPhysics``-standard fields.


4.6.27 (2026-05-01)
~~~~~~~~~~~~~~~~~~~

* Added :class:`~isaaclab.sensors.JointWrenchSensor`.


4.6.26 (2026-05-01)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``Metrics/success_rate`` tracking to benchmark scripts. The result is always logged
  to the benchmark artifact; ``--check_success`` additionally early-stops training on convergence.


4.6.25 (2026-04-28)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``isaaclab.bat --install`` on Windows 11 failing with
  ``'"setuptools<82.0.0"': Expected package name at the start of dependency
  specifier``. ``extract_python_exe`` now prefers the underlying
  ``kit/python/python.exe`` over Isaac Sim's ``python.bat`` so child pip calls
  bypass the cmd.exe quoting hop that was preserving the literal double
  quotes through to pip's argv. The fallback ``cmd.exe /c`` wrapper for
  ``.bat``/``.cmd`` invocations now also uses caret-escaping
  (e.g. ``setuptools^<82.0.0``) for metacharacters instead of double-quoting,
  so the bat-hop path no longer leaks quotes.


4.6.24 (2026-04-28)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``./isaaclab.sh -i`` failing to build the ``nlopt`` wheel on ARM Linux
  (e.g. DGX Spark) when the host image is missing SWIG. The bare-metal install
  path now mirrors ``docker/Dockerfile.base``: on ARM Linux it installs
  ``swig`` via apt and pre-installs ``nlopt==2.6.2`` with
  ``--no-build-isolation`` so later submodule installs skip the source-build
  fallback.


4.6.23 (2026-04-30)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab.assets.AssetBaseCfg.disable_shape_checks` configuration option
  to skip shape/dtype validation in setter and writer methods, reducing per-call overhead
  in production workloads.

Fixed
^^^^^

* Fixed cross-backend asset interface regression tests to cover tensor views passed to
  backend index resolution helpers.


4.6.22 (2026-04-27)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* :class:`~isaaclab.renderers.BaseRenderer` now publishes a renderer-owned
  output contract via ``supported_output_types() -> {RenderBufferKind: RenderBufferSpec}``.
  :class:`~isaaclab.sensors.camera.CameraData` allocates buffers for the
  intersection of the requested ``data_types`` and the contract; ``rgb`` is
  exposed as a view into ``rgba`` when both are published. Requested types
  the active backend cannot produce are dropped with a single warning instead
  of being silently discarded later.
* :class:`~isaaclab_ov.renderers.OVRTXRenderer` now writes rendered tiles
  directly into the torch storage backing ``camera.data.output``, eliminating
  the per-frame ``wp.copy`` bridge.
* Moved Kit/RTX-only logic out of :class:`~isaaclab.sensors.camera.Camera`
  into :class:`~isaaclab_physx.renderers.IsaacRtxRenderer`.

Deprecated
^^^^^^^^^^

* Deprecated RTX-flavored fields on :class:`~isaaclab.sensors.camera.CameraCfg`
  (``semantic_filter``, ``colorize_semantic_segmentation``,
  ``colorize_instance_segmentation``, ``colorize_instance_id_segmentation``,
  ``semantic_segmentation_mapping``, ``depth_clipping_behavior``); set them on
  :attr:`~isaaclab.sensors.camera.CameraCfg.renderer_cfg` instead.


4.6.21 (2026-04-27)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ProxyArray migration guidance and static regression checks to cover
  deprecated ``wp.to_torch(proxy_array)`` usage and direct tensor/wp.array
  method calls on data properties.


4.6.20 (2026-04-27)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab.utils.checked_apply` for forwarding declared
  fields from an Isaac Lab configclass onto an external dataclass
  (typically an upstream library config object). Raises
  :class:`AttributeError` if the target is missing a declared field, so
  upstream renames surface at startup instead of as silent no-ops.
* Added an opt-in runtime detector on :class:`~isaaclab.utils.warp.ProxyArray`
  that emits a :class:`UserWarning` with the call site (``stacklevel=2``) on
  every ``.torch`` read of a ``wp.quatf``-typed array when the
  ``WARN_ON_TORCH_QUATF_ACCESS`` environment variable is set to ``"1"``.
  Helps users find code that still assumes Isaac Lab 2.x's ``(w, x, y, z)``
  quaternion convention after the migration to Isaac Lab 3.x's
  ``(x, y, z, w)`` convention. Documented in the Isaac Lab 3.0 migration
  guide as a complement to the source-level quaternion finder tool.


4.6.19 (2026-04-27)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Marked :meth:`~isaaclab.envs.manager_based_rl_mimic_env.ManagerBasedRLMimicEnv.get_subtask_start_signals` and
  :meth:`~isaaclab.envs.manager_based_rl_mimic_env.ManagerBasedRLMimicEnv.get_subtask_term_signals` with
  ``@optional_method``.


4.6.18 (2026-04-27)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated the :class:`~isaaclab.cloner.TemplateCloneCfg` docstring example to import
  ``get_current_stage`` from :mod:`isaaclab.sim.utils.stage` instead of
  ``isaacsim.core.experimental.utils.stage``, aligning with the Isaac Lab API.
* Added a "Migration off Deprecated Isaac Sim APIs" section to the Isaac Lab 3.0
  migration guide (``docs/source/migration/migrating_to_isaaclab_3-0.rst``) that maps
  deprecated ``isaacsim.core.*`` paths to their recommended replacements, preferring
  Isaac Lab in-tree APIs (``isaaclab.sim.utils.*``, :class:`~isaaclab.sim.views.FrameView`,
  :mod:`~isaaclab.cloner`) over the ``isaacsim.core.experimental.*`` fallbacks where
  an Isaac Lab API exists.

Fixed
^^^^^

* Fixed :class:`~isaaclab.envs.mdp.randomize_visual_color` and
  :class:`~isaaclab.envs.mdp.randomize_visual_texture` failing with
  ``'rtx::neuraylib::MdlModuleId' for '' is Invalid`` on Replicator >= 1.13.0.
  Kit's ``omni_usd_resolver`` intentionally returns an empty string when resolving
  builtin MDL short-names such as ``OmniPBR.mdl`` (``OMNI_USD_RESOLVER_MDL_BUILTIN_BYPASS=1``),
  but Replicator's ``create_sdf_spec_material`` now passes that empty resolved path directly
  into ``UsdMdl.RegistryUtils.GetSubIdentifiersForAsset``. The fix pre-resolves the absolute
  on-disk path via ``carb.tokens`` (``${kit}/mdl/core/Base/OmniPBR.mdl``) before handing it
  to Replicator so the resolver returns a valid path.


4.6.17 (2026-04-27)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated cross-backend asset interface tests to import :class:`~isaaclab_physx.physics.PhysxManager`
  (aliased as ``SimulationManager``) instead of ``isaacsim.core.simulation_manager.SimulationManager``.
* Stopped registering deprecated Isaac Sim extension search paths in Isaac Lab Kit experiences and
  switched explicit Isaac Sim extension dependencies to non-deprecated ``isaacsim.core.experimental.*``,
  ``isaacsim.robot.experimental.wheeled_robots``, ``isaacsim.robot.wheeled_robots.nodes``, and
  ``isaacsim.sensors.experimental.*`` equivalents.
* Migrated remaining Isaac Lab imports off deprecated Isaac Sim core utility/prim Python module paths
  to their ``isaacsim.core.experimental.*`` replacements.

Fixed
^^^^^

* Fixed ``isaaclab.sh --install`` leaving ``pinocchio`` uninstalled on top of recent Isaac Sim
  base images that preinstall ``pin-pink`` in the kit's bundled ``site-packages`` without its
  ``pin`` (cmeel pinocchio) dependency. Pip treats the ``pin-pink`` requirement as already
  satisfied and skips the transitive ``pin`` resolve, so the pink IK controller and its tests
  fail to import. ``isaaclab.cli.commands.install`` now probes ``import pinocchio`` after
  installing the Isaac Lab submodules and force-reinstalls the cmeel ``pin``/``pin-pink``/
  ``daqp`` stack when the probe fails.

Removed
^^^^^^^

* Retired several ``source/isaaclab/test/deps/isaacsim`` standalone reproducers that depended on
  deprecated Isaac Sim core extensions; use :mod:`isaaclab.sim` and ``isaacsim.core.experimental.*``
  for similar debugging workflows.


4.6.16 (2026-04-24)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Renamed the ``TorchArray`` wrapper to
  :class:`~isaaclab.utils.warp.ProxyArray` and its module from
  ``isaaclab.utils.warp.torch_array`` to
  ``isaaclab.utils.warp.proxy_array``. The new name better describes
  the class as a proxy around a :class:`wp.array` exposing both
  ``.warp`` and ``.torch`` accessors, rather than a torch-first type.
  No backward-compatibility alias — downstream code must update
  imports and type hints.

Removed
^^^^^^^

* Removed :meth:`~isaaclab.utils.warp.ProxyArray.rebind`. ``ProxyArray``
  instances are now immutable after construction: assigning to any
  attribute other than the internal ``_torch_cache`` raises
  :class:`AttributeError`. Call sites that previously rebound a
  sim-bound wrapper (Newton / PhysX asset data classes when the solver
  re-creates its arrays) now assign a fresh
  ``ProxyArray(new_buf)`` instead. The old pattern was unsafe —
  callers holding a stale ``.torch`` reference read the old memory
  silently after ``rebind``. Forcing a new wrapper per rebind makes
  the stale-reference hazard local and explicit.

  .. code-block:: python

     # Before (4.6.15)
     self._joint_pos_ta.rebind(self._sim_bind_joint_pos)
     # After (4.6.16)
     self._joint_pos_ta = ProxyArray(self._sim_bind_joint_pos)


4.6.15 (2026-04-24)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* :meth:`~isaaclab.sim.views.BaseFrameView.get_world_poses` and
  :meth:`~isaaclab.sim.views.BaseFrameView.get_local_poses` now return
  a pair of :class:`~isaaclab.utils.warp.ProxyArray` wrappers instead
  of raw ``wp.array``. :class:`~isaaclab.sim.views.UsdFrameView`,
  :class:`~isaaclab_physx.sim.views.FabricFrameView`, and
  :class:`~isaaclab_newton.sim.views.NewtonSiteFrameView` were updated
  accordingly. Calls without ``indices`` reuse a cached ProxyArray
  wrapping the backend's stable buffer (Fabric/Newton); calls with
  ``indices`` and all calls on USD construct a fresh ProxyArray per
  invocation.

  **Breaking change** — call sites that wrapped the return in
  ``wp.to_torch(...)`` or passed the result directly to a kernel must
  migrate:

  .. code-block:: python

     # Before (4.6.14)
     pos_wp, quat_wp = view.get_world_poses(indices)
     tensor = wp.to_torch(pos_wp)
     # After (4.6.15)
     pos_w, quat_w = view.get_world_poses(indices)
     tensor = pos_w.torch
     # ... and when passing to a warp kernel:
     wp.launch(..., inputs=[pos_w.warp, ...])


4.6.14 (2026-04-24)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* :class:`~isaaclab.sensors.RayCasterData` and
  :class:`~isaaclab.sensors.MultiMeshRayCasterData` properties
  :attr:`~isaaclab.sensors.RayCasterData.pos_w`,
  :attr:`~isaaclab.sensors.RayCasterData.quat_w`, and
  :attr:`~isaaclab.sensors.RayCasterData.ray_hits_w` now return
  :class:`~isaaclab.utils.warp.ProxyArray` instead of raw ``wp.array``.
  Use ``.torch`` for a cached zero-copy ``torch.Tensor`` view or ``.warp``
  for the underlying ``wp.array``.

  **Breaking change** — call sites that previously wrapped these in
  ``wp.to_torch(...)`` must migrate to the ``.torch`` accessor:

  .. code-block:: python

     # Before (4.6.13)
     hits = wp.to_torch(sensor.data.ray_hits_w)
     # After (4.6.14)
     hits = sensor.data.ray_hits_w.torch


4.6.13 (2026-04-23)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.utils.warp.ProxyArray`, a warp-first dual-access array
  that provides explicit ``.torch`` and ``.warp`` accessors for seamless
  interoperability between warp and PyTorch workflows.

Changed
^^^^^^^

* All properties on the following base data classes now return
  :class:`~isaaclab.utils.warp.ProxyArray` instead of raw ``wp.array``:
  :class:`~isaaclab.assets.articulation.BaseArticulationData`,
  :class:`~isaaclab.assets.rigid_object.BaseRigidObjectData`,
  :class:`~isaaclab.assets.rigid_object_collection.BaseRigidObjectCollectionData`,
  :class:`~isaaclab.sensors.contact_sensor.BaseContactSensorData`,
  :class:`~isaaclab.sensors.frame_transformer.BaseFrameTransformerData`,
  :class:`~isaaclab.sensors.imu.BaseImuData`, and
  :class:`~isaaclab.sensors.pva.BasePvaData`.
  Use ``.torch`` for a cached zero-copy ``torch.Tensor`` view, or ``.warp`` for
  the underlying ``wp.array``. Implicit torch operations (arithmetic,
  ``torch.*`` functions) work during the deprecation period but emit a warning.


4.6.12 (2026-04-23)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added caching to :func:`~isaaclab.utils.string.resolve_matching_names`,
  avoiding repeated regex matching across ``find_bodies``, ``find_joints``,
  and related calls.


4.6.11 (2026-04-22)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :class:`~isaaclab.sensors.RayCaster` to spawn its own non-physics Xform prim via
  the new :attr:`~isaaclab.sensors.RayCasterCfg.spawn` attribute. ``prim_path`` should now
  point to a child under the parent link (e.g. ``{ENV_REGEX_NS}/Robot/base/raycaster``).
* Renamed :class:`~isaaclab.sim.views.XformPrimView` to :class:`~isaaclab.sim.views.FrameView`,
  ``BaseXformPrimView`` to :class:`~isaaclab.sim.views.BaseFrameView`,
  and ``UsdXformPrimView`` to :class:`~isaaclab.sim.views.UsdFrameView`.
  ``XformPrimView`` is kept as a deprecated alias.
* Moved :class:`~isaaclab.sensors.RayCasterCfg` offset into the spawned prim's local transform
  instead of applying it at runtime. The :class:`~isaaclab.sim.views.FrameView` world pose now
  includes the offset directly.
* Unified sensor prim path resolution in :class:`~isaaclab.sensors.SensorBase`. When
  ``prim_path`` points at a physics body and a spawner is configured, a child prim is
  automatically created underneath.

Deprecated
^^^^^^^^^^

* Deprecated passing a ``prim_path`` with ``ArticulationRootAPI`` or ``RigidBodyAPI`` to
  :class:`~isaaclab.sensors.RayCasterCfg`. The path is automatically extended with
  ``/raycaster``; users should migrate to the child-path convention.

Removed
^^^^^^^

* Removed :attr:`~isaaclab.sensors.RayCasterCfg.attach_yaw_only` (deprecated since 2.1.1).
  Use ``ray_alignment="yaw"`` or ``ray_alignment="base"`` instead.


4.6.10 (2026-04-22)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab.utils.wrench_composer.WrenchComposer.add_raw_buffers_from` to merge one composer's raw
  input buffers into another.
* Added ``render_enabled`` property to all environment base classes
  (:class:`~isaaclab.envs.ManagerBasedEnv`, :class:`~isaaclab.envs.ManagerBasedRLEnv`,
  :class:`~isaaclab.envs.DirectRLEnv`, :class:`~isaaclab.envs.DirectMARLEnv`).
  Setting ``env.render_enabled = False`` before calling ``step()`` skips the Kit app loop
  (``app.update()``) and camera/RTX sensor rendering, while standalone visualizers (Newton,
  Rerun, Viser) continue to update normally.  Kit bundles camera rendering with its app loop
  so the two cannot be separated; non-Kit visualizers have independent ``step()`` methods and
  are unaffected by this flag.  Post-reset re-renders for RTX sensors are also skipped when
  disabled.  The property can be toggled between steps for per-step control.  Defaults to
  ``True`` for full backward compatibility.
* Added ``skip_app_pumping`` parameter to
  :meth:`~isaaclab.sim.SimulationContext.render` and
  :meth:`~isaaclab.sim.SimulationContext.update_visualizers` to selectively skip
  visualizers that pump the Kit app loop (``pumps_app_update() == True``).

Changed
^^^^^^^

* Refactored :class:`~isaaclab.utils.wrench_composer.WrenchComposer` to a dual-buffer architecture with separate
  global (world-frame) and local (body-frame) buffers. A new
  :meth:`~isaaclab.utils.wrench_composer.WrenchComposer.compose_to_body_frame` method rotates global forces/torques
  into the body frame at apply time using the current body orientation, then sums with local forces/torques.
* Updated imports of the PhysX tensors API in the ray caster sensors from
  ``omni.physics.tensors.impl.api`` to ``omni.physics.tensors.api`` to track the upstream
  Isaac Sim module relocation (the ``impl`` submodule was removed).

Deprecated
^^^^^^^^^^

* Deprecated :attr:`~isaaclab.utils.wrench_composer.WrenchComposer.composed_force` and
  :attr:`~isaaclab.utils.wrench_composer.WrenchComposer.composed_torque` in favor of
  :attr:`~isaaclab.utils.wrench_composer.WrenchComposer.out_force_b` and
  :attr:`~isaaclab.utils.wrench_composer.WrenchComposer.out_torque_b`.

Fixed
^^^^^

* Fixed :class:`~isaaclab.utils.wrench_composer.WrenchComposer` not correctly updating the composed torque from global
  positional forces when the body moves.
* Fixed :meth:`~isaaclab.utils.wrench_composer.WrenchComposer.reset` not clearing the ``_active`` flag when called
  with ``slice(None)``.
* Fixed :class:`~isaaclab.utils.wrench_composer.WrenchComposer` producing spurious torque when global forces are
  applied without explicit positions.
* Fixed ``set_external_force_and_torque`` wiping forces from non-resetting environments during partial
  episode resets by using ``reset(env_ids)`` + ``add_forces_and_torques`` instead of ``set_forces_and_torques``.


4.6.9 (2026-04-22)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Converted all four ray caster sensor classes (:class:`~isaaclab.sensors.RayCaster`,
  :class:`~isaaclab.sensors.RayCasterCamera`, :class:`~isaaclab.sensors.MultiMeshRayCaster`,
  :class:`~isaaclab.sensors.MultiMeshRayCasterCamera`) to launch Warp kernels directly via
  ``wp.launch`` instead of going through Python-level torch wrappers. A new
  :mod:`~isaaclab.sensors.ray_caster.kernels` module contains all sensor-specific kernels.
  All intermediate ray buffers are now Warp-owned with zero-copy torch views, eliminating
  per-step allocations. The existing :func:`~isaaclab.utils.warp.kernels.raycast_dynamic_meshes_kernel`
  gained an ``env_mask`` parameter to support partial environment updates natively. A new
  :func:`~isaaclab.utils.warp.kernels.raycast_mesh_masked_kernel` was added to
  :mod:`~isaaclab.utils.warp.kernels` as the general-purpose masked single-mesh variant,
  with ``return_distance`` and ``return_normal`` flags matching the design of
  :func:`~isaaclab.utils.warp.kernels.raycast_mesh_kernel`.

  **Breaking change** — :attr:`~isaaclab.sensors.RayCasterData.pos_w`,
  :attr:`~isaaclab.sensors.RayCasterData.quat_w`, and
  :attr:`~isaaclab.sensors.RayCasterData.ray_hits_w` now return :class:`wp.array`
  instead of :class:`torch.Tensor`. Call-sites that previously accessed these as tensors
  must wrap the result with :func:`wp.to_torch`:

  .. code-block:: python

     # Before
     hits = sensor.data.ray_hits_w          # torch.Tensor (old)
     # After
     hits = wp.to_torch(sensor.data.ray_hits_w)  # torch.Tensor (zero-copy view)

* Changed the :attr:`~isaaclab.sensors.RayCaster.meshes` class variable cache key from
  ``prim_path`` to a ``(prim_path, device)`` tuple so that meshes built on one device
  (e.g. CPU) are not reused by a sensor running on another device (e.g. CUDA).

  **Breaking change** — callers that read or write :attr:`~isaaclab.sensors.RayCaster.meshes`
  directly must update the key:

  .. code-block:: python

     # Before
     wp_mesh = RayCaster.meshes[prim_path]
     # After
     wp_mesh = RayCaster.meshes[(prim_path, device)]

Fixed
^^^^^

* Fixed frame composition in :meth:`~isaaclab.sensors.MultiMeshRayCaster._update_mesh_transforms`
  which used simple subtraction instead of proper frame decomposition when applying mesh offsets.
  With non-identity orientation offsets, tracked mesh positions were incorrect, causing raycasts to
  miss or hit wrong surfaces. The method now uses :func:`~isaaclab.utils.math.combine_frame_transforms`.


4.6.8 (2026-04-21)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Pinned ``mujoco`` and ``mujoco-warp`` to ``3.6.0`` to align with the Newton library.


4.6.7 (2026-04-20)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab.sim.utils.newton_model_utils.replace_newton_shape_colors`
  to align Newton ``shape_color`` with authored USD where OmniPBR inputs or
  ``primvars:displayColor`` apply. Set ``ISAACLAB_REPLACE_NEWTON_SHAPE_COLORS``
  to ``0``, ``false``, ``off``, or ``no`` to disable the pass; the function emits
  a ``FutureWarning`` because this path is temporary until neutral USD materials
  replace OmniPBR in content.
* Added ``test_newton_model_utils`` tests for the Newton shape color pass.

Fixed
^^^^^

* Fixed nondeterministic environment replication when cloning from a template by
  sorting prototype roots before building the clone plan in
  :func:`~isaaclab.cloner.cloner_utils.clone_from_template`, keeping downstream
  order stable across simulation and visualization backends.

4.6.6 (2026-04-17)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the way the python interpreter is called from ``isaaclab.sh`` to allow
  error codes to bubble up to the process level.


4.6.5 (2026-04-16)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed flaky ``test_first_frame_is_textured_camera`` by removing warmup-step
  workaround and relying on the renderer's streaming wait instead.


4.6.4 (2026-04-16)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Newton viewer compatibility by restricting ``pyglet`` to ``<3``.


4.6.3 (2026-04-16)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :class:`~isaaclab.sensors.imu.Imu` and
  :class:`~isaaclab.sensors.imu.ImuData` factory type annotations to include
  the Newton IMU backend types.


4.6.2 (2026-04-14)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^


* Added :class:`~isaaclab.sim.spawners.meshes.MeshSquareCfg` and
  :func:`~isaaclab.sim.spawners.meshes.spawn_mesh_square` for spawning 2D triangle
  mesh grids, used as surface deformable bodies (cloth).
* Added physics material support to
  :func:`~isaaclab.sim.spawners.from_files.spawn_from_usd` for deformable bodies
  loaded from USD files.
* Added wheel builder installation CI tests that verify the isaaclab wheel
  builds, installs, and imports correctly in a clean uv environment.

Changed
^^^^^^^

* Moved :class:`DeformableBodyPropertiesCfg`, :class:`DeformableBodyMaterialCfg`,
  and :class:`DeformableObjectSpawnerCfg` from ``isaaclab`` to ``isaaclab_physx``.
  These are PhysX-specific and are now imported from
  ``isaaclab_physx.sim.schemas``, ``isaaclab_physx.sim.spawners.materials``, and
  ``isaaclab_physx.sim.spawners.spawner_cfg`` respectively.
* Changed deformable body property and material application in mesh and USD spawners
  to use ``isaaclab_physx.sim.schemas`` instead of ``isaaclab.sim.schemas``.
* Changed :func:`~isaaclab.sim.spawners.from_files.spawn_from_usd` to call
  ``define_deformable_body_properties`` when the deformable body API is not yet
  present on the prim, instead of always calling ``modify_deformable_body_properties``.

Removed
^^^^^^^

* Removed :func:`define_deformable_body_properties` and
  :func:`modify_deformable_body_properties` from ``isaaclab.sim.schemas``. Use
  ``isaaclab_physx.sim.schemas`` instead.
* Removed :class:`DeformableBodyPropertiesCfg` from ``isaaclab.sim.schemas``. Use
  :class:`isaaclab_physx.sim.schemas.DeformableBodyPropertiesCfg` instead.
* Removed :class:`DeformableBodyMaterialCfg` and
  :func:`spawn_deformable_body_material` from ``isaaclab.sim.spawners.materials``.
  Use ``isaaclab_physx.sim.spawners.materials`` instead.
* Removed :class:`DeformableObjectSpawnerCfg` from ``isaaclab.sim.spawners``. Use
  ``isaaclab_physx.sim.spawners.spawner_cfg.DeformableObjectSpawnerCfg`` instead.


4.6.1 (2026-04-14)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab.sim.schemas.JointDrivePropertiesCfg.ensure_drives_exist`
  flag to :class:`~isaaclab.sim.schemas.JointDrivePropertiesCfg`. When enabled,
  joints with zero stiffness and damping receive a minimal stiffness so that
  backends like Newton recognise the drive as active.


4.6.0 (2026-04-13)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Unified :class:`~isaaclab.sensors.camera.Camera` and :class:`~isaaclab.sensors.camera.TiledCamera`
  into a single implementation. :class:`Camera` now delegates all rendering to the
  :class:`~isaaclab.renderers.Renderer` abstraction (same approach :class:`TiledCamera` used).
  The public API is unchanged for :class:`Camera` users.
* **Breaking:** :attr:`~isaaclab.sensors.camera.CameraData.info` is now a flat
  ``dict[str, Any]`` keyed by data type (e.g. ``camera.data.info["semantic_segmentation"]``).
  The metadata is shared across all cameras and identical to what the underlying renderer returns.

  - **Camera users (old):** replace ``camera.data.info[cam_idx][data_type]`` with
    ``camera.data.info[data_type]``.
  - **TiledCamera users (old):** access pattern ``camera.data.info[data_type]`` is unchanged.

* **Breaking:** :meth:`~isaaclab.renderers.BaseRenderer.write_output` has been replaced by
  :meth:`~isaaclab.renderers.BaseRenderer.read_output`. The new method receives the full
  :class:`~isaaclab.sensors.camera.CameraData` instance and iterates output types internally.
  Custom renderer implementations must replace ``write_output(render_data, output_name, output_data)``
  with ``read_output(render_data, camera_data)``.

Deprecated
^^^^^^^^^^

* :class:`~isaaclab.sensors.camera.TiledCamera` is deprecated. Use
  :class:`~isaaclab.sensors.camera.Camera` directly — it now supports all renderer backends.
* :class:`~isaaclab.sensors.camera.TiledCameraCfg` is deprecated. Use
  :class:`~isaaclab.sensors.camera.CameraCfg` directly.

Removed
^^^^^^^

* Removed :attr:`~isaaclab.sensors.camera.Camera.render_product_paths`. Render products are
  now managed internally by the renderer backend and are not part of the public API.


4.5.33 (2026-04-13)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.sensors.Pva` (Pose Velocity Acceleration) sensor,
  renamed from the former ``Imu`` to better reflect its full output: pose,
  velocity, and acceleration.
* Added :class:`~isaaclab.sensors.Imu` sensor that models a real inertial
  measurement unit, providing only angular velocity (gyroscope) and linear
  acceleration (accelerometer) in the sensor's body frame.
* Added :func:`~isaaclab.envs.mdp.observations.pva_orientation` and
  :func:`~isaaclab.envs.mdp.observations.pva_projected_gravity` observation
  functions for the PVA sensor.

Changed
^^^^^^^

* Changed ``isaaclab.sensors.Imu`` to refer to a new lightweight IMU sensor
  that only provides angular velocity and linear acceleration. The old
  ``Imu``, ``ImuCfg``, ``ImuData``, ``BaseImu``, and ``BaseImuData`` names
  now refer to this new sensor. For the original full-featured sensor, use
  :class:`~isaaclab.sensors.Pva`, :class:`~isaaclab.sensors.PvaCfg`, etc.

Removed
^^^^^^^

* Removed ``gravity_bias`` configuration parameter from
  :class:`~isaaclab.sensors.PvaCfg`. The PVA sensor now always reports raw
  kinematic acceleration without gravity contribution.
* Removed ``gravity_bias`` and ``visualizer_cfg`` configuration parameters from
  :class:`~isaaclab.sensors.ImuCfg`. The IMU sensor now unconditionally includes
  gravity in its accelerometer readings, matching real hardware behavior. The
  gravity vector is queried from the simulation automatically.
* Removed ``imu_orientation`` and ``imu_projected_gravity`` observation
  functions. Use :func:`~isaaclab.envs.mdp.observations.pva_orientation` and
  :func:`~isaaclab.envs.mdp.observations.pva_projected_gravity` instead.


4.5.32 (2026-04-13)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`~isaaclab.envs.mdp.events.randomize_actuator_gains` producing zero
  stiffness and damping for explicit actuators. The default gains were read from
  ``asset.data.joint_stiffness``, which is zeroed out at the sim level for explicit
  actuator models. The defaults are now patched with the actual actuator PD gains.


4.5.31 (2026-04-13)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.envs.mdp.randomize_rigid_body_inertia` event term for
  randomizing body inertia tensors independently of mass. Supports diagonal-only
  (Ixx, Iyy, Izz) and full 3x3 modes.

Changed
^^^^^^^

* Split :class:`~isaaclab.envs.mdp.randomize_rigid_body_material` into
  backend-specific implementations. PhysX uses bucket-based 3-tuple materials via the
  tensor API; Newton samples friction and restitution continuously per shape via
  view-level attribute bindings.
* Converted ``randomize_rigid_body_com`` from a plain function to a
  :class:`~isaaclab.managers.ManagerTermBase` class with repeatable randomization
  from cached defaults. Newton passes position-only (vec3); PhysX passes full pose
  (pos + quat).
* Converted ``randomize_rigid_body_collider_offsets`` from a plain function to a
  :class:`~isaaclab.managers.ManagerTermBase` class with backend-specific
  implementations. PhysX uses rest/contact offsets directly; Newton maps them to
  ``shape_margin`` and ``shape_gap``.


4.5.30 (2026-04-13)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab.utils.warp.math_ops.transform_to_vec_quat` utility for
  zero-copy splitting of ``wp.transformf`` arrays into ``vec3f`` and ``quatf`` views.


4.5.29 (2026-04-10)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added flag to toggle dataset compression in RecorderManager and dataset file handler.

Changed
^^^^^^^

* Changed RecorderManager to clone value tensors before adding to episode data, removing multiple clones in ``episodes.add()`` and replacing with a single clone.


4.5.28 (2026-04-10)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab.physics.PhysicsManager.wait_for_playing` hook and
  integrated it into :meth:`~isaaclab.sim.SimulationContext.step` so the
  training loop blocks while the Kit GUI timeline is paused.


4.5.27 (2026-04-08)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^


* Added :class:`~isaaclab.sim.views.BaseXformPrimView` abstract base class that defines
  the common interface for backend-specific ``XformPrimView`` implementations.
* Added :class:`~isaaclab.sim.views.XformPrimView` factory to instantiate the correct
  backend-specific ``XformPrimView`` based on the active simulation backend.

Changed
^^^^^^^

* Refactored :class:`~isaaclab.sim.views.XformPrimView` to delegate backend-specific
  logic to :class:`~isaaclab_physx.sim.views.FabricXformPrimView` and
  :class:`~isaaclab_newton.sim.views.NewtonSiteXformPrimView`. The public API is
  unchanged; use :class:`~isaaclab.sim.views.XformPrimView` for backend-aware
  instantiation.

* Added release version to
  :class:`~isaaclab.test.benchmark.recorders.VersionInfoRecorder` output.


4.5.26 (2026-04-08)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed ``SummaryMetrics`` backend to
  dynamically render unknown benchmark phases. Previously only hard-coded phase
  names (``startup``, ``runtime``, ``train``, ``frametime``) were printed in the
  summary report; any other phases were silently dropped. Unknown phases now
  render their ``SingleMeasurement`` and ``StatisticalMeasurement`` entries
  automatically.


4.5.25 (2026-04-01)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added app launcher initialization marker to app launcher for auto hanging detection.


4.5.24 (2026-03-25)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for absolute named imports (``from pkg import a, b``) in
  ``.pyi`` stubs processed by :func:`~isaaclab.utils.module.lazy_export`.
  Previously only relative imports and absolute wildcard fallbacks were
  handled; explicit names from absolute packages are now eagerly resolved
  and re-exported.

Fixed
^^^^^

* Fixed incorrect mass matrix and gravity compensation force indexing for
  floating-base robots in :class:`~isaaclab.envs.mdp.actions.OperationalSpaceControllerAction`.
  The method ``_compute_dynamic_quantities()`` used ``self._joint_ids`` to index into PhysX
  generalized quantities, which does not account for the 6 virtual base DOFs prepended by PhysX
  for floating-base articulations. Replaced with ``self._jacobi_joint_idx`` which correctly
  applies the +6 offset for floating-base robots and is identical to ``self._joint_ids`` for
  fixed-base robots.


4.5.23 (2026-03-16)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed flaky tests in ``test_mock_data_properties`` caused by use-after-free in
  mock asset data properties. Warp view properties (e.g. :attr:`root_com_lin_vel_w`)
  created pointer aliases into locally-scoped temporary arrays; when those temporaries
  were freed by CPython's reference counter before the view was consumed, subsequent
  reads produced garbage. Fixed by caching default arrays in the backing attribute
  (``self._root_link_vel_w``, ``self._root_com_vel_w``, ``self._body_com_vel_w``,
  etc.) so the backing memory remains alive for the lifetime of the mock object.


4.5.22 (2026-03-16)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed multi-GPU distributed training segfault in
  :func:`~isaaclab.sim.spawners.from_files.spawn_from_usd` caused by concurrent
  USD asset downloads and ``Sdf_CrateFile::_MmapStream::Read`` mmap races. When
  ``LOCAL_WORLD_SIZE > 1``, the download and stage composition are now serialized
  with an ``fcntl`` file lock.


4.5.21 (2026-03-13)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :meth:`~isaaclab.sim.SimulationContext.initialize_visualizers` silently
  swallowing failures when visualizers were explicitly requested via the
  ``--visualizer`` CLI flag. Unknown visualizer types and missing packages were
  not caught because they failed during config resolution, before the
  create/initialize loop. A ``RuntimeError`` is now raised for any explicitly
  requested visualizer that cannot be configured or initialized.


4.5.20 (2026-03-13)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Removed verbose ``logger.info`` and ``logger.debug`` calls from
  :class:`~isaaclab.managers.ManagerBase` term initialization and entity resolution,
  :func:`~isaaclab.sim.schemas.activate_contact_sensors` contact report setup, and
  :class:`~isaaclab.sim.views.XformPrimView` Fabric detection. These messages added
  noise to logs without actionable information.


4.5.19 (2026-03-11)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`~isaaclab.sim.views.XFormPrimView` crashing on multi-GPU setups (``cuda:1``
  and higher) when Fabric mode is enabled. USDRT ``SelectPrims`` and Warp fabric arrays only
  support ``cuda:0`` internally — ``SelectPrims`` raises a C++ error when the active CUDA
  context is not GPU 0, regardless of the ``device`` argument. The fix disables Fabric and
  falls back to USD operations when ``self._device`` is not ``cuda:0``. Additionally fixed
  device mismatches in the Fabric methods where Warp arrays were allocated on ``self._device``
  but kernel launches targeted ``_fabric_device`` (``cuda:0``).


4.5.18 (2026-03-11)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added reward convergence checking to benchmark scripts. New ``--check_convergence``
  flag loads thresholds from ``configs.yaml`` automatically. Also accepts
  ``--reward_threshold`` for manual override and ``--convergence_config`` to select
  config section (default: ``full``). Adds ``check_convergence()`` and
  ``log_convergence()`` to benchmark utils.


4.5.17 (2026-03-11)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed simulation hanging on exit by removing the prim-by-prim
  ``clear_stage()`` call from :meth:`~isaaclab.sim.SimulationContext.clear_instance`.
  The subsequent :func:`~isaaclab.sim.utils.close_stage` and app shutdown already
  tear down the entire stage, making the per-prim deletion redundant and slow.
* Fixed ``close_stage()`` ordering so that Kit's USD context is closed before
  the stage cache is cleared, preventing the ``Removal of UsdStage from cache
  failed`` error.


4.5.16 (2026-03-10)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed "[Error] [omni.usd] Stage opening or closing already in progress" on
  shutdown when running with Kit: ``env.close()`` already closes the stage, so
  the redundant explicit :func:`~isaaclab.sim.utils.stage.close_stage` calls
  in the scripts were removed; :meth:`~isaaclab.sim.SimulationContext.clear_instance`
  (invoked by ``env.close()``) already closes the stage, so the duplicate calls
  in the shutdown block triggered the error.


4.5.15 (2026-03-10)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed semantic label warnings (``OgnSdSemanticLabelsMap: invalid input AOV``)
  by restoring standard ``SemanticsLabelsAPI`` usage in :func:`~isaaclab.sim.utils.prims.clone`.


4.5.14 (2026-03-10)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``validate_config`` hook to :func:`~isaaclab.utils.configclass`. Configclass
  subclasses can now override ``validate_config(self)`` to perform domain-specific
  validation that runs automatically as part of :func:`_validate`.

Fixed
^^^^^

* Fixed ``SimulationContext`` singleton leak when environment ``__init__`` fails
  after creating the context. :class:`~isaaclab.envs.DirectRLEnv`,
  :class:`~isaaclab.envs.DirectMARLEnv`, and :class:`~isaaclab.envs.ManagerBasedEnv`
  now call ``clear_instance()`` on the context when initialization raises, preventing
  cascading "Simulation context already exists" errors in test suites and training loops.


4.5.13 (2026-03-10)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^
* Added recursive resolution of nested :class:`~isaaclab.managers.ManagerTermBaseCfg` inside
  :meth:`~isaaclab.managers.ManagerBase._resolve_param_value` so that ``params`` containing
  manager term configs in dicts or lists have their ``func`` references and class-based
  managers resolved automatically.


4.5.12 (2026-03-10)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Unified :class:`~isaaclab.envs.mdp.randomize_physics_scene_gravity` into a single
  class-based term that auto-detects the active physics backend (PhysX or Newton).

Removed
^^^^^^^

* Removed ``randomize_newton_physics_scene_gravity``. Use
  :class:`~isaaclab.envs.mdp.randomize_physics_scene_gravity` instead, which
  handles both PhysX and Newton backends automatically.


4.5.11 (2026-02-28)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``visualizers`` parameter to ``build_simulation_context()``.


4.5.10 (2026-03-09)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Refactored :func:`~isaaclab.utils.module.lazy_export` to infer fallback packages
  and relative wildcard re-exports from the ``.pyi`` stub, making the stub the
  single source of truth. The ``packages`` argument is deprecated.


4.5.9 (2026-03-08)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* :mod:`isaaclab_ov` is now always installed when using ``./isaaclab.sh -i`` (or
  ``--install all``), but with ``--no-deps`` so it is importable (e.g. by
  :mod:`isaaclab_tasks` presets) without pulling in the optional ``ovrtx`` dependency.
  To install the ovrtx dependency for OVRTX rendering, run ``./isaaclab.sh -i ovrtx``.

4.5.8 (2026-03-06)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``debugpy`` to :mod:`isaaclab` package dependencies to support debugging out of the box.

4.5.7 (2026-03-06)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Extended ``test_articulation_iface.py`` with Newton backend mock tests — added
  Newton-specific mock view setup, sim config, and test parametrization alongside
  existing PhysX tests.

* Extended ``test_rigid_object_iface.py`` with Newton backend mock tests — added
  Newton-specific mock view setup and test parametrization.

* Fixed mask type handling in ``test_rigid_object_collection_iface.py`` to use
  consistent mask types across backends.


4.5.6 (2026-03-06)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Reorganized Visualizers and SDP packages
* Added Visualizer unit tests
* Improved PhysX Scene Data Provider perf
* Tweaked default Visualizer Configs


4.5.5 (2026-03-05)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added documentation for :class:`~isaaclab.renderers.BaseRenderer` and the renderer
  extension architecture in ``docs/source/overview/core-concepts/renderers.rst``,
  including the factory pattern.


4.5.4 (2026-03-01)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Enhanced :class:`~isaaclab.utils.timer.Timer` with configurable time format
  (``s``/``ms``/``us``/``ns``), global enable/disable toggle, display output
  control, and ``wp.synchronize()`` before stopping to ensure accurate
  GPU timing.


4.5.3 (2026-03-05)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Passed ``default_env_origins`` to the Newton replication pipeline so environment offsets to adapt new newton
  cloning logic.

4.5.2 (2026-03-04)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.test.benchmark.backends.SummaryMetrics` backend for benchmarks:
  prints a human-readable boxed summary to the console while still writing full JSON output.
  Use ``--benchmark_backend summary`` in benchmark scripts.

Fixed
^^^^^

* Fixed runtime stats in benchmark scripts so FPS metrics (e.g. Collection FPS, Total FPS)
  are labeled with unit "FPS" instead of "ms". Unit is now inferred from the me
  name in ``log_min_max_mean_stats`` (benchmark utils).

* Enabled frametime recorders for the ``omniperf`` backend in benchmark scripts to
  preserve Grafana metrics ingestion.


4.5.1 (2026-03-02)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added interface-conformance test suites that verify data property shapes/dtypes, writer
  methods, setters, and alias consistency across Mock and PhysX backends:

  - ``test/assets/test_articulation_iface.py`` for
    :class:`~isaaclab.assets.BaseArticulation`.
  - ``test/assets/test_rigid_object_iface.py`` for
    :class:`~isaaclab.assets.BaseRigidObject`.
  - ``test/assets/test_rigid_object_collection_iface.py`` for
    :class:`~isaaclab.assets.BaseRigidObjectCollection`.

Fixed
^^^^^

* Fixed structured warp types in ``MockArticulationData``, ``MockRigidObjectData``, and
  ``MockRigidObjectCollectionData``: velocity, acceleration, and limit properties now
  return the correct structured dtypes (``wp.spatial_vectorf``, ``wp.vec2f``, etc.) and
  sliced velocity properties use zero-copy pointer arithmetic instead of torch-based
  slicing, matching the PhysX backend contract.

* Added shape and dtype validation to all ``_index`` / ``_mask`` writer methods in
  ``MockArticulation``, ``MockRigidObject``, and ``MockRigidObjectCollection``, replacing
  bare ``pass`` stubs.

* Fixed ``set_coms_index`` / ``set_coms_mask`` docstrings in
  :class:`~isaaclab.assets.BaseArticulation` to document the correct dtype
  (``wp.transformf``) and frame of reference (body link frame).

* Fixed XR instruction widget for Fabric and switch to current scene view APIs.

* Fixed session lifecycle pre-shutdown by removing invalid unsubscribe() call.


4.5.0 (2026-02-27)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Replaced ``omni.kit.commands`` and async Nucleus calls in asset utilities, prim
  helpers.


4.4.0 (2026-02-26)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Migrated lazy-loading to ``lazy_loader.attach_stub`` with ``.pyi`` stubs as the
  single source of truth for module exports.  Removed the old ``attach_cascading``
  helper, avoided eager callable resolution during deepcopy of
  :class:`~isaaclab.utils.string.ResolvableString`, and updated MDP
  exports/import boundaries so ``test_env_cfg_no_forbidden_imports.py`` passes
  without importing runtime modules.


4.3.2 (2026-02-25)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed inconsistent ``body_mass`` shape in :class:`~isaaclab.assets.BaseRigidObjectData`
  from ``(num_instances, 1, 1)`` to ``(num_instances, 1)`` to align with the articulation
  convention.

* Unified inertia scaling in :func:`~isaaclab.envs.mdp.events.randomize_rigid_body_mass`
  to use a single code path for both articulations and rigid objects.

Changed
^^^^^^^

* Reworked mock interfaces for assets and sensors to align with updated data shapes and
  remove stale convenience aliases.


4.3.1 (2026-02-27)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab.assets.AssetBase.assert_shape_and_dtype` and
  :meth:`~isaaclab.assets.AssetBase.assert_shape_and_dtype_mask` validation methods to
  :class:`~isaaclab.assets.AssetBase` for runtime shape and dtype checking of write method
  inputs. Checks are only active in debug mode (``__debug__``), adding zero overhead in
  optimized builds.

Changed
^^^^^^^

* Fixed tendon setter signatures in :class:`~isaaclab.assets.BaseArticulation`
  (``set_fixed_tendon_*`` and ``set_spatial_tendon_*``) now accept ``float`` values in
  addition to tensors and warp arrays.


4.3.0 (2026-02-26)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added lazy callable-string resolution for config fields through
  :class:`~isaaclab.utils.string.ResolvableString` in :mod:`isaaclab.utils.configclass`.
  Config values such as ``class_type``/``func`` can now remain as strings until first
  use and then resolve/cached automatically.

* Added ``{DIR}`` callable-string shorthand support in :mod:`isaaclab.utils.configclass`
  for config defaults. ``"{DIR}.module:Symbol"`` now expands to the declaring config
  module directory before resolution.

* Updated :func:`~isaaclab.utils.dict.update_class_from_dict` to stop eagerly resolving
  callable strings during updates. Callable-string inputs are now preserved as lazy
  :class:`~isaaclab.utils.string.ResolvableString` values and resolve only on first use.


4.2.3 (2026-02-25)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :func:`~isaaclab.cloner.usd_replicate` and :func:`~isaaclab.cloner.physx_replicate`
  skipping ``Sdf.CopySpec`` when the source and destination paths are identical (self-copy),
  avoiding a redundant and potentially destructive USD spec overwrite.


4.2.2 (2026-02-26)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab.assets.AssetBase.assert_shape_and_dtype` and
  :meth:`~isaaclab.assets.AssetBase.assert_shape_and_dtype_mask` validation methods to
  :class:`~isaaclab.assets.AssetBase` for runtime shape and dtype checking of write method
  inputs. Checks are only active in debug mode (``__debug__``), adding zero overhead in
  optimized builds.

Changed
^^^^^^^

* Fixed tendon setter signatures in :class:`~isaaclab.assets.BaseArticulation`
  (``set_fixed_tendon_*`` and ``set_spatial_tendon_*``) now accept ``float`` values in
  addition to tensors and warp arrays.


4.2.1 (2026-02-25)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Migrated all MDP action terms to use new ``_index`` write/set APIs with keyword-only arguments.

* Migrated all MDP event terms to use new ``_index`` write/set APIs (mass, inertia, COM,
  joint properties, root state resets, fixed tendon parameters).

* Updated ``InteractiveScene.set_state`` to use new ``_index`` APIs for root pose/velocity
  and joint state writes.

* Updated ``SceneEntityCfg`` body resolution to use ``find_sensors``/``num_sensors`` for
  ContactSensor entities.


4.2.0 (2026-02-24)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Refined base asset class abstractions (:class:`~isaaclab.assets.BaseArticulation`,
  :class:`~isaaclab.assets.BaseRigidObject`) to better support multiple backends.
  Removed abstract method requirements that forced unnecessary boilerplate in backend
  implementations, making it easier to add new physics backends.

* Unified docstrings across all base asset classes with precise shape and dtype annotations
  for warp array properties and write methods, ensuring consistent documentation between
  PhysX and Newton backend implementations.


4.1.0 (2026-02-18)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed hard dependency on the Isaac Sim Cloner for scene replication. Replication now uses internal utilities
  :func:`~isaaclab.scene.cloner.usd_replicate` and :func:`~isaaclab.scene.cloner.physx_replicate`, reducing coupling
  to Isaac Sim. Public APIs in :class:`~isaaclab.scene.interactive_scene.InteractiveScene` remain unchanged; code
  directly importing the external Cloner should migrate to these utilities.

Added
^^^^^

* Added optional random prototype selection during environment cloning in
  :class:`~isaaclab.scene.interactive_scene.InteractiveScene` via
  :attr:`~isaaclab.scene.interactive_scene_cfg.InteractiveSceneCfg.random_heterogeneous_cloning`.
  Defaults to ``True``; round-robin (modulo) mapping remains available by setting it to ``False``.

* Added flexible per-object cloning path in
  :class:`~isaaclab.scene.interactive_scene.InteractiveScene`: when environments are heterogeneous
  (different prototypes across envs), replication switches to per-object instead of whole-env cloning.
  This reduces PhysX cloning time in heterogeneous scenes.


4.0.0 (2026-02-22)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated :class:`~isaaclab.sim.converters.MjcfConverter` and
  :class:`~isaaclab.sim.converters.MjcfConverterCfg` for the rewritten MJCF importer in Isaac Sim 5.0.
  The converter now uses the ``MJCFImporter`` / ``MJCFImporterConfig`` API backed by the
  ``mujoco-usd-converter`` library. The old settings ``fix_base``, ``link_density``,
  ``import_inertia_tensor``, ``import_sites``, and ``make_instanceable`` have been removed
  (handled automatically by the new converter). New settings ``merge_mesh``,
  ``collision_from_visuals``, and ``collision_type`` have been added. The ``convert_mjcf.py``
  CLI tool has been updated accordingly. Note that the new importer produces assets with nested
  rigid bodies (``RigidBodyAPI`` applied per link) instead of a flat hierarchy.



3.5.3 (2026-02-22)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Refactored ``SimulationContext.clear_instance`` to delegate stage teardown to
  :func:`~isaaclab.sim.utils.close_stage` instead of manually clearing the stage cache,
  thread-local context, and Kit USD context inline.
* Updated :func:`~isaaclab.sim.utils.close_stage` to also close the Kit USD context stage
  (``omni.usd.get_context().close_stage()``) when Kit is running, making it a complete
  stage teardown function.


3.5.2 (2026-02-23)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* ``NUCLEUS_ASSET_ROOT_DIR`` and derived Nucleus path constants are now parsed from ``apps/isaaclab.python.kit``


3.5.1 (2026-02-21)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed ``omni.usd`` calls with pure USD (``pxr``) equivalents in sim utils and sensors.

Deprecated
^^^^^^^^^^

* ``create_new_stage_in_memory`` — use ``create_new_stage`` instead.
* ``is_stage_loading`` — Kit-only, no production callers.


3.5.0 (2026-02-21)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* The in-memory stage created with ``SimulationCfg(create_stage_in_memory=True)`` is now automatically
  attached to the USD context at :class:`~isaaclab.sim.SimulationContext` creation. This ensures proper
  stage lifecycle events for viewport and physics systems, preventing test isolation issues.


3.4.3 (2026-02-22)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Migrated settings access from ``carb.settings`` to :class:`~isaaclab.app.settings_manager.SettingsManager`.
  Application code and tests now use :func:`~isaaclab.app.settings_manager.get_settings_manager` or
  :meth:`~isaaclab.sim.SimulationContext.get_setting` / :meth:`~isaaclab.sim.SimulationContext.set_setting`
  instead of ``carb.settings.get_settings()``.


3.4.2 (2026-02-20)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Replaced PhysX schema interactions via ``pxr.PhysxSchema`` API helpers with direct prim schema apply/get calls.
* Replaced ``omni.kit.commands.execute("ChangePropertyCommand")`` uses with direct ``CreateAttribute`` + ``Set`` calls.


Removed
^^^^^^^

* Removed :func:`~isaaclab.sim.utils.attach_stage_to_usd_context`. This function is no longer needed
  since the in-memory stage is now automatically attached to the USD context at ``SimulationContext``
  creation. Remove any calls to this function from your code.

Fixed
^^^^^

* Fixed :func:`~isaaclab.sim.utils.add_labels` to use :class:`UsdSemantics.LabelsAPI` directly
  instead of the Replicator API for Isaac Sim 5.0+. This resolves ``'NoneType' object has no
  attribute 'GetEditTarget'`` errors when using stage-in-memory mode.


3.4.0 (2026-02-18)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Integrated TeleopCore as the teleoperation backend via the new :mod:`isaaclab_teleop` extension.
  The :class:`~isaaclab_teleop.IsaacTeleopDevice` provides a unified teleoperation interface that
  replaces the previous XR-specific device and retargeter classes.

Deprecated
^^^^^^^^^^

* Deprecated the existing XR teleoperation solution. :class:`~isaaclab.devices.openxr.OpenXRDevice`,
  :class:`~isaaclab.devices.openxr.OpenXRDeviceCfg`, :class:`~isaaclab.devices.openxr.ManusVive`,
  :class:`~isaaclab.devices.RetargeterBase`, :class:`~isaaclab.devices.RetargeterCfg`, and all
  retargeters under :mod:`isaaclab.devices.openxr.retargeters` are deprecated in favor of
  :class:`~isaaclab_teleop.IsaacTeleopDevice`. Existing imports will continue to work but emit
  :class:`DeprecationWarning` when ``isaaclab_teleop`` is installed.


3.3.0 (2026-02-13)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Migrated all asset and sensor data properties from ``torch.Tensor`` to ``wp.array`` (NVIDIA Warp).
  All ``.data.*`` properties on :class:`~isaaclab.assets.Articulation`,
  :class:`~isaaclab.assets.RigidObject`, :class:`~isaaclab.assets.RigidObjectCollection`, and
  sensor data classes now return ``wp.array``. Use ``wp.to_torch()`` to convert back to
  ``torch.Tensor`` when needed.

* Split all asset write methods into ``_index`` and ``_mask`` variants. The old ``env_ids``
  parameter has been replaced by explicit ``_index`` methods (sparse indexed data) and ``_mask``
  methods (full data with boolean mask). For example,
  ``write_root_link_pose_to_sim(data, env_ids)`` is now
  ``write_root_link_pose_to_sim_index(data, env_ids)`` or
  ``write_root_link_pose_to_sim_mask(data, env_mask)``.

* Refactored :mod:`isaaclab.utils.wrench_composer` to use warp kernels internally.

* Updated all MDP action, observation, reward, termination, command, and event functions
  to wrap ``wp.array`` data accesses with ``wp.to_torch()`` for torch compatibility.

* Updated mock interfaces for all assets and sensors to produce ``wp.array``-backed data.

Added
^^^^^

* Added :class:`~isaaclab.utils.buffers.TimestampedBufferWarp` for warp-native timestamped
  data buffers, replacing ``TimestampedBuffer`` in warp-backed asset and sensor classes.

* Added shared warp math kernels in :mod:`isaaclab.utils.warp.kernels` for quaternion
  operations, coordinate transforms, and velocity computations.

3.2.0 (2026-02-06)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Refactored :class:`~isaaclab.sim.SimulationContext` to use :class:`~isaaclab.physics.PhysicsManager`
  abstraction layer for cleaner separation between simulation orchestration and physics backend.


3.1.0 (2026-02-05)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.test.benchmark.BaseIsaacLabBenchmark` class replacing dependency on
  ``isaacsim.benchmark.services`` for benchmarking workflows. This provides a standalone framework
  for measuring performance of Isaac Lab components.

* Added measurement types in :mod:`isaaclab.test.benchmark.measurements`:

  * :class:`~isaaclab.test.benchmark.SingleMeasurement`: Single floating-point measurement with unit.
  * :class:`~isaaclab.test.benchmark.StatisticalMeasurement`: Mean, std, and sample count.
  * :class:`~isaaclab.test.benchmark.DictMeasurement`: Dictionary-valued measurement.
  * :class:`~isaaclab.test.benchmark.ListMeasurement`: List-valued measurement.
  * :class:`~isaaclab.test.benchmark.BooleanMeasurement`: Boolean measurement.

* Added metadata types in :mod:`isaaclab.test.benchmark.measurements`:

  * :class:`~isaaclab.test.benchmark.StringMetadata`: String metadata.
  * :class:`~isaaclab.test.benchmark.IntMetadata`: Integer metadata.
  * :class:`~isaaclab.test.benchmark.FloatMetadata`: Float metadata.
  * :class:`~isaaclab.test.benchmark.DictMetadata`: Dictionary metadata.

* Added :class:`~isaaclab.test.benchmark.TestPhase` for organizing measurements and metadata
  into logical phases within a benchmark.

* Added :class:`~isaaclab.test.benchmark.BenchmarkMonitor` context manager for async system
  resource monitoring during blocking operations like RL training loops.

* Added pluggable backend architecture in :mod:`isaaclab.test.benchmark.backends`:

  * ``json``: Full JSON output with all phases, measurements, and metadata.
  * ``osmo``: Osmo KPI format for CI/CD integration.
  * ``omniperf``: OmniPerf format for database upload.
  * ``summary``: Human-readable console summary plus JSON output.

* Added system recorders in :mod:`isaaclab.test.benchmark.recorders`:

  * :class:`~isaaclab.test.benchmark.recorders.CPUInfoRecorder`: CPU information capture.
  * :class:`~isaaclab.test.benchmark.recorders.GPUInfoRecorder`: GPU information capture.
  * :class:`~isaaclab.test.benchmark.recorders.MemoryInfoRecorder`: Memory usage tracking.
  * :class:`~isaaclab.test.benchmark.recorders.VersionInfoRecorder`: Software version capture.

* Added CLI arguments for benchmark scripts: ``--benchmark_backend``, ``--output_path``.

* Added shell scripts for running benchmark suites:

  * ``scripts/benchmarks/run_non_rl_benchmarks.sh``: Non-RL environment stepping benchmarks.
  * ``scripts/benchmarks/run_physx_benchmarks.sh``: PhysX micro-benchmarks.
  * ``scripts/benchmarks/run_training_benchmarks.sh``: RL training benchmarks.

* Added fallback in :mod:`isaaclab.test.benchmark.benchmark_core` for Isaac Sim packaging that
  bundles frametime recorders in a single module, so frametime collection works across variants.

Changed
^^^^^^^

* Refactored benchmark scripts to use new :class:`~isaaclab.test.benchmark.BaseIsaacLabBenchmark`
  class instead of ``isaacsim.benchmark.services``.

Fixed
^^^^^

* Fixed runtime stats in ``log_min_max_mean_stats`` (``scripts/benchmarks/utils.py``) so FPS
  metrics are labeled with unit ``FPS`` and time metrics with ``ms`` instead of all being ``ms``.

Removed
^^^^^^^

* Removed hard dependency on ``isaacsim.benchmark.services`` extension for benchmarking.
  The extension is now optional and only used for frametime recorders when available.


3.0.3 (2026-02-05)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Modified all the base classes so that they implement the shorthands and the deprecation cycle to IsaacLab 4.0


3.0.2 (2026-02-04)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Removed exact version pinning for URDF asset importer extension that is incompatible with Isaac Sim 6.0.


3.0.1 (2026-02-04)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :file:`isaaclab.sh` to use libstdc++ CXXABI_1.3.15 from conda for systems that lack that version (e.g., Ubuntu 22.04).


3.0.0 (2026-02-02)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added albedo annotator for faster diffuse albedo rendering. This path will be the most performant when GUI is not required and only albedo and/or depth annotations are requested.

Changed
^^^^^^^

* Updated Isaac Lab to be compatible with Isaac Sim 6.0.0.
* Updated the required Python version to 3.12 for Isaac Lab installation.
* Updated the required PyTorch version to 2.9.0+cu128 and torchvision to 0.24.0 for Isaac Lab installation.
* Updated numpy to 2.3.1 following version in Kit 109.0.
* Updated dex-retargeting to 0.5.0 with numpy 2.0+ dependency.
* Removed explicit URDF importer extension version dependency in :class:`~isaaclab.sim.converters.urdf_converter.UrdfConverter` and related code.


2.1.2 (2026-01-30)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :mod:`isaaclab.test.benchmark` module providing a comprehensive benchmarking framework
  for measuring performance of Isaac Lab components. Includes:

  * :class:`BenchmarkConfig`: Configuration dataclass for benchmark execution parameters
    (iterations, warmup steps, instances, device).
  * :class:`BenchmarkResult`: Dataclass capturing timing statistics (mean, std in microseconds),
    skip status, and dependency information.
  * :class:`MethodBenchmark`: Definition class for methods to benchmark with multi-mode
    input generators.
  * Input generator helpers for creating standardized tensors and Warp masks:
    ``make_tensor_env_ids``, ``make_tensor_joint_ids``, ``make_tensor_body_ids``,
    ``make_warp_env_mask``, ``make_warp_joint_mask``, ``make_warp_body_mask``.
  * :func:`benchmark_method`: Core function for benchmarking with warmup phases,
    GPU synchronization, and graceful error handling.
  * I/O utilities: :func:`get_hardware_info`, :func:`get_git_info`, :func:`print_hardware_info`,
    :func:`print_results`, :func:`export_results_json`, :func:`export_results_csv`.


2.1.1 (2026-02-03)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :mod:`isaaclab.test.mock_interfaces` module providing mock implementations for unit testing
  without requiring Isaac Sim. Includes:

  * Mock assets: :class:`MockArticulation`, :class:`MockRigidObject`, :class:`MockRigidObjectCollection`
    with full state tracking and property management.
  * Mock sensors: :class:`MockContactSensor`, :class:`MockImu`, :class:`MockFrameTransformer`
    with configurable data outputs.
  * Utility classes: :class:`MockArticulationBuilder`, :class:`MockSensorBuilder`,
    :class:`MockWrenchComposer` for flexible mock construction.
  * Factory functions for common robot morphologies (quadruped, humanoid).
  * Patching utilities and decorators for easy test injection.


2.1.0 (2026-02-02)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.sensors.contact_sensor.BaseContactSensor` and
  :class:`~isaaclab.sensors.contact_sensor.BaseContactSensorData` abstract base classes that define
  the interface for contact sensors. These classes provide a backend-agnostic API for contact sensing.
* Added :class:`~isaaclab.sensors.imu.BaseImu` and :class:`~isaaclab.sensors.imu.BaseImuData` abstract
  base classes that define the interface for IMU sensors. These classes provide a backend-agnostic
  API for inertial measurement.
* Added :class:`~isaaclab.sensors.frame_transformer.BaseFrameTransformer` and
  :class:`~isaaclab.sensors.frame_transformer.BaseFrameTransformerData` abstract base classes that
  define the interface for frame transformer sensors. These classes provide a backend-agnostic API
  for coordinate frame transformations.

Changed
^^^^^^^

* Refactored the sensor classes (:class:`~isaaclab.sensors.ContactSensor`,
  :class:`~isaaclab.sensors.Imu`, :class:`~isaaclab.sensors.FrameTransformer`) to follow the
  multi-backend architecture. The classes now act as factory wrappers that instantiate the
  appropriate backend-specific implementation (PhysX by default).
* Refactored the sensor data classes (:class:`~isaaclab.sensors.ContactSensorData`,
  :class:`~isaaclab.sensors.ImuData`, :class:`~isaaclab.sensors.FrameTransformerData`) to use the
  factory pattern for backend-specific instantiation.
* Moved PhysX-specific sensor tests to the ``isaaclab_physx`` package:

  * ``test_contact_sensor.py`` → ``isaaclab_physx/test/sensors/``
  * ``test_imu.py`` → ``isaaclab_physx/test/sensors/``
  * ``test_frame_transformer.py`` → ``isaaclab_physx/test/sensors/``


2.0.0 (2026-01-30)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.assets.BaseArticulation` and :class:`~isaaclab.assets.BaseArticulationData`
  abstract base classes that define the interface for articulation assets. These classes provide
  a backend-agnostic API for articulation operations.
* Added :class:`~isaaclab.assets.BaseRigidObject` and :class:`~isaaclab.assets.BaseRigidObjectData`
  abstract base classes that define the interface for rigid object assets. These classes provide
  a backend-agnostic API for rigid object operations.
* Added :class:`~isaaclab.assets.BaseRigidObjectCollection` and :class:`~isaaclab.assets.BaseRigidObjectCollectionData`
  abstract base classes that define the interface for rigid object collection assets. These classes
  provide a backend-agnostic API for managing collections of rigid objects.
* Added :mod:`~isaaclab.utils.backend_utils` module with utilities for managing simulation backends.

Changed
^^^^^^^

* Refactored the asset classes to follow a multi-backend architecture. The core :mod:`isaaclab.assets`
  module now provides abstract base classes that define the interface, while backend-specific
  implementations are provided in separate packages (e.g., ``isaaclab_physx``).
* The concrete :class:`~isaaclab.assets.Articulation`, :class:`~isaaclab.assets.RigidObject`,
  and :class:`~isaaclab.assets.RigidObjectCollection` classes in the ``isaaclab`` package
  now inherit from their respective base classes, and using the backend-specific implementations provided
  in the ``isaaclab_physx`` package, provide the default PhysX-based implementation.
* Moved :class:`DeformableObject`, :class:`DeformableObjectCfg`, and :class:`DeformableObjectData`
  to the ``isaaclab_physx`` package since deformable bodies are specific to PhysX simulation.
* Moved :class:`SurfaceGripper` and :class:`SurfaceGripperCfg` to the ``isaaclab_physx`` package
  since surface grippers rely on PhysX-specific contact APIs.

Deprecated
^^^^^^^^^^

* Deprecated the ``root_physx_view`` property on :class:`~isaaclab.assets.Articulation`,
  :class:`~isaaclab.assets.RigidObject`, and :class:`~isaaclab.assets.RigidObjectCollection`
  in favor of the backend-agnostic ``root_view`` property.

* Deprecated the ``object_*`` naming convention in :class:`~isaaclab.assets.RigidObjectCollection`
  and :class:`~isaaclab.assets.RigidObjectCollectionData` in favor of ``body_*``:

  **RigidObjectCollection methods:**

  * ``write_object_state_to_sim()`` → use ``write_body_state_to_sim()``
  * ``write_object_link_state_to_sim()`` → use ``write_body_link_state_to_sim()``
  * ``write_object_pose_to_sim()`` → use ``write_body_pose_to_sim()``
  * ``write_object_link_pose_to_sim()`` → use ``write_body_link_pose_to_sim()``
  * ``write_object_com_pose_to_sim()`` → use ``write_body_com_pose_to_sim()``
  * ``write_object_velocity_to_sim()`` → use ``write_body_com_velocity_to_sim()``
  * ``write_object_com_velocity_to_sim()`` → use ``write_body_com_velocity_to_sim()``
  * ``write_object_link_velocity_to_sim()`` → use ``write_body_link_velocity_to_sim()``
  * ``find_objects()`` → use ``find_bodies()``

  **RigidObjectCollectionData properties:**

  * ``default_object_state`` → use ``default_body_state``
  * ``object_names`` → use ``body_names``
  * ``object_pose_w``, ``object_pos_w``, ``object_quat_w`` → use ``body_pose_w``, ``body_pos_w``, ``body_quat_w``
  * ``object_vel_w``, ``object_lin_vel_w``, ``object_ang_vel_w`` → use ``body_vel_w``, ``body_lin_vel_w``, ``body_ang_vel_w``
  * ``object_acc_w``, ``object_lin_acc_w``, ``object_ang_acc_w`` → use ``body_acc_w``, ``body_lin_acc_w``, ``body_ang_acc_w``
  * And all other ``object_*`` properties (see :ref:`migrating-to-isaaclab-3-0` for complete list).

Migration
^^^^^^^^^

* See :ref:`migrating-to-isaaclab-3-0` for detailed migration instructions.


1.0.0 (2026-01-30)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a tool to find hard-coded quaternions in the codebase and help user convert them to the new XYZW ordering.

Changed
^^^^^^^

* Changed the quaternion ordering to match warp, PhysX, and Newton native XYZW quaternion ordering.


0.54.5 (2026-01-30)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab.utils.timer.Timer.get_timer_statistics` to get the statistics of the elapsed time of a timer.

Changed
^^^^^^^

* Changed :class:`~isaaclab.utils.timer.Timer` class to use the online Welford's algorithm to compute the mean and standard deviation of the elapsed time.


0.54.4 (2026-02-04)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`~isaaclab.envs.mdp.actions.JointPositionToLimitsAction` and
  :class:`~isaaclab.envs.mdp.actions.EMAJointPositionToLimitsAction` ignoring
  ``preserve_order=True`` when the number of specified joints matches the total
  number of joints in the asset. The optimization that replaced joint indices with
  ``slice(None)`` now correctly checks for the ``preserve_order`` flag.


0.54.3 (2026-01-28)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Moved :mod:`isaaclab.sensors.tacsl_sensor` to :mod:`isaaclab_contrib.sensors.tacsl_sensor` module,
  since it is not completely ready for release yet.


0.54.2 (2026-01-25)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added test suite for ray caster patterns with comprehensive parameterized tests.

Fixed
^^^^^

* Fixed incorrect horizontal angle calculation in :func:`~isaaclab.sensors.ray_caster.patterns.patterns.lidar_pattern`
  that caused the actual angular resolution to differ from the requested resolution.


0.54.1 (2026-01-28)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Teleop: update carb settings to be compatible with Isaac Sim 6.0/Kit XR 110.0


0.54.0 (2026-01-13)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Fabric backend support to :class:`~isaaclab.sim.views.XformPrimView` for GPU-accelerated
  batch transform operations on all Boundable prims using Warp kernels.
* Added :mod:`~isaaclab.sim.utils.fabric_utils` module with Warp kernels for efficient Fabric matrix operations.

Changed
^^^^^^^

* Changed :class:`~isaaclab.sensors.camera.Camera` to use Fabric backend for faster pose queries.


0.53.2 (2026-01-14)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.assets.utils.wrench_composer.WrenchComposer` to compose forces and torques at the body's center of mass frame.
* Added :meth:`~isaaclab.assets.Articulation.instantaneous_wrench_composer` to add or set instantaneous external wrenches to the articulation.
* Added :meth:`~isaaclab.assets.Articulation.permanent_wrench_composer` to add or set permanent external wrenches to the articulation.
* Added :meth:`~isaaclab.assets.RigidObject.instantaneous_wrench_composer` to add or set instantaneous external wrenches to the rigid object.
* Added :meth:`~isaaclab.assets.RigidObject.permanent_wrench_composer` to add or set permanent external wrenches to the rigid object.
* Added :meth:`~isaaclab.assets.RigidObjectCollection.instantaneous_wrench_composer` to add or set instantaneous external wrenches to the rigid object collection.
* Added :meth:`~isaaclab.assets.RigidObjectCollection.permanent_wrench_composer` to add or set permanent external wrenches to the rigid object collection.
* Added unit tests for the wrench composer.
* Added kernels for the wrench composer in the :mod:`isaaclab.utils.warp.kernels` module.

Changed
^^^^^^^

* Deprecated :meth:`~isaaclab.assets.Articulation.set_external_force_and_torque`  in favor of :meth:`~isaaclab.assets.Articulation.permanent_wrench_composer.set_forces_and_torques`.
* Deprecated :meth:`~isaaclab.assets.RigidObject.set_external_force_and_torque`  in favor of :meth:`~isaaclab.assets.RigidObject.permanent_wrench_composer.set_forces_and_torques`.
* Deprecated :meth:`~isaaclab.assets.RigidObjectCollection.set_external_force_and_torque`  in favor of :meth:`~isaaclab.assets.RigidObjectCollection.permanent_wrench_composer.set_forces_and_torques`.
* Modified the tests of the articulation, rigid object, and rigid object collection to use the new permanent and instantaneous external wrench functions and test them.

0.53.1 (2026-01-08)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added function :func:`~isaaclab.sim.utils.prims.change_prim_property` to change attributes on a USD prim.
  This replaces the previously used USD command ``ChangeProperty`` that depends on Omniverse Kit API.

Changed
^^^^^^^

* Replaced occurrences of ``ChangeProperty`` USD command to :func:`~isaaclab.sim.utils.prims.change_prim_property`.


0.53.0 (2026-01-07)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.sim.views.XformPrimView` class to provide a
  view of the USD Xform operations. Compared to Isaac Sim implementation,
  this class optimizes several operations using USD SDF API.

Changed
^^^^^^^

* Switched the sensor classes to use the :class:`~isaaclab.sim.views.XformPrimView`
  class for the internal view wherever applicable.

Removed
^^^^^^^

* Removed the usage of :class:`isaacsim.core.utils.prims.XformPrim`
  class from the sensor classes.


0.52.2 (2026-01-06)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Improved logic for the URDF importer extension version pinning: the older extension version
  is now pinned only on Isaac Sim 5.1 and later, while older Isaac Sim versions no longer
  attempt to pin to a version that does not exist.


0.52.1 (2026-01-02)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed FrameTransformer body name collision when tracking bodies with the same name but different hierarchical paths
  (e.g., Robot/left_hand vs Robot_1/left_hand). The sensor now uses the full prim path (with env_* patterns normalized)
  as the unique body identifier instead of just the leaf body name. This ensures bodies at different hierarchy levels
  are tracked separately. The change is backwards compatible: user-facing frame names still default to leaf names when
  not explicitly provided, while internal body tracking uses full paths to avoid collisions. Works for both
  environment-scoped paths (e.g., /World/envs/env_0/Robot) and non-environment paths (e.g., /World/Robot).


0.52.0 (2026-01-02)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :mod:`~isaaclab.sim.utils.transforms` module to handle USD Xform operations.
* Added passing of ``stage`` to the :func:`~isaaclab.sim.utils.prims.create_prim` function
  inside spawning functions to allow for the creation of prims in a specific stage.

Changed
^^^^^^^

* Changed :func:`~isaaclab.sim.utils.prims.create_prim` function to use the :mod:`~isaaclab.sim.utils.transforms`
  module for USD Xform operations. It removes the usage of Isaac Sim's XformPrim class.


0.51.2 (2025-12-30)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :attr:`~isaaclab.managers.ObservationManager.get_active_iterable_terms`
  to handle observation data when not concatenated along the last dimension.


0.51.1 (2025-12-29)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab.utils.version.get_isaac_sim_version` to get the version of Isaac Sim.
  This function caches the version of Isaac Sim and returns it immediately if it has already been computed.
  This helps avoid parsing the VERSION file from disk multiple times.

Changed
^^^^^^^

* Changed the function :meth:`~isaaclab.utils.version.compare_versions` to use :mod:`packaging.version.Version` module.
* Changed occurrences of :func:`isaacsim.core.version.get_version` to :func:`~isaaclab.utils.version.get_isaac_sim_version`.

Removed
^^^^^^^

* Removed storing of Isaac Sim version inside the environment base classes defined inside
  :mod:`isaaclab.envs` module.


0.51.0 (2025-12-29)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added tests for the :mod:`isaaclab.sim.utils.prims` module.
* Added tests for the :mod:`isaaclab.sim.utils.stage` module.
* Created :mod:`isaaclab.sim.utils.legacy` sub-module to keep deprecated functions.

Removed
^^^^^^^

* Removed many unused USD prim and stage related operations from the :mod:`isaaclab.sim.utils` module.
* Moved :mod:`isaaclab.sim.utils.nucleus` sub-module to the ``tests/deps/isaacsim`` directory as it
  is only being used for Isaac Sim check scripts.

Changed
^^^^^^^

* Changed the organization of the :mod:`isaaclab.sim.utils` module to make it clearer which functions
  are related to the stage and which are related to the prims.
* Modified imports of :mod:`~isaaclab.sim.utils.stage` and :mod:`~isaaclab.sim.utils.prims` modules
  to only use the :mod:`isaaclab.sim.utils` module.
* Moved ``logger.py`` to the :mod:`isaaclab.utils` module.


0.50.7 (2025-12-29)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Moved ``pretrained_checkpoint.py`` to the :mod:`isaaclab_rl.utils` module.


0.50.6 (2025-12-18)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed issue where :meth:~isaaclab.envs.mdp.observations.body_pose_w` was modifying the original body pose data
  when using slice or int for body_ids in the observation config. A clone of the data is now created to avoid modifying
  the original data.


0.50.5 (2025-12-15)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.sensors.MultiMeshRayCaster` sensor to support tracking of dynamic meshes for ray-casting.
  We keep the previous implementation of :class:`~isaaclab.sensors.RayCaster` for backwards compatibility.
* Added :mod:`isaaclab.utils.mesh` sub-module to perform various Trimesh and USD Mesh related operations.


0.50.4 (2025-12-15)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab.sim.PhysxCfg.enable_external_forces_every_iteration` to enable external forces every position
  iteration. This can help improve the accuracy of velocity updates. Consider enabling this flag if the velocities
  generated by the simulation are noisy.
* Added warning when :attr:`~isaaclab.sim.PhysxCfg.enable_external_forces_every_iteration` is set to False and
  the solver type is TGS.


0.50.3 (2025-12-11)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed missing mesh collision approximation attribute when running :class:`~isaaclab.sim.converters.MeshConverter`.
  The collision approximation attribute is now properly set on the USD prim when converting meshes with mesh collision
  properties.


0.50.2 (2025-11-21)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Prevent randomizing mass to zero in :meth:`~isaaclab.envs.mdp.events.randomize_mass_by_scale` to avoid physics errors.


0.50.1 (2025-11-25)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed advanced indexing issue in resetting prev action
  in :class:`~isaaclab.envs.mdp.actions.JointPositionToLimitsAction` .


0.50.0 (2025-12-8)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Implemented ability to attach an imu sensor to xform primitives in a usd file. This PR is based on work by '@GiulioRomualdi'
  here: #3094 Addressing issue #3088.


0.49.3 (2025-12-03)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`G1TriHandUpperBodyMotionControllerGripperRetargeter` and :class:`G1TriHandUpperBodyMotionControllerGripperRetargeterCfg` for retargeting the gripper state from motion controllers.
* Added unit tests for the retargeters.


0.49.2 (2025-11-17)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab.sensors.contact_sensor.ContactSensorCfg.track_friction_forces` to toggle tracking of friction forces between sensor bodies and filtered bodies.
* Added :attr:`~isaaclab.sensors.contact_sensor.ContactSensorData.friction_forces_w` data field for tracking friction forces.


0.49.1 (2025-11-26)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed import from ``isaacsim.core.utils.prims`` to ``isaaclab.sim.utils.prims`` across repo to reduce IsaacLab dependencies.

0.49.0 (2025-11-10)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Updated the URDF Importer version to 2.4.31 to avoid issues with merging joints on the latest URDF importer in Isaac Sim 5.1


0.48.9 (2025-11-21)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Add navigation state API to IsaacLabManagerBasedRLMimicEnv
* Add optional custom recorder config to MimicEnvCfg


0.48.8 (2025-10-15)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`preserve_order` flag to :class:`~isaaclab.envs.mdp.actions.actions_cfg.JointPositionToLimitsActionCfg`


0.48.7 (2025-11-25)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed import from ``isaaclab.sim.utils`` to ``isaaclab.sim.utils.stage`` in ``isaaclab.devices.openxr.xr_anchor_utils.py``
  to properly propagate the Isaac Sim stage context.


0.48.6 (2025-11-18)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added OpenXR motion controller support for the G1 robot locomanipulation environment
  ``Isaac-PickPlace-Locomanipulation-G1-Abs-v0``. This enables teleoperation using XR motion controllers
  in addition to hand tracking.
* Added :class:`OpenXRDeviceMotionController` for motion controller-based teleoperation with headset anchoring control.
* Added motion controller-specific retargeters:
  * :class:`G1TriHandControllerUpperBodyRetargeterCfg` for upper body and hand control using motion controllers.
  * :class:`G1LowerBodyStandingControllerRetargeterCfg` for lower body control using motion controllers.


0.48.5 (2025-11-14)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed import from ``isaacsim.core.utils.stage`` to ``isaaclab.sim.utils.stage`` to reduce IsaacLab dependencies.


0.48.4 (2025-11-14)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Refactored modules related to the actuator configs in order to remediate a circular import necessary to support future
  actuator drive model improvements.


0.48.3 (2025-11-13)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Moved retargeter and device declaration out of factory and into the devices/retargeters themselves.


0.48.2 (2025-11-13)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed from using :meth:`isaacsim.core.utils.torch.set_seed` to :meth:`~isaaclab.utils.seed.configure_seed`


0.48.1 (2025-11-10)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.devices.haply.HaplyDevice` class for SE(3) teleoperation with dual Haply Inverse3 and Versegrip devices,
  supporting robot manipulation with haptic feedback.
* Added demo script ``scripts/demos/haply_teleoperation.py`` and documentation guide in
  ``docs/source/how-to/haply_teleoperation.rst`` for Haply-based robot teleoperation.


0.48.0 (2025-11-03)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Detected contacts are reported with the threshold of 0.0 (instead of 1.0). This increases the sensitivity of contact
  detection.

Fixed
^^^^^

* Removed passing the boolean flag to :meth:`isaaclab.sim.schemas.activate_contact_sensors` when activating contact
  sensors. This was incorrectly modifying the threshold attribute to 1.0 when contact sensors were activated.


0.47.11 (2025-11-03)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the bug where effort limits were being overridden in :class:`~isaaclab.actuators.ActuatorBase` when the ``effort_limit`` parameter is set to None.
* Corrected the unit tests for three effort limit scenarios with proper assertions


0.47.10 (2025-11-06)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``num_rerenders_on_reset`` parameter to ManagerBasedEnvCfg and DirectRLEnvCfg to configure the number
  of render steps to perform after reset. This enables more control over DLSS rendering behavior after reset.

Changed
^^^^^^^

* Added deprecation warning for ``rerender_on_reset`` parameter in ManagerBasedEnv and DirectRLEnv.


0.47.9 (2025-11-05)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Fixed termination term bookkeeping in :class:`~isaaclab.managers.TerminationManager`:
  per-step termination and last-episode termination bookkeeping are now separated.
  last-episode dones are now updated once per step from all term outputs, avoiding per-term overwrites
  and ensuring Episode_Termination metrics reflect the actual triggering terms.


0.47.8 (2025-11-06)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added parameter :attr:`~isaaclab.terrains.TerrainImporterCfg.use_terrain_origins` to allow generated sub terrains with grid origins.


0.47.7 (2025-10-31)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed Pink IK controller qpsolver from osqp to daqp.
* Changed Null Space matrix computation in Pink IK's Null Space Posture Task to a faster matrix pseudo inverse computation.


0.47.6 (2025-11-01)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed an issue in recurrent policy evaluation in RSL-RL framework where the recurrent state was not reset after an episode termination.


0.47.5 (2025-10-30)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added docstrings notes to clarify the friction coefficient modeling in Isaac Sim 4.5 and 5.0.


0.47.4 (2025-10-30)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Enhanced :meth:`~isaaclab.managers.RecorderManager.export_episodes` method to support customizable sequence of demo IDs:

  - Added argument ``demo_ids`` to :meth:`~isaaclab.managers.RecorderManager.export_episodes` to accept a sequence of integers
    for custom episode identifiers.

* Enhanced :meth:`~isaaclab.utils.datasets.HDF5DatasetFileHandler.write_episode` method to support customizable episode identifiers:

  - Added argument ``demo_id`` to :meth:`~isaaclab.utils.datasets.HDF5DatasetFileHandler.write_episode` to accept a custom integer
    for episode identifier.


0.47.3 (2025-10-22)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the data type conversion in :class:`~isaaclab.sensors.tiled_camera.TiledCamera` to
  support the correct data type when converting from numpy arrays to warp arrays on the CPU.


0.47.2 (2025-10-17)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab.sim.utils.resolve_prim_pose` to resolve the pose of a prim with respect to another prim.
* Added :meth:`~isaaclab.sim.utils.resolve_prim_scale` to resolve the scale of a prim in the world frame.


0.47.1 (2025-10-17)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Suppressed yourdfpy warnings when trying to load meshes from hand urdfs in dex_retargeting. These mesh files are not
  used by dex_retargeting, but the parser is incorrectly configured by dex_retargeting to load them anyway which results
  in warning spam.


0.47.0 (2025-10-14)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Removed pickle utilities for saving and loading configurations as pickle contains security vulnerabilities in its APIs.
  Configurations can continue to be saved and loaded through yaml.


0.46.11 (2025-10-15)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for modifying the :attr:`/rtx/domeLight/upperLowerStrategy` Sim rendering setting.


0.46.10 (2025-10-13)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ARM64 architecture for pink ik and dex-retargetting setup installations.


0.46.9 (2025-10-09)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :meth:`~isaaclab.devices.keyboard.se3_keyboard.Se3Keyboard.__del__` to use the correct method name
  for unsubscribing from keyboard events "unsubscribe_to_keyboard_events" instead of "unsubscribe_from_keyboard_events".


0.46.8 (2025-10-02)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed scaling factor for retargeting of GR1T2 hand.


0.46.7 (2025-09-30)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed finger joint indices with manus extension.


0.46.6 (2025-09-30)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added argument :attr:`traverse_instance_prims` to :meth:`~isaaclab.sim.utils.get_all_matching_child_prims` and
  :meth:`~isaaclab.sim.utils.get_first_matching_child_prim` to control whether to traverse instance prims
  during the traversal. Earlier, instanced prims were skipped since :meth:`Usd.Prim.GetChildren` did not return
  instanced prims, which is now fixed.

Changed
^^^^^^^

* Made parsing of instanced prims in :meth:`~isaaclab.sim.utils.get_all_matching_child_prims` and
  :meth:`~isaaclab.sim.utils.get_first_matching_child_prim` as the default behavior.
* Added parsing of instanced prims in :meth:`~isaaclab.sim.utils.make_uninstanceable` to make all prims uninstanceable.


0.46.5 (2025-10-14)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Exposed parameter :attr:`~isaaclab.sim.spawners.PhysxCfg.solve_articulation_contact_last`
  to configure USD attribute ``physxscene:solveArticulationContactLast``. This parameter may
  help improve solver stability with grippers, which previously required reducing simulation time-steps.
  :class:`~isaaclab.sim.spawners.PhysxCfg`


0.46.4 (2025-10-06)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Fixed :attr:`~isaaclab.sim.simulation_context.SimulationContext.device` to return the device from the configuration.
  Previously, it was returning the device from the simulation manager, which was causing a performance overhead.


0.46.3 (2025-09-17)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Modified setter to support for viscous and dynamic joint friction coefficients in articulation based on IsaacSim 5.0.
* Added randomization of viscous and dynamic joint friction coefficients in event term.


0.46.2 (2025-09-13)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Fixed missing actuator indices in :meth:`~isaaclab.envs.mdp.events.randomize_actuator_gains`


0.46.1 (2025-09-10)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Moved IO descriptors output directory to a subfolder under the task log directory.


0.46.0 (2025-09-06)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added argument :attr:`traverse_instance_prims` to :meth:`~isaaclab.sim.utils.get_all_matching_child_prims` and
  :meth:`~isaaclab.sim.utils.get_first_matching_child_prim` to control whether to traverse instance prims
  during the traversal. Earlier, instanced prims were skipped since :meth:`Usd.Prim.GetChildren` did not return
  instanced prims, which is now fixed.

Changed
^^^^^^^

* Made parsing of instanced prims in :meth:`~isaaclab.sim.utils.get_all_matching_child_prims` and
  :meth:`~isaaclab.sim.utils.get_first_matching_child_prim` as the default behavior.
* Added parsing of instanced prims in :meth:`~isaaclab.sim.utils.make_uninstanceable` to make all prims uninstanceable.


0.45.16 (2025-09-06)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added teleoperation environments for Unitree G1. This includes an environment with lower body fixed and upper body
  controlled by IK, and an environment with the lower body controlled by a policy and the upper body controlled by IK.


0.45.15 (2025-09-05)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added action terms for using RMPFlow in Manager-Based environments.


0.45.14 (2025-09-08)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.ui.xr_widgets.TeleopVisualizationManager` and :class:`~isaaclab.ui.xr_widgets.XRVisualization`
  classes to provide real-time visualization of teleoperation and inverse kinematics status in XR environments.


0.45.13 (2025-09-08)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.devices.openxr.manus_vive.ManusVive` to support teleoperation with Manus gloves and Vive trackers.


0.45.12 (2025-09-05)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.envs.mdp.actions.SurfaceGripperBinaryAction` for supporting surface grippers in Manager-Based workflows.

Changed
^^^^^^^

* Added AssetBase inheritance for :class:`~isaaclab.assets.surface_gripper.SurfaceGripper`.


0.45.11 (2025-09-04)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixes a high memory usage and perf slowdown issue in episode data by removing the use of torch.cat when appending to the episode data
  at each timestep. The use of torch.cat was causing the episode data to be copied at each timestep, which causes high memory usage and
  significant performance slowdown when recording longer episode data.
* Patches the configclass to allow validate dict with key is not a string.

Added
^^^^^

* Added optional episode metadata (ep_meta) to be stored in the HDF5 data attributes.
* Added option to record data pre-physics step.
* Added joint_target data to episode data. Joint target data can be optionally recorded by the user and replayed to improve
  determinism of replay.


0.45.10 (2025-09-02)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed regression in reach task configuration where the gripper command was being returned.
* Added :attr:`~isaaclab.devices.Se3GamepadCfg.gripper_term` to :class:`~isaaclab.devices.Se3GamepadCfg`
  to control whether the gamepad device should return a gripper command.
* Added :attr:`~isaaclab.devices.Se3SpaceMouseCfg.gripper_term` to :class:`~isaaclab.devices.Se3SpaceMouseCfg`
  to control whether the spacemouse device should return a gripper command.
* Added :attr:`~isaaclab.devices.Se3KeyboardCfg.gripper_term` to :class:`~isaaclab.devices.Se3KeyboardCfg`
  to control whether the keyboard device should return a gripper command.


0.45.9 (2025-08-27)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed removing import of pink_ik controller from isaaclab.controllers which is causing pinocchio import error.


0.45.8 (2025-07-25)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Created :attr:`~isaaclab.controllers.pink_ik.PinkIKControllerCfg.target_eef_link_names` to :class:`~isaaclab.controllers.pink_ik.PinkIKControllerCfg`
  to specify the target end-effector link names for the pink inverse kinematics controller.

Changed
^^^^^^^

* Updated pink inverse kinematics controller configuration for the following tasks (Isaac-PickPlace-GR1T2, Isaac-NutPour-GR1T2, Isaac-ExhaustPipe-GR1T2)
  to increase end-effector tracking accuracy and speed. Also added a null-space regularizer that enables turning on of waist degrees-of-freedom.
* Improved the test_pink_ik script to more comprehensive test on controller accuracy. Also, migrated to use pytest. With the current IK controller
  improvements, our unit tests pass position and orientation accuracy test within **(1 mm, 1 degree)**. Previously, the position accuracy tolerances
  were set to **(30 mm, 10 degrees)**.
* Included a new config parameter :attr:`fail_on_ik_error` to :class:`~isaaclab.controllers.pink_ik.PinkIKControllerCfg`
  to control whether the IK controller raise an exception if robot joint limits are exceeded. In the case of an exception, the controller will hold the
  last joint position. This adds to stability of the controller and avoids operator experiencing what is perceived as sudden large delays in robot control.


0.45.7 (2025-08-21)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added periodic logging when checking if a USD path exists on a Nucleus server
  to improve user experience when the checks takes a while.


0.45.6 (2025-08-22)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :meth:`~isaaclab.envs.mdp.events.randomize_rigid_body_com` to broadcasts the environment ids.


0.45.5 (2025-08-21)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :meth:`~isaaclab.assets.Articulation.write_joint_friction_coefficient_to_sim` to set the friction coefficients in the simulation.
* Fixed :meth:`~isaaclab.assets.Articulation.write_joint_dynamic_friction_coefficient_to_sim` to set the friction coefficients in the simulation.* Added :meth:`~isaaclab.envs.ManagerBasedEnvCfg.export_io_descriptors` to toggle the export of the IO descriptors.
* Fixed :meth:`~isaaclab.assets.Articulation.write_joint_viscous_friction_coefficient_to_sim` to set the friction coefficients in the simulation.



0.45.4 (2025-08-21)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added unit tests for :class:`~isaaclab.sensor.sensor_base`


0.45.3 (2025-08-20)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :meth:`isaaclab.envs.mdp.terminations.joint_effort_out_of_limit` so that it correctly reports whether a joint
  effort limit has been violated. Previously, the implementation marked a violation when the applied and computed
  torques were equal; in fact, equality should indicate no violation, and vice versa.


0.45.2 (2025-08-18)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab.managers.ObservationManager.get_IO_descriptors` to export the IO descriptors for the observation manager.
* Added :meth:`~isaaclab.envs.ManagerBasedEnvCfg.io_descriptors_output_dir` to configure the directory to export the IO descriptors to.
* Added :meth:`~isaaclab.envs.ManagerBasedEnvCfg.export_io_descriptors` to toggle the export of the IO descriptors.
* Added the option to export the Observation and Action of the managed environments into a YAML file. This can be used to more easily
  deploy policies trained in Isaac Lab.


0.45.1 (2025-08-16)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added validations for scale-based randomization ranges across mass, actuator, joint, and tendon parameters.

Changed
^^^^^^^

* Refactored randomization functions into classes with initialization-time checks to avoid runtime overhead.


0.45.0 (2025-08-07)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab.sensors.contact_sensor.ContactSensorCfg.track_contact_points` to toggle tracking of contact
  point locations between sensor bodies and filtered bodies.
* Added :attr:`~isaaclab.sensors.contact_sensor.ContactSensorCfg.max_contact_data_per_prim` to configure the maximum
  amount of contacts per sensor body.
* Added :attr:`~isaaclab.sensors.contact_sensor.ContactSensorData.contact_pos_w` data field for tracking contact point
  locations.


0.44.12 (2025-08-12)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed IndexError in :meth:`isaaclab.envs.mdp.events.reset_joints_by_scale`,
  :meth:`isaaclab.envs.mdp.events.reset_joints_by_offsets` by adding dimension to env_ids when indexing.


0.44.11 (2025-08-11)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed rendering preset mode when an experience CLI arg is provided.


0.44.10 (2025-08-06)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the old termination manager in :class:`~isaaclab.managers.TerminationManager` term_done logging that
  logs the instantaneous term done count at reset. This let to inaccurate aggregation of termination count,
  obscuring the what really happening during the training. Instead we log the episodic term done.


0.44.9 (2025-07-30)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``from __future__ import annotations`` to manager_based_rl_mimic_env.py to fix Sphinx
  doc warnings for IsaacLab Mimic docs.


0.44.8 (2025-07-30)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Improved handling of deprecated flag :attr:`~isaaclab.sensors.RayCasterCfg.attach_yaw_only`.
  Previously, the flag was only handled if it was set to True. This led to a bug where the yaw was not accounted for
  when the flag was set to False.
* Fixed the handling of interval-based events inside :class:`~isaaclab.managers.EventManager` to properly handle
  their resets. Previously, only class-based events were properly handled.


0.44.7 (2025-07-30)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a new argument ``is_global`` to :meth:`~isaaclab.assets.Articulation.set_external_force_and_torque`,
  :meth:`~isaaclab.assets.RigidObject.set_external_force_and_torque`, and
  :meth:`~isaaclab.assets.RigidObjectCollection.set_external_force_and_torque` allowing to set external wrenches
  in the global frame directly from the method call rather than having to set the frame in the configuration.

Removed
^^^^^^^^

* Removed :attr:`xxx_external_wrench_frame` flag from asset configuration classes in favor of direct argument
  passed to the :meth:`set_external_force_and_torque` function.


0.44.6 (2025-07-28)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Tweak default behavior for rendering preset modes.


0.44.5 (2025-07-28)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :meth:`isaaclab.scene.reset_to` to properly accept None as valid argument.
* Added tests to verify that argument types.


0.44.4 (2025-07-22)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added safe callbacks for stage in memory attaching.
* Remove on prim deletion callback workaround


0.44.3 (2025-07-21)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed rendering preset mode regression.


0.44.2 (2025-07-22)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated teleop scripts to print to console vs omni log.


0.44.1 (2025-07-17)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated test_pink_ik.py test case to pytest format.


0.44.0 (2025-07-21)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the way clipping is handled for :class:`~isaaclab.actuator.DCMotor` for torque-speed points in when in
  negative power regions.

Added
^^^^^

* Added unit tests for :class:`~isaaclab.actuator.ImplicitActuator`, :class:`~isaaclab.actuator.IdealPDActuator`,
  and :class:`~isaaclab.actuator.DCMotor` independent of :class:`~isaaclab.assets.Articulation`


0.43.0 (2025-07-21)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updates torch version to 2.7.0 and torchvision to 0.22.0.
  Some dependencies now require torch>=2.6, and given the vulnerabilities in Torch 2.5.1,
  we are updating the torch version to 2.7.0 to also include Blackwell support. Since Isaac Sim 4.5 has not updated the
  torch version, we are now overwriting the torch installation step in isaaclab.sh when running ``./isaaclab.sh -i``.


0.42.26 (2025-06-29)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added MangerBasedRLEnv support for composite gym observation spaces.
* A test for the composite gym observation spaces in ManagerBasedRLEnv is added to ensure that the observation spaces
  are correctly configured base on the clip.


0.42.25 (2025-07-11)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab.sensors.ContactSensorData.force_matrix_w_history` that tracks the history of the filtered
  contact forces in the world frame.


0.42.24 (2025-06-25)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added new curriculum mdp :func:`~isaaclab.envs.mdp.curriculums.modify_env_param` and
  :func:`~isaaclab.envs.mdp.curriculums.modify_env_param` that enables flexible changes to any configurations in the
  env instance


0.42.23 (2025-07-11)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :meth:`isaaclab.envs.mdp.events.reset_joints_by_scale`, :meth:`isaaclab.envs.mdp.events.reset_joints_by_offsets`
  restricting the resetting joint indices be that user defined joint indices.


0.42.22 (2025-07-11)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed missing attribute in :class:`~isaaclab.sensors.ray_caster.RayCasterCamera` class and its reset method when no
  env_ids are passed.


0.42.21 (2025-07-09)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added input param ``update_history`` to :meth:`~isaaclab.managers.ObservationManager.compute`
  to control whether the history buffer should be updated.
* Added unit test for :class:`~isaaclab.envs.ManagerBasedEnv`.

Fixed
^^^^^

* Fixed :class:`~isaaclab.envs.ManagerBasedEnv` and :class:`~isaaclab.envs.ManagerBasedRLEnv` to not update the history
  buffer on recording.


0.42.20 (2025-07-10)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added unit tests for multiple math functions:
  :func:`~isaaclab.utils.math.scale_transform`.
  :func:`~isaaclab.utils.math.unscale_transform`.
  :func:`~isaaclab.utils.math.saturate`.
  :func:`~isaaclab.utils.math.normalize`.
  :func:`~isaaclab.utils.math.copysign`.
  :func:`~isaaclab.utils.math.convert_quat`.
  :func:`~isaaclab.utils.math.quat_conjugate`.
  :func:`~isaaclab.utils.math.quat_from_euler_xyz`.
  :func:`~isaaclab.utils.math.quat_from_matrix`.
  :func:`~isaaclab.utils.math.euler_xyz_from_quat`.
  :func:`~isaaclab.utils.math.matrix_from_euler`.
  :func:`~isaaclab.utils.math.quat_from_angle_axis`.
  :func:`~isaaclab.utils.math.axis_angle_from_quat`.
  :func:`~isaaclab.utils.math.skew_symmetric_matrix`.
  :func:`~isaaclab.utils.math.combine_transform`.
  :func:`~isaaclab.utils.math.subtract_transform`.
  :func:`~isaaclab.utils.math.compute_pose_error`.

Changed
^^^^^^^

* Changed the implementation of :func:`~isaaclab.utils.math.copysign` to better reflect the documented functionality.


0.42.19 (2025-07-09)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added clone_in_fabric config flag to :class:`~isaaclab.scene.interactive_scene_cfg.InteractiveSceneCfg`
* Enable clone_in_fabric for envs which work with limited benchmark_non_rl.py script


0.42.18 (2025-07-07)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed texture and color randomization to use new replicator functional APIs.


0.42.17 (2025-07-08)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed hanging quat_rotate calls to point to quat_apply in :class:`~isaaclab.assets.articulation.ArticulationData` and
  :class:`~isaaclab.assets.articulation.RigidObjectCollectionData`


0.42.16 (2025-07-08)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ability to set platform height independent of object height for trimesh terrains.


0.42.15 (2025-07-01)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`abs_height_noise` and :attr:`rel_height_noise` to give minimum and maximum absolute and relative noise to
  :class:`isaaclab.terrrains.trimesh.MeshRepeatedObjectsTerrainCfg`
* Added deprecation warnings to the existing :attr:`max_height_noise` but still functions.


0.42.14 (2025-07-03)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed unittest tests that are floating inside pytests for articulation and rendering


0.42.13 (2025-07-07)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated gymnasium to v1.2.0. This update includes fixes for a memory leak that appears when recording
  videos with the ``--video`` flag.


0.42.12 (2025-06-27)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added unit test for :func:`~isaaclab.utils.math.quat_inv`.

Fixed
^^^^^

* Fixed the implementation mistake in :func:`~isaaclab.utils.math.quat_inv`.


0.42.11 (2025-06-25)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :func:`~isaaclab.utils.dict.update_class_from_dict` preventing setting flat Iterables with different lengths.


0.42.10 (2025-06-25)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``sample_bias_per_component`` flag to :class:`~isaaclab.utils.noise.noise_model.NoiseModelWithAdditiveBias`
  to enable independent per-component bias sampling, which is now the default behavior. If set to False, the previous
  behavior of sharing the same bias value across all components is retained.


0.42.9 (2025-06-18)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed data inconsistency between read_body, read_link, read_com when write_body, write_com, write_joint performed, in
  :class:`~isaaclab.assets.Articulation`, :class:`~isaaclab.assets.RigidObject`, and
  :class:`~isaaclab.assets.RigidObjectCollection`
* added pytest that check against these data consistencies


0.42.8 (2025-06-24)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* :class:`~isaaclab.utils.noise.NoiseModel` support for manager-based workflows.

Changed
^^^^^^^

* Renamed :func:`~isaaclab.utils.noise.NoiseModel.apply` method to :func:`~isaaclab.utils.noise.NoiseModel.__call__`.


0.42.7 (2025-06-12)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed potential issues in :func:`~isaaclab.envs.mdp.events.randomize_visual_texture_material` related to handling
  visual prims during texture randomization.


0.42.6 (2025-06-11)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Remove deprecated usage of quat_rotate from articulation data class and replace with quat_apply.


0.42.5 (2025-05-22)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed collision filtering logic for CPU simulation. The automatic collision filtering feature
  currently has limitations for CPU simulation. Collision filtering needs to be manually enabled when using
  CPU simulation.


0.42.4 (2025-06-03)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Removes the hardcoding to :class:`~isaaclab.terrains.terrain_generator.TerrainGenerator` in
  :class:`~isaaclab.terrains.terrain_generator.TerrainImporter` and instead the ``class_type`` is used which is
  passed in the ``TerrainGeneratorCfg``.


0.42.3 (2025-03-20)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Made separate data buffers for poses and velocities for the :class:`~isaaclab.assets.Articulation`,
  :class:`~isaaclab.assets.RigidObject`, and :class:`~isaaclab.assets.RigidObjectCollection` classes.
  Previously, the two data buffers were stored together in a single buffer requiring an additional
  concatenation operation when accessing the data.
* Cleaned up ordering of members inside the data classes for the assets to make them easier
  to comprehend. This reduced the code duplication within the class and made the class
  more readable.


0.42.2 (2025-05-31)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Updated gymnasium to >= 1.0
* Added support for specifying module:task_name as task name to avoid module import for ``gym.make``


0.42.1 (2025-06-02)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added time observation functions to ~isaaclab.envs.mdp.observations module,
  :func:`~isaaclab.envs.mdp.observations.current_time_s` and :func:`~isaaclab.envs.mdp.observations.remaining_time_s`.

Changed
^^^^^^^

* Moved initialization of ``episode_length_buf`` outside of :meth:`load_managers()` of
  :class:`~isaaclab.envs.ManagerBasedRLEnv` to make it available for mdp functions.


0.42.0 (2025-06-02)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for stage in memory and cloning in fabric. This will help improve performance for scene setup and lower
  overall startup time.


0.41.0 (2025-05-19)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added simulation schemas for spatial tendons. These can be configured for assets imported
  from file formats.
* Added support for spatial tendons.


0.40.14 (2025-05-29)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added deprecation warning for :meth:`~isaaclab.utils.math.quat_rotate` and
  :meth:`~isaaclab.utils.math.quat_rotate_inverse`

Changed
^^^^^^^

* Changed all calls to :meth:`~isaaclab.utils.math.quat_rotate` and :meth:`~isaaclab.utils.math.quat_rotate_inverse` to
  :meth:`~isaaclab.utils.math.quat_apply` and :meth:`~isaaclab.utils.math.quat_apply_inverse` for speed.


0.40.13 (2025-05-19)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Raising exceptions in step, render and reset if they occurred inside the initialization callbacks
  of assets and sensors.used from the experience files and the double definition is removed.


0.40.12 (2025-01-30)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added method :meth:`omni.isaac.lab.assets.AssetBase.set_visibility` to set the visibility of the asset
  in the simulation.


0.40.11 (2025-05-16)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for concatenation of observations along different dimensions in
  :class:`~isaaclab.managers.observation_manager.ObservationManager`.

Changed
^^^^^^^

* Updated the :class:`~isaaclab.managers.command_manager.CommandManager` to update the command counter after the
  resampling call.


0.40.10 (2025-05-16)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed penetration issue for negative border height in :class:`~isaaclab.terrains.terrain_generator.TerrainGeneratorCfg`.


0.40.9 (2025-05-20)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the implementation of :meth:`~isaaclab.utils.math.quat_box_minus`

Added
^^^^^

* Added :meth:`~isaaclab.utils.math.quat_box_plus`
* Added :meth:`~isaaclab.utils.math.rigid_body_twist_transform`


0.40.8 (2025-05-15)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :meth:`omni.isaac.lab.sensors.camera.camera.Camera.set_intrinsic_matrices` preventing setting of unused USD
  camera parameters.
* Fixed :meth:`omni.isaac.lab.sensors.camera.camera.Camera._update_intrinsic_matrices` preventing unused USD camera
  parameters from being used to calculate :attr:`omni.isaac.lab.sensors.camera.CameraData.intrinsic_matrices`
* Fixed :meth:`omni.isaac.lab.spawners.sensors.sensors_cfg.PinholeCameraCfg.from_intrinsic_matrix` preventing setting of
  unused USD camera parameters.


0.40.7 (2025-05-14)
~~~~~~~~~~~~~~~~~~~

* Added a new attribute :attr:`articulation_root_prim_path` to the :class:`~isaaclab.assets.ArticulationCfg` class
  to allow explicitly specifying the prim path of the articulation root.


0.40.6 (2025-05-14)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Enabled external cameras in XR.


0.40.5 (2025-05-23)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added feature for animation recording through baking physics operations into OVD files.


0.40.4 (2025-05-17)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed livestreaming options to use ``LIVESTREAM=1`` for WebRTC over public networks and ``LIVESTREAM=2`` for WebRTC over private networks.


0.40.3 (2025-05-20)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Made modifications to :func:`isaaclab.envs.mdp.image` to handle image normalization for normal maps.


0.40.2 (2025-05-14)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Refactored remove_camera_configs to be a function that can be used in the record_demos and teleop scripts.


0.40.1 (2025-05-14)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed spacemouse device add callback function to work with record_demos/teleop_se3_agent scripts.


0.40.0 (2025-05-03)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added check in RecorderManager to ensure that the success indicator is only set if the termination manager is present.
* Added semantic tags in :func:`isaaclab.sim.spawners.from_files.spawn_ground_plane`.
  This allows for :attr:`semantic_segmentation_mapping` to be used when using the ground plane spawner.


0.39.0 (2025-04-01)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the :meth:`~isaaclab.env.mdp.observations.joint_effort`


0.38.0 (2025-04-01)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab.envs.mdp.observations.body_pose_w`
* Added :meth:`~isaaclab.envs.mdp.observations.body_projected_gravity_b`


0.37.5 (2025-05-12)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a new teleop configuration class :class:`~isaaclab.devices.DevicesCfg` to support multiple teleoperation
  devices declared in the environment configuration file.
* Implemented a factory function to create teleoperation devices based on the device configuration.


0.37.4 (2025-05-12)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Remove isaacsim.xr.openxr from openxr experience file.
* Use Performance AR profile for XR rendering.


0.37.3 (2025-05-08)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Updated PINK task space action to record processed actions.
* Added new recorder term for recording post step processed actions.


0.37.2 (2025-05-06)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Migrated OpenXR device to use the new OpenXR handtracking API from omni.kit.xr.core.


0.37.1 (2025-05-05)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Removed xr rendering mode.


0.37.0 (2025-04-24)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated pytorch to latest 2.7.0 with cuda 12.8 for Blackwell support.
  Torch is now installed as part of the isaaclab.sh/bat scripts to ensure the correct version is installed.
* Removed :attr:`~isaaclab.sim.spawners.PhysicsMaterialCfg.improve_patch_friction` as it has been deprecated and removed from the simulation.
  The simulation will always behave as if this attribute is set to true.


0.36.23 (2025-04-24)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``return_latest_camera_pose`` option in :class:`~isaaclab.sensors.TiledCameraCfg` from not being used to the
  argument ``update_latest_camera_pose`` in :class:`~isaaclab.sensors.CameraCfg` with application in both
  :class:`~isaaclab.sensors.Camera` and :class:`~isaaclab.sensors.TiledCamera`.


0.36.22 (2025-04-23)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^^^

* Adds correct type check for ManagerTermBase class in event_manager.py.


0.36.21 (2025-04-15)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Removed direct call of qpsovlers library from pink_ik controller and changed solver from quadprog to osqp.


0.36.20 (2025-04-09)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added call to set cuda device after each ``app.update()`` call in :class:`~isaaclab.sim.SimulationContext`.
  This is now required for multi-GPU workflows because some underlying logic in ``app.update()`` is modifying
  the cuda device, which results in NCCL errors on distributed setups.


0.36.19 (2025-04-01)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added check in RecorderManager to ensure that the success indicator is only set if the termination manager is present.


0.36.18 (2025-03-26)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a dynamic text instruction widget that provides real-time feedback
  on the number of successful recordings during demonstration sessions.


0.36.17 (2025-03-26)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added override in AppLauncher to apply patch for ``pxr.Gf.Matrix4d`` to work with Pinocchio 2.7.0.


0.36.16 (2025-03-25)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Modified rendering mode default behavior when the launcher arg :attr:`enable_cameras` is not set.


0.36.15 (2025-03-25)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added near plane distance configuration for XR device.


0.36.14 (2025-03-24)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed default render settings in :class:`~isaaclab.sim.SimulationCfg` to None, which means that
  the default settings will be used from the experience files and the double definition is removed.


0.36.13 (2025-03-24)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added headpose support to OpenXRDevice.


0.36.12 (2025-03-19)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added parameter to show warning if Pink IK solver fails to find a solution.


0.36.11 (2025-03-19)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed default behavior of :class:`~isaaclab.actuators.ImplicitActuator` if no :attr:`effort_limits_sim` or
  :attr:`effort_limit` is set.


0.36.10 (2025-03-17)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* App launcher to update the cli arguments if conditional defaults are used.


0.36.9 (2025-03-18)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^^^

* Xr rendering mode, which is default when xr is used.


0.36.8 (2025-03-17)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Removed ``scalar_first`` from scipy function usage to support older versions of scipy.


0.36.7 (2025-03-14)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Changed the import structure to only import ``pinocchio`` when ``pink-ik`` or ``dex-retargeting`` is being used.
  This also solves for the problem that ``pink-ik`` and ``dex-retargeting`` are not supported in windows.
* Removed ``isaacsim.robot_motion.lula`` and ``isaacsim.robot_motion.motion_generation`` from the default loaded Isaac Sim extensions.
* Moved pink ik action config to a separate file.


0.36.6 (2025-03-13)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Worked around an issue where the render mode is set to ``"RayTracedLighting"`` instead of ``"RaytracedLighting"`` by
  some dependencies.


0.36.5 (2025-03-11)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^^^

* Added 3 rendering mode presets: performance, balanced, and quality.
* Preset settings are stored in ``apps/rendering_modes``.
* Presets can be set with cli arg ``--rendering_mode`` or with :class:`RenderCfg`.
* Preset rendering settings can be overwritten with :class:`RenderCfg`.
* :class:`RenderCfg` supports all native RTX carb settings.

Changed
^^^^^^^
* :class:`RenderCfg` default settings are unset.


0.36.4 (2025-03-11)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated the OpenXR kit file ``isaaclab.python.xr.openxr.kit`` to inherit from ``isaaclab.python.kit`` instead of
  ``isaaclab.python.rendering.kit`` which is not appropriate.


0.36.3 (2025-03-10)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added the PinkIKController controller class that interfaces Isaac Lab with the Pink differential inverse kinematics solver
  to allow control of multiple links in a robot using a single solver.


0.36.2 (2025-03-07)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Allowed users to exit on 1 Ctrl+C instead of consecutive 2 key strokes.
* Allowed physics reset during simulation through :meth:`reset` in :class:`~isaaclab.sim.SimulationContext`.


0.36.1 (2025-03-10)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`semantic_segmentation_mapping` for camera configs to allow specifying colors for semantics.


0.36.0 (2025-03-07)
~~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed the storage of tri-meshes and warp meshes inside the :class:`~isaaclab.terrains.TerrainImporter` class.
  Initially these meshes were added for ray-casting purposes. However, since the ray-caster reads the terrains
  directly from the USD files, these meshes are no longer needed.
* Deprecated the :attr:`warp_meshes` and :attr:`meshes` attributes from the
  :class:`~isaaclab.terrains.TerrainImporter` class. These attributes now return an empty dictionary
  with a deprecation warning.

Changed
^^^^^^^

* Changed the prim path of the "plane" terrain inside the :class:`~isaaclab.terrains.TerrainImporter` class.
  Earlier, the terrain was imported directly as the importer's prim path. Now, the terrain is imported as
  ``{importer_prim_path}/{name}``, where ``name`` is the name of the terrain.


0.35.0 (2025-03-07)
~~~~~~~~~~~~~~~~~~~

* Improved documentation of various attributes in the :class:`~isaaclab.assets.ArticulationData` class to make
  it clearer which values represent the simulation and internal class values. In the new convention,
  the ``default_xxx`` attributes are whatever the user configured from their configuration of the articulation
  class, while the ``xxx`` attributes are the values from the simulation.
* Updated the soft joint position limits inside the :meth:`~isaaclab.assets.Articulation.write_joint_pos_limits_to_sim`
  method to use the new limits passed to the function.
* Added setting of :attr:`~isaaclab.assets.ArticulationData.default_joint_armature` and
  :attr:`~isaaclab.assets.ArticulationData.default_joint_friction` attributes in the
  :class:`~isaaclab.assets.Articulation` class based on user configuration.

Changed
^^^^^^^

* Removed unnecessary buffer creation operations inside the :class:`~isaaclab.assets.Articulation` class.
  Earlier, the class initialized a variety of buffer data with zeros and in the next function assigned
  them the value from PhysX. This made the code bulkier and more complex for no reason.
* Renamed parameters for a consistent nomenclature. These changes are backwards compatible with previous releases
  with a deprecation warning for the old names.

  * ``joint_velocity_limits`` → ``joint_vel_limits`` (to match attribute ``joint_vel`` and ``joint_vel_limits``)
  * ``joint_limits`` → ``joint_pos_limits`` (to match attribute ``joint_pos`` and ``soft_joint_pos_limits``)
  * ``default_joint_limits`` → ``default_joint_pos_limits``
  * ``write_joint_limits_to_sim`` → ``write_joint_position_limit_to_sim``
  * ``joint_friction`` → ``joint_friction_coeff``
  * ``default_joint_friction`` → ``default_joint_friction_coeff``
  * ``write_joint_friction_to_sim`` → ``write_joint_friction_coefficient_to_sim``
  * ``fixed_tendon_limit`` → ``fixed_tendon_pos_limits``
  * ``default_fixed_tendon_limit`` → ``default_fixed_tendon_pos_limits``
  * ``set_fixed_tendon_limit`` → ``set_fixed_tendon_position_limit``


0.34.13 (2025-03-06)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a new event mode called "prestartup", which gets called right after the scene design is complete
  and before the simulation is played.
* Added a callback to resolve the scene entity configurations separately once the simulation plays,
  since the scene entities cannot be resolved before the simulation starts playing
  (as we currently rely on PhysX to provide us with the joint/body ordering)


0.34.12 (2025-03-06)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Updated the mimic API :meth:`target_eef_pose_to_action` in :class:`isaaclab.envs.ManagerBasedRLMimicEnv` to take a dictionary of
  eef noise values instead of a single noise value.
* Added support for optional subtask constraints based on DexMimicGen to the mimic configuration class :class:`isaaclab.envs.MimicEnvCfg`.
* Enabled data compression in HDF5 dataset file handler :class:`isaaclab.utils.datasets.hdf5_dataset_file_handler.HDF5DatasetFileHandler`.


0.34.11 (2025-03-04)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed issue in :class:`~isaaclab.sensors.TiledCamera` and :class:`~isaaclab.sensors.Camera` where segmentation outputs only display the first tile
  when scene instancing is enabled. A workaround is added for now to disable instancing when segmentation
  outputs are requested.


0.34.10 (2025-03-04)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the issue of misalignment in the motion vectors from the :class:`TiledCamera`
  with other modalities such as RGBA and depth.


0.34.9 (2025-03-04)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added methods inside the :class:`omni.isaac.lab.assets.Articulation` class to set the joint
  position and velocity for the articulation. Previously, the joint position and velocity could
  only be set using the :meth:`omni.isaac.lab.assets.Articulation.write_joint_state_to_sim` method,
  which didn't allow setting the joint position and velocity separately.


0.34.8 (2025-03-02)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the propagation of the :attr:`activate_contact_sensors` attribute to the
  :class:`~isaaclab.sim.spawners.wrappers.wrappers_cfg.MultiAssetSpawnerCfg` class. Previously, this value
  was always set to False, which led to incorrect contact sensor settings for the spawned assets.


0.34.7 (2025-03-02)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Enabled the physics flag for disabling contact processing in the :class:`~isaaclab.sim.SimulationContact`
  class. This means that by default, no contact reporting is done by the physics engine, which should provide
  a performance boost in simulations with no contact processing requirements.
* Disabled the physics flag for disabling contact processing in the :class:`~isaaclab.sensors.ContactSensor`
  class when the sensor is created to allow contact reporting for the sensor.

Removed
^^^^^^^

* Removed the attribute ``disable_contact_processing`` from :class:`~isaaclab.sim.SimulationContact`.


0.34.6 (2025-03-01)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a new attribute :attr:`is_implicit_model` to the :class:`isaaclab.actuators.ActuatorBase` class to
  indicate if the actuator model is implicit or explicit. This helps checking that the correct model type
  is being used when initializing the actuator models.

Fixed
^^^^^

* Added copy of configurations to :class:`~isaaclab.assets.AssetBase` and :class:`~isaaclab.sensors.SensorBase`
  to prevent modifications of the configurations from leaking outside of the classes.
* Fixed the case where setting velocity/effort limits for the simulation in the
  :class:`~isaaclab.actuators.ActuatorBaseCfg` class was not being used to update the actuator-specific
  velocity/effort limits.

Changed
^^^^^^^

* Moved warnings and checks for implicit actuator models to the :class:`~isaaclab.actuators.ImplicitActuator` class.
* Reverted to IsaacLab v1.3 behavior where :attr:`isaaclab.actuators.ImplicitActuatorCfg.velocity_limit`
  attribute was not used for setting the velocity limits in the simulation. This makes it possible to deploy
  policies from previous release without any changes. If users want to set the velocity limits for the simulation,
  they should use the :attr:`isaaclab.actuators.ImplicitActuatorCfg.velocity_limit_sim` attribute instead.


0.34.5 (2025-02-28)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added IP address support for WebRTC livestream to allow specifying IP address to stream across networks.
  This feature requires an updated livestream extension, which is current only available in the pre-built Isaac Lab 2.0.1 docker image.
  Support for other Isaac Sim builds will become available in Isaac Sim 5.0.


0.34.4 (2025-02-27)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Refactored retargeting code from Se3Handtracking class into separate modules for better modularity
* Added scaffolding for developing additional retargeters (e.g. dex)


0.34.3 (2025-02-26)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Enablec specifying the placement of the simulation when viewed in an XR device. This is achieved by
  adding an ``XrCfg`` environment configuration with ``anchor_pos`` and ``anchor_rot`` parameters.


0.34.2 (2025-02-21)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed setting of root velocities inside the event term :meth:`reset_root_state_from_terrain`. Earlier, the indexing
  based on the environment IDs was missing.


0.34.1 (2025-02-17)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Ensured that the loaded torch JIT models inside actuator networks are correctly set to eval mode
  to prevent any unexpected behavior during inference.


0.34.0 (2025-02-14)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added attributes :attr:`velocity_limits_sim` and :attr:`effort_limits_sim` to the
  :class:`isaaclab.actuators.ActuatorBaseCfg` class to separate solver limits from actuator limits.


0.33.17 (2025-02-13)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Imu sensor based observations at first step by updating scene during initialization for
  :class:`~isaaclab.envs.ManagerBasedEnv`, :class:`~isaaclab.envs.DirectRLEnv`, and :class:`~isaaclab.envs.DirectMARLEnv`


0.33.16 (2025-02-09)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Removes old deprecation warning from :attr:`isaaclab.assets.RigidObectData.body_state_w`


0.33.15 (2025-02-09)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed not updating the ``drift`` when calling :func:`~isaaclab.sensors.RayCaster.reset`


0.33.14 (2025-02-01)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed not updating the timestamp of ``body_link_state_w`` and ``body_com_state_w`` when ``write_root_pose_to_sim`` and ``write_joint_state_to_sim`` in the ``Articulation`` class are called.


0.33.13 (2025-01-30)
~~~~~~~~~~~~~~~~~~~~

* Fixed resampling of interval time left for the next event in the :class:`~isaaclab.managers.EventManager`
  class. Earlier, the time left for interval-based events was not being resampled on episodic resets. This led
  to the event being triggered at the wrong time after the reset.


0.33.12 (2025-01-28)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed missing import in ``line_plot.py``


0.33.11 (2025-01-25)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`isaaclab.scene.InteractiveSceneCfg.filter_collisions` to allow specifying whether collision masking across environments is desired.

Changed
^^^^^^^

* Automatic collision filtering now happens as part of the replicate_physics call. When replicate_physics is not enabled, we call the previous
  ``filter_collisions`` API to mask collisions between environments.


0.33.10 (2025-01-22)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* In :meth:`isaaclab.assets.Articulation.write_joint_limits_to_sim`, we previously added a check for if default joint positions exceed the
  new limits being set. When this is True, we log a warning message to indicate that the default joint positions will be clipped to be within
  the range of the new limits. However, the warning message can become overly verbose in a randomization setting where this API is called on
  every environment reset. We now default to only writing the message to info level logging if called within randomization, and expose a
  parameter that can be used to choose the logging level desired.


0.33.9 (2025-01-22)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed typo in /physics/autoPopupSimulationOutputWindow setting in :class:`~isaaclab.sim.SimulationContext`


0.33.8 (2025-01-17)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Removed deprecation of :attr:`isaaclab.assets.ArticulationData.root_state_w` and
  :attr:`isaaclab.assets.ArticulationData.body_state_w` derived properties.
* Removed deprecation of :meth:`isaaclab.assets.Articulation.write_root_state_to_sim`.
* Replaced calls to :attr:`isaaclab.assets.ArticulationData.root_com_state_w` and
  :attr:`isaaclab.assets.ArticulationData.root_link_state_w` with corresponding calls to
  :attr:`isaaclab.assets.ArticulationData.root_state_w`.
* Replaced calls to :attr:`isaaclab.assets.ArticulationData.body_com_state_w` and
  :attr:`isaaclab.assets.ArticulationData.body_link_state_w` properties with corresponding calls to
  :attr:`isaaclab.assets.ArticulationData.body_state_w` properties.
* Removed deprecation of :attr:`isaaclab.assets.RigidObjectData.root_state_w` derived properties.
* Removed deprecation of :meth:`isaaclab.assets.RigidObject.write_root_state_to_sim`.
* Replaced calls to :attr:`isaaclab.assets.RigidObjectData.root_com_state_w` and
  :attr:`isaaclab.assets.RigidObjectData.root_link_state_w` properties with corresponding calls to
  :attr:`isaaclab.assets.RigidObjectData.root_state_w` properties.
* Removed deprecation of :attr:`isaaclab.assets.RigidObjectCollectionData.root_state_w` derived properties.
* Removed deprecation of :meth:`isaaclab.assets.RigidObjectCollection.write_root_state_to_sim`.
* Replaced calls to :attr:`isaaclab.assets.RigidObjectCollectionData.root_com_state_w` and
  :attr:`isaaclab.assets.RigidObjectData.root_link_state_w` properties with corresponding calls to
  :attr:`isaaclab.assets.RigidObjectData.root_state_w` properties.
* Fixed indexing issue in ``write_root_link_velocity_to_sim`` in :class:`isaaclab.assets.RigidObject`
* Fixed index broadcasting in ``write_object_link_velocity_to_sim`` and ``write_object_com_pose_to_sim`` in
  the :class:`isaaclab.assets.RigidObjectCollection` class.


0.33.7 (2025-01-14)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the respawn of only wrong object samples in :func:`repeated_objects_terrain` of :mod:`isaaclab.terrains.trimesh` module.
  Previously, the function was respawning all objects in the scene instead of only the wrong object samples, which in worst case
  could lead to infinite respawn loop.


0.33.6 (2025-01-16)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added initial unit tests for multiple tiled cameras, including tests for initialization, groundtruth annotators, different poses, and different resolutions.


0.33.5 (2025-01-13)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Moved the definition of ``/persistent/isaac/asset_root/*`` settings from :class:`AppLauncher` to the app files.
  This is needed to prevent errors where ``isaaclab_assets`` was loaded prior to the carbonite setting being set.


0.33.4 (2025-01-10)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added an optional parameter in the :meth:`record_pre_reset` method in
  :class:`~isaaclab.managers.RecorderManager` to override the export config upon invoking.


0.33.3 (2025-01-08)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed docstring in articulation data :class:`isaaclab.assets.ArticulationData`.
  In body properties sections, the second dimension should be num_bodies but was documented as 1.


0.33.2 (2025-01-02)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added body tracking as an origin type to :class:`isaaclab.envs.ViewerCfg` and :class:`isaaclab.envs.ui.ViewportCameraController`.


0.33.1 (2024-12-26)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added kinematics initialization call for populating kinematic prim transforms to fabric for rendering.
* Added ``enable_env_ids`` flag for cloning and replication to replace collision filtering.


0.33.0 (2024-12-22)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed populating default_joint_stiffness and default_joint_damping values for ImplicitActuator instances in :class:`isaaclab.assets.Articulation`


0.32.2 (2024-12-17)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added null-space (position) control option to :class:`isaaclab.controllers.OperationalSpaceController`.
* Added test cases that uses null-space control for :class:`isaaclab.controllers.OperationalSpaceController`.
* Added information regarding null-space control to the tutorial script and documentation of
  :class:`isaaclab.controllers.OperationalSpaceController`.
* Added arguments to set specific null-space joint position targets within
  :class:`isaaclab.envs.mdp.actions.OperationalSpaceControllerAction` class.


0.32.1 (2024-12-17)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added a default and generic implementation of the :meth:`get_object_poses` function
  in the :class:`ManagerBasedRLMimicEnv` class.
* Added a ``EXPORT_NONE`` mode in the :class:`DatasetExportMode` class and updated
  :class:`~isaaclab.managers.RecorderManager` to enable recording without exporting
  the data to a file.


0.32.0 (2024-12-16)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Previously, physx returns the rigid bodies and articulations velocities in the com of bodies rather than the
  link frame, while poses are in link frames. We now explicitly provide :attr:`body_link_state` and
  :attr:`body_com_state` APIs replacing the previous :attr:`body_state` API. Previous APIs are now marked as
  deprecated. Please update any code using the previous pose and velocity APIs to use the new
  ``*_link_*`` or ``*_com_*`` APIs in :attr:`isaaclab.assets.RigidBody`,
  :attr:`isaaclab.assets.RigidBodyCollection`, and :attr:`isaaclab.assets.Articulation`.


0.31.0 (2024-12-16)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`ManagerBasedRLMimicEnv` and config classes for mimic data generation workflow for imitation learning.


0.30.3 (2024-12-16)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ordering of logging and resamping in the command manager, where we were logging the metrics
  after resampling the commands. This leads to incorrect logging of metrics when inside the resample call,
  the metrics tensors get reset.


0.30.2 (2024-12-16)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed errors within the calculations of :class:`isaaclab.controllers.OperationalSpaceController`.

Added
^^^^^

* Added :class:`isaaclab.controllers.OperationalSpaceController` to API documentation.
* Added test cases for :class:`isaaclab.controllers.OperationalSpaceController`.
* Added a tutorial for :class:`isaaclab.controllers.OperationalSpaceController`.
* Added the implementation of :class:`isaaclab.envs.mdp.actions.OperationalSpaceControllerAction` class.


0.30.1 (2024-12-15)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added call to update articulation kinematics after reset to ensure states are updated for non-rendering sensors.
  Previously, some changes in reset such as modifying joint states would not be reflected in the rigid body
  states immediately after reset.


0.30.0 (2024-12-15)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added UI interface to the Managers in the ManagerBasedEnv and MangerBasedRLEnv classes.
* Added UI widgets for :class:`LiveLinePlot` and :class:`ImagePlot`.
* Added ``ManagerLiveVisualizer/Cfg``: Given a ManagerBase (i.e. action_manager, observation_manager, etc) and a
  config file this class creates the the interface between managers and the UI.
* Added :class:`EnvLiveVisualizer`: A 'manager' of ManagerLiveVisualizer. This is added to the ManagerBasedEnv
  but is only called during the initialization of the managers in load_managers
* Added ``get_active_iterable_terms`` implementation methods to ActionManager, ObservationManager, CommandsManager,
  CurriculumManager, RewardManager, and TerminationManager. This method exports the active term data and labels
  for each manager and is called by ManagerLiveVisualizer.
* Additions to :class:`BaseEnvWindow` and :class:`RLEnvWindow` to register ManagerLiveVisualizer UI interfaces
  for the chosen managers.


0.29.0 (2024-12-15)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added observation history computation to :class:`isaaclab.manager.observation_manager.ObservationManager`.
* Added ``history_length`` and ``flatten_history_dim`` configuration parameters to :class:`isaaclab.manager.manager_term_cfg.ObservationTermCfg`
* Added ``history_length`` and ``flatten_history_dim`` configuration parameters to :class:`isaaclab.manager.manager_term_cfg.ObservationGroupCfg`
* Added full buffer property to :class:`isaaclab.utils.buffers.circular_buffer.CircularBuffer`


0.28.4 (2024-12-15)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added action clip to all :class:`isaaclab.envs.mdp.actions`.


0.28.3 (2024-12-14)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added check for error below threshold in state machines to ensure the state has been reached.


0.28.2 (2024-12-13)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the shape of ``quat_w`` in the ``apply_actions`` method of :attr:`~isaaclab.env.mdp.NonHolonomicAction`
  (previously (N,B,4), now (N,4) since the number of root bodies B is required to be 1). Previously ``apply_actions``
  errored because ``euler_xyz_from_quat`` requires inputs of shape (N,4).


0.28.1 (2024-12-13)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the internal buffers for ``set_external_force_and_torque`` where the buffer values would be stale if zero
  values are sent to the APIs.


0.28.0 (2024-12-12)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Adapted the :class:`~isaaclab.sim.converters.UrdfConverter` to use the latest URDF converter API from Isaac Sim 4.5.
  The physics articulation root can now be set separately, and the joint drive gains can be set on a per joint basis.


0.27.33 (2024-12-11)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Introduced an optional ``sensor_cfg`` parameter to the :meth:`~isaaclab.envs.mdp.rewards.base_height_l2` function,
  enabling the use of :class:`~isaaclab.sensors.RayCaster` for height adjustments. For flat terrains, the function
  retains its previous behavior.
* Improved documentation to clarify the usage of the :meth:`~isaaclab.envs.mdp.rewards.base_height_l2` function in
  both flat and rough terrain settings.


0.27.32 (2024-12-11)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Modified :class:`isaaclab.envs.mdp.actions.DifferentialInverseKinematicsAction` class to use the geometric
  Jacobian computed w.r.t. to the root frame of the robot. This helps ensure that root pose does not affect the tracking.


0.27.31 (2024-12-09)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Introduced configuration options in :class:`Se3HandTracking` to:

  - Zero out rotation around the x/y axes
  - Apply smoothing and thresholding to position and rotation deltas for reduced jitter
  - Use wrist-based rotation reference as an alternative to fingertip-based rotation

* Switched the default position reference in :class:`Se3HandTracking` to the wrist joint pose, providing more stable
  relative-based positioning.


0.27.30 (2024-12-09)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the initial state recorder term in :class:`isaaclab.envs.mdp.recorders.InitialStateRecorder` to
  return only the states of the specified environment IDs.


0.27.29 (2024-12-06)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the enforcement of :attr:`~isaaclab.actuators.ActuatorBaseCfg.velocity_limits` at the
  :attr:`~isaaclab.assets.Articulation.root_physx_view` level.


0.27.28 (2024-12-06)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* If a USD that contains an articulation root is loaded using a
  :attr:`isaaclab.assets.RigidBody` we now fail unless the articulation root is explicitly
  disabled. Using an articulation root for rigid bodies is not needed and decreases overall performance.


0.27.27 (2024-12-06)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Corrected the projection types of fisheye camera in :class:`isaaclab.sim.spawners.sensors.sensors_cfg.FisheyeCameraCfg`.
  Earlier, the projection names used snakecase instead of camelcase.


0.27.26 (2024-12-06)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added option to define the clipping behavior for depth images generated by
  :class:`~isaaclab.sensors.RayCasterCamera`, :class:`~isaaclab.sensors.Camera`, and :class:`~isaaclab.sensors.TiledCamera`

Changed
^^^^^^^

* Unified the clipping behavior for the depth images of all camera implementations. Per default, all values exceeding
  the range are clipped to zero for both ``distance_to_image_plane`` and ``distance_to_camera`` depth images. Prev.
  :class:`~isaaclab.sensors.RayCasterCamera` clipped the values to the maximum value of the depth image,
  :class:`~isaaclab.sensors.Camera` did not clip them and had a different behavior for both types.


0.27.25 (2024-12-05)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the condition in ``isaaclab.sh`` that checks whether ``pre-commit`` is installed before attempting installation.


0.27.24 (2024-12-05)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Removed workaround in :class:`isaaclab.sensors.TiledCamera` and :class:`isaaclab.sensors.Camera`
  that was previously required to prevent frame offsets in renders. The denoiser setting is no longer
  automatically modified based on the resolution of the cameras.


0.27.23 (2024-12-04)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added the attributes :attr:`~isaaclab.envs.DirectRLEnvCfg.wait_for_textures` and
  :attr:`~isaaclab.envs.ManagerBasedEnvCfg.wait_for_textures` to enable assets loading check
  during :class:`~isaaclab.DirectRLEnv` and :class:`~isaaclab.ManagerBasedEnv` reset method when
  rtx sensors are added to the scene.


0.27.22 (2024-12-04)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the order of the incoming parameters in :class:`isaaclab.envs.DirectMARLEnv` to correctly use
  ``NoiseModel`` in marl-envs.


0.27.21 (2024-12-04)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.managers.RecorderManager` and its utility classes to record data from the simulation.
* Added :class:`~isaaclab.utils.datasets.EpisodeData` to store data for an episode.
* Added :class:`~isaaclab.utils.datasets.DatasetFileHandlerBase` as a base class for handling dataset files.
* Added :class:`~isaaclab.utils.datasets.HDF5DatasetFileHandler` as a dataset file handler implementation to
  export and load episodes from HDF5 files.
* Added ``record_demos.py`` script to record human-teleoperated demos for a specified task and export to an HDF5 file.
* Added ``replay_demos.py`` script to replay demos loaded from an HDF5 file.


0.27.20 (2024-12-02)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :class:`isaaclab.envs.DirectMARLEnv` to inherit from ``Gymnasium.Env`` due to requirement from Gymnasium
  v1.0.0 requiring all environments to be a subclass of ``Gymnasium.Env`` when using the ``make`` interface.


0.27.19 (2024-12-02)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``isaaclab.utils.pretrained_checkpoints`` containing constants and utility functions used to manipulate
  paths and load checkpoints from Nucleus.


0.27.18 (2024-11-28)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Renamed Isaac Sim imports to follow Isaac Sim 4.5 naming conventions.


0.27.17 (2024-11-20)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``create_new_stage`` setting in :class:`~isaaclab.app.AppLauncher` to avoid creating a default new
  stage on startup in Isaac Sim. This helps reduce the startup time when launching Isaac Lab.


0.27.16 (2024-11-15)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the class :class:`~isaaclab.devices.Se3HandTracking` which enables XR teleop for manipulators.


0.27.15 (2024-11-09)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed indexing in :meth:`isaaclab.assets.Articulation.write_joint_limits_to_sim` to correctly process
  non-None ``env_ids`` and ``joint_ids``.


0.27.14 (2024-10-23)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the class :class:`~isaaclab.assets.RigidObjectCollection` which allows to spawn
  multiple objects in each environment and access/modify the quantities with a unified (env_ids, object_ids) API.


0.27.13 (2024-10-30)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the attributes :attr:`~isaaclab.sim.converters.MeshConverterCfg.translation`, :attr:`~isaaclab.sim.converters.MeshConverterCfg.rotation`,
  :attr:`~isaaclab.sim.converters.MeshConverterCfg.scale` to translate, rotate, and scale meshes
  when importing them with :class:`~isaaclab.sim.converters.MeshConverter`.


0.27.12 (2024-11-04)
~~~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed TensorDict usage in favor of Python dictionary in sensors


0.27.11 (2024-10-31)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support to define tuple of floats to scale observation terms by expanding the
  :attr:`isaaclab.managers.manager_term_cfg.ObservationManagerCfg.scale` attribute.


0.27.10 (2024-11-01)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Cached the PhysX view's joint paths before looping over them when processing fixed joint tendons
  inside the :class:`Articulation` class. This helps improve the processing time for the tendons.


0.27.9 (2024-11-01)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the :class:`isaaclab.utils.types.ArticulationActions` class to store the joint actions
  for an articulation. Earlier, the class from Isaac Sim was being used. However, it used a different
  type for the joint actions which was not compatible with the Isaac Lab framework.


0.27.8 (2024-11-01)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added sanity check if the term is a valid type inside the command manager.
* Corrected the iteration over ``group_cfg_items`` inside the observation manager.


0.27.7 (2024-10-28)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added frozen encoder feature extraction observation space with ResNet and Theia


0.27.6 (2024-10-25)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed usage of ``meshes`` property in :class:`isaaclab.sensors.RayCasterCamera` to use ``self.meshes``
  instead of the undefined ``RayCaster.meshes``.
* Fixed issue in :class:`isaaclab.envs.ui.BaseEnvWindow` where undefined configs were being accessed when
  creating debug visualization elements in UI.


0.27.5 (2024-10-25)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added utilities for serializing/deserializing Gymnasium spaces.


0.27.4 (2024-10-18)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Updated installation path instructions for Windows in the Isaac Lab documentation to remove redundancy in the
  use of %USERPROFILE% for path definitions.


0.27.3 (2024-10-22)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the issue with using list or tuples of ``configclass`` within a ``configclass``. Earlier, the list of
  configclass objects were not converted to dictionary properly when ``to_dict`` function was called.


0.27.2 (2024-10-21)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``--kit_args`` to :class:`~isaaclab.app.AppLauncher` to allow passing command line arguments directly to
  Omniverse Kit SDK.


0.27.1 (2024-10-20)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab.sim.RenderCfg` and the attribute :attr:`~isaaclab.sim.SimulationCfg.render` for
  specifying render related settings.


0.27.0 (2024-10-14)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a method to :class:`~isaaclab.utils.configclass` to check for attributes with values of
  type ``MISSING``. This is useful when the user wants to check if a certain attribute has been set or not.
* Added the configuration validation check inside the constructor of all the core classes
  (such as sensor base, asset base, scene and environment base classes).
* Added support for environments without commands by leaving the attribute
  :attr:`isaaclab.envs.ManagerBasedRLEnvCfg.commands` as None. Before, this had to be done using
  the class :class:`isaaclab.command_generators.NullCommandGenerator`.
* Moved the ``meshes`` attribute in the :class:`isaaclab.sensors.RayCaster` class from class variable to instance variable.
  This prevents the meshes to overwrite each other.


0.26.0 (2024-10-16)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Imu sensor implementation that directly accesses the physx view :class:`isaaclab.sensors.Imu`. The
  sensor comes with a configuration class :class:`isaaclab.sensors.ImuCfg` and data class
  :class:`isaaclab.sensors.ImuData`.
* Moved and renamed :meth:`isaaclab.sensors.camera.utils.convert_orientation_convention` to
  :meth:`isaaclab.utils.math.convert_camera_frame_orientation_convention`
* Moved :meth:`isaaclab.sensors.camera.utils.create_rotation_matrix_from_view` to
  :meth:`isaaclab.utils.math.create_rotation_matrix_from_view`


0.25.2 (2024-10-16)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for different Gymnasium spaces (``Box``, ``Discrete``, ``MultiDiscrete``, ``Tuple`` and ``Dict``)
  to define observation, action and state spaces in the direct workflow.
* Added :meth:`sample_space` to environment utils to sample supported spaces where data containers are torch tensors.

Changed
^^^^^^^

* Mark the :attr:`num_observations`, :attr:`num_actions` and :attr:`num_states` in :class:`DirectRLEnvCfg` as deprecated
  in favor of :attr:`observation_space`, :attr:`action_space` and :attr:`state_space` respectively.
* Mark the :attr:`num_observations`, :attr:`num_actions` and :attr:`num_states` in :class:`DirectMARLEnvCfg` as deprecated
  in favor of :attr:`observation_spaces`, :attr:`action_spaces` and :attr:`state_space` respectively.


0.25.1 (2024-10-10)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed potential issue where default joint positions can fall outside of the limits being set with Articulation's
  ``write_joint_limits_to_sim`` API.


0.25.0 (2024-10-06)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added configuration classes for spawning assets from a list of individual asset configurations randomly
  at the specified prim paths.


0.24.20 (2024-10-07)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the :meth:`isaaclab.envs.mdp.events.randomize_rigid_body_material` function to
  correctly sample friction and restitution from the given ranges.


0.24.19 (2024-10-05)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added new functionalities to the FrameTransformer to make it more general. It is now possible to track:

  * Target frames that aren't children of the source frame prim_path
  * Target frames that are based upon the source frame prim_path


0.24.18 (2024-10-04)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixes parsing and application of ``size`` parameter for :class:`~isaaclab.sim.spawn.GroundPlaneCfg` to correctly
  scale the grid-based ground plane.


0.24.17 (2024-10-04)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the deprecation notice for using ``pxr.Semantics``. The corresponding modules use ``Semantics`` module
  directly.


0.24.16 (2024-10-03)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Renamed the observation function :meth:`grab_images` to :meth:`image` to follow convention of noun-based naming.
* Renamed the function :meth:`convert_perspective_depth_to_orthogonal_depth` to a shorter name
  :meth:`isaaclab.utils.math.orthogonalize_perspective_depth`.


0.24.15 (2024-09-20)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`grab_images` to be able to use images for an observation term in manager-based environments.


0.24.14 (2024-09-20)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the method :meth:`convert_perspective_depth_to_orthogonal_depth` to convert perspective depth
  images to orthogonal depth images. This is useful for the :meth:`~isaaclab.utils.math.unproject_depth`,
  since it expects orthogonal depth images as inputs.


0.24.13 (2024-09-08)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Moved the configuration of visualization markers for the command terms to their respective configuration classes.
  This allows users to modify the markers for the command terms without having to modify the command term classes.


0.24.12 (2024-09-18)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed outdated fetching of articulation data by using the method ``update_articulations_kinematic`` in
  :class:`isaaclab.assets.ArticulationData`. Before if an articulation was moved during a reset, the pose of the
  links were outdated if fetched before the next physics step. Adding this method ensures that the pose of the links
  is always up-to-date. Similarly ``update_articulations_kinematic`` was added before any render step to ensure that the
  articulation displays correctly after a reset.


0.24.11 (2024-09-11)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added skrl's JAX environment variables to :class:`~isaaclab.app.AppLauncher`
  to support distributed multi-GPU and multi-node training using JAX


0.24.10 (2024-09-10)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added config class, support, and tests for MJCF conversion via standalone python scripts.


0.24.9 (2024-09-09)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a seed parameter to the :attr:`isaaclab.envs.ManagerBasedEnvCfg` and :attr:`isaaclab.envs.DirectRLEnvCfg`
  classes to set the seed for the environment. This seed is used to initialize the random number generator for the environment.
* Adapted the workflow scripts to set the seed for the environment using the seed specified in the learning agent's configuration
  file or the command line argument. This ensures that the simulation results are reproducible across different runs.


0.24.8 (2024-09-08)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Modified:meth:`quat_rotate` and :meth:`quat_rotate_inverse` operations to use :meth:`torch.einsum`
  for faster processing of high dimensional input tensors.


0.24.7 (2024-09-06)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for property attributes in the :meth:``isaaclab.utils.configclass`` method.
  Earlier, the configclass decorator failed to parse the property attributes correctly and made them
  instance variables instead.


0.24.6 (2024-09-05)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Adapted the ``A`` and ``D`` button bindings inside :meth:`isaaclab.device.Se3Keyboard` to make them now
  more-intuitive to control the y-axis motion based on the right-hand rule.


0.24.5 (2024-08-29)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added alternative data type "distance_to_camera" in :class:`isaaclab.sensors.TiledCamera` class to be
  consistent with all other cameras (equal to type "depth").


0.24.4 (2024-09-02)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added missing SI units to the documentation of :class:`isaaclab.sensors.Camera` and
  :class:`isaaclab.sensors.RayCasterCamera`.
* Added test to check :attr:`isaaclab.sensors.RayCasterCamera.set_intrinsic_matrices`


0.24.3 (2024-08-29)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the support for class-bounded methods when creating a configclass
  out of them. Earlier, these methods were being made as instance methods
  which required initialization of the class to call the class-methods.


0.24.2 (2024-08-28)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a class method to initialize camera configurations with an intrinsic matrix in the
  :class:`isaaclab.sim.spawner.sensors.PinholeCameraCfg`
  :class:`isaaclab.sensors.ray_caster.patterns_cfg.PinholeCameraPatternCfg` classes.

Fixed
^^^^^

* Fixed the ray direction in :func:`isaaclab.sensors.ray_caster.patterns.patterns.pinhole_camera_pattern` to
  point to the center of the pixel instead of the top-left corner.
* Fixed the clipping of the "distance_to_image_plane" depth image obtained using the
  :class:`isaaclab.sensors.ray_caster.RayCasterCamera` class. Earlier, the depth image was being clipped
  before the depth image was generated. Now, the clipping is applied after the depth image is generated. This makes
  the behavior equal to the USD Camera.


0.24.1 (2024-08-21)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Disabled default viewport in certain headless scenarios for better performance.


0.24.0 (2024-08-17)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added additional annotators for :class:`isaaclab.sensors.camera.TiledCamera` class.

Changed
^^^^^^^

* Updated :class:`isaaclab.sensors.TiledCamera` to latest RTX tiled rendering API.
* Single channel outputs for :class:`isaaclab.sensors.TiledCamera`, :class:`isaaclab.sensors.Camera` and :class:`isaaclab.sensors.RayCasterCamera` now has shape (H, W, 1).
* Data type for RGB output for :class:`isaaclab.sensors.TiledCamera` changed from ``torch.float`` to ``torch.uint8``.
* Dimension of RGB output for :class:`isaaclab.sensors.Camera` changed from (H, W, 4) to (H, W, 3). Use type ``rgba`` to retrieve the previous dimension.


0.23.1 (2024-08-17)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated torch to version 2.4.0.


0.23.0 (2024-08-16)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added direct workflow base class :class:`isaaclab.envs.DirectMARLEnv` for multi-agent environments.


0.22.1 (2024-08-17)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added APIs to interact with the physics simulation of deformable objects. This includes setting the
  material properties, setting kinematic targets, and getting the state of the deformable object.
  For more information, please refer to the :mod:`isaaclab.assets.DeformableObject` class.


0.22.0 (2024-08-14)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :mod:`~isaaclab.utils.modifiers` module to provide framework for configurable and custom
  observation data modifiers.
* Adapted the :class:`~isaaclab.managers.ObservationManager` class to support custom modifiers.
  These are applied to the observation data before applying any noise or scaling operations.


0.21.2 (2024-08-13)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Moved event mode-based checks in the :meth:`isaaclab.managers.EventManager.apply` method outside
  the loop that iterates over the event terms. This prevents unnecessary checks and improves readability.
* Fixed the logic for global and per environment interval times when using the "interval" mode inside the
  event manager. Earlier, the internal lists for these times were of unequal lengths which led to wrong indexing
  inside the loop that iterates over the event terms.


0.21.1 (2024-08-06)
~~~~~~~~~~~~~~~~~~~

* Added a flag to preserve joint ordering inside the :class:`isaaclab.envs.mdp.JointAction` action term.


0.21.0 (2024-08-05)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the command line argument ``--device`` in :class:`~isaaclab.app.AppLauncher`. Valid options are:

  * ``cpu``: Use CPU.
  * ``cuda``: Use GPU with device ID ``0``.
  * ``cuda:N``: Use GPU, where N is the device ID. For example, ``cuda:0``. The default value is ``cuda:0``.

Changed
^^^^^^^

* Simplified setting the device throughout the code by relying on :attr:`isaaclab.sim.SimulationCfg.device`
  to activate gpu/cpu pipelines.

Removed
^^^^^^^

* Removed the parameter :attr:`isaaclab.sim.SimulationCfg.use_gpu_pipeline`. This is now directly inferred from
  :attr:`isaaclab.sim.SimulationCfg.device`.
* Removed the command line input argument ``--device_id`` in :class:`~isaaclab.app.AppLauncher`. The device id can
  now be set using the ``--device`` argument, for example with ``--device cuda:0``.


0.20.8 (2024-08-02)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the handling of observation terms with different shapes in the
  :class:`~isaaclab.managers.ObservationManager` class. Earlier, the constructor would throw an error if the
  shapes of the observation terms were different. Now, this operation only happens when the terms in an observation
  group are being concatenated. Otherwise, the terms are stored as a dictionary of tensors.
* Improved the error message when the observation terms are not of the same shape in the
  :class:`~isaaclab.managers.ObservationManager` class and the terms are being concatenated.


0.20.7 (2024-08-02)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Performance improvements for material randomization in events.

Added
^^^^^

* Added minimum randomization frequency for reset mode randomizations.


0.20.6 (2024-08-02)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Removed the hierarchy from :class:`~isaaclab.assets.RigidObject` class to
  :class:`~isaaclab.assets.Articulation` class. Previously, the articulation class overrode  almost
  all the functions of the rigid object class making the hierarchy redundant. Now, the articulation class
  is a standalone class that does not inherit from the rigid object class. This does add some code
  duplication but the simplicity and clarity of the code is improved.


0.20.5 (2024-08-02)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`isaaclab.terrain.TerrainGeneratorCfg.border_height` to set the height of the border
  around the terrain.


0.20.4 (2024-08-02)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the caching of terrains when using the :class:`isaaclab.terrains.TerrainGenerator` class.
  Earlier, the random sampling of the difficulty levels led to different hash values for the same terrain
  configuration. This caused the terrains to be re-generated even when the same configuration was used.
  Now, the numpy random generator is seeded with the same seed to ensure that the difficulty levels are
  sampled in the same order between different runs.


0.20.3 (2024-08-02)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the setting of translation and orientation when spawning a mesh prim. Earlier, the translation
  and orientation was being applied both on the parent Xform and the mesh prim. This was causing the
  mesh prim to be offset by the translation and orientation of the parent Xform, which is not the intended
  behavior.


0.20.2 (2024-08-02)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Modified the computation of body acceleration for rigid body data to use PhysX APIs instead of
  numerical finite-differencing. This removes the need for computation of body acceleration at
  every update call of the data buffer.


0.20.1 (2024-07-30)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the :meth:`isaaclab.utils.math.wrap_to_pi` method to handle the wrapping of angles correctly.
  Earlier, the method was not wrapping the angles to the range [-pi, pi] correctly when the angles were outside
  the range [-2*pi, 2*pi].


0.20.0 (2024-07-26)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Support for the Isaac Sim 4.1.0 release.

Removed
^^^^^^^

* The ``mdp.add_body_mass`` method in the events. Please use the
  :meth:`isaaclab.envs.mdp.randomize_rigid_body_mass` method instead.
* The classes ``managers.RandomizationManager`` and ``managers.RandomizationTermCfg`` are replaced with
  :class:`isaaclab.managers.EventManager` and :class:`isaaclab.managers.EventTermCfg` classes.
* The following properties in :class:`isaaclab.sensors.FrameTransformerData`:

  * ``target_rot_source`` --> :attr:`~isaaclab.sensors.FrameTransformerData.target_quat_w`
  * ``target_rot_w`` --> :attr:`~isaaclab.sensors.FrameTransformerData.target_quat_source`
  * ``source_rot_w`` --> :attr:`~isaaclab.sensors.FrameTransformerData.source_quat_w`

* The kit experience file ``isaaclab.backwards.compatible.kit``. This is followed by dropping the support for
  Isaac Sim 2023.1.1 completely.


0.19.4 (2024-07-13)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added the call to "startup" events when using the :class:`~isaaclab.envs.ManagerBasedEnv` class.
  Earlier, the "startup" events were not being called when the environment was initialized. This issue
  did not occur when using the :class:`~isaaclab.envs.ManagerBasedRLEnv` class since the "startup"
  events were called in the constructor.


0.19.3 (2024-07-13)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added schemas for setting and modifying deformable body properties on a USD prim.
* Added API to spawn a deformable body material in the simulation.
* Added APIs to spawn rigid and deformable meshes of primitive shapes (cone, cylinder, sphere, box, capsule)
  in the simulation. This is possible through the :mod:`isaaclab.sim.spawners.meshes` module.


0.19.2 (2024-07-05)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Modified cloning scheme based on the attribute :attr:`~isaaclab.scene.InteractiveSceneCfg.replicate_physics`
  to determine whether environment is homogeneous or heterogeneous.


0.19.1 (2024-07-05)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a lidar pattern function :func:`~isaaclab.sensors.ray_caster.patterns.patterns.lidar_pattern` with
  corresponding config :class:`~isaaclab.sensors.ray_caster.patterns_cfg.LidarPatternCfg`.


0.19.0 (2024-07-04)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed parsing of articulations with nested rigid links while using the :class:`isaaclab.assets.Articulation`
  class. Earlier, the class initialization failed when the articulation had nested rigid links since the rigid
  links were not being parsed correctly by the PhysX view.

Removed
^^^^^^^

* Removed the attribute :attr:`body_physx_view` from the :class:`isaaclab.assets.Articulation` and
  :class:`isaaclab.assets.RigidObject` classes. These were causing confusions when used with articulation
  view since the body names were not following the same ordering.
* Dropped support for Isaac Sim 2023.1.1. The minimum supported version is now Isaac Sim 4.0.0.


0.18.6 (2024-07-01)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the environment stepping logic. Earlier, the environments' rendering logic was updating the kit app which
  would in turn step the physics :attr:`isaaclab.sim.SimulationCfg.render_interval` times. Now, a render
  call only does rendering and does not step the physics.


0.18.5 (2024-06-26)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the gravity vector direction used inside the :class:`isaaclab.assets.RigidObjectData` class.
  Earlier, the gravity direction was hard-coded as (0, 0, -1) which may be different from the actual
  gravity direction in the simulation. Now, the gravity direction is obtained from the simulation context
  and used to compute the projection of the gravity vector on the object.


0.18.4 (2024-06-26)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed double reference count of the physics sim view inside the asset classes. This was causing issues
  when destroying the asset class instance since the physics sim view was not being properly released.

Added
^^^^^

* Added the attribute :attr:`~isaaclab.assets.AssetBase.is_initialized` to check if the asset and sensor
  has been initialized properly. This can be used to ensure that the asset or sensor is ready to use in the simulation.


0.18.3 (2024-06-25)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the docstrings at multiple places related to the different buffer implementations inside the
  :mod:`isaaclab.utils.buffers` module. The docstrings were not clear and did not provide enough
  information about the classes and their methods.

Added
^^^^^

* Added the field for fixed tendom names in the :class:`isaaclab.assets.ArticulationData` class.
  Earlier, this information was not exposed which was inconsistent with other name related information
  such as joint or body names.

Changed
^^^^^^^

* Renamed the fields ``min_num_time_lags`` and ``max_num_time_lags`` to ``min_delay`` and
  ``max_delay`` in the :class:`isaaclab.actuators.DelayedPDActuatorCfg` class. This is to make
  the naming simpler to understand.


0.18.2 (2024-06-25)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Moved the configuration for tile-rendered camera into its own file named ``tiled_camera_cfg.py``.
  This makes it easier to follow where the configuration is located and how it is related to the class.


0.18.1 (2024-06-25)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Ensured that a parity between class and its configuration class is explicitly visible in the
  :mod:`isaaclab.envs` module. This makes it easier to follow where definitions are located and how
  they are related. This should not be a breaking change as the classes are still accessible through the same module.


0.18.0 (2024-06-13)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the rendering logic to render at the specified interval. Earlier, the substep parameter had no effect and rendering
  would happen once every env.step() when active.

Changed
^^^^^^^

* Renamed :attr:`isaaclab.sim.SimulationCfg.substeps` to :attr:`isaaclab.sim.SimulationCfg.render_interval`.
  The render logic is now integrated in the decimation loop of the environment.


0.17.13 (2024-06-13)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the orientation reset logic in :func:`isaaclab.envs.mdp.events.reset_root_state_uniform` to make it relative to
  the default orientation. Earlier, the position was sampled relative to the default and the orientation not.


0.17.12 (2024-06-13)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the class :class:`isaaclab.utils.buffers.TimestampedBuffer` to store timestamped data.

Changed
^^^^^^^

* Added time-stamped buffers in the classes :class:`isaaclab.assets.RigidObjectData` and :class:`isaaclab.assets.ArticulationData`
  to update some values lazily and avoid unnecessary computations between physics updates. Before, all the data was always
  updated at every step, even if it was not used by the task.


0.17.11 (2024-05-30)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`isaaclab.sensor.ContactSensor` not loading correctly in extension mode.
  Earlier, the :attr:`isaaclab.sensor.ContactSensor.body_physx_view` was not initialized when
  :meth:`isaaclab.sensor.ContactSensor._debug_vis_callback` is called which references it.


0.17.10 (2024-05-30)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed compound classes being directly assigned in ``default_factory`` generator method
  :meth:`isaaclab.utils.configclass._return_f`, which resulted in shared references such that modifications to
  compound objects were reflected across all instances generated from the same ``default_factory`` method.


0.17.9 (2024-05-30)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``variants`` attribute to the :class:`isaaclab.sim.from_files.UsdFileCfg` class to select USD
  variants when loading assets from USD files.


0.17.8 (2024-05-28)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Implemented the reset methods in the action terms to avoid returning outdated data.


0.17.7 (2024-05-28)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added debug visualization utilities in the :class:`isaaclab.managers.ActionManager` class.


0.17.6 (2024-05-27)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``wp.init()`` call in Warp utils.


0.17.5 (2024-05-22)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Websocket livestreaming is no longer supported. Valid livestream options are {0, 1, 2}.
* WebRTC livestream is now set with livestream=2.


0.17.4 (2024-05-17)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Modified the noise functions to also support add, scale, and abs operations on the data. Added aliases
  to ensure backward compatibility with the previous functions.

  * Added :attr:`isaaclab.utils.noise.NoiseCfg.operation` for the different operations.
  * Renamed ``constant_bias_noise`` to :func:`isaaclab.utils.noise.constant_noise`.
  * Renamed ``additive_uniform_noise`` to :func:`isaaclab.utils.noise.uniform_noise`.
  * Renamed ``additive_gaussian_noise`` to :func:`isaaclab.utils.noise.gaussian_noise`.


0.17.3 (2024-05-15)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Set ``hide_ui`` flag in the app launcher for livestream.
* Fix native client livestream extensions.


0.17.2 (2024-05-09)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Renamed ``_range`` to ``distribution_params`` in ``events.py`` for methods that defined a distribution.
* Apply additive/scaling randomization noise on default data instead of current data.
* Changed material bucketing logic to prevent exceeding 64k materials.

Fixed
^^^^^

* Fixed broadcasting issues with indexing when environment and joint IDs are provided.
* Fixed incorrect tensor dimensions when setting a subset of environments.

Added
^^^^^

* Added support for randomization of fixed tendon parameters.
* Added support for randomization of dof limits.
* Added support for randomization of gravity.
* Added support for Gaussian sampling.
* Added default buffers to Articulation/Rigid object data classes for randomization.


0.17.1 (2024-05-10)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added attribute :attr:`isaaclab.sim.converters.UrdfConverterCfg.override_joint_dynamics` to properly parse
  joint dynamics in :class:`isaaclab.sim.converters.UrdfConverter`.


0.17.0 (2024-05-07)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Renamed ``BaseEnv`` to :class:`isaaclab.envs.ManagerBasedEnv`.
* Renamed ``base_env.py`` to ``manager_based_env.py``.
* Renamed ``BaseEnvCfg`` to :class:`isaaclab.envs.ManagerBasedEnvCfg`.
* Renamed ``RLTaskEnv`` to :class:`isaaclab.envs.ManagerBasedRLEnv`.
* Renamed ``rl_task_env.py`` to ``manager_based_rl_env.py``.
* Renamed ``RLTaskEnvCfg`` to :class:`isaaclab.envs.ManagerBasedRLEnvCfg`.
* Renamed ``rl_task_env_cfg.py`` to ``rl_env_cfg.py``.
* Renamed ``OIGEEnv`` to :class:`isaaclab.envs.DirectRLEnv`.
* Renamed ``oige_env.py`` to ``direct_rl_env.py``.
* Renamed ``RLTaskEnvWindow`` to :class:`isaaclab.envs.ui.ManagerBasedRLEnvWindow`.
* Renamed ``rl_task_env_window.py`` to ``manager_based_rl_env_window.py``.
* Renamed all references of ``BaseEnv``, ``BaseEnvCfg``, ``RLTaskEnv``, ``RLTaskEnvCfg``,  ``OIGEEnv``, and ``RLTaskEnvWindow``.

Added
^^^^^

* Added direct workflow base class :class:`isaaclab.envs.DirectRLEnv`.


0.16.4 (2024-05-06)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added :class:`isaaclab.sensors.TiledCamera` to support tiled rendering with RGB and depth.


0.16.3 (2024-04-26)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed parsing of filter prim path expressions in the :class:`isaaclab.sensors.ContactSensor` class.
  Earlier, the filter prim paths given to the physics view was not being parsed since they were specified as
  regex expressions instead of glob expressions.


0.16.2 (2024-04-25)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Simplified the installation procedure, isaaclab -e is no longer needed
* Updated torch dependency to 2.2.2


0.16.1 (2024-04-20)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added attribute :attr:`isaaclab.sim.ArticulationRootPropertiesCfg.fix_root_link` to fix the root link
  of an articulation to the world frame.


0.16.0 (2024-04-16)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the function :meth:`isaaclab.utils.math.quat_unique` to standardize quaternion representations,
  i.e. always have a non-negative real part.
* Added events terms for randomizing mass by scale, simulation joint properties (stiffness, damping, armature,
  and friction)

Fixed
^^^^^

* Added clamping of joint positions and velocities in event terms for resetting joints. The simulation does not
  throw an error if the set values are out of their range. Hence, users are expected to clamp them before setting.
* Fixed :class:`isaaclab.envs.mdp.EMAJointPositionToLimitsActionCfg` to smoothen the actions
  at environment frequency instead of simulation frequency.

* Renamed the following functions in :meth:`isaaclab.envs.mdp` to avoid confusions:

  * Observation: :meth:`joint_pos_norm` -> :meth:`joint_pos_limit_normalized`
  * Action: :class:`ExponentialMovingAverageJointPositionAction` -> :class:`EMAJointPositionToLimitsAction`
  * Termination: :meth:`base_height` -> :meth:`root_height_below_minimum`
  * Termination: :meth:`joint_pos_limit` -> :meth:`joint_pos_out_of_limit`
  * Termination: :meth:`joint_pos_manual_limit` -> :meth:`joint_pos_out_of_manual_limit`
  * Termination: :meth:`joint_vel_limit` -> :meth:`joint_vel_out_of_limit`
  * Termination: :meth:`joint_vel_manual_limit` -> :meth:`joint_vel_out_of_manual_limit`
  * Termination: :meth:`joint_torque_limit` -> :meth:`joint_effort_out_of_limit`

Deprecated
^^^^^^^^^^

* Deprecated the function :meth:`isaaclab.envs.mdp.add_body_mass` in favor of
  :meth:`isaaclab.envs.mdp.randomize_rigid_body_mass`. This supports randomizing the mass based on different
  operations (add, scale, or set) and sampling distributions.


0.15.13 (2024-04-16)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Improved startup performance by enabling rendering-based extensions only when necessary and caching of nucleus directory.
* Renamed the flag ``OFFSCREEN_RENDER`` or ``--offscreen_render`` to ``ENABLE_CAMERAS`` or ``--enable_cameras`` respectively.


0.15.12 (2024-04-16)
~~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Replaced calls to the ``check_file_path`` function in the :mod:`isaaclab.sim.spawners.from_files`
  with the USD stage resolve identifier function. This helps speed up the loading of assets from file paths
  by avoiding Nucleus server calls.


0.15.11 (2024-04-15)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the :meth:`isaaclab.sim.SimulationContext.has_rtx_sensors` method to check if any
  RTX-related sensors such as cameras have been created in the simulation. This is useful to determine
  if simulation requires RTX rendering during step or not.

Fixed
^^^^^

* Fixed the rendering of RTX-related sensors such as cameras inside the :class:`isaaclab.envs.RLTaskEnv` class.
  Earlier the rendering did not happen inside the step function, which caused the sensor data to be empty.


0.15.10 (2024-04-11)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed sharing of the same memory address between returned tensors from observation terms
  in the :class:`isaaclab.managers.ObservationManager` class. Earlier, the returned
  tensors could map to the same memory address, causing issues when the tensors were modified
  during scaling, clipping or other operations.


0.15.9 (2024-04-04)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed assignment of individual termination terms inside the :class:`isaaclab.managers.TerminationManager`
  class. Earlier, the terms were being assigned their values through an OR operation which resulted in incorrect
  values. This regression was introduced in version 0.15.1.


0.15.8 (2024-04-02)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added option to define ordering of points for the mesh-grid generation in the
  :func:`isaaclab.sensors.ray_caster.patterns.grid_pattern`. This parameter defaults to 'xy'
  for backward compatibility.


0.15.7 (2024-03-28)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Adds option to return indices/data in the specified query keys order in
  :class:`isaaclab.managers.SceneEntityCfg` class, and the respective
  :func:`isaaclab.utils.string.resolve_matching_names_values` and
  :func:`isaaclab.utils.string.resolve_matching_names` functions.


0.15.6 (2024-03-28)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Extended the :class:`isaaclab.app.AppLauncher` class to support the loading of experience files
  from the command line. This allows users to load a specific experience file when running the application
  (such as for multi-camera rendering or headless mode).

Changed
^^^^^^^

* Changed default loading of experience files in the :class:`isaaclab.app.AppLauncher` class from the ones
  provided by Isaac Sim to the ones provided in Isaac Lab's ``apps`` directory.


0.15.5 (2024-03-23)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the env origins in :meth:`_compute_env_origins_grid` of :class:`isaaclab.terrain.TerrainImporter`
  to match that obtained from the Isaac Sim :class:`isaacsim.core.cloner.GridCloner` class.

Added
^^^^^

* Added unit test to ensure consistency between environment origins generated by IsaacSim's Grid Cloner and those
  produced by the TerrainImporter.


0.15.4 (2024-03-22)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the :class:`isaaclab.envs.mdp.actions.NonHolonomicActionCfg` class to use
  the correct variable when applying actions.


0.15.3 (2024-03-21)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added unit test to check that :class:`isaaclab.scene.InteractiveScene` entity data is not shared between separate instances.

Fixed
^^^^^

* Moved class variables in :class:`isaaclab.scene.InteractiveScene` to correctly  be assigned as
  instance variables.
* Removed custom ``__del__`` magic method from :class:`isaaclab.scene.InteractiveScene`.


0.15.2 (2024-03-21)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added resolving of relative paths for the main asset USD file when using the
  :class:`isaaclab.sim.converters.UrdfConverter` class. This is to ensure that the material paths are
  resolved correctly when the main asset file is moved to a different location.


0.15.1 (2024-03-19)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the imitation learning workflow example script, updating Isaac Lab and Robomimic API calls.
* Removed the resetting of :attr:`_term_dones` in the :meth:`isaaclab.managers.TerminationManager.reset`.
  Previously, the environment cleared out all the terms. However, it impaired reading the specific term's values externally.


0.15.0 (2024-03-17)
~~~~~~~~~~~~~~~~~~~

Deprecated
^^^^^^^^^^

* Renamed :class:`isaaclab.managers.RandomizationManager` to :class:`isaaclab.managers.EventManager`
  class for clarification as the manager takes care of events such as reset in addition to pure randomizations.
* Renamed :class:`isaaclab.managers.RandomizationTermCfg` to :class:`isaaclab.managers.EventTermCfg`
  for consistency with the class name change.


0.14.1 (2024-03-16)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added simulation schemas for joint drive and fixed tendons. These can be configured for assets imported
  from file formats.
* Added logging of tendon properties to the articulation class (if they are present in the USD prim).


0.14.0 (2024-03-15)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the ordering of body names used in the :class:`isaaclab.assets.Articulation` class. Earlier,
  the body names were not following the same ordering as the bodies in the articulation. This led
  to issues when using the body names to access data related to the links from the articulation view
  (such as Jacobians, mass matrices, etc.).

Removed
^^^^^^^

* Removed the attribute :attr:`body_physx_view` from the :class:`isaaclab.assets.RigidObject`
  and :class:`isaaclab.assets.Articulation` classes. These were causing confusions when used
  with articulation view since the body names were not following the same ordering.


0.13.1 (2024-03-14)
~~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed the :mod:`isaaclab.compat` module. This module was used to provide compatibility
  with older versions of Isaac Sim. It is no longer needed since we have most of the functionality
  absorbed into the main classes.


0.13.0 (2024-03-12)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for the following data types inside the :class:`isaaclab.sensors.Camera` class:
  ``instance_segmentation_fast`` and ``instance_id_segmentation_fast``. These are GPU-supported annotations
  and are faster than the regular annotations.

Fixed
^^^^^

* Fixed handling of semantic filtering inside the :class:`isaaclab.sensors.Camera` class. Earlier,
  the annotator was given ``semanticTypes`` as an argument. However, with Isaac Sim 2023.1, the annotator
  does not accept this argument. Instead the mapping needs to be set to the synthetic data interface directly.
* Fixed the return shape of colored images for segmentation data types inside the
  :class:`isaaclab.sensors.Camera` class. Earlier, the images were always returned as ``int32``. Now,
  they are casted to ``uint8`` 4-channel array before returning if colorization is enabled for the annotation type.

Removed
^^^^^^^

* Dropped support for ``instance_segmentation`` and ``instance_id_segmentation`` annotations in the
  :class:`isaaclab.sensors.Camera` class. Their "fast" counterparts should be used instead.
* Renamed the argument :attr:`isaaclab.sensors.CameraCfg.semantic_types` to
  :attr:`isaaclab.sensors.CameraCfg.semantic_filter`. This is more aligned with Replicator's terminology
  for semantic filter predicates.
* Replaced the argument :attr:`isaaclab.sensors.CameraCfg.colorize` with separate colorized
  arguments for each annotation type (:attr:`~isaaclab.sensors.CameraCfg.colorize_instance_segmentation`,
  :attr:`~isaaclab.sensors.CameraCfg.colorize_instance_id_segmentation`, and
  :attr:`~isaaclab.sensors.CameraCfg.colorize_semantic_segmentation`).


0.12.4 (2024-03-11)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^


* Adapted randomization terms to deal with ``slice`` for the body indices. Earlier, the terms were not
  able to handle the slice object and were throwing an error.
* Added ``slice`` type-hinting to all body and joint related methods in the rigid body and articulation
  classes. This is to make it clear that the methods can handle both list of indices and slices.


0.12.3 (2024-03-11)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added signal handler to the :class:`isaaclab.app.AppLauncher` class to catch the ``SIGINT`` signal
  and close the application gracefully. This is to prevent the application from crashing when the user
  presses ``Ctrl+C`` to close the application.


0.12.2 (2024-03-10)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added observation terms for states of a rigid object in world frame.
* Added randomization terms to set root state with randomized orientation and joint state within user-specified limits.
* Added reward term for penalizing specific termination terms.

Fixed
^^^^^

* Improved sampling of states inside randomization terms. Earlier, the code did multiple torch calls
  for sampling different components of the vector. Now, it uses a single call to sample the entire vector.


0.12.1 (2024-03-09)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added an option to the last actions observation term to get a specific term by name from the action manager.
  If None, the behavior remains the same as before (the entire action is returned).


0.12.0 (2024-03-08)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added functionality to sample flat patches on a generated terrain. This can be configured using
  :attr:`isaaclab.terrains.SubTerrainBaseCfg.flat_patch_sampling` attribute.
* Added a randomization function for setting terrain-aware root state. Through this, an asset can be
  reset to a randomly sampled flat patches.

Fixed
^^^^^

* Separated normal and terrain-base position commands. The terrain based commands rely on the
  terrain to sample flat patches for setting the target position.
* Fixed command resample termination function.

Changed
^^^^^^^

* Added the attribute :attr:`isaaclab.envs.mdp.commands.UniformVelocityCommandCfg.heading_control_stiffness`
  to control the stiffness of the heading control term in the velocity command term. Earlier, this was
  hard-coded to 0.5 inside the term.

Removed
^^^^^^^

* Removed the function :meth:`sample_new_targets` in the terrain importer. Instead the attribute
  :attr:`isaaclab.terrains.TerrainImporter.flat_patches` should be used to sample new targets.


0.11.3 (2024-03-04)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Corrects the functions :func:`isaaclab.utils.math.axis_angle_from_quat` and :func:`isaaclab.utils.math.quat_error_magnitude`
  to accept tensors of the form (..., 4) instead of (N, 4). This brings us in line with our documentation and also upgrades one of our functions
  to handle higher dimensions.


0.11.2 (2024-03-04)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added checks for default joint position and joint velocity in the articulation class. This is to prevent
  users from configuring values for these quantities that might be outside the valid range from the simulation.


0.11.1 (2024-02-29)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Replaced the default values for ``joint_ids`` and ``body_ids`` from ``None`` to ``slice(None)``
  in the :class:`isaaclab.managers.SceneEntityCfg`.
* Adapted rewards and observations terms so that the users can query a subset of joints and bodies.


0.11.0 (2024-02-27)
~~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Dropped support for Isaac Sim<=2022.2. As part of this, removed the components of :class:`isaaclab.app.AppLauncher`
  which handled ROS extension loading. We no longer need them in Isaac Sim>=2023.1 to control the load order to avoid crashes.
* Upgraded Dockerfile to use ISAACSIM_VERSION=2023.1.1 by default.


0.10.28 (2024-02-29)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Implemented relative and moving average joint position action terms. These allow the user to specify
  the target joint positions as relative to the current joint positions or as a moving average of the
  joint positions over a window of time.


0.10.27 (2024-02-28)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added UI feature to start and stop animation recording in the stage when running an environment.
  To enable this feature, please pass the argument ``--disable_fabric`` to the environment script to allow
  USD read/write operations. Be aware that this will slow down the simulation.


0.10.26 (2024-02-26)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a viewport camera controller class to the :class:`isaaclab.envs.BaseEnv`. This is useful
  for applications where the user wants to render the viewport from different perspectives even when the
  simulation is running in headless mode.


0.10.25 (2024-02-26)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Ensures that all path arguments in :mod:`isaaclab.sim.utils` are cast to ``str``. Previously,
  we had handled path types as strings without casting.


0.10.24 (2024-02-26)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added tracking of contact time in the :class:`isaaclab.sensors.ContactSensor` class. Previously,
  only the air time was being tracked.
* Added contact force threshold, :attr:`isaaclab.sensors.ContactSensorCfg.force_threshold`, to detect
  when the contact sensor is in contact. Previously, this was set to hard-coded 1.0 in the sensor class.


0.10.23 (2024-02-21)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixes the order of size arguments in :meth:`isaaclab.terrains.height_field.random_uniform_terrain`. Previously, the function
  would crash if the size along x and y were not the same.


0.10.22 (2024-02-14)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed "divide by zero" bug in :class:`~isaaclab.sim.SimulationContext` when setting gravity vector.
  Now, it is correctly disabled when the gravity vector is set to zero.


0.10.21 (2024-02-12)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the printing of articulation joint information when the articulation has only one joint.
  Earlier, the function was performing a squeeze operation on the tensor, which caused an error when
  trying to index the tensor of shape (1,).


0.10.20 (2024-02-12)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Adds :attr:`isaaclab.sim.PhysxCfg.enable_enhanced_determinism` to enable improved
  determinism from PhysX. Please note this comes at the expense of performance.


0.10.19 (2024-02-08)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed environment closing so that articulations, objects, and sensors are cleared properly.


0.10.18 (2024-02-05)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Pinned :mod:`torch` version to 2.0.1 in the setup.py to keep parity version of :mod:`torch` supplied by
  Isaac 2023.1.1, and prevent version incompatibility between :mod:`torch` ==2.2 and
  :mod:`typing-extensions` ==3.7.4.3


0.10.17 (2024-02-02)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^^

* Fixed carb setting ``/app/livestream/enabled`` to be set as False unless live-streaming is specified
  by :class:`isaaclab.app.AppLauncher` settings. This fixes the logic of :meth:`SimulationContext.render`,
  which depended on the config in previous versions of Isaac defaulting to false for this setting.


0.10.16 (2024-01-29)
~~~~~~~~~~~~~~~~~~~~

Added
^^^^^^

* Added an offset parameter to the height scan observation term. This allows the user to specify the
  height offset of the scan from the tracked body. Previously it was hard-coded to be 0.5.


0.10.15 (2024-01-29)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed joint torque computation for implicit actuators. Earlier, the torque was always zero for implicit
  actuators. Now, it is computed approximately by applying the PD law.


0.10.14 (2024-01-22)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the tensor shape of :attr:`isaaclab.sensors.ContactSensorData.force_matrix_w`. Earlier, the reshaping
  led to a mismatch with the data obtained from PhysX.


0.10.13 (2024-01-15)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed running of environments with a single instance even if the :attr:`replicate_physics`` flag is set to True.


0.10.12 (2024-01-10)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed indexing of source and target frames in the :class:`isaaclab.sensors.FrameTransformer` class.
  Earlier, it always assumed that the source frame body is at index 0. Now, it uses the body index of the
  source frame to compute the transformation.

Deprecated
^^^^^^^^^^

* Renamed quantities in the :class:`isaaclab.sensors.FrameTransformerData` class to be more
  consistent with the terminology used in the asset classes. The following quantities are deprecated:

  * ``target_rot_w`` -> ``target_quat_w``
  * ``source_rot_w`` -> ``source_quat_w``
  * ``target_rot_source`` -> ``target_quat_source``


0.10.11 (2024-01-08)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed attribute error raised when calling the :class:`isaaclab.envs.mdp.TerrainBasedPositionCommand`
  command term.
* Added a dummy function in :class:`isaaclab.terrain.TerrainImporter` that returns environment
  origins as terrain-aware sampled targets. This function should be implemented by child classes based on
  the terrain type.


0.10.10 (2023-12-21)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed reliance on non-existent ``Viewport`` in :class:`isaaclab.sim.SimulationContext` when loading livestreaming
  by ensuring that the extension ``omni.kit.viewport.window`` is enabled in :class:`isaaclab.app.AppLauncher` when
  livestreaming is enabled


0.10.9 (2023-12-21)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed invalidation of physics views inside the asset and sensor classes. Earlier, they were left initialized
  even when the simulation was stopped. This caused issues when closing the application.


0.10.8 (2023-12-20)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the :class:`isaaclab.envs.mdp.actions.DifferentialInverseKinematicsAction` class
  to account for the offset pose of the end-effector.


0.10.7 (2023-12-19)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added a check to ray-cast and camera sensor classes to ensure that the sensor prim path does not
  have a regex expression at its leaf. For instance, ``/World/Robot/camera_.*`` is not supported
  for these sensor types. This behavior needs to be fixed in the future.


0.10.6 (2023-12-19)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for using articulations as visualization markers. This disables all physics APIs from
  the articulation and allows the user to use it as a visualization marker. It is useful for creating
  visualization markers for the end-effectors or base of the robot.

Fixed
^^^^^

* Fixed hiding of debug markers from secondary images when using the
  :class:`isaaclab.markers.VisualizationMarkers` class. Earlier, the properties were applied on
  the XForm prim instead of the Mesh prim.


0.10.5 (2023-12-18)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed test ``check_base_env_anymal_locomotion.py``, which
  previously called :func:`torch.jit.load` with the path to a policy (which would work
  for a local file), rather than calling
  :func:`isaaclab.utils.assets.read_file` on the path to get the file itself.


0.10.4 (2023-12-14)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed potentially breaking import of omni.kit.widget.toolbar by ensuring that
  if live-stream is enabled, then the :mod:`omni.kit.widget.toolbar`
  extension is loaded.

0.10.3 (2023-12-12)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the attribute :attr:`isaaclab.actuators.ActuatorNetMLPCfg.input_order`
  to specify the order of the input tensors to the MLP network.

Fixed
^^^^^

* Fixed computation of metrics for the velocity command term. Earlier, the norm was being computed
  over the entire batch instead of the last dimension.
* Fixed the clipping inside the :class:`isaaclab.actuators.DCMotor` class. Earlier, it was
  not able to handle the case when configured saturation limit was set to None.


0.10.2 (2023-12-12)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added a check in the simulation stop callback in the :class:`isaaclab.sim.SimulationContext` class
  to not render when an exception is raised. The while loop in the callback was preventing the application
  from closing when an exception was raised.


0.10.1 (2023-12-06)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added command manager class with terms defined by :class:`isaaclab.managers.CommandTerm`. This
  allow for multiple types of command generators to be used in the same environment.


0.10.0 (2023-12-04)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Modified the sensor and asset base classes to use the underlying PhysX views instead of Isaac Sim views.
  Using Isaac Sim classes led to a very high load time (of the order of minutes) when using a scene with
  many assets. This is because Isaac Sim supports USD paths which are slow and not required.

Added
^^^^^

* Added faster implementation of USD stage traversal methods inside the :class:`isaaclab.sim.utils` module.
* Added properties :attr:`isaaclab.assets.AssetBase.num_instances` and
  :attr:`isaaclab.sensor.SensorBase.num_instances` to obtain the number of instances of the asset
  or sensor in the simulation respectively.

Removed
^^^^^^^

* Removed dependencies on Isaac Sim view classes. It is no longer possible to use :attr:`root_view` and
  :attr:`body_view`. Instead use :attr:`root_physx_view` and :attr:`body_physx_view` to access the underlying
  PhysX views.


0.9.55 (2023-12-03)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the Nucleus directory path in the :attr:`isaaclab.utils.assets.NVIDIA_NUCLEUS_DIR`.
  Earlier, it was referring to the ``NVIDIA/Assets`` directory instead of ``NVIDIA``.


0.9.54 (2023-11-29)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed pose computation in the :class:`isaaclab.sensors.Camera` class to obtain them from XFormPrimView
  instead of using ``UsdGeomCamera.ComputeLocalToWorldTransform`` method. The latter is not updated correctly
  during GPU simulation.
* Fixed initialization of the annotator info in the class :class:`isaaclab.sensors.Camera`. Previously
  all dicts had the same memory address which caused all annotators to have the same info.
* Fixed the conversion of ``uint32`` warp arrays inside the :meth:`isaaclab.utils.array.convert_to_torch`
  method. PyTorch does not support this type, so it is converted to ``int32`` before converting to PyTorch tensor.
* Added render call inside :meth:`isaaclab.sim.SimulationContext.reset` to initialize Replicator
  buffers when the simulation is reset.


0.9.53 (2023-11-29)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the behavior of passing :obj:`None` to the :class:`isaaclab.actuators.ActuatorBaseCfg`
  class. Earlier, they were resolved to fixed default values. Now, they imply that the values are loaded
  from the USD joint drive configuration.

Added
^^^^^

* Added setting of joint armature and friction quantities to the articulation class.


0.9.52 (2023-11-29)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the warning print in :meth:`isaaclab.sim.utils.apply_nested` method
  to be more descriptive. Earlier, it was printing a warning for every instanced prim.
  Now, it only prints a warning if it could not apply the attribute to any of the prims.

Added
^^^^^

* Added the method :meth:`isaaclab.utils.assets.retrieve_file_path` to
  obtain the absolute path of a file on the Nucleus server or locally.

Fixed
^^^^^

* Fixed hiding of STOP button in the :class:`AppLauncher` class when running the
  simulation in headless mode.
* Fixed a bug with :meth:`isaaclab.sim.utils.clone` failing when the input prim path
  had no parent (example: "/Table").


0.9.51 (2023-11-29)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the :meth:`isaaclab.sensor.SensorBase.update` method to always recompute the buffers if
  the sensor is in visualization mode.

Added
^^^^^

* Added available entities to the error message when accessing a non-existent entity in the
  :class:`InteractiveScene` class.
* Added a warning message when the user tries to reference an invalid prim in the :class:`FrameTransformer` sensor.


0.9.50 (2023-11-28)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Hid the ``STOP`` button in the UI when running standalone Python scripts. This is to prevent
  users from accidentally clicking the button and stopping the simulation. They should only be able to
  play and pause the simulation from the UI.

Removed
^^^^^^^

* Removed :attr:`isaaclab.sim.SimulationCfg.shutdown_app_on_stop`. The simulation is always rendering
  if it is stopped from the UI. The user needs to close the window or press ``Ctrl+C`` to close the simulation.


0.9.49 (2023-11-27)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added an interface class, :class:`isaaclab.managers.ManagerTermBase`, to serve as the parent class
  for term implementations that are functional classes.
* Adapted all managers to support terms that are classes and not just functions clearer. This allows the user to
  create more complex terms that require additional state information.


0.9.48 (2023-11-24)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed initialization of drift in the :class:`isaaclab.sensors.RayCasterCamera` class.


0.9.47 (2023-11-24)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Automated identification of the root prim in the :class:`isaaclab.assets.RigidObject` and
  :class:`isaaclab.assets.Articulation` classes. Earlier, the root prim was hard-coded to
  the spawn prim path. Now, the class searches for the root prim under the spawn prim path.


0.9.46 (2023-11-24)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed a critical issue in the asset classes with writing states into physics handles.
  Earlier, the states were written over all the indices instead of the indices of the
  asset that were being updated. This caused the physics handles to refresh the states
  of all the assets in the scene, which is not desirable.


0.9.45 (2023-11-24)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`isaaclab.command_generators.UniformPoseCommandGenerator` to generate
  poses in the asset's root frame by uniformly sampling from a given range.


0.9.44 (2023-11-16)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added methods :meth:`reset` and :meth:`step` to the :class:`isaaclab.envs.BaseEnv`. This unifies
  the environment interface for simple standalone applications with the class.


0.9.43 (2023-11-16)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Replaced subscription of physics play and stop events in the :class:`isaaclab.assets.AssetBase` and
  :class:`isaaclab.sensors.SensorBase` classes with subscription to time-line play and stop events.
  This is to prevent issues in cases where physics first needs to perform mesh cooking and handles are not
  available immediately. For instance, with deformable meshes.


0.9.42 (2023-11-16)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed setting of damping values from the configuration for :class:`ActuatorBase` class. Earlier,
  the stiffness values were being set into damping when a dictionary configuration was passed to the
  actuator model.
* Added dealing with :class:`int` and :class:`float` values in the configurations of :class:`ActuatorBase`.
  Earlier, a type-error was thrown when integer values were passed to the actuator model.


0.9.41 (2023-11-16)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the naming and shaping issues in the binary joint action term.


0.9.40 (2023-11-09)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Simplified the manual initialization of Isaac Sim :class:`ArticulationView` class. Earlier, we basically
  copied the code from the Isaac Sim source code. Now, we just call their initialize method.

Changed
^^^^^^^

* Changed the name of attribute :attr:`default_root_state_w` to :attr:`default_root_state`. The latter is
  more correct since the data is actually in the local environment frame and not the simulation world frame.


0.9.39 (2023-11-08)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Changed the reference of private ``_body_view`` variable inside the :class:`RigidObject` class
  to the public ``body_view`` property. For a rigid object, the private variable is not defined.


0.9.38 (2023-11-07)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Upgraded the :class:`isaaclab.envs.RLTaskEnv` class to support Gym 0.29.0 environment definition.

Added
^^^^^

* Added computation of ``time_outs`` and ``terminated`` signals inside the termination manager. These follow the
  definition mentioned in `Gym 0.29.0 <https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/>`_.
* Added proper handling of observation and action spaces in the :class:`isaaclab.envs.RLTaskEnv` class.
  These now follow closely to how Gym VecEnv handles the spaces.


0.9.37 (2023-11-06)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed broken visualization in :mod:`isaaclab.sensors.FrameTramsformer` class by overwriting the
  correct ``_debug_vis_callback`` function.
* Moved the visualization marker configurations of sensors to their respective sensor configuration classes.
  This allows users to set these configurations from the configuration object itself.


0.9.36 (2023-11-03)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added explicit deleting of different managers in the :class:`isaaclab.envs.BaseEnv` and
  :class:`isaaclab.envs.RLTaskEnv` classes. This is required since deleting the managers
  is order-sensitive (many managers need to be deleted before the scene is deleted).


0.9.35 (2023-11-02)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the error: ``'str' object has no attribute '__module__'`` introduced by adding the future import inside the
  :mod:`isaaclab.utils.warp.kernels` module. Warp language does not support the ``__future__`` imports.


0.9.34 (2023-11-02)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added missing import of ``from __future__ import annotations`` in the :mod:`isaaclab.utils.warp`
  module. This is needed to have a consistent behavior across Python versions.


0.9.33 (2023-11-02)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the :class:`isaaclab.command_generators.NullCommandGenerator` class. Earlier,
  it was having a runtime error due to infinity in the resampling time range. Now, the class just
  overrides the parent methods to perform no operations.


0.9.32 (2023-11-02)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Renamed the :class:`isaaclab.envs.RLEnv` class to :class:`isaaclab.envs.RLTaskEnv` to
  avoid confusions in terminologies between environments and tasks.


0.9.31 (2023-11-02)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the :class:`isaaclab.sensors.RayCasterCamera` class, as a ray-casting based camera for
  "distance_to_camera", "distance_to_image_plane" and "normals" annotations. It has the same interface and
  functionalities as the USD Camera while it is on average 30% faster.


0.9.30 (2023-11-01)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added skipping of None values in the :class:`InteractiveScene` class when creating the scene from configuration
  objects. Earlier, it was throwing an error when the user passed a None value for a scene element.
* Added ``kwargs`` to the :class:`RLEnv` class to allow passing additional arguments from gym registry function.
  This is now needed since the registry function passes args beyond the ones specified in the constructor.


0.9.29 (2023-11-01)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the material path resolution inside the :class:`isaaclab.sim.converters.UrdfConverter` class.
  With Isaac Sim 2023.1, the material paths from the importer are always saved as absolute paths. This caused
  issues when the generated USD file was moved to a different location. The fix now resolves the material paths
  relative to the USD file location.


0.9.28 (2023-11-01)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the way the :func:`isaaclab.sim.spawners.from_files.spawn_ground_plane` function sets the
  height of the ground. Earlier, it was reading the height from the configuration object. Now, it expects the
  desired transformation as inputs to the function. This makes it consistent with the other spawner functions.


0.9.27 (2023-10-31)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Removed the default value of the argument ``camel_case`` in setters of USD attributes. This is to avoid
  confusion with the naming of the attributes in the USD file.

Fixed
^^^^^

* Fixed the selection of material prim in the :class:`isaaclab.sim.spawners.materials.spawn_preview_surface`
  method. Earlier, the created prim was being selected in the viewport which interfered with the selection of
  prims by the user.
* Updated :class:`isaaclab.sim.converters.MeshConverter` to use a different stage than the default stage
  for the conversion. This is to avoid the issue of the stage being closed when the conversion is done.


0.9.26 (2023-10-31)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the sensor implementation for :class:`isaaclab.sensors.FrameTransformer` class. Currently,
  it handles obtaining the transformation between two frames in the same articulation.


0.9.25 (2023-10-27)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the :mod:`isaaclab.envs.ui` module to put all the UI-related classes in one place. This currently
  implements the :class:`isaaclab.envs.ui.BaseEnvWindow` and :class:`isaaclab.envs.ui.RLEnvWindow`
  classes. Users can inherit from these classes to create their own UI windows.
* Added the attribute :attr:`isaaclab.envs.BaseEnvCfg.ui_window_class_type` to specify the UI window class
  to be used for the environment. This allows the user to specify their own UI window class to be used for the
  environment.


0.9.24 (2023-10-27)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the behavior of setting up debug visualization for assets, sensors and command generators.
  Earlier it was raising an error if debug visualization was not enabled in the configuration object.
  Now it checks whether debug visualization is implemented and only sets up the callback if it is
  implemented.


0.9.23 (2023-10-27)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed a typo in the :class:`AssetBase` and :class:`SensorBase` that effected the class destructor.
  Earlier, a tuple was being created in the constructor instead of the actual object.


0.9.22 (2023-10-26)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a :class:`isaaclab.command_generators.NullCommandGenerator` class for no command environments.
  This is easier to work with than having checks for :obj:`None` in the command generator.

Fixed
^^^^^

* Moved the randomization manager to the :class:`isaaclab.envs.BaseEnv` class with the default
  settings to reset the scene to the defaults specified in the configurations of assets.
* Moved command generator to the :class:`isaaclab.envs.RlEnv` class to have all task-specification
  related classes in the same place.


0.9.21 (2023-10-26)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Decreased the priority of callbacks in asset and sensor base classes. This may help in preventing
  crashes when warm starting the simulation.
* Fixed no rendering mode when running the environment from the GUI. Earlier the function
  :meth:`SimulationContext.set_render_mode` was erroring out.


0.9.20 (2023-10-25)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Changed naming in :class:`isaaclab.sim.SimulationContext.RenderMode` to use ``NO_GUI_OR_RENDERING``
  and ``NO_RENDERING`` instead of ``HEADLESS`` for clarity.
* Changed :class:`isaaclab.sim.SimulationContext` to be capable of handling livestreaming and
  offscreen rendering.
* Changed :class:`isaaclab.app.AppLauncher` envvar ``VIEWPORT_RECORD`` to the more descriptive
  ``OFFSCREEN_RENDER``.


0.9.19 (2023-10-25)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Gym observation and action spaces for the :class:`isaaclab.envs.RLEnv` class.


0.9.18 (2023-10-23)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Created :class:`isaaclab.sim.converters.asset_converter.AssetConverter` to serve as a base
  class for all asset converters.
* Added :class:`isaaclab.sim.converters.mesh_converter.MeshConverter` to handle loading and conversion
  of mesh files (OBJ, STL and FBX) into USD format.
* Added script ``convert_mesh.py`` to ``source/tools`` to allow users to convert a mesh to USD via command line arguments.

Changed
^^^^^^^

* Renamed the submodule :mod:`isaaclab.sim.loaders` to :mod:`isaaclab.sim.converters` to be more
  general with the functionality of the module.
* Updated ``check_instanceable.py`` script to convert relative paths to absolute paths.


0.9.17 (2023-10-22)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added setters and getters for term configurations in the :class:`RandomizationManager`, :class:`RewardManager`
  and :class:`TerminationManager` classes. This allows the user to modify the term configurations after the
  manager has been created.
* Added the method :meth:`compute_group` to the :class:`isaaclab.managers.ObservationManager` class to
  compute the observations for only a given group.
* Added the curriculum term for modifying reward weights after certain environment steps.


0.9.16 (2023-10-22)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for keyword arguments for terms in the :class:`isaaclab.managers.ManagerBase`.

Fixed
^^^^^

* Fixed resetting of buffers in the :class:`TerminationManager` class. Earlier, the values were being set
  to ``0.0`` instead of ``False``.


0.9.15 (2023-10-22)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added base yaw heading and body acceleration into :class:`isaaclab.assets.RigidObjectData` class.
  These quantities are computed inside the :class:`RigidObject` class.

Fixed
^^^^^

* Fixed the :meth:`isaaclab.assets.RigidObject.set_external_force_and_torque` method to correctly
  deal with the body indices.
* Fixed a bug in the :meth:`isaaclab.utils.math.wrap_to_pi` method to prevent self-assignment of
  the input tensor.


0.9.14 (2023-10-21)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added 2-D drift (i.e. along x and y) to the :class:`isaaclab.sensors.RayCaster` class.
* Added flags to the :class:`isaaclab.sensors.ContactSensorCfg` to optionally obtain the
  sensor origin and air time information. Since these are not required by default, they are
  disabled by default.

Fixed
^^^^^

* Fixed the handling of contact sensor history buffer in the :class:`isaaclab.sensors.ContactSensor` class.
  Earlier, the buffer was not being updated correctly.


0.9.13 (2023-10-20)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the issue with double :obj:`Ellipsis` when indexing tensors with multiple dimensions.
  The fix now uses :obj:`slice(None)` instead of :obj:`Ellipsis` to index the tensors.


0.9.12 (2023-10-18)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed bugs in actuator model implementation for actuator nets. Earlier the DC motor clipping was not working.
* Fixed bug in applying actuator model in the :class:`isaaclab.asset.Articulation` class. The new
  implementation caches the outputs from explicit actuator model into the ``joint_pos_*_sim`` buffer to
  avoid feedback loops in the tensor operation.


0.9.11 (2023-10-17)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the support for semantic tags into the :class:`isaaclab.sim.spawner.SpawnerCfg` class. This allows
  the user to specify the semantic tags for a prim when spawning it into the scene. It follows the same format as
  Omniverse Replicator.


0.9.10 (2023-10-16)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``--livestream`` and ``--ros`` CLI args to :class:`isaaclab.app.AppLauncher` class.
* Added a static function :meth:`isaaclab.app.AppLauncher.add_app_launcher_args`, which
  appends the arguments needed for :class:`isaaclab.app.AppLauncher` to the argument parser.

Changed
^^^^^^^

* Within :class:`isaaclab.app.AppLauncher`, removed ``REMOTE_DEPLOYMENT`` env-var processing
  in the favor of ``HEADLESS`` and ``LIVESTREAM`` env-vars. These have clearer uses and better parity
  with the CLI args.


0.9.9 (2023-10-12)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the property :attr:`isaaclab.assets.Articulation.is_fixed_base` to the articulation class to
  check if the base of the articulation is fixed or floating.
* Added the task-space action term corresponding to the differential inverse-kinematics controller.

Fixed
^^^^^

* Simplified the :class:`isaaclab.controllers.DifferentialIKController` to assume that user provides the
  correct end-effector poses and Jacobians. Earlier it was doing internal frame transformations which made the
  code more complicated and error-prone.


0.9.8 (2023-09-30)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the boundedness of class objects that register callbacks into the simulator.
  These include devices, :class:`AssetBase`, :class:`SensorBase` and :class:`CommandGenerator`.
  The fix ensures that object gets deleted when the user deletes the object.


0.9.7 (2023-09-26)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Modified the :class:`isaaclab.markers.VisualizationMarkers` to use the
  :class:`isaaclab.sim.spawner.SpawnerCfg` class instead of their
  own configuration objects. This makes it consistent with the other ways to spawn assets in the scene.

Added
^^^^^

* Added the method :meth:`copy` to configclass to allow copying of configuration objects.


0.9.6 (2023-09-26)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Changed class-level configuration classes to refer to class types using ``class_type`` attribute instead
  of ``cls`` or ``cls_name``.


0.9.5 (2023-09-25)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added future import of ``annotations`` to have a consistent behavior across Python versions.
* Removed the type-hinting from docstrings to simplify maintenance of the documentation. All type-hints are
  now in the code itself.


0.9.4 (2023-08-29)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`isaaclab.scene.InteractiveScene`, as the central scene unit that contains all entities
  that are part of the simulation. These include the terrain, sensors, articulations, rigid objects etc.
  The scene groups the common operations of these entities and allows to access them via their unique names.
* Added :mod:`isaaclab.envs` module that contains environment definitions that encapsulate the different
  general (scene, action manager, observation manager) and RL-specific (reward and termination manager) managers.
* Added :class:`isaaclab.managers.SceneEntityCfg` to handle which scene elements are required by the
  manager's terms. This allows the manager to parse useful information from the scene elements, such as the
  joint and body indices, and pass them to the term.
* Added :class:`isaaclab.sim.SimulationContext.RenderMode` to handle different rendering modes based on
  what the user wants to update (viewport, cameras, or UI elements).

Fixed
^^^^^

* Fixed the :class:`isaaclab.command_generators.CommandGeneratorBase` to register a debug visualization
  callback similar to how sensors and robots handle visualization.


0.9.3 (2023-08-23)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Enabled the `faulthander <https://docs.python.org/3/library/faulthandler.html>`_ to catch segfaults and print
  the stack trace. This is enabled by default in the :class:`isaaclab.app.AppLauncher` class.

Fixed
^^^^^

* Re-added the :mod:`isaaclab.utils.kit` to the ``compat`` directory and fixed all the references to it.
* Fixed the deletion of Replicator nodes for the :class:`isaaclab.sensors.Camera` class. Earlier, the
  Replicator nodes were not being deleted when the camera was deleted. However, this does not prevent the random
  crashes that happen when the camera is deleted.
* Fixed the :meth:`isaaclab.utils.math.convert_quat` to support both numpy and torch tensors.

Changed
^^^^^^^

* Renamed all the scripts inside the ``test`` directory to follow the convention:

  * ``test_<module_name>.py``: Tests for the module ``<module_name>`` using unittest.
  * ``check_<module_name>``: Check for the module ``<module_name>`` using python main function.


0.9.2 (2023-08-22)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the ability to color meshes in the :class:`isaaclab.terrain.TerrainGenerator` class. Currently,
  it only supports coloring the mesh randomly (``"random"``), based on the terrain height (``"height"``), and
  no coloring (``"none"``).

Fixed
^^^^^

* Modified the :class:`isaaclab.terrain.TerrainImporter` class to configure visual and physics materials
  based on the configuration object.


0.9.1 (2023-08-18)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Introduced three different rotation conventions in the :class:`isaaclab.sensors.Camera` class. These
  conventions are:

  * ``opengl``: the camera is looking down the -Z axis with the +Y axis pointing up
  * ``ros``: the camera is looking down the +Z axis with the +Y axis pointing down
  * ``world``: the camera is looking along the +X axis with the -Z axis pointing down

  These can be used to declare the camera offset in :class:`isaaclab.sensors.CameraCfg.OffsetCfg` class
  and in :meth:`isaaclab.sensors.Camera.set_world_pose` method. Additionally, all conventions are
  saved to :class:`isaaclab.sensors.CameraData` class for easy access.

Changed
^^^^^^^

* Adapted all the sensor classes to follow a structure similar to the :class:`isaaclab.assets.AssetBase`.
  Hence, the spawning and initialization of sensors manually by the users is avoided.
* Removed the :meth:`debug_vis` function since that this functionality is handled by a render callback automatically
  (based on the passed configuration for the :class:`isaaclab.sensors.SensorBaseCfg.debug_vis` flag).


0.9.0 (2023-08-18)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Introduces a new set of asset interfaces. These interfaces simplify the spawning of assets into the scene
  and initializing the physics handle by putting that inside post-startup physics callbacks. With this, users
  no longer need to worry about the :meth:`spawn` and :meth:`initialize` calls.
* Added utility methods to :mod:`isaaclab.utils.string` module that resolve regex expressions based
  on passed list of target keys.

Changed
^^^^^^^

* Renamed all references of joints in an articulation from "dof" to "joint". This makes it consistent with the
  terminology used in robotics.

Deprecated
^^^^^^^^^^

* Removed the previous modules for objects and robots. Instead the :class:`Articulation` and :class:`RigidObject`
  should be used.


0.8.12 (2023-08-18)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added other properties provided by ``PhysicsScene`` to the :class:`isaaclab.sim.SimulationContext`
  class to allow setting CCD, solver iterations, etc.
* Added commonly used functions to the :class:`SimulationContext` class itself to avoid having additional
  imports from Isaac Sim when doing simple tasks such as setting camera view or retrieving the simulation settings.

Fixed
^^^^^

* Switched the notations of default buffer values in :class:`isaaclab.sim.PhysxCfg` from multiplication
  to scientific notation to avoid confusion with the values.


0.8.11 (2023-08-18)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Adds utility functions and configuration objects in the :mod:`isaaclab.sim.spawners`
  to create the following prims in the scene:

  * :mod:`isaaclab.sim.spawners.from_file`: Create a prim from a USD/URDF file.
  * :mod:`isaaclab.sim.spawners.shapes`: Create USDGeom prims for shapes (box, sphere, cylinder, capsule, etc.).
  * :mod:`isaaclab.sim.spawners.materials`: Create a visual or physics material prim.
  * :mod:`isaaclab.sim.spawners.lights`: Create a USDLux prim for different types of lights.
  * :mod:`isaaclab.sim.spawners.sensors`: Create a USD prim for supported sensors.

Changed
^^^^^^^

* Modified the :class:`SimulationContext` class to take the default physics material using the material spawn
  configuration object.


0.8.10 (2023-08-17)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added methods for defining different physics-based schemas in the :mod:`isaaclab.sim.schemas` module.
  These methods allow creating the schema if it doesn't exist at the specified prim path and modify
  its properties based on the configuration object.


0.8.9 (2023-08-09)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Moved the :class:`isaaclab.asset_loader.UrdfLoader` class to the :mod:`isaaclab.sim.loaders`
  module to make it more accessible to the user.


0.8.8 (2023-08-09)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added configuration classes and functions for setting different physics-based schemas in the
  :mod:`isaaclab.sim.schemas` module. These allow modifying properties of the physics solver
  on the asset using configuration objects.


0.8.7 (2023-08-03)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added support for `__post_init__ <https://docs.python.org/3/library/dataclasses.html#post-init-processing>`_ in
  the :class:`isaaclab.utils.configclass` decorator.


0.8.6 (2023-08-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for callable classes in the :class:`isaaclab.managers.ManagerBase`.


0.8.5 (2023-08-03)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the :class:`isaaclab.markers.Visualizationmarkers` class so that the markers are not visible in camera rendering mode.

Changed
^^^^^^^

* Simplified the creation of the point instancer in the :class:`isaaclab.markers.Visualizationmarkers` class. It now creates a new
  prim at the next available prim path if a prim already exists at the given path.


0.8.4 (2023-08-02)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the :class:`isaaclab.sim.SimulationContext` class to the :mod:`isaaclab.sim` module.
  This class inherits from the :class:`isaacsim.core.api.simulation_context.SimulationContext` class and adds
  the ability to create a simulation context from a configuration object.


0.8.3 (2023-08-02)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Moved the :class:`ActuatorBase` class to the :mod:`isaaclab.actuators.actuator_base` module.
* Renamed the :mod:`isaaclab.actuators.actuator` module to :mod:`isaaclab.actuators.actuator_pd`
  to make it more explicit that it contains the PD actuator models.


0.8.2 (2023-08-02)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Cleaned up the :class:`isaaclab.terrain.TerrainImporter` class to take all the parameters from the configuration
  object. This makes it consistent with the other classes in the package.
* Moved the configuration classes for terrain generator and terrain importer into separate files to resolve circular
  dependency issues.


0.8.1 (2023-08-02)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added a hack into :class:`isaaclab.app.AppLauncher` class to remove Isaac Lab packages from the path before launching
  the simulation application. This prevents the warning messages that appears when the user launches the ``SimulationApp``.

Added
^^^^^

* Enabled necessary viewport extensions in the :class:`isaaclab.app.AppLauncher` class itself if ``VIEWPORT_ENABLED``
  flag is true.


0.8.0 (2023-07-26)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the :class:`ActionManager` class to the :mod:`isaaclab.managers` module to handle actions in the
  environment through action terms.
* Added contact force history to the :class:`isaaclab.sensors.ContactSensor` class. The history is stored
  in the ``net_forces_w_history`` attribute of the sensor data.

Changed
^^^^^^^

* Implemented lazy update of buffers in the :class:`isaaclab.sensors.SensorBase` class. This allows the user
  to update the sensor data only when required, i.e. when the data is requested by the user. This helps avoid double
  computation of sensor data when a reset is called in the environment.

Deprecated
^^^^^^^^^^

* Removed the support for different backends in the sensor class. We only use Pytorch as the backend now.
* Removed the concept of actuator groups. They are now handled by the :class:`isaaclab.managers.ActionManager`
  class. The actuator models are now directly handled by the robot class itself.


0.7.4 (2023-07-26)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the behavior of the :class:`isaaclab.terrains.TerrainImporter` class. It now expects the terrain
  type to be specified in the configuration object. This allows the user to specify everything in the configuration
  object and not have to do an explicit call to import a terrain.

Fixed
^^^^^

* Fixed setting of quaternion orientations inside the :class:`isaaclab.markers.Visualizationmarkers` class.
  Earlier, the orientation was being set into the point instancer in the wrong order (``wxyz`` instead of ``xyzw``).


0.7.3 (2023-07-25)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the issue with multiple inheritance in the :class:`isaaclab.utils.configclass` decorator.
  Earlier, if the inheritance tree was more than one level deep and the lowest level configuration class was
  not updating its values from the middle level classes.


0.7.2 (2023-07-24)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the method :meth:`replace` to the :class:`isaaclab.utils.configclass` decorator to allow
  creating a new configuration object with values replaced from keyword arguments. This function internally
  calls the `dataclasses.replace <https://docs.python.org/3/library/dataclasses.html#dataclasses.replace>`_.

Fixed
^^^^^

* Fixed the handling of class types as member values in the :meth:`isaaclab.utils.configclass`. Earlier it was
  throwing an error since class types were skipped in the if-else block.


0.7.1 (2023-07-22)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the :class:`TerminationManager`, :class:`CurriculumManager`, and :class:`RandomizationManager` classes
  to the :mod:`isaaclab.managers` module to handle termination, curriculum, and randomization respectively.


0.7.0 (2023-07-22)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Created a new :mod:`isaaclab.managers` module for all the managers related to the environment / scene.
  This includes the :class:`isaaclab.managers.ObservationManager` and :class:`isaaclab.managers.RewardManager`
  classes that were previously in the :mod:`isaaclab.utils.mdp` module.
* Added the :class:`isaaclab.managers.ManagerBase` class to handle the creation of managers.
* Added configuration classes for :class:`ObservationTermCfg` and :class:`RewardTermCfg` to allow easy creation of
  observation and reward terms.

Changed
^^^^^^^

* Changed the behavior of :class:`ObservationManager` and :class:`RewardManager` classes to accept the key ``func``
  in each configuration term to be a callable. This removes the need to inherit from the base class
  and allows more reusability of the functions across different environments.
* Moved the old managers to the :mod:`isaaclab.compat.utils.mdp` module.
* Modified the necessary scripts to use the :mod:`isaaclab.compat.utils.mdp` module.


0.6.2 (2023-07-21)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the :mod:`isaaclab.command_generators` to generate different commands based on the desired task.
  It allows the user to generate commands for different tasks in the same environment without having to write
  custom code for each task.


0.6.1 (2023-07-16)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the :meth:`isaaclab.utils.math.quat_apply_yaw` to compute the yaw quaternion correctly.

Added
^^^^^

* Added functions to convert string and callable objects in :mod:`isaaclab.utils.string`.


0.6.0 (2023-07-16)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the argument :attr:`sort_keys` to the :meth:`isaaclab.utils.io.yaml.dump_yaml` method to allow
  enabling/disabling of sorting of keys in the output yaml file.

Fixed
^^^^^

* Fixed the ordering of terms in :mod:`isaaclab.utils.configclass` to be consistent in the order in which
  they are defined. Previously, the ordering was done alphabetically which made it inconsistent with the order in which
  the parameters were defined.

Changed
^^^^^^^

* Changed the default value of the argument :attr:`sort_keys` in the :meth:`isaaclab.utils.io.yaml.dump_yaml`
  method to ``False``.
* Moved the old config classes in :mod:`isaaclab.utils.configclass` to
  :mod:`isaaclab.compat.utils.configclass` so that users can still run their old code where alphabetical
  ordering was used.


0.5.0 (2023-07-04)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a generalized :class:`isaaclab.sensors.SensorBase` class that leverages the ideas of views to
  handle multiple sensors in a single class.
* Added the classes :class:`isaaclab.sensors.RayCaster`, :class:`isaaclab.sensors.ContactSensor`,
  and :class:`isaaclab.sensors.Camera` that output a batched tensor of sensor data.

Changed
^^^^^^^

* Renamed the parameter ``sensor_tick`` to ``update_freq`` to make it more intuitive.
* Moved the old sensors in :mod:`isaaclab.sensors` to :mod:`isaaclab.compat.sensors`.
* Modified the standalone scripts to use the :mod:`isaaclab.compat.sensors` module.


0.4.4 (2023-07-05)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the :meth:`isaaclab.terrains.trimesh.utils.make_plane` method to handle the case when the
  plane origin does not need to be centered.
* Added the :attr:`isaaclab.terrains.TerrainGeneratorCfg.seed` to make generation of terrains reproducible.
  The default value is ``None`` which means that the seed is not set.

Changed
^^^^^^^

* Changed the saving of ``origins`` in :class:`isaaclab.terrains.TerrainGenerator` class to be in CSV format
  instead of NPY format.


0.4.3 (2023-06-28)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the :class:`isaaclab.markers.PointInstancerMarker` class that wraps around
  `UsdGeom.PointInstancer <https://graphics.pixar.com/usd/dev/api/class_usd_geom_point_instancer.html>`_
  to directly work with torch and numpy arrays.

Changed
^^^^^^^

* Moved the old markers in :mod:`isaaclab.markers` to :mod:`isaaclab.compat.markers`.
* Modified the standalone scripts to use the :mod:`isaaclab.compat.markers` module.


0.4.2 (2023-06-28)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the sub-module :mod:`isaaclab.terrains` to allow procedural generation of terrains and supporting
  importing of terrains from different sources (meshes, usd files or default ground plane).


0.4.1 (2023-06-27)
~~~~~~~~~~~~~~~~~~

* Added the :class:`isaaclab.app.AppLauncher` class to allow controlled instantiation of
  the SimulationApp and extension loading for remote deployment and ROS bridges.

Changed
^^^^^^^

* Modified all standalone scripts to use the :class:`isaaclab.app.AppLauncher` class.


0.4.0 (2023-05-27)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a helper class :class:`isaaclab.asset_loader.UrdfLoader` that converts a URDF file to instanceable USD
  file based on the input configuration object.


0.3.2 (2023-04-27)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added safe-printing of functions while using the :meth:`isaaclab.utils.dict.print_dict` function.


0.3.1 (2023-04-23)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a modified version of ``lula_franka_gen.urdf`` which includes an end-effector frame.
* Added a standalone script ``play_rmpflow.py`` to show RMPFlow controller.

Fixed
^^^^^

* Fixed the splitting of commands in the :meth:`ActuatorGroup.compute` method. Earlier it was reshaping the
  commands to the shape ``(num_actuators, num_commands)`` which was causing the commands to be split incorrectly.
* Fixed the processing of actuator command in the :meth:`RobotBase._process_actuators_cfg` to deal with multiple
  command types when using "implicit" actuator group.

0.3.0 (2023-04-20)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added the destructor to the keyboard devices to unsubscribe from carb.

Added
^^^^^

* Added the :class:`Se2Gamepad` and :class:`Se3Gamepad` for gamepad teleoperation support.


0.2.8 (2023-04-10)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed bugs in :meth:`axis_angle_from_quat` in the ``isaaclab.utils.math`` to handle quaternion with negative w component.
* Fixed bugs in :meth:`subtract_frame_transforms` in the ``isaaclab.utils.math`` by adding the missing final rotation.


0.2.7 (2023-04-07)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed repetition in applying mimic multiplier for "p_abs" in the :class:`GripperActuatorGroup` class.
* Fixed bugs in :meth:`reset_buffers` in the :class:`RobotBase` and :class:`LeggedRobot` classes.

0.2.6 (2023-03-16)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the :class:`CollisionPropertiesCfg` to rigid/articulated object and robot base classes.
* Added the :class:`PhysicsMaterialCfg` to the :class:`SingleArm` class for tool sites.

Changed
^^^^^^^

* Changed the default control mode of the :obj:`PANDA_HAND_MIMIC_GROUP_CFG` to be from ``"v_abs"`` to ``"p_abs"``.
  Using velocity control for the mimic group can cause the hand to move in a jerky manner.


0.2.5 (2023-03-08)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the indices used for the Jacobian and dynamics quantities in the :class:`MobileManipulator` class.


0.2.4 (2023-03-04)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`apply_nested_physics_material` to the ``isaaclab.utils.kit``.
* Added the :meth:`sample_cylinder` to sample points from a cylinder's surface.
* Added documentation about the issue in using instanceable asset as markers.

Fixed
^^^^^

* Simplified the physics material application in the rigid object and legged robot classes.

Removed
^^^^^^^

* Removed the ``geom_prim_rel_path`` argument in the :class:`RigidObjectCfg.MetaInfoCfg` class.


0.2.3 (2023-02-24)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the end-effector body index used for getting the Jacobian in the :class:`SingleArm` and :class:`MobileManipulator` classes.


0.2.2 (2023-01-27)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the :meth:`set_world_pose_ros` and :meth:`set_world_pose_from_view` in the :class:`Camera` class.

Deprecated
^^^^^^^^^^

* Removed the :meth:`set_world_pose_from_ypr` method from the :class:`Camera` class.


0.2.1 (2023-01-26)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the :class:`Camera` class to support different fisheye projection types.


0.2.0 (2023-01-25)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for warp backend in camera utilities.
* Extended the ``play_camera.py`` with ``--gpu`` flag to use GPU replicator backend.

0.1.1 (2023-01-24)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed setting of physics material on the ground plane when using :meth:`isaaclab.utils.kit.create_ground_plane` function.


0.1.0 (2023-01-17)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Initial release of the extension with experimental API.
* Available robot configurations:

  * **Quadrupeds:** Unitree A1, ANYmal B, ANYmal C
  * **Single-arm manipulators:** Franka Emika arm, UR5
  * **Mobile manipulators:** Clearpath Ridgeback with Franka Emika arm or UR5
