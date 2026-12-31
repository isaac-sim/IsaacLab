Changelog
---------

.. towncrier release notes start

18.0.2 (2026-12-31)
~~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed ``RigidObjectCollection.reshape_data_to_view_2d``. To flatten a Warp array in body-major order,
  use ``wp.clone(data.transpose(), device=device).flatten()``.

Fixed
^^^^^

* Fixed acceleration spikes after velocity writes. OVPhysX reports the last solver acceleration until the next
  physics step. To include a prescribed velocity jump, difference velocities across the write and divide by elapsed time.
  Read ``body_com_acc_w`` again after stepping to refresh a previously returned view.
* Fixed body ordering in rigid object collections when the body count matches a tensor's component count.
  Partial state writes now preserve the other bodies in each selected environment.
* Fixed frame views and :func:`~isaaclab_ov.cloner.ovphysx_replicate` to use the simulation that owns their USD stage.


18.0.1 (2026-12-30)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``ISAACLAB_OVRTX_LOG_FILE`` to set the default renderer log path per process without changing
  the temporary directory shared by asset downloads. An explicit ``log_file_path`` takes precedence.
* Added ``OVRTX_SHADER_CACHE_SEED`` to let concurrent renderer processes start from a shared, read-only
  shader snapshot. An explicit ``OVRTX_SHADER_CACHE_PATH`` still selects a writable cache.


18.0.0 (2026-12-29)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Replaced the static mode setters on ``OVRTXRendererCfg`` with
  ``RtxRenderSettingsCfg`` for use in ``CameraCfg.render_settings``.
  Isaac Lab 3.3 will remove support for legacy USD setting dictionaries in cameras and Newton viewers.
* OVRTX automatically skips color shading for data-only camera outputs, including depth and segmentation.
  RGB and RGBA retain path-traced lighting by default. Simple-shading outputs still select Minimal.
* **Breaking:** Removed ``isaaclab_ov.app.OvrtxLauncher``. Launch registers schemas automatically.
  Launch validates rendering GPUs, stage ownership and camera modes before native initialization.
* OVRTX cameras and OVXR sessions now use the same native engine implementation.
  Both check the process GPU selection before startup and retain separate scene resources.
  Native scenes assign environment and light visibility during cloning, including copies deferred for physics.


17.0.0 (2026-12-25)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Exposed repeated authored body names in public articulation queries. Use asset-relative paths such as
  ``./gripper/base_link`` in place of generated suffixes. Raw names remained available in ``backend_body_names``.


16.0.0 (2026-12-23)
~~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* **Breaking:** Removed ``OVRTXRenderer.update_lidar``. Use ``update_sensor_pose`` with the same lidar path,
  positions, and orientations. For keyword calls, rename ``data_path=`` to ``render_data=``.


15.0.1 (2026-12-22)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Removed the extra renderer step before the first camera or lidar capture when using legacy OVRTX with GPU transforms.


15.0.0 (2026-12-19)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Renamed ``OVRTXRenderer.update_camera`` to ``update_sensor_pose`` and removed its intrinsics argument.
  Pass calibration separately to ``update_sensor_intrinsics`` (formerly ``update_camera_intrinsics``)
  with ``ProxyArray`` wrappers for both the intrinsic matrices and physical projection parameters.
* Updated the OVRTX renderer to use ``SimulationContext.get_visualization_dt()``.

Fixed
^^^^^

* Advanced OVRTX camera sensor clocks and temporal effects using elapsed physics simulation time.
  Camera renderers sharing an engine now measure the first interval from engine creation and subsequent
  intervals from the previous camera submission, independently of visualization.


14.0.2 (2026-12-18)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed OVStage 1.0 ordinal conflicts by coalescing camera poses per prim and skipping duplicate registration writes.
* Cleared stale OVPhysX contacts between G1 demonstrations and when replaying with
  ``--reset_sim_buffer_each_episode``. Ordinary resets retain camera and contact bindings.
* Fixed startup, stage attachment and detachment, cloning, and gravity updates with the OvPhysX 1.0
  configuration and operation APIs while retaining support for earlier task-based runtimes.


14.0.1 (2026-12-17)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed renderer startup with OVRTX 1.0 builds that select the simulation's CUDA device through global initialization.


14.0.0 (2026-12-16)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Consolidated camera submission into ``OVRTXRenderer.render(*paths)``.
  Call ``render(path)`` for one camera and replace ``render_batch(paths)`` with ``render(*paths)`` for a collection.
* **Breaking:** Replaced ``create_lidar_render_data(cfg, paths, num_envs)`` with
  ``create_render_data(spec, data_path=path)`` for OVRTX lidar registration. Pass a ``SensorRenderSpec`` with a
  lidar configuration and use the registered path for ``update_lidar``, ``render_lidar``, and ``cleanup``.
* Updated OVRTX camera registration to use ``SensorRenderSpec`` and its ``prim_paths`` field.

Fixed
^^^^^

* Fixed the OVRTX renderer hanging on the first frame when dense debug markers, such as ray-caster hits, are
  visible. Marker instances were authored one prim at a time, which recomposed the stage on every prim; they are
  now written in one USD change block.
* Fixed :class:`~isaaclab_ov.assets.RigidObject` and :class:`~isaaclab_ov.assets.RigidObjectCollection`
  raising a ``Long`` tensor error on the first reset when :attr:`~isaaclab.sim.SimulationCfg.gravity`
  held integer components such as ``(0, 0, 0)``.
* Skip direct velocity writes to kinematic bodies in OVPhysX rigid objects and collections, including native replicas.


13.4.0 (2026-12-15)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_ov.renderers.OVRTXLidarCfg.return_processing_mode` for the LidarWpm return processing pipeline.

Fixed
^^^^^

* Fixed an OVRTX lidar issue where lidars in one render product shared a Vulkan storage buffer that could exceed
  the shader-access range of about 4 GiB by splitting them into smaller groups before the first capture.
* Fixed slow OVPhysX startup with ray casters and other frame views. A frame view now binds only the bodies it
  tracks. Previously it mapped into the scene-data publication, which named every body in every environment.
* Fixed OVPhysX views re-reading every environment's path from the previous binding, and re-checking its order,
  for each further binding of the same body family.
* Fixed slow OVPhysX startup at high environment counts. The exported stage now has environment isolation
  groups only for the worlds OVPhysX imports from USD; native copies keep their source's group and stay
  apart by environment ID.


13.3.0 (2026-12-12)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added opt-in ``ovd_recording_capable`` to :class:`~isaaclab_ov.physics.OvPhysxCfg` for
  live OVD start and stop with the native OVPhysX handle.
* Added :meth:`~isaaclab_ov.assets.Articulation.invalidate_state_mask` and
  :meth:`~isaaclab_ov.assets.RigidObject.invalidate_state_mask`.
* Added :func:`~isaaclab_ov.envs.mdp.events.write_material_properties`, which writes the materials of rows of a
  material binding and keeps the stiffness of compliant contacts, for
  :class:`~isaaclab_ov.envs.mdp.events.randomize_rigid_body_material`, and
  :class:`~isaaclab_ov.envs.mdp.events.RigidBodyMaterialWriter`, which writes the materials of an asset in the masked
  worlds.

Fixed
^^^^^

* Fixed the root state writers of :class:`~isaaclab_ov.assets.Articulation` and
  :class:`~isaaclab_ov.assets.RigidObject` refreshing their cached root state from the simulation before writing
  it. A stale cache overwrote the input when it was the asset's own data buffer, and the refresh cost a read.


13.2.0 (2026-12-11)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.log_to_terminal` to print all native OVRTX messages to the
  terminal.
* Added scene collision-group compilation to full-stage OVPhysX imports. Isolation-only scenes retain
  native environment IDs and USD groups, including heterogeneous cloning. A scene collision filter, or
  authored groups combined with environment isolation, selects full-stage import and logs a warning.
* Added :attr:`~isaaclab_ov.physics.OvPhysxBackendCfg.use_environment_ids` to select native GPU clone IDs for
  environment isolation.

Changed
^^^^^^^

* **Breaking:** Changed the OVPhysX assets and sensors and the ``OVRTXLidar`` sensor to take the
  simulation they belong to as a required constructor argument, ``Articulation(cfg, sim)``.
* Changed the render product split search to log a warning after each failed try of the first frame. A try can take
  many seconds, so the warning says that the renderer errors before it are expected and names the layout that the
  search tries next. The warning after a successful split no longer repeats the failure.
* Changed the OVRTX renderer to print only fatal native messages to the terminal. The other messages stay in the log
  file at :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.log_file_path`, which the error about a failed frame and the
  warning about smaller render products name.

Deprecated
^^^^^^^^^^

* Deprecated :class:`~isaaclab_ov.sim.schemas.PhysxFixedTendonPropertiesCfg` and its ``FixedTendonPropertiesCfg``
  alias in favor of :class:`~isaaclab_ov.sim.schemas.PhysxTendonAxisRootCfg` in the spawner's
  ``fixed_tendons_props`` slot. They will be removed in 3.2.
* Deprecated :class:`~isaaclab_ov.sim.schemas.PhysxSpatialTendonPropertiesCfg` and its
  ``SpatialTendonPropertiesCfg`` alias in favor of :class:`~isaaclab_ov.sim.schemas.PhysxTendonAttachmentRootCfg`
  in the spawner's ``spatial_tendons_props`` slot. They will be removed in 3.2.

Removed
^^^^^^^

* **Breaking:** Removed ``OvPhysxCfg.legacy_joint_friction_replacements``. OVPhysX ignores the legacy
  ``physxJoint:jointFriction`` coefficient, as Newton does, and articulations write the friction efforts of their
  actuator configuration when they initialize. Declare ``friction``, ``dynamic_friction`` and ``viscous_friction`` on
  the articulation's actuators instead.

Fixed
^^^^^

* Fixed OVRTX visualization markers referencing a USD file, such as the velocity command arrows, rendering 100 times
  too large: the marker stage now authors metres instead of USD's centimeter fallback.
* Fixed scenes that compose assets authoring legacy ``physxJoint:jointFriction``, such as the ``heterogeneous-scene``
  example with the Kuka-Allegro tasks, failing in ``sim.reset()`` on OVPhysX.
* Fixed removed articulations staying alive in a reference cycle with their actuator control.
* Fixed the docstring of the deprecated ``max_velocity`` alias on :class:`~isaaclab_ov.sim.schemas.PhysxJointCfg`,
  which named 3.2 as its removal release. The alias is removed in 4.0, as its deprecation warning states.


13.1.2 (2026-12-10)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Add an experimental OVRTX and OVStage 1.0 runtime path for Newton rendering with local
  wheels. The standard dependency pins and legacy renderer route are preserved.


13.1.1 (2026-12-09)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Moved OVRTX startup-mode resolution from :func:`~isaaclab.app.validate_launch` into
  :class:`~isaaclab_ov.app.OvrtxLauncher`, which resolves it when :func:`~isaaclab.app.launch_simulation` starts
  the runtimes, so validation no longer imports runtime launchers. A Minimal OVRTX camera with an HDR input now
  fails in :func:`~isaaclab.app.launch_simulation` instead of :func:`~isaaclab.app.validate_launch`.
* Move OVRTX startup-mode selection to launch configuration resolution and native resource acquisition to
  :class:`~isaaclab_ov.renderers.OVRTXRenderer`. Clone preparation only determines scene ownership.
* **Breaking change:** Reject late cameras that require modes disabled at startup instead of silently changing
  their rendering mode. Declare all cameras in the configuration passed to
  :func:`~isaaclab.app.launch_simulation`. Compatible late cameras remain supported.

Fixed
^^^^^

* Fixed the OVRTX split-search warning, which said that failed render products stay in the scene, and
  noted that the renderer errors before it come from the failed first frame.
* Fixed native rendering copies to resolve regex clone sources to concrete source and destination paths.
* Fixed OvPhysX frame views to preserve regex source mappings and repeated destination names.


13.1.0 (2026-12-08)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Minimal-only OVRTX startup: when every OVRTX consumer is a Minimal camera of the scene, clone preparation
  starts the native engine without real-time path tracing and path tracing, so it does not reserve their memory.
  A later simulation that needs other modes first releases the resources OVRTX retained.
* Added :mod:`isaaclab_ov.sim.schemas` and :mod:`isaaclab_ov.sim.spawners.materials` with the PhysX USD schema
  and physics material configurations, moved from ``isaaclab_isaacsim``. They only author USD and do not need Kit.

Changed
^^^^^^^

* Demoted OVRTX cameras that request real-time path tracing to Minimal mode, with a logged warning, when they are
  created after OVRTX started with only Minimal available. Declare them in the scene to keep their mode.

Fixed
^^^^^

* Fixed :class:`~isaaclab_ov.renderers.ovrtx_lidar_sensor.OVRTXLidar` overwriting the returns of
  every environment when only some were due. A capture still traces all tiles, but with
  ``update_period > 0`` it writes only the due environments, so each environment keeps its own
  sampling period after partial resets.
* Fixed :class:`~isaaclab_ov.renderers.OVRTXLidarCfg` schema authoring, point-cloud readback, and complete-scan selection for upcoming ``ovrtx`` 1.0 (``0.8.0.dev``) builds while preserving ``ovrtx`` 0.7 compatibility.


13.0.0 (2026-12-06)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* **Breaking:** Resolved contact filter regexes to rigid bodies and static colliders before native
  binding, sharing discovery with Isaac Sim PhysX. Multi-body expressions now create one column per
  body; use explicit descendant regexes for containers and ``{ENV_REGEX_NS}`` for environments.
  Unmatched or nonphysical filters now fail initialization instead of silently reporting zero forces.


12.0.0 (2026-12-05)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Register OVRTX camera captures with ``create_render_data(spec, data_path=path)``.
  The caller supplies the absolute path, uses it for subsequent operations, and receives no return value.

Fixed
^^^^^

* Fixed gravity randomization using the ambient device instead of its CPU sampling buffers.
* Fixed :meth:`~isaaclab_ov.assets.Articulation.set_inertias_index`,
  :meth:`~isaaclab_ov.assets.Articulation.set_inertias_mask`,
  :meth:`~isaaclab_ov.assets.RigidObject.set_inertias_index`,
  :meth:`~isaaclab_ov.assets.RigidObject.set_inertias_mask`,
  :meth:`~isaaclab_ov.assets.RigidObjectCollection.set_inertias_index` and
  :meth:`~isaaclab_ov.assets.RigidObjectCollection.set_inertias_mask` leaving the cached center-of-mass pose stale.
  OVPhysX recomputes the principal-axis rotation when inertia is set, so ``body_com_quat_b`` and the
  world-frame center-of-mass quantities derived from it kept the old principal axes after writing a rotated,
  non-diagonal inertia. The writes now invalidate the cache.
* Fixed articulation-root relocation leaving authored properties on the former root by using the shared relocation operation.


11.0.0 (2026-12-04)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``frame_rate`` to :class:`~isaaclab_ov.renderers.ovrtx_lidar_cfg.OVRTXLidarCfg` and authored it as ``omni:sensor:frameRate``.
  The default is ``(10.0, 1.0)`` (10 Hz). The numerator and denominator must be finite and positive.

Changed
^^^^^^^

* **Breaking:** Changed ``instant_lidar`` to default to ``False``, so rays are spread across the lidar frame instead of emitted in one render step.
  Set ``instant_lidar=True`` on the config passed to ``spawn_lidar`` to restore a complete scan per capture.
* Changed lidar capture to copy the newest complete scan. OVRTX 1.0 and newer copy that frame directly.
  Older OVRTX skips one unmapped in-progress frame and copies the previous complete frame.
  A second map failure is raised. When a step has no frames, or the only candidate frame is incomplete, the previous returns stay in place.
  A partial or unmapped point cloud is no longer copied from a CPU fallback.
* Removed the authored ``cameraSensorType`` attribute from spawned OmniLidar prims.
* **Breaking:** Changed OVRTX camera registration to return a stable capture data path.
  Pass it to subsequent renderer calls, including after a change in native tile layout.


10.0.0 (2026-12-03)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added an OvPhysX compiled-stage cache opt-out to avoid long attach times in large deformable
  scenes. The option preserves cooked-collider caching.
* Added optional OvPhysX scene solver, iteration-bound, friction-offset, and GPU partition
  settings so migrated tasks retained their Isaac Sim PhysX tuning.
* Preserved configured semantic class colors and matching segmentation metadata when migrating Isaac RTX cameras to OVRTX.
* Added ``bounce_threshold_velocity``, ``friction_correlation_distance`` and
  ``solve_articulation_contact_last`` to :class:`~isaaclab_ov.physics.OvPhysxCfg`. Unset values keep
  the stage's scene settings.
* Added :meth:`~isaaclab_ov.renderers.OVRTXRenderer.set_environment_visibility` to hide the bodies and markers of
  cloned environments in the scene shared by every OVRTX camera.
* Added tiled OmniLidar capture and firing-pattern configuration for OvRTX. Both spherical and Cartesian native returns publish XYZ positions in meters.
* Added :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.max_envs_per_render_product` to split the camera sensors
  of an OVRTX renderer over several render products. Each render product renders a contiguous range of
  environments into its own, smaller tiled image, so a very large camera sensor can render. An integer sets the
  maximum number of environments in one render product, and ``"all"`` keeps one render product. Added a note that
  names this setting to the error about a failed frame.
* Added a split search to the OVRTX renderer for the default ``"auto"``. If the first frame fails, the renderer
  halves the environments per render product of one camera sensor and renders the frame again. One frame tries at
  most four smaller layouts. If a smaller layout renders, a warning gives the integer that skips the search on
  later runs. The new render products get the attributes of the failed render product, so render settings that a
  script wrote onto it stay in effect. With asynchronous rendering, a step waits for its frame until every camera
  sensor on the engine has a rendered frame.
* Added explicit per-camera RTX render modes and Minimal shading levels, with validated output compatibility.
  Simple-shading output shortcuts overrode the configured render mode and shading level.
* Exposed ``RtxRenderMode`` and ``RtxMinimalShadingMode`` aliases through the renderer configuration module
  and package, keeping their shared definitions private.
* Added ``apply_render_mode`` and ``apply_minimal_shading_mode`` methods on ``OVRTXRendererCfg`` for per-camera render-product
  attributes, allowing different modes to share one renderer without RTX fields on its configuration.

Changed
^^^^^^^

* Removed PPISP from the OVRTX renderer; cameras apply it through ``CameraCfg.tensor_processors``.
* **Breaking:** Removed ``physics.ovphysx_compat``, ``ovstage_compat``, and
  ``renderers.ovrtx_compat`` and their older SDK fallbacks. Callers must use the
  pinned SDK APIs, typed handles, and named segmentation tensors directly.
  PhysX schema discovery moved to ``physics.schemas.physx_schema_paths()``.
* Removed OVRTX workarounds for eco-mode GPU transform updates and reusing runtime
  mesh paths, and adopted the current ``MinimalRendering`` mode token.
* Enabled native cloning for acceleration-spring contact materials after the
  OvPhysX 0.8 material-cloning fix.
* Replaced ``OVRTXRendererCfg.max_envs_per_render_product`` by the environment variable
  ``ISAAC_LAB_OVRTX_MAX_ENVS_PER_RENDER_PRODUCT``, because the render product split is a temporary workaround for a
  renderer limit and not a feature. The attribute was never in a release. Unset or ``auto`` keeps the search after a
  failed first frame, ``all`` keeps one render product, and an integer sets the maximum number of environments in one
  render product.
* Replaced the unreleased internal binding event with direct physics-consumer preparation on
  borrowed stages, preserving initialization before render copies and public readiness callbacks.
  Owned-stage callback ordering remained unchanged.

Deprecated
^^^^^^^^^^

* Deprecated ``OVRTXCameraRenderData.render_product_path``, ``num_cols`` and ``num_rows``, because a camera sensor
  can now have several render products. Use ``OVRTXCameraRenderData.products`` instead. Each entry has the
  ``path``, ``num_cols`` and ``num_rows`` of one render product. The deprecated properties raise an error for a
  camera sensor with several render products.

Removed
^^^^^^^

* **Breaking:** Removed ``get_world_poses()`` and ``count`` from the OVPhysX ray casters, which now track their
  mount through a frame view. Read sensor poses from ``sensor.data.pos_w`` and ``sensor.data.quat_w``, and the
  number of mounts from ``sensor.num_instances``.
* Removed ``OVRTXCameraRenderData.render_product_path``, ``num_cols`` and ``num_rows``, which this version
  deprecated, because ``OVRTXCameraRenderData`` is opaque to the caller. Each entry of
  ``OVRTXCameraRenderData.products`` has the ``path``, ``num_cols`` and ``num_rows`` of one render product.

Fixed
^^^^^

* Submit delayed implicit position and velocity targets to the OVPhysX solver.
* Reduced shared-OVStage joint-wrench initialization work by resolving native articulation
  selections from clone-plan paths.
* Fixed ``rgb_hdr`` extraction after OVRTX falls back from the requested CUDA device.
* Fixed cloned deformable state and material bindings to follow clone-plan environment order,
  preventing reads, indexed writes, and resets from targeting another environment once indices
  reach two digits. Removed redundant path remapping from deformable geometry publication.
* Fixed the OVRTX renderer stepping temporal effects such as motion blur and motion vectors with a fixed
  1/60 s delta, by passing the simulation's rendering time step to each render submission.
* Fixed environment-root frames to use clone-plan placements and ray-caster mounts to use frame views.
  Frame views read shared scene-data poses instead of creating separate native pose bindings.
* Preserved resolved contact body names in sensor data for LEAPP pose input labels.
* Fixed initialization of zero-joint articulations used by assembly fixtures.
* Fixed frame lookup beneath camera declarations with regular-expression paths by
  resolving frames through the owning authored asset.
* Added a shared material-property view interface for articulation and rigid-body friction updates.
* Reused the known rigid-body or articulation binding family for material access instead of probing the wrong native family.
* Fixed OvPhysX initialization with newer runtimes that complete construction and GPU upload during
  attach and clone tasks, while retaining explicit warmup for pinned runtimes.
* Fixed :meth:`~isaaclab_ov.renderers.OVRTXRenderer.log_mesh` failing with a USD type mismatch when the mesh color
  was a NumPy row or a sequence of NumPy scalars rather than a three-float tuple.


9.2.1 (2026-11-19)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Rejected explicit contact stiffness/damping ranges in material randomization because OVPhysX does not expose runtime gain bindings.
* Updated the Omniverse library dependency pins to OVRTX 0.7.0.1794596436,
  OvPhysX 0.8.0.43443703471, and OvStage 0.4.0.1794520352.


9.2.0 (2026-11-18)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added OVPhysX support for :meth:`~isaaclab.scene.InteractiveScene.export_to_usd`, including deformable objects.

Changed
^^^^^^^

* Replaced the handwritten physics population description with the OvPhysX SDK contract,
  while preserving legacy domain-based population. Custom properties outside the physics
  and requested rendering domains are no longer copied to the native stage; the source
  USD scene remains unchanged.

Fixed
^^^^^

* Skipped redundant OvPhysX gravity control updates to avoid repeated OVStage seals when reset events sampled unchanged gravity.
* Included joint armature in OvPhysX articulation mass matrices used by inertia-based controllers.


9.1.2 (2026-11-17)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ovstage physics population overriding RTX exposure settings by excluding properties in the ``exposure`` namespace.


9.1.1 (2026-11-16)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Initialized scene-data bookkeeping and articulation command bindings in mocked OVPhysX asset benchmarks so pose writes and joint targets completed.


9.1.0 (2026-11-14)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the env selection helpers of the OVPhysX assets to resolve ``env_ids`` through
  :func:`~isaaclab.utils.warp.memory.resolve_ids` and ``env_mask`` through
  :func:`~isaaclab.utils.warp.memory.resolve_1d_mask`. Any integer sequence and slices with a negative step are accepted,
  and a :class:`~isaaclab.utils.warp.ProxyArray` is rejected with a :class:`TypeError`.
* Changed the body, joint and tendon selection helpers of the OVPhysX assets to resolve ids and masks through
  :func:`~isaaclab.utils.warp.memory.resolve_ids` and :func:`~isaaclab.utils.warp.memory.resolve_1d_mask`, as the env
  selection does, so slices other than ``slice(None)`` are accepted.
* Reduced shared OVStage initialization work and host memory by attaching and cloning physics originals
  before acquiring bindings and completing render copies. This order is selected automatically with
  ``ISAAC_LAB_SHARE_OVSTAGE=1``; shared stages remain experimental and opt-in.
* Completed shared-stage bindings and render copies before public physics-readiness callbacks, preserving
  startup gravity edits. Failed render copies remained pending and required a stage rebuild before retry.
* Preserved full-stage physics import and world placement for CPU simulations using a shared OVStage.
* Respected ``populate_physics`` when deferring render copies, preserving rendering-only population.
* Restricted early binding initialization to shared stages, preserving non-shared callback priorities
  during startup, resets, and forced reinitialization.
* Preserved joints and authored physics properties when selecting clone recipes and original worlds,
  and rejected unsupported physics-only native clone roots before attachment instead of dropping them.
  Reused source classifications within each export to avoid repeated USD traversal.
* Exposed the OVPhysX binding phase through ``binding_init_event`` and ``initialize_event`` attributes,
  removing asset and contact-sensor dependencies on private event selection.


9.0.3 (2026-11-11)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed OVRTX camera tasks stalling when their output is read slowly, for example by a benchmark harness. The
  default :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.log_level` is now ``"error"``: lower levels print an
  OVRTX warning for each attribute of every cloned environment (over a million lines at 8192 environments).
* Fixed articulation resets with only ``env_mask`` resetting the actuator state of every environment.


9.0.2 (2026-11-10)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed reduced OVPhysX training throughput with cloned environments and shared ground by no longer forcing
  ``physxScene:envIdInBoundsBitCount`` during scene initialization.


9.0.1 (2026-11-06)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Authored ``omni:rtx:gaussian:skipTonemapping:enabled = false`` on the OVRTX render product when a camera sets
  an ISP, so Gaussian splats are tonemapped with the rest of the frame.

Fixed
^^^^^

* Fixed OVPhysX stage population and shared OVRTX stage setup for OVStage 0.4 builds that replaced
  physics population domains with selectors, while retaining support for older domain-based builds.
* Fixed OVRTX stage export to compose collider geometry whenever physics population was enabled,
  including isolated stages.
* Fixed Newton with OVRTX and OVStage failing during camera initialization with OVStage builds that
  removed physics population flags, while preserving composed USD export for shared OVPhysX stages.


9.0.0 (2026-11-05)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Adopted shared PVA output storage and optional output groups; skip unused native bindings and clear measurements on STOP.
* Reused shared sensor math, packing, and reset operations while retaining native gathering and solver-specific policies.
* Used tiled concatenation for packed contact and frame-transformer poses, reusing recorded CUDA commands until sensor buffers are recreated.
* Initialized frame-transformer orientations directly in Warp without Torch mutation.

Deprecated
^^^^^^^^^^

* Marked direct use of OVPhysX PvaData as deprecated in its API documentation. Imports remain available without warnings; use isaaclab.sensors.PvaData or sensor.data.

Fixed
^^^^^

* Fixed environment-owned lights affecting cameras in other OVRTX scene partitions.
* Added CPU hierarchy preparation before cloning on the OVStage 0.4 release line, including
  development builds, to reduce clone time while preserving the GPU hierarchy default at runtime.


8.0.4 (2026-11-03)
~~~~~~~~~~~~~~~~~~

Deprecated
^^^^^^^^^^

* Deprecated ``Articulation.write_joint_state_to_sim_index``. Use ``write_joint_state_to_sim_mask``, or
  ``write_joint_position_to_sim_index`` and ``write_joint_velocity_to_sim_index``.

Fixed
^^^^^

* Fixed OVRTX stage preparation, camera relationships, and mesh and marker visibility writes with typed OVStage
  token and path handles (new in OVStage 0.4.0) while preserving compatibility with integer IDs from older builds.


8.0.3 (2026-10-31)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed OVRTX cameras selecting an intermediate DLSS image instead of the latest capture when
  frame generation returned multiple frames.


8.0.2 (2026-10-30)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated the public runtime compatibility set to ``ovrtx==0.6.0.1791947691``,
  ``ovphysx==0.7.0.74035321``, and ``ovstage==0.3.0.1791986420``. The ``ov`` and
  ``ovphysx`` extras installed the external PhysX USD schemas required by OvPhysX 0.7.
  Upgrade the runtimes together with ``uv sync --inexact --extra ov``.

Fixed
^^^^^

* Fixed joint friction writers to broadcast scalar coefficients directly in the fused Warp kernels,
  including integer zero, without allocating expanded input tensors.
* Fixed stale camera poses in the first legacy OVRTX render with GPU transform propagation
  by initializing native world transforms without advancing sensor simulation time.
* Added compatibility with OVRTX 0.7 named segmentation tensors while preserving
  decoding of the packed label maps returned by the pinned OVRTX 0.6 runtime.
* Disabled GPU camera transform reads for OVRTX 0.7 only to preserve independent tiled
  captures and pose updates while retaining GPU scene transforms; pinned OVRTX
  0.6 behavior was preserved.
* Preserved renderer API documentation builds when the optional OVRTX distribution is not installed.
* Fixed runtime meshes disappearing after material or texture changes with OVRTX 0.6 by
  using a fresh USD reference path for each replacement.


8.0.1 (2026-10-29)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Reused native Warp indexed views and copy/fill for selected asset writes and root-column reads; shared kernels handle boolean masks and fused state layouts.


8.0.0 (2026-10-27)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Replaced duplicated heading, quaternion rotation, interval, and Jacobian math with core Warp operations.
* **Breaking:** :class:`~isaaclab_ov.physics.OvPhysxManager` takes its :class:`~isaaclab_ov.physics.OvPhysxCfg` at construction.


7.1.2 (2026-10-25)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed OVRTX camera bindings and partition assignments for custom clone namespaces,
  nonzero source environments, and explicitly ordered camera paths.
* Fixed native scene export and OVPhysX frame transforms to follow declared clone destinations
  instead of assuming the default environment namespace.


7.1.1 (2026-10-24)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Reduced OVRTX scene-export overhead and preserved nested material bindings by retaining clean file-backed USD references and instances during rendering initialization.
* Refreshed sensor and frame-view kinematics after articulation state writes.
* Rejected incomplete native sensor bindings instead of shrinking the scene's
  environment rows and shared scheduling buffers.


7.1.0 (2026-10-23)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Allowed OVPhysX frame views to read physics-body poses while keeping writes in the asset APIs.

Fixed
^^^^^

* Fixed multi-mesh ray-cast targets spanning several rigid bodies and binding to bodies
  in other environments. Sensors and targets now read shared body poses by exact path,
  preserving environment order across native clone batches and articulation links.
* Reported a sensor instance-count error when a ray-caster mount existed in only some
  cloned environments, instead of failing with an unmapped native-body path.


7.0.1 (2026-10-20)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Restored native OVRTX cloning as the default with OVPhysX, avoiding camera-task throughput regressions
  when ``ISAAC_LAB_OVRTX_USE_OVSTAGE`` was unset. Independent OVStage rendering remained available through
  ``ISAAC_LAB_OVRTX_USE_OVSTAGE=1``, and shared physics/rendering stages through ``ISAAC_LAB_SHARE_OVSTAGE=1``.


7.0.0 (2026-10-19)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** :class:`~isaaclab_ov.physics.OvPhysxManager` is used as an instance (``sim.backend_manager``). The
  OVPhysX asset data classes take the manager as a keyword-only ``backend_manager`` argument.

Deprecated
^^^^^^^^^^

* Deprecated constructing OVPhysX asset data classes without ``backend_manager``; the active simulation's manager
  is used with a :class:`DeprecationWarning`.


6.1.0 (2026-10-18)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added opt-in OVStage sharing between OVPhysX and OVRTX through ``ISAAC_LAB_SHARE_OVSTAGE=1``. Clone preparation combined
  their asset routes and populated both USD domains before either consumer attached. Without flags, OVPhysX
  retained native physics cloning with independent OVStage rendering, and Newton retained native OVRTX cloning.
  Sharing remained opt-in pending OVPhysX binding improvements.
* Shared one OVRTX engine across camera configurations on a shared physics stage and submitted all its active
  products. Cameras must agree on native logging and transform-cache settings and precede the first reset.
* Coordinated gravity control ordinals with rendering writes and rebuilt the shared stage from current USD
  during forced physics initialization after releasing bindings and detaching consumers.
  Private physics stages reused the same stage owner for population, queries, and write ordinals.
* Rejected full-stage physics imports in shared mode instead of dropping authored environment overrides.
  Those scenes must leave ``ISAAC_LAB_SHARE_OVSTAGE`` disabled.
* Removed custom import-error wrappers and redundant schema-registration fallbacks. Missing dependencies
  retained Python's original import errors; renderer cleanup propagated binding failures after releasing resources.

Fixed
^^^^^

* Fixed :class:`~isaaclab_ov.sensors.ContactSensor` returning pre-reset contact forces, force histories and contact
  points when its data was read after :meth:`~isaaclab.scene.InteractiveScene.reset` and before the next physics
  step, as the observation that follows an environment reset does. These buffers now keep their reset values until
  the sensor's next update.


6.0.0 (2026-10-17)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab_ov.cloner.ovrtx_replicate` and :func:`~isaaclab_ov.cloner.ovstage_replicate` to apply
  prepared subtree copies and environment positions to either native scene without interpreting a clone plan.
* Added :class:`~isaaclab_ov.cloner.OvrtxReplicateContext` and :class:`~isaaclab_ov.cloner.OvstageReplicateContext`
  with shared subtree preparation and separate routing to internal OVRTX scenes and simulation-owned stages.
* Added :class:`~isaaclab_ov.stage.OvstageBackend` to own detached stages, path dictionaries, population domains,
  stage cloning, and write ordinals independently of consumers. OVRTX borrowed an isolated rendering
  stage by default with OVPhysX, which retained native cloning. Newton retained native OVRTX cloning;
  ``ISAAC_LAB_OVRTX_USE_OVSTAGE=0`` or ``1`` explicitly selected either rendering path.
* Added explicit joint-friction replacements for private OVPhysX 0.7 exports, preserving source assets and older runtime behavior.
* Corrected runtime friction documentation to describe force/torque efforts and added native physical-unit validation.
* Preserved individually authored per-axis friction efforts while filling missing values
  from OVPhysX 0.7 legacy joint friction replacement profiles.
* Added opt-in OVPhysX 0.7 support while retaining the pinned and legacy runtime paths,
  including task completion, stage ownership, external schema discovery and renderer scene reads.
* Preserved legacy joint velocity and armature settings in private OVPhysX 0.7 exports.
  Unsupported nonzero legacy joint friction now reports a migration error instead of being silently ignored.

Changed
^^^^^^^

* Moved clone-plan interpretation out of OVRTX camera initialization and into its clone context. Both scene
  paths consumed the same prepared copies after camera overrides were authored. The renderer cloned and
  exported only assets routed to OVRTX, including spawned and shared assets.
* Unified first and subsequent OVRTX camera registration, and propagated object scales from the prepared
  clone copies instead of traversing the clone plan again.
* Consolidated scene binding setup, camera pose updates, and render submission across OVRTX scene paths.
  Converted camera poses directly into retained matrix buffers and shared unscaled SDP publications between renderers.
  Paired query and path-list lifetimes on the stage backend, including material updates, and decoded segmentation
  labels once per frame. Removed duplicate USD scene-partition authoring; camera registration authored
  the runtime attributes. Created missing environment partition attributes during native setup so sensor cameras
  continued to exclude neighboring environments.
* Created native environment frames only in private USD exports and placed OVPhysX originals from the clone plan.
  Replaced recursive export filtering with a pruned USD traversal while retaining routed prototype selection.
* Moved scene selection from renderer construction into clone preparation. OVRTX configurations
  requested native cloning by default; preparation selected isolated OVStage rendering with OVPhysX
  and native OVRTX cloning with Newton. ``ISAAC_LAB_OVRTX_USE_OVSTAGE=0|1`` overrode that selection.
  Resources were acquired only after deciding scene ownership.
* **Breaking:** Removed the OVStage 0.1 and OVRTX 0.4 compatibility modules and their version fallbacks.
  Used the pinned SDKs' GPU hierarchy model and RenderVar prim-path keys directly. Code importing
  ``ovstage_compat`` or ``renderers.ovrtx_compat`` must use OVStage 0.2 and OVRTX 0.5 APIs directly.
* Used ordinary camera sensors for interactive RTX views, including global cameras declared through ``ReplicateSession`` in standalone scenes. Removed the separate perspective creation, capture, and resize paths; camera buffers retained their fixed resolution. Unified camera registration so each product owned its resources from creation, removing the separate first-camera setup and handle transfers.
* Preserved runtime mesh and marker projection through the shared renderer and retained the reusable ``OvstageBackend`` for downstream scene consumers. RTX windows no longer created their own stages; ``populate`` required the declared ``ClonePlan``.
* Completed scene import, cloning, and bindings during stage preparation, before registering camera products. Selected the rendering device from the simulation and accumulated all camera products in the optional USD debug dump.
* Shared runtime geometry across camera products and published it during sensor capture. Removed duplicate marker projections when switching cameras and applied subsequent runtime mesh appearance updates.

Fixed
^^^^^

* Preserved environment-root transforms and partition metadata for asset-level OVStage rendering clones,
  fixing geometry leaking between camera views and misplaced static geometry in repeated environments.
* Ignored ineffective fixed-joint legacy properties and rejected invalid merged friction efforts before OVPhysX 0.7 attachment.
* Consolidated migration and renderer compatibility code and refined lifecycle, schema, and native joint coverage.


5.0.1 (2026-10-13)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Preserved compliant-contact stiffness during material randomization.
* Preserved acceleration-spring contact behavior by importing cloned scenes through USD when these materials were present, at the cost of native-cloning startup savings.


5.0.0 (2026-10-10)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``ArticulationData.body_joint_wrench`` in public body order,
  using the child-side joint frame and joint anchor for force and torque.
* Added simulation-owned OVStage resources for native Newton RTX viewers, reusing the renderer's
  scene export and clone placement operations.
* Made scene partition preparation reusable across hard simulation resets.
* Added renderer-owned perspective cameras through an empty ``CameraRenderSpec.camera_prim_paths``.
  Shared scene preparation and native resources with sensor products while allowing independent
  resize, product settings, and cleanup. Perspective cameras saw all environment partitions;
  sensor cameras retained per-environment isolation.
* **Breaking:** Removed implicit ambient illumination from OVRTX products. Scenes without authored lights remained unlit;
  add scene lights to illuminate their geometry.
* **Breaking:** Removed implicit RGB output and unsupported-output skipping in OVRTX product authoring.
  Request supported outputs explicitly through ``CameraCfg.data_types``; invalid requests now raised ``ValueError``.
* Added :meth:`~isaaclab_ov.physics.OvPhysxManager.setup_deformable_body` so the
  ``volume_deformable_props`` and ``surface_deformable_props`` spawner slots, and
  :func:`~isaaclab.sim.schemas.apply_volume_deformable_properties` /
  :func:`~isaaclab.sim.schemas.apply_surface_deformable_properties` with ``create_if_missing=True``,
  create deformable bodies on the OvPhysX backend. They previously raised
  ``NotImplementedError`` there. The OmniPhysics anchor schemas are authored exactly as on the Kit
  PhysX backend.

Changed
^^^^^^^

* Updated the optional OV dependencies to ``ovrtx==0.5.1.385782``, ``ovstage==0.2.1.385922``, and
  ``ovphysx==0.6.4.72118723``. These versions form one compatibility set; upgrade them together with
  ``uv sync --inexact --extra ov``.

Fixed
^^^^^

* Fixed OVPhysX contact sensors to report total contact forces as normal plus friction,
  including filtered forces and histories. Added aggregate friction reporting without
  contact filters and removed the detailed-contact capacity requirement for friction forces.
  Requires OVPhysX 0.6.4.
* Fixed ``friction_forces_w`` to return the documented aggregate vectors with shape
  ``(E, S, 3)``. Use ``friction_force_matrix_w`` for filtered forces with shape ``(E, S, F, 3)``.
* Fixed OVRTX camera outputs freezing after 500 frames. The OVRTX render products now disable RTX
  eco mode, because OVRTX does not detect transform updates read from GPU as scene changes.
* Selected the simulation's CUDA device for OVRTX rendering in multi-GPU runs.
* Fixed the air and contact times of :class:`~isaaclab_ov.sensors.ContactSensor` drifting with the age of the
  sensor clock. Each refresh added the difference of two growing float32 timestamps, which was off by up to 8e-5 s
  after 40 s of simulated time. It now adds the float64 time since the last refresh kept by the sensor base class.


4.1.3 (2026-10-03)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed CPU simulations to select CPU dynamics through the attributes of every physics scene in the stage instead
  of the OVPhysX process-wide CPU-only mode, which cannot be reverted. To keep OVPhysX off CUDA entirely, set
  ``OVPHYSX_DISABLE_GPU``.
* Update runtime installation guidance and launcher examples to use uv.

Fixed
^^^^^

* Fixed :class:`~isaaclab_ov.physics.OvPhysxManager` refusing to start a CPU simulation after a CUDA simulation, or
  the reverse, in the same process.


4.1.2 (2026-10-02)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed OVRTX render-output reads and attribute writes skipping synchronization on Torch's
  legacy default CUDA stream.
* Fixed mapped-buffer release racing asynchronous render-output extraction.
* Fixed frame-transformer path expressions that directly match a rigid body from also selecting
  nested rigid-body descendants.


4.1.1 (2026-10-01)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed OVPhysX PVA and frame-transformer debug visualization to refresh outdated sensor
  buffers before drawing.
* Changed the OVPhysX rigid-object ``body_com_acc_w`` finite difference to use the elapsed time since the
  previous update, matching joint accelerations and the Newton backend.

* Skipped the joint-limit clamping counter readback when its logging level is disabled and reused
  the counter buffer across writes.

Fixed
^^^^^

* Used resolved callable defaults when constructing manager terms instead of duplicating defaults in constructors.


4.1.0 (2026-09-30)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added plan-driven OvPhysX cloning for heterogeneous rigid-body and articulation geometry variants. GPU cloning imported complete original worlds and assigned one native environment ID per copied world; CPU imported full USD copies with collision grouping.
* Added an opt-in asynchronous OVRTX render path controlled by
  :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.async_rendering`.
  ``True`` returns each camera's previous capture while rendering the next image. The first
  capture and the first capture after reset wait for a fresh image. Matching capture poses,
  calibration, and frame indices are available in ``camera.data.info[output_name]["capture"]``;
  the live camera fields remain current.

Fixed
^^^^^

* Preserved numeric environment order in tensor bindings, including non-cloned multi-instance assets, so indexed state reads and writes address the intended instances.
* Paired each cloned contact sensor with its own environment's filters and shared filters, and rejected missing filters that would silently remove sensor rows.
* Preserved all active source variants and independently authored assets during physics export, including custom environment templates and scaled asset roots.
* Preserved contacts with USD-only physics in each world composition and rejected incompatible active rotation-axis and tendon layouts before combining articulation variants.
* Removed destination placeholders and empty exported environment roots that caused quadratic native binding lookup costs.
* Registered Newton USD schemas before OVStage parsing. This affected all authored physics assets, including mimic-joint constraints, not only cloned assets.
* Deferred scene-data tensor bindings until visualization requests them, avoiding unnecessary headless-training startup cost.
* Matched the native scene's declared step rate to ``SimulationCfg.dt`` so automatic contact offsets used the actual simulation timestep instead of the 60 Hz default.
* Unified retention of asynchronous OVRTX camera, transform, and geometry buffers until native writes completed,
  isolated camera captures across resets, and avoided extracting priming images twice.


4.0.0 (2026-09-29)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added filtered contact-position and friction-force tracking to the OvPhysX contact
  sensor, including friction-force history and selective reset. Both tracking options
  required non-empty filters and a positive ``max_contact_data_count_per_prim``.
  Truncated SDK contact buffers were bounded before aggregation.
  Contact positions and friction forces were aggregated in a single kernel launch
  while retaining independent raw-data buffers. Aggregate friction reporting and the
  existing normal-only force aliases remained unchanged.

Changed
^^^^^^^

* **Breaking:** Changed :attr:`~isaaclab_ov.physics.OvPhysxCfg.enable_external_forces_every_iteration`
  to default to ``True``, matching the PhysX backend's TGS force integration setting.
  This changed the default velocity updates and contact-force response of OvPhysX simulations.
  Set ``enable_external_forces_every_iteration=False`` explicitly in ``OvPhysxCfg`` to retain
  the previous behavior.

Fixed
^^^^^

* Fixed a large rendering slowdown in the OVRTX renderer by submitting every registered
  render product on each step instead of only the requested ones. OVRTX batches products
  within a step, so naming a subset made every product that re-entered the set on a later
  step far more expensive. Only the requested cameras are read back, so products left out
  of a request keep their previous outputs. Both the legacy and ``ovstage`` submission
  paths were updated.


3.5.0 (2026-09-28)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_ov.app.OvrtxLauncher` and ``launcher_type`` on
  :class:`~isaaclab_ov.renderers.OVRTXRendererCfg`, so :func:`~isaaclab.app.launch_simulation` registers the
  OVRTX USD schemas through the renderer's launcher.

Changed
^^^^^^^

* Moved physics randomization implementations into backend ``envs.mdp.events`` modules.
  The shared ``isaaclab.envs.mdp`` terms kept their API and selected the backend internally.

Fixed
^^^^^

* Bound SDP rigid-body poses through one native OVPhysX view, removing USD discovery,
  clone-path reconstruction, and an extra view adapter. Published canonical articulation-link
  paths instead of root aliases, with native metadata initialized on both CPU and GPU.
* Loaded OVRTX's bundled native dependency when constructing its backend, so renderer creation
  no longer depended on viewer-specific setup.


3.4.2 (2026-09-27)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Used timestamped buffers for native pose/geometry reads and OVRTX uploads, sharing freshness
  handling between legacy and ovstage transports while preserving retries after failed writes.
* Removed redundant zero initialization from fully overwritten asset read caches.
* Allocated articulation Jacobian, mass-matrix, and gravity-compensation buffers on first access,
  with backend-order scratch allocated only when reordering was required. With CUDA memory pools
  disabled, access these quantities before graph capture.

Fixed
^^^^^

* Fixed :class:`~isaaclab_ov.sensors.contact_sensor.ContactSensor` registering the same leaf
  body once per matching ancestor when the sensor ``prim_path`` used a mid-path wildcard (for
  example ``Robot/.*/left_ankle_roll_link``), which inflated the sensor and filter counts and
  tripped the physics-cloned init guard. Body discovery now relies on the shared prim
  resolver's unique results.
* Fixed partial reset slices in OVPhysX asset state writers using cached device indices,
  keeping deformable indices contiguous as required by the native binding.
* Shared pending kinematic refresh between articulation and scene-data reads so one state write
  did not trigger redundant FK for separate consumers.


3.4.1 (2026-09-26)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Used declared prototype geometry and native ranges for OVPhysX deformable publications and OVRTX
  visual bindings, including partial environment coverage and custom namespaces.
* Read OVPhysX deformable positions directly into the shared point buffer without an extra packing pass.
* Routed OVRTX deformable, particle, and cable updates exclusively through SDP, removing its Newton
  model requirement and renderer-owned interpolation.
* Fixed :meth:`~isaaclab_ov.assets.Articulation.set_fixed_tendon_position_limit_index` and
  :meth:`~isaaclab_ov.assets.Articulation.set_fixed_tendon_position_limit_mask` rejecting ``wp.vec2f`` arrays,
  the layout of :attr:`~isaaclab_ov.assets.ArticulationData.fixed_tendon_pos_limits`, and passing a float to the
  kernel instead of raising ``ValueError``.


3.4.0 (2026-09-25)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added an OVRTX ``render_batch()`` implementation that submitted all requested camera
  products in one native renderer step while preserving the single-camera ``render()`` interface.

Fixed
^^^^^

* Fixed OVPhysX joint-wrench sensors applying an extra frame transformation to readings that are already
  expressed in the child-side joint frame at the joint anchor, and removed the redundant USD frame buffers.
  Force and torque values changed for joints with non-identity child frames; the documented frame
  convention is unchanged.


3.3.2 (2026-09-24)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Cached OVRTX render-var frame keys during camera initialization, avoiding repeated version checks and
  path construction during frame processing. Existing camera output behavior and APIs remained unchanged.
* Derived OVRTX cloned camera paths from the authored absolute source path in
  ``CameraRenderSpec.camera_prim_paths``. Remove the ``camera_path_relative_to_env_0`` argument
  when constructing render specs; OVRTX validated the source path under
  ``/World/envs/env_0/`` and resolved the per-environment paths internally.
* Changed the external-wrench writers to submit through
  :meth:`~isaaclab.utils.wrench_composer.WrenchComposer.get_forces_and_torques`. A wrench that is already
  global-frame at the center of mass is now packed without rotating it into the body frame and back,
  and an all-local-frame wrench no longer reads the body transforms before packing.
* Published OVPhysX rigid poses directly into shared scene-data storage and invalidated cached transforms after
  physics steps and manual pose writes. Binding failures were surfaced instead of publishing incomplete poses.
* Routed OVRTX rigid transforms through cached SDP matrix requests, preserving authored scales without a Newton
  rigid-state intermediary. Existing renderer configurations remained valid; Newton-backed deformable, particle,
  and cable geometry transport remained unchanged.
* Captured OVRTX authored scales from clone-plan prototypes and shared roots, including bodies outside the
  default environment namespace.

Fixed
^^^^^

* Fixed OVRTX scenes with more than one camera failing at startup with
  ``Layout-compatible non-array tensor shape[0] (N) must equal binding prim count (1)``. Cameras
  registered after the first one bound the camera prims authored on the USD stage, which is one
  prototype per spawn variant rather than one per environment whenever USD replication does not
  run, as in kitless runs on OvPhysx and Newton. Every camera now binds one prim per environment,
  for both its transform and its calibration columns.


3.3.1 (2026-09-23)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Centralized camera identity and simplified USD helper inputs. Pass ``render_scope_name``
  explicitly to ``OVRTXCameraRenderData`` and render-var configuration helpers. Pass ``spec`` and ``render_data``
  to ``build_render_scope_usd`` and ``build_render_product_as_string`` instead of individual camera fields.
  The product builder returns a complete USD layer string; pass it directly to USD loaders without adding
  a header or default-prim metadata, and use ``OVRTXCameraRenderData.render_product_path`` instead of
  unpacking a path from the builder's return value.

Removed
^^^^^^^

* **Breaking:** Removed ``build_render_var_frame_keys`` and ``RENDER_VAR_FRAME_KEYS``.
  Use ``render_var_prim_names_by_source()`` for the static source-to-prim-name mapping. Direct frame readers
  must use source names on OVRTX 0.4 and ``/<camera scope>/Vars/<prim name>`` paths on OVRTX 0.5 and later.

Fixed
^^^^^

* Fixed OVRTX 0.5 camera output and segmentation metadata lookups to use each camera's
  authored RenderVar paths, preventing empty images and missing segmentation maps.
  Kept OVRTX 0.4 support by resolving frame keys in the shared output lookup helper.
* Fixed OVRTX cloning of homogeneous scenes, where every spawner is single-variant and the clone plan replicates the
  environment roots themselves. The exported stage retained those roots, so cloning targeted prims that already
  existed. The env roots were trimmed for such plans and kept for plans whose rows target prims beneath them.


3.3.0 (2026-09-22)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Updated the optional OV dependencies to ``ovrtx==0.5.0.377615``,
  ``ovstage==0.2.0.377349``, ``ovphysx==0.6.3``, and ``omniverseclient==2.74.0``. Upgrade
  them together with ``uv sync --inexact --extra ov``.
* **Breaking:** OvPhysX CPU-backed property writes require CPU-resident ``values``,
  ``indices``, and ``mask`` arrays.
* Declared OVRTX's Newton geometry adapter before cloning so it used the shared clone plan.

Fixed
^^^^^

* Fixed OVPhysX ``FrameTransformer`` reusing the last offset when distinct bodies
  share the same implicit frame name.
* Fixed OVRTX cameras sharing a renderer to use separate tiled render products and pose bindings,
  preserving each sensor's resolution, output types, and camera poses across environment copies.
  Released each camera's render product during cleanup.
* Applied runtime camera calibration through bulk device writes in both OVRTX binding and ovstage
  paths. Previously camera updates only synchronized poses, leaving calibration changes unapplied
  in the renderer-owned scene. Native tiled-projection restrictions were unchanged.
* Scoped calibration bindings and queries to each camera's render data so cameras sharing a renderer
  no longer overwrote each other's calibration. Accessed native resources through the shared backend
  for calibration binding, updates, and cleanup.


3.2.0 (2026-09-21)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``OvPhysxBackendCfg`` and ``OVRTXBackendCfg`` for cfg-only native resource acquisition through the registry.
  ``OvPhysxCfg`` continued to configure the physics manager and its scene policy.
* Exposed ``OvPhysxManager.backend`` and ``OVRTXRenderer.backend`` as borrowed native resources owned by the registry.

Changed
^^^^^^^

* Moved OVPhysX runtime and attached OVStage ownership into the simulation backend registry, preserving
  the existing reset, native teardown order, and public ``OvPhysxManager.get_physx_instance()`` API.
* Moved OVRTX engine and detached-stage ownership into the same registry. Camera bindings stayed on the renderer;
  renderer closure released only its bindings, leaving shared native resources alive until simulation shutdown.
  Native engine destruction preceded detached-stage release, including cleanup before scene attachment.


3.1.3 (2026-09-17)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :func:`~isaaclab_ov.stage.create_ovstage` to select the ovstage hierarchy computation
  model from the installed ovstage version instead of always requesting
  ``HierarchyComputationModel.CPU_INCREMENTAL``. ovstage 0.2 and later place objects correctly
  under ``GPU_INCREMENTAL``, which moves world-transform computation off the host; ovstage 0.1
  keeps the host model. The version is resolved once at import by the new
  :mod:`isaaclab_ov.ovstage_compat` module. No migration is required: the public extras stay
  pinned to ``ovstage==0.1.1.355824``, so the host model remains in force until that pin moves,
  and a missing or unparsable install also keeps the host model.

Fixed
^^^^^

* Fixed OVPhysX articulation joint properties (stiffness, damping, armature, position/velocity/effort
  limits, friction) and body mass/inertia being re-read from their CPU-only bindings on every simulation
  step. These static properties are now read once after invalidation and kept current by the
  ``write_*`` / ``set_*`` setters. This removes three blocking host round-trips per physics step from the
  native Newton actuator path, which made it several times slower than the Isaac Lab actuator path on
  OVPhysX at large environment counts.


3.1.2 (2026-09-16)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed implicit actuator PD estimates being submitted as additional joint forces
  alongside the native ovphysx joint drives. Implicit actuators now submit only
  their feedforward effort commands while retaining PD estimates as telemetry.


3.1.1 (2026-09-12)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Disabled the reversed-joint sign correction for OvPhysX 0.6 and newer, which already returned Jacobians and mass matrices
  in the public joint basis. Preserved the correction for the default OvPhysX 0.5.11
  runtime and custom joint and body ordering on both versions.
* Removed an unnecessary reversed-joint sign correction from gravity compensation forces on OvPhysX 0.5.11.
* Registered the OvPhysX codeless physics schemas with OVStage before scene population when its registration API was
  available, including when the host USD registry already provided those schemas.
* Fixed :class:`~isaaclab_ov.sensors.ContactSensor` reporting the last in-contact force forever after a body
  left contact on GPU (issue #7613), when the sensor was configured with ``history_length=0`` and its data
  was read less often than every physics step (for example once per policy step with
  ``lazy_sensor_update=True``). PhysX zeroes the net contact force of a body only on the exact physics step
  where its contact is lost, so a lazily refreshed sensor skipped that step. The ovphysx contact bindings
  are now read on every physics step regardless of the history length, while the warp kernels that consume
  the fetched buffers stay lazy.


3.1.0 (2026-09-08)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :meth:`compute_first_contact` and :meth:`compute_first_air` on the contact sensor silently
  missing touchdowns and lift-offs once the simulation had run for a few seconds (issue #7283).
  Their ``abs_tol`` argument now defaults to ``None``, which resolves to half the sensor update
  interval instead of a fixed ``1e-8``. The old value was around 100x smaller than the float32
  rounding error of the sensor clock, so most transitions were dropped. Callers that relied on the
  previous behavior can pass ``abs_tol=1e-8`` explicitly.
  Both methods now also refresh outdated sensor buffers before comparing, so a sensor with
  ``history_length=0`` no longer reports the previous step's transitions when it is queried before
  its data is read.


3.0.2 (2026-09-07)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Projected source-only world frames from clone-plan positions when destination USD environment prims are absent.


3.0.1 (2026-09-06)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added version-selected support for the OVPhysX 0.6 ``warmup()`` and ``destroy()``
  lifecycle APIs while retaining the released 0.5.11 ``warmup_gpu()`` and
  ``release()`` path. The public extras remain pinned to ``ovphysx==0.5.11``.

Fixed
^^^^^

* Fixed fixed tendons being named after the joint carrying the tendon's root rather than after the
  tendon instance itself, which gave the same tendon a different name on each physics engine and
  left it unreachable from a shared configuration.

* Fixed every fixed tendon being counted twice, which made ``fixed_tendon_ids=None`` address twice
  as many tendons as the articulation has and index past the end of every fixed-tendon buffer. The
  prim's applied schemas were read from both ``GetAppliedSchemas()`` and the ``apiSchemas``
  metadata, which report the same entries.


3.0.0 (2026-09-05)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_ov.tensor_types.DOF_DRIVE_TYPE`,
  :attr:`~isaaclab_ov.tensor_types.DOF_DRIVE_MODEL`,
  :attr:`~isaaclab_ov.tensor_types.BODY_DISABLE_GRAVITY`,
  :attr:`~isaaclab_ov.tensor_types.CONTACT_OFFSET`,
  :attr:`~isaaclab_ov.tensor_types.REST_OFFSET`,
  :attr:`~isaaclab_ov.tensor_types.RIGID_BODY_DISABLE_GRAVITY`,
  :attr:`~isaaclab_ov.tensor_types.RIGID_BODY_CONTACT_OFFSET`, and
  :attr:`~isaaclab_ov.tensor_types.RIGID_BODY_REST_OFFSET` tensor type aliases,
  documenting the shape, dtype and units of each.

Changed
^^^^^^^

* **Breaking:** Routed production OvPhysX cloning through the simulation-owned
  ``OvPhysxReplicateContext.replicate(plan)`` contract and removed ``PHYSICS_CONTEXT``, ``queue(...)``,
  and ``queue_mapping(...)``. Standalone tooling may continue to use ``ovphysx_replicate(...)`` with
  NumPy arrays; its unused ``device`` argument was removed.
* Changed the IMU and PVA sensors to read rigid-body accelerations from the solver through the
  ``RIGID_BODY_ACCELERATION`` tensor binding, including the transport terms for the sensor offset
  from the center of mass, instead of finite-differencing the body velocity between updates. The
  reported acceleration is available from the first update, is independent of the sensor update
  period, and no longer spikes when velocities are written directly (for example on environment
  resets or teleports).

Fixed
^^^^^

* Fixed OVRTX transform synchronization dropping authored scale from clone-plan destinations.
* Fixed :class:`~isaaclab_ov.sim.views.OvPhysxView` routing eight CPU-resident
  tensor types to the simulation device. The per-collision-shape contact and rest
  offsets, the articulation and rigid-body gravity-disable flags, and the DOF drive
  type and drive model are CPU-resident even on a GPU simulation, but were absent
  from the internal CPU-only classification. Reads and writes of these types
  incurred a hidden per-call host-to-device staging copy, and a correctly placed
  host buffer was rejected with ``OvPhysxView.DeviceMismatch``. Residency was
  measured on a GPU simulation by counting CUDA memcpys around a binding read.
* **Breaking:** Fixed ``articulation_dof_drive_type`` not being classified as
  read-only. The underlying tensor type is read-only, but
  :meth:`~isaaclab_ov.sim.views.OvPhysxView.set_attribute` previously accepted
  writes to it and silently forwarded them. Such calls now raise
  ``OvPhysxView.ReadOnlyAttribute``. Remove any write to this attribute; drive
  type is authored through the USD drive schema, not the tensor path.
* Fixed :meth:`~isaaclab_ov.physics.OvPhysxManager.get_gravity` returning the construction-time
  gravity after :meth:`~isaaclab_ov.physics.OvPhysxManager.set_gravity` changed the running scene.
  The manager now tracks the applied gravity vector, while ``SimulationCfg.gravity`` stays the
  nominal value that randomization terms resample from.
* Fixed :class:`~isaaclab_ov.sensors.Imu` and :class:`~isaaclab_ov.sensors.Pva` reporting gravity
  captured at sensor initialization. Both sensors now re-read the scene gravity on every update, so
  runtime randomization through :func:`~isaaclab.envs.mdp.events.randomize_physics_scene_gravity`
  is reflected in the accelerometer bias and the projected gravity direction.


2.6.0 (2026-09-04)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``OVRTX_SHADER_CACHE_PATH`` support to
  :class:`~isaaclab_ov.renderers.OVRTXRenderer` for selecting the NVIDIA driver
  shader-cache directory.


2.5.0 (2026-09-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.enable_shadows`, which authors
  ``omni:rtx:minimal:castShadows`` on the OVRTX render product. It applies to the
  ``simple_shading_*`` data types, which are the ones that select RTX Minimal mode; OVRTX's
  path-traced modes provide no shadow switch and always cast shadows.
* Added translation of :attr:`~isaaclab.physics.PhysicsCfg.deterministic` in ``OvPhysxManager``, which
  enables ``physxScene:enableEnhancedDeterminism``. Reproducibility on OvPhysX is best-effort and is
  not verified end to end.

Changed
^^^^^^^

* Changed the OVRTX renderer to turn shadows off by default in RTX Minimal mode. Renders that need
  cast shadows from the ``simple_shading_*`` data types must now set
  ``OVRTXRendererCfg(enable_shadows=True)``.

Fixed
^^^^^

* Fixed OVPhysX CPU-only property writes (joint stiffness, damping, limits, armature, friction,
  body mass, center of mass, and inertia) on GPU simulations consuming their pinned-host staging
  buffers before the asynchronous device-to-host copy had completed. Environments could silently
  receive stale (typically zero) property values, which made repeated training runs diverge.
  Every pinned-host staging copy in :class:`~isaaclab_ov.assets.Articulation`,
  :class:`~isaaclab_ov.assets.RigidObject`, and :class:`~isaaclab_ov.assets.RigidObjectCollection`
  now waits for the device stream before the CPU setter runs.


2.4.0 (2026-08-30)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added config-owned construction to ``OVRTXRendererCfg`` through its ``class_type`` field.


2.3.1 (2026-08-29)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added compatibility with the OVRTX 0.5 ``frame.render_vars`` API, which keys render vars by the
  authored RenderVar prim path (for example ``/Render/Vars/LdrColor``) instead of the source name.
  The key form is resolved from the installed ``ovrtx`` version when
  :mod:`isaaclab_ov.renderers.ovrtx_compat` is imported; OVRTX 0.4 keeps source-name keys and the
  public extras stay pinned to ``ovrtx==0.4.1.364340``.

Changed
^^^^^^^

* Updated the optional ovphysx runtime to 0.5.11. OVStage attachment now honors
  explicit CUDA device selection. OVStage-backed articulation link and DOF
  indices now use stable path-derived ordering, which may differ from 0.5.10;
  use reported paths or names when identity matters.


2.3.0 (2026-08-28)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_ov.physics.OvPhysxCfg.cooked_collider_cache_dir` to select where OVPhysX
  writes its cooked-collider cache. It defaults to a per-user directory under the system temporary
  directory, so cooked colliders are reusable across runs from that directory. Set it to ``None`` to
  use the runtime default.

Fixed
^^^^^

* Fixed OvPhysX writing its cooked-collider cache into the directory holding the Python interpreter,
  which logged ``omni.datastore`` errors when that directory was not writable.


2.2.3 (2026-08-27)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed the ``isaaclab_ov.renderers.ovrtx_mapping`` module
  (:func:`map_attribute_for_warp_writes` and ``cuda_device_id``). Nothing calls it since GPU
  transform updates moved to caller-owned buffers with
  ``binding.write(data_access=DataAccess.ASYNC, cuda_stream=...)``, and mapping OVRTX attribute
  memory for per-frame GPU writes is an anti-pattern: every map/unmap cycle is a hidden
  ``cudaMalloc``/``cudaFree``, and the API is deprecated in ovrtx and refused in BORROW attach
  mode. Migration: write into a persistent caller-owned Warp buffer and hand it to
  ``binding.write(..., cuda_stream=<producing Warp stream>)``; if mapping is unavoidable, pass the
  producing stream explicitly via ``unmap(stream=...)`` — the mapping's context manager commits
  without any CUDA sync.

Fixed
^^^^^

* Fixed the OVRTX renderer re-deriving its CUDA device per call site from the device string, which
  split a bare ``"cuda"`` across GPUs on multi-GPU processes: render-product device ids parsed it
  to device 0 while Warp resolved kernel launches and sync streams on its current CUDA device. The
  renderer now resolves the Warp device once when the render spec arrives, normalizes its device
  string from it, and derives the render-product device ids and every CUDA sync stream — attribute
  writes on both the legacy and ovstage paths, and render-var reads — from the cached device.


2.2.2 (2026-08-26)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed an illegal memory access (CUDA error 700) when rendering with OVRTX on a device other than
  ``cuda:0``. The OVRTX render product is now pinned to the renderer's CUDA device through its
  ``deviceIds`` attribute, so its render var buffers are allocated on the same device as the Warp
  kernels that extract camera tiles from them. Previously OVRTX chose the device itself, which on a
  multi-GPU machine placed the buffers on ``cuda:0`` while the extraction kernels ran on the
  simulation device.


2.2.1 (2026-08-23)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed OVRTX object and camera transform updates to write a caller-owned GPU buffer instead of mapping and unmapping OVRTX memory every frame.


2.2.0 (2026-08-22)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added batched GPU material-channel writes for both OVRTX detached-scene APIs.

Changed
^^^^^^^

* Changed the OVRTX ovstage path to write object transforms, camera transforms and deformable or
  particle points straight from their Warp GPU buffers as CUDA DLTensors, removing the per-frame
  host copies that ``ovstage 0.1.0`` required.
* Changed those writes to be ordered by handing ovstage the producing Warp stream
  (``write_attribute(cuda_stream=...)``), replacing the device-wide ``wp.synchronize_device`` with
  stream-scoped producer ordering, and matching the legacy OVRTX binding path. The write is still
  awaited, so the calling thread can block; the gain is the removed host copy and the narrower
  synchronization scope, not a nonblocking handoff.
* **Breaking:** Changed :class:`~isaaclab_ov.renderers.OVRTXRenderer` to raise :class:`ValueError` when a camera
  requests ``rgb`` or ``rgba`` together with a ``simple_shading_*`` data type, or more than one
  distinct ``simple_shading_*`` data type. These outputs all read the ``LdrColor`` render var and
  simple shading additionally requires the render product to be in RTX Minimal mode, so one render
  product cannot serve them. Previously the conflict was resolved silently and produced wrongly
  shaded or empty images. Request the conflicting outputs from separate cameras. Repeated identical
  simple-shading requests still collapse to one render var.

Fixed
^^^^^

* Cleared ``ContactSensorData.force_matrix_w_history`` when resetting an
  OVPhysX contact sensor.
* Fixed :class:`~isaaclab_ov.renderers.OVRTXRenderer` authoring only one pixel render var when a
  camera requested several data types, which left every other requested output empty. The render
  product now authors one render var per requested data type, so combinations such as ``rgb`` with
  ``normals``, ``albedo``, ``motion_vectors``, segmentation, and depth are rendered together.
* Fixed :class:`~isaaclab_ov.renderers.OVRTXRenderer` filling ``depth``,
  ``distance_to_image_plane``, and ``distance_to_camera`` from a single depth render var, which
  returned euclidean distance for the image-plane outputs (or the reverse) when they were requested
  together. Each output is now extracted from the source that measures it.


2.1.1 (2026-08-21)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added live scene gravity updates through sealed OvStage control ordinals.

Fixed
^^^^^

* Fixed OVPhysX shape material bindings to allocate CPU buffers during GPU simulation.


2.1.0 (2026-08-20)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added OVPhysX execution of supported native explicit actuators through the
  shared host adapter when
  :attr:`~isaaclab.sim.SimulationCfg.use_newton_actuators` is enabled.
* Added OVRTX cable curve point updates driven by Newton segment shapes.
* Added :func:`~isaaclab_ov.renderers.map_attribute_for_warp_writes`, a context manager that maps
  an OVRTX attribute binding for CUDA writes and unmaps it with the producing Warp stream as the
  CUDA sync. Use it instead of ``with binding.map(...)`` for GPU writes: the binding's own context
  manager unmaps without a CUDA sync, so OVRTX's commit is not ordered against the fill.

Changed
^^^^^^^

* Routed OVPhysX articulation actuator setup, compute, reset, and command
  submission through :class:`~isaaclab.actuators.ActuatorCollection`.

Fixed
^^^^^

* Fixed :class:`~isaaclab_ov.renderers.OVRTXRenderer` dropping authored USD scale when syncing
  Newton body transforms into OVRTX, which rendered scaled assets (for example Shadow Hand) at
  unit scale.
* Fixed the OVRTX renderer's GPU transform writes (object and camera ``omni:xform`` mappings)
  committing without CUDA synchronization against the Warp kernels that fill the mapped buffers.
  The commit is now ordered on the producing Warp stream, as the OVRTX API contract requires;
  previously the ordering held only through CUDA legacy default-stream serialization, an
  implementation detail the contract does not promise.


2.0.5 (2026-08-19)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated the optional OVRTX runtime dependency to the public ``ovrtx==0.4.1.364340`` package and
  enabled synchronous texture streaming for deterministic material readiness. Reinstall the OVRTX
  extra with ``uv sync --extra ovrtx`` to use the supported runtime.
* Updated OvPhysX to ``0.5.10`` and OVStage to ``0.1.1.355824``, which must be installed together.
  Reinstall the Omniverse extras with ``uv sync --extra ov`` to use the supported runtime pair.


2.0.4 (2026-08-18)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Improved OVRTX camera-output throughput on Linux. A render var has to be read in an order that
  respects render completion, and on Linux blocking the calling thread on the render-completion
  event measures faster than a GPU-side wait. Camera outputs are now read that way on Linux, worth
  15-70% more end-to-end throughput depending on task and environment count. Other platforms order
  the read on the consuming Warp stream, which Linux can also be switched to by setting
  ``ISAAC_LAB_OVRTX_DISABLE_LINUX_CUDA_CPU_SYNC=1``. Camera outputs themselves are unchanged.


2.0.3 (2026-08-16)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Constrained the optional OVRTX runtime to ``ovrtx>0.4.0,<0.4.1`` to retain the validated
  OVRTX 0.4.0 rendering outputs. Users with OVRTX 0.4.1 should downgrade until its output
  changes are adopted with updated rendering baselines.
* Changed :class:`~isaaclab_ov.renderers.OVRTXRenderer` to suppress the OVRTX deprecation warnings
  emitted for the legacy stage API. Isaac Lab still drives that API until the ovstage path becomes
  the default, so the warnings were noise no user of this renderer could act on. The option is set
  only when the installed OVRTX build exposes it, so older wheels are unaffected.

Fixed
^^^^^

* Fixed OVRTX environment placement by authoring root translations from the clone plan after
  cloning instead of capturing transforms from the USD stage.


2.0.2 (2026-08-14)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed prim path expressions to spell a single path segment ``[^/]`` rather than ``.``, so each
  pattern selects what it selected before now that ``.`` matches ``/`` in
  :func:`~isaaclab.sim.utils.find_matching_prims`.

Fixed
^^^^^

* Fixed the OVRTX deformable render bindings leaving the environment slot unresolved, so they
  bound against a path expression instead of the concrete per-environment mesh prims.
* Fixed physics views receiving a regular expression where the engine expects a glob. The
  conversion rewrote only ``.*`` and left a segment-safe wildcard untouched, so the view matched
  no bodies; it now goes through :func:`~isaaclab.sim.utils.path_expr_to_glob`.


2.0.1 (2026-08-13)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`~isaaclab_ov.physics.OvPhysxManager` attaching its OVStage at an
  unsealed write ordinal. ``ovstage.population.open_usd_from_string()`` only
  completes population; it never commits the ordinal it wrote to. Newer
  ``ovphysx`` releases fail the parse when attaching at an unsealed ordinal and
  yield an empty scene, so every articulation, rigid body, and sensor binding
  resolved to zero prims. The manager now calls ``advance_write_floor().wait()``
  to seal the ordinal before ``attach_ovstage()``.


2.0.0 (2026-08-12)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Merged the ``isaaclab_ovphysx`` distribution into
  ``isaaclab_ov``. Install ``isaaclab_ov`` and replace
  ``isaaclab_ovphysx`` imports with ``isaaclab_ov``.


1.0.0 (2026-08-11)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed the OV-RTX override of the unused temporal-camera-data capability method.


0.10.5 (2026-08-09)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the ``isaaclab_ppisp`` import error raised by
  :class:`~isaaclab_ov.renderers.OVRTXRenderer` when ``CameraCfg.isp_cfg`` is set. It
  pointed at ``pip install isaaclab[all]``, but the ``all`` extra never carried
  ``isaaclab_ppisp`` -- the extension ships with the base ``isaaclab`` wheel.


0.10.4 (2026-08-06)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed OVRTX installations to use the OVStage release compatible with the pinned OV runtime stack.


0.10.3 (2026-08-05)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed cameras using the OVRTX renderer losing their MDL materials after an environment is torn
  down, which left surfaces such as the ground plane unshaded in the ``simple_shading_diffuse_mdl``
  and ``simple_shading_full_mdl`` outputs. Per-camera cleanup no longer releases the stage queries,
  tensor bindings and render products shared by every camera on the backend; those are released by
  :meth:`~isaaclab.renderers.BaseRenderer.close` when the simulation is torn down.


0.10.2 (2026-08-04)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed OVRTX missing-runtime errors to recommend supported uv-managed and
  direct-wheel commands.


0.10.1 (2026-08-02)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the missing OVRTX runtime error to recommend the uv-managed ``ovrtx`` extra.


0.10.0 (2026-07-28)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added an opt-in ovstage scene-ownership path to :class:`~isaaclab_ov.renderers.OVRTXRenderer`,
  enabled by setting ``ISAAC_LAB_OVRTX_USE_OVSTAGE=1`` with the ``ovstage`` wheel installed. Under
  this split-ownership model ovstage owns the scene data and ovrtx owns only rendering, replacing
  the renderer-owned scene APIs deprecated in ovrtx 0.4. The path is selected once per renderer and
  covers stage population, environment cloning, scene partitions, and the camera, rigid-body,
  deformable, and particle-cloud updates. It defaults to off, so existing deployments are
  unaffected until the variable is set.
* Added support for :attr:`~isaaclab.sensors.camera.CameraCfg.background_color` in
  :class:`~isaaclab_ov.renderers.OVRTXRenderer`. When set, authors
  ``omni:rtx:background:source:type = "color"`` and ``omni:rtx:background:source:color`` on the
  USD render product instead of the default ``"domeLight"`` background.


0.9.0 (2026-07-25)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Updated :class:`~isaaclab_ov.renderers.OVRTXRenderer` to use the renamed
  ``"instance_segmentation"`` data type key (previously ``"instance_segmentation_fast"``).
  Output buffer and ``camera.data.info`` dict keys now use the new name.

Fixed
^^^^^

* Fixed :class:`~isaaclab_ov.renderers.OVRTXRenderer` to return ``int32`` instance IDs (shape
  ``(B, H, W, 1)``) when ``colorize_instance_segmentation=False``, matching the Isaac RTX renderer.
  Previously the non-colorized path incorrectly declared ``uint32``.


0.8.0 (2026-07-24)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``idToLabels`` (instance to USD prim path) and ``idToSemantics`` (instance to semantic label)
  mappings to the OVRTX renderer's ``instance_segmentation_fast`` output, exposed through
  ``camera.data.info["instance_segmentation_fast"]``. The mappings are decoded from the
  ``StableIdSemanticIdMap``, ``StableIdMap``, and ``SemanticIdMap`` render vars and are keyed by the raw
  ``(r, g, b, a)`` color tuple when ``colorize_instance_segmentation=True`` (matching Replicator's fast
  instance-segmentation node) or by the raw instance ID otherwise.
* Added OVRTX rendering to stream Newton MPM particle positions into registered
  ``UsdGeom.Points`` prims, so kitless cameras can visualize MPM particle clouds.

Changed
^^^^^^^

* Changed the colorized ``semantic_segmentation`` ``idToLabels`` keys produced by the OVRTX renderer from the
  stringified ``"(r, g, b, a)"`` form to raw ``(r, g, b, a)`` tuples, matching Replicator's fast segmentation
  nodes and the Isaac RTX renderer. Index ``camera.data.info["semantic_segmentation"]["idToLabels"]`` with an
  ``(r, g, b, a)`` tuple instead of its string form.
* Removed support for ``instance_id_segmentation_fast`` from the OVRTX renderer, as it has no
  real-world sensor equivalent. Requesting this data type via
  :class:`~isaaclab_ov.renderers.OVRTXRendererCfg` will now raise an error at camera allocation
  time. Use ``instance_segmentation_fast`` or ``semantic_segmentation`` instead.
* Updated the optional OVRTX runtime dependency to ``ovrtx>=0.4.0,<0.5.0``. Reinstall the OVRTX
  extra with ``./isaaclab.sh -i 'ov[ovrtx]'`` to use the supported 0.4 runtime.

Removed
^^^^^^^

* Removed ``config/extension.toml`` Kit extension manifest. Inter-package dependencies are now
  declared via PEP 508 ``file:`` references in ``[project.dependencies]`` of ``pyproject.toml``,
  ensuring standalone pip installs resolve local checkouts without a package index.

Fixed
^^^^^

* Fixed the OVRTX renderer raising ``RuntimeError: Cannot convert Torch type torch.uint32`` when reading a
  non-colorized ID segmentation output (``semantic_segmentation``, ``instance_segmentation_fast``, or
  ``instance_id_segmentation_fast`` with the corresponding ``colorize_*`` flag set to ``False``) on Torch
  builds that expose ``torch.uint32``.
* Fixed the OVRTX renderer producing string keys (e.g. ``"0"``, ``"1"``, ``"2"``) instead of integer keys
  in the non-colorized ``idToLabels`` and ``idToSemantics`` mappings for ``semantic_segmentation`` and
  ``instance_segmentation_fast``. Index ``camera.data.info[...]["idToLabels"]`` and
  ``camera.data.info[...]["idToSemantics"]`` with integer pixel/semantic IDs when
  ``colorize_semantic_segmentation=False`` or ``colorize_instance_segmentation=False``.
* Worked around OVRTX 0.4 tiled RenderProducts retaining only cameras present at stage load by
  initially authoring only the resolvable source camera and rewriting the relationship after runtime cloning.


0.7.1 (2026-07-15)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added deformable body rendering support in
  :class:`~isaaclab_ov.renderers.OVRTXRenderer` for Newton surface and volume
  deformables. :meth:`~isaaclab_ov.renderers.ovrtx_renderer.OVRTXRenderer.update_geometries`
  syncs ``particle_q`` mesh points into OVRTX bindings each frame through
  asynchronous zero-copy handoffs.

Fixed
^^^^^

* Fixed deprecation warnings emitted during OVRTX rendering by replacing uses
  of the deprecated ``MappedRenderVar.tensor`` accessor with direct DLPack
  reads in :class:`~isaaclab_ov.renderers.OVRTXRenderer`.


0.7.0 (2026-07-09)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added semantic-segmentation label metadata to the OVRTX renderer. The
  ``SemanticIdMap`` render var is now decoded into
  ``camera.data.info["semantic_segmentation"]["idToLabels"]``, matching the
  Isaac RTX / Replicator contract (keys are semantic IDs or RGBA colors, values
  are ``{semantic_type: label}`` dicts, always including ``BACKGROUND`` and
  ``UNLABELLED``).
* Added :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.colorize_semantic_segmentation`
  to select between colorized RGBA (``uint8``) and raw ``int32`` semantic-ID
  output, at parity with the Isaac RTX renderer.

Fixed
^^^^^

* Fixed the OVRTX segmentation colorization hash to use 32-bit wraparound
  arithmetic (it previously widened to ``uint64``, changing the hashed bits).
  Colorized semantic and instance segmentation IDs now map to the same colors
  as ``omni.replicator`` / the Isaac RTX renderer.


0.6.0 (2026-07-06)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``motion_vectors`` data type support to :class:`~isaaclab_ov.renderers.OVRTXRenderer`.

Fixed
^^^^^

* Removed overly broad ``except Exception`` handling in :class:`~isaaclab_ov.renderers.ovrtx_renderer.OVRTXRenderer`
  that downgraded failures in scene initialization, camera and object binding setup, scene partition writes,
  Newton transform syncing, and :meth:`~isaaclab_ov.renderers.ovrtx_renderer.OVRTXRenderer.render` to log
  warnings and silently continue. These now propagate so callers can decide how to handle the failure.


0.5.4 (2026-07-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.colorize_instance_segmentation` and
  :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.colorize_instance_id_segmentation` config fields
  to :class:`~isaaclab_ov.renderers.OVRTXRendererCfg`.
* Added support for the ``instance_segmentation_fast`` and ``instance_id_segmentation_fast``
  data types in the OVRTX renderer, via the ``NonStableInstanceSegmentation`` and
  ``InstanceSegmentationSD`` AOVs respectively. When the corresponding
  :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.colorize_instance_segmentation` /
  :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.colorize_instance_id_segmentation` flag is
  ``True`` (default), instance IDs are colorized and returned as ``uint8`` RGBA; when ``False``,
  raw ``uint32`` instance IDs are returned.

Changed
^^^^^^^

* Consolidated the OVRTX tile-extraction Warp kernels into a single generic
  :func:`~isaaclab_ov.renderers.ovrtx_renderer_kernels.extract_all_tiles_kernel`.


0.5.3 (2026-07-01)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the ``ISAAC_LAB_OVRTX_READ_GPU_TRANSFORMS`` environment variable to control whether
  :class:`~isaaclab_ov.renderers.OVRTXRenderer` enables OVRTX GPU transform reads.


0.5.2 (2026-06-26)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``"normals"`` support to :class:`~isaaclab_ov.renderers.OVRTXRenderer`. The renderer now
  declares :attr:`~isaaclab.renderers.RenderBufferKind.NORMALS` in
  :meth:`~isaaclab_ov.renderers.OVRTXRenderer.supported_output_types` (3-channel ``float32``) and
  extracts the ``NormalSD`` AOV from each rendered frame into the output buffer.


0.5.1 (2026-06-25)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``distance_to_camera`` incorrectly mapping to ``DistanceToImagePlaneSD`` in the OVRTX
  renderer backend. It now correctly uses ``DistanceToCameraSD``, matching the intended semantics
  of eye-space ray length versus perpendicular image-plane distance.


0.5.0 (2026-06-24)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Overrode :meth:`provides_temporal_camera_data` on :class:`OVRTXRenderer` to return ``True``
  only for the ``rgb``/``rgba`` beauty buffer (temporally accumulated by DLSS), matching Isaac RTX;
  other AOVs return ``False``.


0.4.6 (2026-06-16)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed OVRTX camera PPISP/HDR rendering to disable Gaussian skip-tonemapping before renderer initialization.


0.4.5 (2026-06-12)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Extended the :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.use_ovrtx_cloning` path to support
  heterogeneous scenes as well as homogeneous ones. :meth:`~isaaclab_ov.renderers.OVRTXRenderer.prepare_stage`
  now exports only :class:`~isaaclab.cloner.ClonePlan` source prototypes plus global stage metadata, and
  replication uses OVRTX cloning API (``clone_usd``) for all rows in the published clone plan instead of
  cloning only ``/World/envs/env_0``.


0.4.4 (2026-06-09)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed OVRTX package resolution so ``isaaclab_ppisp`` is only required when camera ``isp_cfg`` is set.


0.4.3 (2026-06-06)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the OVRTX renderer to raise a clear, actionable error when the optional
  ``ovrtx`` runtime wheel is not installed, pointing users to
  ``./isaaclab.sh -i 'ov[ovrtx]'`` instead of a cryptic ``No module named 'ovrtx'``.


0.4.2 (2026-06-02)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Removed legacy OVRTX 0.2.x code paths from :class:`~isaaclab_ov.renderers.OVRTXRenderer`.
* Removed the "experimental" statement from the ``isaaclab_ov`` package documentation.


0.4.1 (2026-05-23)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed default OVRTX log file path by using the cross-platform temp directory instead of Linux-specific path ``/tmp``.


0.4.0 (2026-05-21)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added an HDR output (:attr:`~isaaclab.renderers.RenderBufferKind.RGB_HDR`) to :class:`~isaaclab_ov.renderers.OVRTXRenderer`, sourced from the OVRTX HDR render var.
* Added internal :class:`~isaaclab.renderers.PpispPipeline` composition in :class:`~isaaclab_ov.renderers.OVRTXRenderer`: when :attr:`~isaaclab.sensors.camera.CameraCfg.isp_cfg` is set the renderer allocates its own HDR scratch tensor and dispatches the PPISP kernel into the camera's ``rgb`` / ``rgba`` output after each render.
* Added a :meth:`~isaaclab.renderers.BaseRenderer.prepare_cameras` override on :class:`~isaaclab_ov.renderers.OVRTXRenderer` that authors a neutral ``OmniRtxCameraExposureAPI_1`` schema on each camera prim so RTX-side tonemapping does not double-process the ISP output.


0.3.0 (2026-05-19)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated the ``[ovrtx]`` optional extra for :mod:`isaaclab_ov` to ``ovrtx>=0.3.0,<0.4.0``
 (previously ``>=0.2.0,<0.3.0``). The renderer remains compatible with ``ovrtx`` 0.2.x when
 that version is installed separately; the extra now tracks the supported 0.3.x line by default.


0.2.1 (2026-05-17)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.temp_usd_dir` defaults to ``None``. Set it to a writable
  directory when you want the combined stage written to disk for debugging.

Removed
^^^^^^^

* Removed :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.temp_usd_suffix`. When a temp file is written, the renderer
  uses ``ovrtx_renderer_stage.usda`` filename under the configured temp directory.

Fixed
^^^^^

* Avoided OVRTX staging disk I/O by exporting the prepared USD to memory and loading it with ``open_usd_from_string``
  instead of always writing intermediate scene and combined USD files.


0.2.0 (2026-05-16)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Renamed the ``use_cloning`` field on :class:`~isaaclab_ov.renderers.OVRTXRendererCfg` to ``use_ovrtx_cloning``.
  Changed its default value to ``True``. This will bring notable speedup for the total startup time (Launch to Train),
  esp. for large-scale env setups. On Isaac-Dexsuite-Kuka-Allegro-Lift-v0 with 1024 env clones, the total startup time
  dropped from ~78s to ~43s. Note that if ``use_ovrtx_cloning`` is enabled but the env setup is heterogeneous, the
  OVRTX renderer will disable the internal cloning path and logs a warning, exporting the full multi-environment stage
  instead (same effect as setting ``use_ovrtx_cloning`` to ``False`` for that run).
* Updated :class:`~isaaclab_ov.renderers.OVRTXRenderer` to accept
  :class:`~isaaclab.utils.warp.ProxyArray` in :meth:`set_outputs` and :meth:`update_camera`,
  matching the updated :class:`~isaaclab.renderers.BaseRenderer` interface. Output buffers are
  accessed via their underlying warp array directly.

Fixed
^^^^^

* Fixed :class:`OVRTXRenderer` crash on multi-GPU systems when ``sim.device``
  is not ``cuda:0``. All Warp kernel launches, buffer allocations, and OVRTX
  ``binding.map()`` calls now use the device from :class:`CameraRenderSpec`
  instead of hardcoded defaults.
* Fixed cloned environments disappearing from tiled camera output if
  :attr:`~isaaclab_ov.renderers.OVRTXRendererCfg.use_ovrtx_cloning` is set to ``True``,
  by correcting scene-partition attribute creation on env roots and cameras.


0.1.9 (2026-05-14)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** :class:`~isaaclab_ov.renderers.OVRTXRenderer` now reads the
  Newton ``Model`` and ``State`` it binds OVRTX attributes against from
  :meth:`~isaaclab_newton.physics.NewtonManager.get_model` /
  :meth:`~isaaclab_newton.physics.NewtonManager.get_state` instead of the
  removed ``BaseSceneDataProvider.get_newton_model()`` /
  ``get_newton_state()``.


0.1.8 (2026-05-13)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Newton transform synchronization for Warp 1.13 compatibility in the
  RTX renderer.


0.1.7 (2026-05-12)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Construct the underlying OVRTX ``Renderer`` in
  :class:`~isaaclab_ov.renderers.OVRTXRenderer` ``__init__`` instead of
  during :meth:`~isaaclab_ov.renderers.OVRTXRenderer.prepare_stage`. This
  pairs with the new pre-physics ``__init__`` /
  post-physics :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.initialize`
  lifecycle: when invoked eagerly via
  :meth:`~isaaclab.scene.InteractiveScene.initialize_renderers`, the OVRTX
  ``Renderer`` is created before
  :meth:`~isaaclab.sim.SimulationContext.reset` (and therefore before
  ovphysx initialises), which OVRTX 0.3 requires.
* Replaced an ``assert`` on the OVRTX ``Renderer`` construction with an
  explicit :class:`RuntimeError` so the failure is reported even when
  Python is run with ``-O``.
* Renamed the internal ``OVRTXRenderer.initialize(spec)`` helper to
  ``_initialize_from_spec(spec)`` to avoid shadowing the new
  no-arg :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.initialize`
  lifecycle hook.


0.1.6 (2026-05-09)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Set ``keep_system_alive=True`` on the internal OVRTX ``RendererConfig`` in
  :class:`~isaaclab_ov.renderers.ovrtx_renderer.OVRTXRenderer` so the renderer
  system is not torn down prematurely during pytest sessions.
* Initialize Warp runtime for OvRTX renderer.


0.1.5 (2026-05-08)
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


0.1.4 (2026-05-08)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Modified the OVRTX renderer to use the new patterns from renderer/camera decoupling.

Fixed
^^^^^

* Fixed ``AttributeError: 'Renderer' object has no attribute 'add_usd'`` in
  :class:`~isaaclab_ov.renderers.OVRTXRenderer` when using ``ovrtx`` 0.3.0 or
  newer. The renderer now calls :meth:`ovrtx.Renderer.open_usd` on 0.3.0+ and
  falls back to ``Renderer.add_usd`` on older versions.


0.1.3 (2026-04-30)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Simple-shading outputs, with RTX Minimal mode resolved from the requested camera data types and written on
  the injected render product in USD.
* Expanded unit tests for OVRTX Warp kernels in ``test_ovrtx_renderer_kernels.py``.

Changed
^^^^^^^

* OVRTX integration now branches ``read_gpu_transforms``, depth tile extraction, and semantic ID coloring kernels on
  ovrtx **0.3.0** vs older versions so tiled buffers and transforms stay correct across ovrtx versions.
* RGB tiling reads ``LdrColor`` and supports both 3- and 4-channel buffers.

Removed
^^^^^^^

* Removed ``OVRTXRendererCfg.simple_shading_mode``. Request simple shading via the simple-shading data types on the
  camera instead; the renderer derives RTX minimal mode from the data types.

0.1.2 (2026-03-23)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Semantic segmentation in :class:`~isaaclab_ov.renderers.OVRTXRenderer` maps
  semantic instance IDs to RGBA using the same pseudo-random per-ID HSV scheme as the
  Isaac Sim RTX render backend, so OVRTX and Isaac RTX produce matching colors for the
  same IDs. Numeric IDs ``0`` (BACKGROUND) and ``1`` (UNLABELLED) use fixed RGBA.

0.1.1 (2026-03-07)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``ovrtx>=0.2.0,<0.3.0`` as a declared dependency, installable from the
  public NVIDIA package index (``pypi.nvidia.com``).
* Added ``ov`` to the list of valid sub-packages for selective installation via
  ``./isaaclab.sh -i ov``.

0.1.0 (2026-03-04)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :mod:`isaaclab_ov.renderers` module with OVRTX renderer for tiled camera
  rendering:

  * :class:`~isaaclab_ov.renderers.OVRTXRenderer` and
    :class:`~isaaclab_ov.renderers.OVRTXRendererCfg`: RTX-based rendering via the
    ovrtx library, with stage export, USD cloning, and camera/object bindings.

  * :meth:`~isaaclab.renderers.base_renderer.BaseRenderer.prepare_stage`: Base
    interface hook for stage preprocessing before create_render_data (OVRTX
    exports USD stage; Isaac RTX and Newton Warp use no-op implementations).
