Changelog
---------

.. towncrier release notes start

22.0.0 (2026-12-24)
~~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* **Breaking:** Removed the Kit backend. ``isaaclab_isaacsim`` remains an empty package with no runtime
  dependencies. Use ``isaaclab_ov`` (OVPhysX) or ``isaaclab_newton`` for physics and OVRTX for rendering.
  The following modules and APIs were removed.

  * ``isaaclab_isaacsim.physics``: ``PhysxManager``, ``IsaacEvents``, ``PhysxCfg`` and ``PhysxBackendCfg``.
  * ``isaaclab_isaacsim.assets``: the PhysX ``Articulation``, ``RigidObject``, ``RigidObjectCollection``,
    ``DeformableObject`` and ``SurfaceGripper``, with their data and configuration classes.
  * ``isaaclab_isaacsim.sensors``: the PhysX ``ContactSensor``, ``FrameTransformer``, ``Imu``,
    ``JointWrenchSensor``, ``Pva``, ``RayCaster``, ``RayCasterCamera``, ``MultiMeshRayCaster`` and
    ``MultiMeshRayCasterCamera``.
  * ``isaaclab_isaacsim.cloner``: ``PhysxReplicateContext`` and ``physx_replicate``.
  * ``isaaclab_isaacsim.envs.mdp``: the PhysX randomization events.
  * ``isaaclab_isaacsim.sim.views``: ``FabricFrameView``; ``isaaclab_isaacsim.sim.usd_export``: ``UsdExporter``.
  * ``isaaclab_isaacsim.renderers``: ``IsaacRtxRendererGlobalSettingsCfg``, the Isaac RTX settings helpers,
    ``FabricBackend`` and ``FabricBackendCfg``.
  * ``isaaclab_isaacsim.app``: ``KitLauncher``, ``KitStageBackend`` and ``KitStageBackendCfg``.
  * ``isaaclab_isaacsim.benchmark`` and the PhysX asset and sensor benchmarks.
  * The deprecated ``isaaclab_physx`` alias package.


21.0.3 (2026-12-18)
~~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed the disabled Kit startup implementation and its headless and rendering experience files.
  For direct launches or derived experiences that use ``isaaclab.python.headless.kit``,
  ``isaaclab.python.headless.rendering.kit`` or ``isaaclab.python.rendering.kit``, stay on Isaac Lab 3.1.
  The launcher still accepts ``--experience`` and ``--kit_args``. Use Newton or OvPhysX for standalone simulation.
* Removed the sensor benchmark scripts that required Kit startup. Run
  ``isaaclab microbenchmark --component <sensor> physics=ovphysx`` or select a Newton variant instead.
  Drop the Kit-only ``--disable_graph`` and ``--disable_recorded_launch`` flags.


21.0.2 (2026-12-16)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :class:`~isaaclab_isaacsim.assets.SurfaceGripper` to reject the Newton-only
  :attr:`~isaaclab.assets.SurfaceGripperCfg.pad_force_limit`, like the other Newton pad settings.


21.0.1 (2026-12-15)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Connected PhysX initialization to the running Kit settings service when Isaac Sim is launched
  manually, preventing CPU tensor buffers from being used in CUDA simulations.


21.0.0 (2026-12-12)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab_isaacsim.assets.Articulation.invalidate_state_mask` and
  :meth:`~isaaclab_isaacsim.assets.RigidObject.invalidate_state_mask`.

Changed
^^^^^^^

* **Breaking:** Disabled Kit startup through :class:`~isaaclab_isaacsim.app.KitLauncher`, including launches requested
  through :func:`~isaaclab.app.launch_simulation`. The CLI still accepts Kit options. Use Newton or OVPhysX for
  standalone simulation, or stay on Isaac Lab 3.1 for workflows that require Kit.


20.0.0 (2026-12-11)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added scene collision-group compilation before native PhysX replication, composing authored USD
  groups with environment isolation and preserving explicit filtered pairs. A scene collision filter,
  or authored groups combined with environment isolation, makes PhysX parse every environment from USD
  instead of replicating natively, and logs a warning.

Changed
^^^^^^^

* Changed the PhysX manager to register Isaac events through
  :meth:`~isaaclab.physics.PhysicsManager.register_callback`, so those registrations also end with their owner, and
  to store the exception of every subscribed callback, which the carb event bus would otherwise swallow.
* **Breaking:** Changed the Isaac Sim assets and sensors to take the simulation they belong to as a required
  constructor argument, ``Articulation(cfg, sim)``. :class:`~isaaclab_isaacsim.assets.SurfaceGripper` takes it
  positionally instead of as an optional keyword.

Removed
^^^^^^^

* Removed the windowed Kit app from :class:`~isaaclab_isaacsim.app.KitLauncher`: Kit always starts headless, and the
  ``--livestream`` option and the ``HEADLESS``, ``LIVESTREAM`` and ``PUBLIC_IP`` environment variables are removed.
* Removed animation recording, which needed the windowed Kit app: the ``--anim_recording_enabled``,
  ``--anim_recording_start_time`` and ``--anim_recording_stop_time`` launcher options and the PhysX
  ``AnimationRecorder``.
* Removed ``isaaclab_isaacsim.renderers.visual_material``, whose Fabric material writer only the Kit visualizer used.
* Removed ``isaaclab_isaacsim.renderers.kit_viewport_utils``, which only the Kit visualizer used.
* Removed ``wait_for_stage_load`` from ``isaaclab_isaacsim.renderers.isaac_rtx_renderer_utils``. Only the removed
  Kit stage-load wait of ``teleop_replay_agent.py`` called it.

Fixed
^^^^^

* Removed the obsolete headless-video render callback and its frame cache; Kit viewport capture owns its app updates.
* Fixed removed articulations staying alive in a reference cycle with their actuator control.


19.0.0 (2026-12-10)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :meth:`~isaaclab_isaacsim.app.KitLauncher.add_launcher_args` to add only the Kit options
  (``--livestream``, ``--experience``, ``--kit_args`` and the animation recording options). Use
  :func:`isaaclab.app.add_launcher_args`, which adds these and the device, logging, reproducibility and
  visualizer options.
* Changed the Kit launcher to use ``cuda:0`` when neither ``--device`` nor a simulation configuration selects a device.

Removed
^^^^^^^

* Removed the Kit XR launch mode: the ``--xr`` launcher option, the ``XR`` environment variable and the
  ``isaaclab.python.xr.openxr`` experience files. Use ``--ovxr`` on the teleoperation commands. Setting ``XR``
  now logs a warning.


18.0.1 (2026-12-09)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`~isaaclab_isaacsim.app.KitLauncher` leaving temporary rewritten USD layers behind when Kit
  terminates the process on close.


18.0.0 (2026-12-08)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Set Isaac Sim PhysX explicitly in the contact sensor, frame transformer, IMU/PVA and ray caster benchmarks,
  which relied on the previous default physics.

Removed
^^^^^^^

* Removed ``isaaclab_isaacsim.sim.schemas`` and ``isaaclab_isaacsim.sim.spawners``. Import the PhysX schema and
  material configurations from :mod:`isaaclab_ov.sim.schemas` and :mod:`isaaclab_ov.sim.spawners.materials`.


17.0.0 (2026-12-06)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* **Breaking:** Resolved contact filter regexes to rigid bodies and static colliders before native
  view creation. Multi-body expressions now create one column per body; use explicit descendant
  regexes for containers and ``{ENV_REGEX_NS}`` for environments. Invalid targets fail initialization.
* Reduced cloned contact sensor initialization work by expanding sensor paths from the clone plan
  before native view creation, including filtered sensors, while preserving USD environment order.


16.0.0 (2026-12-05)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Register Isaac RTX camera captures with ``create_render_data(spec, data_path=path)``.
  The caller supplies the absolute path, uses it for subsequent operations, and receives no return value.

Removed
^^^^^^^

* Removed the Isaac RTX camera renderer: ``IsaacRtxRendererCfg``, ``IsaacRtxRenderer`` and the
  ``RtxRenderMode`` and ``RtxMinimalShadingMode`` exports of :mod:`isaaclab_isaacsim.renderers`. Use
  :class:`~isaaclab_ov.renderers.OVRTXRendererCfg`, or :class:`~isaaclab_newton.renderers.NewtonWarpRendererCfg`
  in runs that start Kit. :class:`~isaaclab_isaacsim.renderers.IsaacRtxRendererGlobalSettingsCfg` remains for the
  Kit visualizer, recording, livestreaming and XR.

Fixed
^^^^^

* Fixed gravity randomization using the ambient device instead of the CPU required by the PhysX view.
* Fixed :meth:`~isaaclab_isaacsim.assets.Articulation.set_inertias_index`,
  :meth:`~isaaclab_isaacsim.assets.Articulation.set_inertias_mask`,
  :meth:`~isaaclab_isaacsim.assets.RigidObject.set_inertias_index` and
  :meth:`~isaaclab_isaacsim.assets.RigidObject.set_inertias_mask` leaving the cached center-of-mass pose stale.
  PhysX recomputes the principal-axis rotation when inertia is set, so
  :attr:`~isaaclab_isaacsim.assets.ArticulationData.body_com_quat_b`, :attr:`~isaaclab_isaacsim.assets.RigidObjectData.body_com_quat_b`
  and the world-frame center-of-mass quantities derived from them kept the old principal axes after writing a
  rotated, non-diagonal inertia. The writes now invalidate the cache, as
  :class:`~isaaclab_isaacsim.assets.RigidObjectCollection` already did.
* Fixed articulation-root relocation leaving authored properties on the former root by using the shared relocation operation.
* Fixed heap corruption when lxml was first imported after Kit started, which crashed Kit XR teleoperation
  of GR1T2 hand retargeting on Isaac Sim 6.3. ``KitLauncher`` now imports ``lxml.etree`` before Kit
  starts, so lxml keeps its own libxml2 instead of binding to the copy ``omni.kit.asset_converter`` loads
  globally.


15.0.0 (2026-12-04)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Changed Isaac RTX camera registration to return the Replicator render product path.
  Pass it to subsequent renderer calls.

Fixed
^^^^^

* Fixed Newton-native actuators on PhysX using stale joint positions when joint ordering was identity
  and callers did not read the joint state between physics steps.
* Fixed unbounded Fabric calibration attribute names during repeated camera reinitialization by reusing
  tags after they have been removed from every camera prim, preventing Fabric bucket growth across resets.


14.0.0 (2026-12-03)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added explicit per-camera RTX render modes and Minimal shading levels, with validated output compatibility.
  Simple-shading output shortcuts overrode the configured render mode and shading level.
* Exposed ``RtxRenderMode`` and ``RtxMinimalShadingMode`` aliases through the renderer configuration module
  and package, keeping their shared definitions private.
* Added ``apply_render_mode`` and ``apply_minimal_shading_mode`` methods on ``IsaacRtxRendererCfg`` for per-camera render-product
  attributes, allowing different modes to share one renderer without RTX fields on its configuration.
* Applied camera ``render_settings`` attributes to Isaac RTX render products.

Changed
^^^^^^^

* Removed PPISP from the Isaac RTX renderer; cameras apply it through ``CameraCfg.tensor_processors``.
* Changed Kit RTX rendering of particle clouds and cables, such as Newton MPM particles and cable objects,
  in a GPU simulation. Kit RTX now reads their positions directly from GPU Fabric. Before, Isaac Lab copied
  the positions to the CPU at each update, and the CPU waited for the GPU each time.
* Updated the Kit launcher's ``--visualizer`` help to list ``newton`` (``newton_gl`` is an alias) and to drop
  ``newton_rtx``.
* Renamed the ``isaaclab_physx`` package to ``isaaclab_isaacsim``, since it holds the Isaac Sim integration (PhysX
  physics, Isaac RTX rendering and app launch) rather than only PhysX. The ``isaacsim_physx`` and ``isaacsim_rtx``
  selectors keep their names. The package directory moved to ``source/isaaclab_isaacsim``.
* Preserved existing surface-gripper imports and implemented the common Isaac Lab command,
  selector, and teardown interfaces. Selected resets open only the selected grippers and
  preserve pending commands in other environments. Rejected unsupported nondefault Newton
  tool settings instead of silently ignoring them.

Deprecated
^^^^^^^^^^

* Deprecated the ``isaaclab_physx`` package name. Import from :mod:`isaaclab_isaacsim` instead. The old name still
  imports, emits a :class:`DeprecationWarning`, and is removed in 3.2.
* Deprecated the whole package, which is the Isaac Sim (Kit) path, in 3.1 for removal in 3.2 together with the Kit
  visualizer and the ``isaacsim_physx`` and ``isaacsim_rtx`` selectors. Use :mod:`isaaclab_newton` or
  :mod:`isaaclab_ov` for Kit-free runs.

Fixed
^^^^^

* Preserved resolved contact body names in sensor data for LEAPP pose input labels.


13.2.0 (2026-11-19)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added bucketed contact stiffness and damping randomization to the material event, preserving unspecified gains and selected environments/bodies. Explicit gain updates used force-based contacts; damping updates required a uniform authored friction combine mode.

Fixed
^^^^^

* Fixed material randomization across multiple environments with all shapes selected and resolved physics material bindings using the USD physics material purpose.
* Kept damping updates on the compliant-material setter so a subsequent rigid-material write did not reset damping.


13.1.0 (2026-11-18)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Isaac Sim PhysX support for :meth:`~isaaclab.scene.InteractiveScene.export_to_usd`, including
  deformable objects.
* Added :meth:`~isaaclab_physx.physics.PhysxManager.get_gravity` to read the scene gravity, as
  :meth:`~isaaclab_ov.physics.OvPhysxManager.get_gravity` does.

Fixed
^^^^^

* Applied the Gaussian tonemapping policy to explicit ``rgb_hdr`` requests in Isaac RTX,
  including cameras without PPISP, using both the legacy setting and render-product attribute.
* Included joint armature in PhysX articulation mass matrices used by inertia-based controllers.


13.0.2 (2026-11-16)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the :class:`~isaaclab_physx.assets.Articulation` fixed and spatial tendon mask setters to write the
  tendon buffers through the masks instead of converting them to indices, removing a host wait per call.

Fixed
^^^^^

* Initialized the joint-limit clamping counter in mocked PhysX articulation benchmarks so joint position limit writes completed.


13.0.1 (2026-11-14)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the env selection helpers of the PhysX assets to resolve ``env_ids`` through
  :func:`~isaaclab.utils.warp.memory.resolve_ids`. Any integer sequence and slices with a negative step are accepted,
  ids on another device are moved to the asset's device, and a :class:`~isaaclab.utils.warp.ProxyArray` is rejected
  with a :class:`TypeError`.
* Changed the body, joint and tendon selection helpers of the PhysX assets to resolve ids and masks through
  :func:`~isaaclab.utils.warp.memory.resolve_ids`, as the env selection does, so slices other than ``slice(None)`` are
  accepted.
* Changed the PhysX assets to use ``env_ids`` when both ``env_ids`` and ``env_mask`` are given: their views take
  indices, so the mask is converted only when no ids are given.

Fixed
^^^^^

* Fixed the ``write_nodal_*_to_sim_mask`` methods of :class:`~isaaclab_physx.assets.DeformableObject` raising a
  :class:`RuntimeError` whenever ``env_mask`` was given.


13.0.0 (2026-11-11)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** :meth:`~isaaclab_physx.assets.SurfaceGripper.reset` now takes ``env_ids`` and ``env_mask``
  instead of ``indices``.

Fixed
^^^^^

* Fixed articulation and rigid-object resets with only ``env_mask`` resetting the actuator state or external
  wrenches of every environment instead of the masked ones.


12.0.0 (2026-11-07)
~~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* **Breaking:** Removed ``Articulation.write_actuator_stiffness_to_sim`` and
  ``write_actuator_damping_to_sim``, deprecated in Isaac Lab 3.0 for removal in 3.1. Use
  ``randomize_actuator_gains`` for managed randomization, or
  ``isaaclab.actuators.newton.write_group_parameter`` with the ``"drive"`` component and
  ``"kp"`` or ``"kd"`` for direct native gain writes. The direct writer takes an actuator
  group name and group-local joint indices.


11.0.1 (2026-11-06)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Configured RTX camera rendering before simulation reset and Gaussian HDR tonemapping when creating render products,
  including the legacy setting required by Isaac Sim 6.2.


11.0.0 (2026-11-05)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Adopted shared PVA output storage and optional output groups; skip unavailable native reads, retain recorded launches, and clear measurements on STOP.
* Reused shared sensor math, packing, and reset operations while retaining native gathering and solver-specific policies.
* Used tiled concatenation for packed contact and frame-transformer poses, reusing recorded CUDA commands until sensor buffers are recreated.
* Initialized frame-transformer orientations directly in Warp without Torch mutation.

Deprecated
^^^^^^^^^^

* Marked direct use of PhysX PvaData as deprecated in its API documentation. Imports remain available without warnings; use isaaclab.sensors.PvaData or sensor.data.

Fixed
^^^^^

* Fixed environment-owned lights affecting cameras in other Isaac RTX scene partitions.


10.0.4 (2026-11-03)
~~~~~~~~~~~~~~~~~~~

Deprecated
^^^^^^^^^^

* Deprecated ``Articulation.write_joint_state_to_sim_index``. Use ``write_joint_state_to_sim_mask``, or
  ``write_joint_position_to_sim_index`` and ``write_joint_velocity_to_sim_index``.


10.0.3 (2026-10-30)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :meth:`~isaaclab_physx.assets.Articulation.write_joint_friction_coefficient_to_sim_index`
  and its mask variant to broadcast scalar coefficients directly in the fused Warp kernel, including integer zero,
  without allocating expanded input arrays.


10.0.2 (2026-10-29)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Reused native Warp indexed views and copy/fill for selected asset writes, normalizing strided/int64 selectors once and keeping simulator row-ID handling in the backend.

Fixed
^^^^^

* Fixed the PhysX replicator building a second, hidden body for a clone source that only its own environment
  uses, such as a :class:`~isaaclab.sim.spawners.wrappers.MultiAssetSpawnerCfg` variant assigned to a single
  environment. The hidden body pushed the visible one out of its spawn pose. Such a source is now parsed from the
  stage, and the replicator still handles every other source.
* Fixed later scenes of a process reusing the PhysX stage-parse exclusions of the first scene that registered the
  replicator. After a scene with a USD-only asset, such as a spawned camera, a later scene with more environments
  got a second body for each object of the extra environments.


10.0.1 (2026-10-28)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed FrameTransformer initialization and numeric environment ordering for manually authored
  environments without a clone plan.


10.0.0 (2026-10-27)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Replaced duplicated heading, quaternion rotation, interval, and Jacobian math with core Warp operations.
* **Breaking:** :class:`~isaaclab_physx.physics.PhysxManager` takes its :class:`~isaaclab_physx.physics.PhysxCfg` at construction.

Fixed
^^^^^

* Fixed the Kit launcher hiding modules whose name contains ``lab`` from other threads while Isaac Sim starts,
  and not restoring the previous ``sys.stdout`` afterwards.


9.0.3 (2026-10-25)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Isaac RTX environment partitioning to use the clone plan's declared namespace.
* Fixed frame-transformer row ordering and source exclusion during cloning for custom namespaces.


9.0.2 (2026-10-24)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Refreshed sensor kinematics after articulation state writes and rejected bindings
  that did not cover every sensor environment.
* Updated PhysX-mounted cameras with the Newton Warp renderer through the native
  Fabric publisher, preserving live poses when views were initialized after motion.


9.0.1 (2026-10-23)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Reused shared body poses for multi-mesh ray-cast targets instead of creating separate
  PhysX target views.

Fixed
^^^^^

* Refreshed articulation kinematics before ray-caster sensor-frame reads so mounted
  sensors followed root or joint writes before the next physics step.
* Removed duplicate USD seeding from Fabric frame views so reading a newly bound view no longer reset a moved body to its authored pose.


9.0.0 (2026-10-19)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Derived Kit viewport and streaming requirements from composed visualizer configs. Honored
  windowed or headless viewer configuration uniformly, including with XR, and retained
  ``--viz`` / ``--visualizer`` as preset-selection aliases.
* **Breaking:** :class:`~isaaclab_physx.physics.PhysxManager` is used as an instance (``sim.backend_manager``). The
  PhysX asset data classes take the manager as a keyword-only ``backend_manager`` argument.

Deprecated
^^^^^^^^^^

* Deprecated constructing PhysX asset data classes without ``backend_manager``; the active simulation's manager is
  used with a :class:`DeprecationWarning`.


8.0.1 (2026-10-18)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Moved PPISP discovery and RTX exposure authoring to camera construction, before scene import.
  Authored PPISP camera attributes must be present before constructing the sensor; renderer initialization
  continued to create render products and the image-processing pipeline.
* Removed validation of ``replicate_physics=False`` from visual color and texture randomization events
  after scene physics replication became unconditional.

Fixed
^^^^^

* Fixed :class:`~isaaclab_physx.sensors.ContactSensor` returning pre-reset contact points and, with Isaac Sim 6.1,
  pre-reset filtered friction forces and friction history when its data was read after
  :meth:`~isaaclab.scene.InteractiveScene.reset` and before the next physics step. Like the net forces, these
  buffers now keep their reset values until the sensor's next update.


8.0.0 (2026-10-17)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Changed ``joint_ordering="physx"`` or ``body_ordering="physx"`` on Isaac Sim PhysX to mean the
  OVPhysX order, mapped from Isaac Sim PhysX's authored order. Resolving it imports the asset with Newton and raises
  where that fails or the order is ambiguous, for example for Humanoid-AMP, UR10e with the Robotiq 2F-85 gripper and
  the gravity-compensated Rizon 4s. Checkpoints trained on Isaac Sim PhysX with ``"physx"`` used the authored order;
  replay them with explicit name lists recorded without an ordering.


7.5.2 (2026-10-13)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Allowed a further Ctrl+C during Kit shutdown to force process termination.
* Fixed Isaac Sim PhysX 6.2 contact sensors to report total contact forces as normal plus friction,
  including filtered forces and histories, and to report aggregate friction without filters or a
  detailed-contact capacity. Isaac Sim PhysX 6.1 retains its normal-only compatibility behavior.

* Fixed ``friction_forces_w`` on Isaac Sim PhysX 6.2 to return the documented aggregate vector
  shape instead of the filtered friction matrix shape.
* Fixed PhysX startup error logs in static-only scenes by avoiding empty scene-data rigid-body view requests.
* Preserved compliant-contact stiffness while randomizing friction and non-compliant restitution.


7.5.1 (2026-10-12)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Defaulted the launcher's parsed ``visualizer`` selection to an empty list instead of ``None``.
  Omission of ``--viz`` continued to select no display; code inspecting the parsed arguments could iterate
  the selection directly.

Fixed
^^^^^

* Fixed the first camera observation after :meth:`~isaaclab.envs.ManagerBasedEnv.reset` showing rigid bodies at
  their spawn pose on GPU simulation. The Fabric re-synchronization in :meth:`~isaaclab_physx.physics.PhysxManager.play`
  now runs only when the timeline resumes from pause.


7.5.0 (2026-10-10)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``ArticulationData.body_joint_wrench`` in public body order,
  using the child-side joint frame and joint anchor for force and torque.

Deprecated
^^^^^^^^^^

* Deprecated the PhysX deformable-body cfg classes in favor of the deformable-body schema
  fragments. Each class now raises a ``DeprecationWarning`` on instantiation and will be removed in
  3.2. The warning names every fragment the class's fields need and the spawner slot to put them
  in. Replace :class:`~isaaclab_physx.sim.schemas.OmniPhysicsDeformableBodyPropertiesCfg` with
  :class:`~isaaclab.sim.schemas.OmniPhysicsDeformableBodyCfg`;
  ``PhysXDeformableBodyPropertiesCfg`` with :class:`~isaaclab_physx.sim.schemas.PhysxDeformableBodyCfg`
  plus, for surface deformables, :class:`~isaaclab_physx.sim.schemas.PhysxSurfaceDeformableBodyCfg`;
  and :class:`~isaaclab_physx.sim.schemas.PhysxDeformableBodyPropertiesCfg` and the
  :class:`~isaaclab_physx.sim.schemas.DeformableBodyPropertiesCfg` alias with all three. Put them in
  ``surface_deformable_props`` when the spawner's ``physics_material`` is a surface deformable
  material and in ``volume_deformable_props`` otherwise, which is the type the legacy
  ``deformable_props`` field derived. The legacy cfgs author ``kinematic_enabled=False`` and
  ``solver_position_iteration_count=16`` by default. The fragments leave both unset, which
  simulates the same through the schema fallbacks. Set them explicitly to keep the authored USD
  identical.

Fixed
^^^^^

* Fixed :meth:`~isaaclab_physx.assets.Articulation.write_root_link_velocity_to_sim_index` and
  :meth:`~isaaclab_physx.assets.Articulation.write_root_link_velocity_to_sim_mask` writing the link velocity into
  PhysX, which stores the center-of-mass velocity. A root whose center of mass is offset from its link frame now
  moves with the written link velocity.
* Fixed missing LEAPP input semantics on PhysX deformable data by inheriting the backend-neutral data interface.
* Fixed PhysX bodies rendering at their default pose in headless Kit video recordings.
* Fixed :attr:`~isaaclab_physx.assets.ArticulationData.gravity_compensation_forces` having the wrong sign on
  reversed joints (``physics:body0`` is the child link), because the PhysX values, already in the authored joint
  direction, were flipped a second time.
* Fixed the air and contact times of :class:`~isaaclab_physx.sensors.ContactSensor` drifting with the age of the
  sensor clock. Each refresh added the difference of two growing float32 timestamps, which was off by up to 8e-5 s
  after 40 s of simulated time. It now adds the float64 time since the last refresh kept by the sensor base class.


7.4.4 (2026-10-06)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the ``--device`` default to ``cpu`` on macOS, which has no CUDA, so commands run without passing
  ``--device cpu``. Other platforms still default to ``cuda:0``.


7.4.3 (2026-10-03)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the contact sensor debug-visualization notice and the surface gripper stage-attribute fallbacks
  to use ``logger.warning`` instead of ``warnings.warn``, since they report runtime conditions that the
  caller cannot fix.
* Changed :class:`~isaaclab_physx.app.KitLauncher` to reuse the console logging handlers from
  ``isaaclab.app.logging_utils``, removing the stderr warning handler once Kit's log bridge is active.
* Missing-runtime diagnostics direct users to uv installation and source-build launch commands.

Fixed
^^^^^

* Fixed :meth:`~isaaclab_physx.assets.RigidObjectCollection.set_coms_index` and
  :meth:`~isaaclab_physx.assets.RigidObjectCollection.set_coms_mask` raising a ``KeyError`` because the
  center-of-mass poses were passed to the PhysX tensor API as ``wp.transformf`` instead of ``float32``.
* Fixed :meth:`~isaaclab_physx.assets.RigidObjectCollection.set_coms_index` and
  :meth:`~isaaclab_physx.assets.RigidObjectCollection.set_coms_mask` leaving the unselected entries of
  :attr:`~isaaclab_physx.assets.RigidObjectCollectionData.body_com_pose_b` zeroed when they were called for a
  subset of bodies or environments before the property was first read.
* Fixed :meth:`~isaaclab_physx.assets.RigidObjectCollection.set_inertias_index` and
  :meth:`~isaaclab_physx.assets.RigidObjectCollection.set_inertias_mask` failing in the PhysX backend because the
  inertias were passed to the PhysX tensor API with the wrong layout.
* Fixed inertia writes leaving cached center-of-mass poses and their derived states stale when PhysX
  recomputed the principal-axis rotation.
* Report the source-build launch hint without requiring the ``ISAACLAB_PATH`` environment variable.


7.4.2 (2026-10-02)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* :class:`~isaaclab_physx.app.KitLauncher` reads whether the run has the Kit visualizer from the ``visualizer``
  selection (``--visualizer kit``) instead of the removed ``kit_visualizer`` launcher argument.
* **Breaking:** :class:`~isaaclab_physx.app.KitLauncher` no longer reads a ``headless`` launcher argument: it opens
  a window exactly when ``--visualizer`` selects ``kit`` and neither ``HEADLESS=1`` nor livestreaming is set, so a
  Kit visualizer only a video records from (``--video viz:kit``) runs headless. XR auto-starts under the same
  rule, when ``--visualizer`` does not select ``kit``.

Fixed
^^^^^

* Fixed frame-transformer path expressions that directly match a rigid body from also selecting
  nested rigid-body descendants.
* Added a PhysX warning and known-issues documentation for GPU articulation scenes that may hit the known solver
  partition aliasing issue, and pointed users to ``PhysxCfg(gpu_max_num_partitions=1)`` as the workaround.


7.4.1 (2026-10-01)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* :class:`~isaaclab_physx.app.KitLauncher` auto-starts XR only when the run has no Kit visualizer, whether it comes
  from the config or ``--visualizer``, so a Kit visualizer declared in the config keeps its window with ``--xr``
  instead of being forced headless.
* Removed the per-frame channel-compacting copies for normals, motion vectors, HDR color, and
  simple-shading outputs in :class:`~isaaclab_physx.renderers.IsaacRtxRenderer`.
* Changed PhysX contact, PVA, and frame-transformer debug visualization to refresh outdated
  sensor buffers before drawing.

* Skipped the joint-limit clamping counter readback when its logging level is disabled and reused
  the counter buffer across writes.

Fixed
^^^^^

* Used resolved callable defaults when constructing manager terms instead of duplicating defaults in constructors.


7.4.0 (2026-09-29)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab_physx.renderers.isaac_rtx_renderer_utils.wait_for_stage_load` to run Kit app updates
  until the USD stage has no assets left to load.
* Added the PhysX deformable-body fragments :class:`~isaaclab_physx.sim.schemas.PhysxDeformableBodyCfg`
  and :class:`~isaaclab_physx.sim.schemas.PhysxSurfaceDeformableBodyCfg`, covering the solver,
  damping, and self-collision attributes from ``PhysxBaseDeformableBodyAPI`` and the
  surface-only collision attributes from ``PhysxSurfaceDeformableBodyAPI``.
* Added the PhysX deformable material fragments
  :class:`~isaaclab_physx.sim.spawners.materials.PhysxDeformableMaterialCfg` and
  :class:`~isaaclab_physx.sim.spawners.materials.PhysxSurfaceDeformableMaterialCfg`, authoring
  ``physxDeformableMaterial:*`` attributes from ``PhysxDeformableMaterialAPI`` and
  ``PhysxSurfaceDeformableMaterialAPI``.
* Added :meth:`~isaaclab_physx.physics.PhysxManager.setup_deformable_body`, applying the
  OmniPhysics deformable sim and body anchor APIs, rest state, and visual bind pose to a prepared
  deformable mesh.

Changed
^^^^^^^

* **Breaking:** Renamed ``KitLauncher.add_app_launcher_args`` to
  :meth:`~isaaclab_physx.app.KitLauncher.add_launcher_args`, matching :func:`~isaaclab.app.add_launcher_args`.
  Replace the calls, or call :func:`~isaaclab.app.add_launcher_args`.

Removed
^^^^^^^

* Removed ``isaaclab_physx.app.show_stage_in_viewport``. Preview a USD file by spawning it into a scene and
  rendering it with the visualizer selected with ``--viz``, as the ``convert_*`` tools do.

Fixed
^^^^^

* Prevented repeated Ctrl+C presses from interrupting Kit shutdown, restoring the previous signal
  handler when shutdown returned.


7.3.0 (2026-09-28)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_physx.app.KitLauncher`, the Isaac Sim / Kit launcher formerly
  ``isaaclab.app.AppLauncher``. :func:`~isaaclab.app.launch_simulation` constructs it; scripts do not.
* Added ``launcher_type`` to :class:`~isaaclab_physx.physics.PhysxCfg`, naming the launcher its runtime needs.
* Added :class:`~isaaclab_physx.app.KitStageBackendCfg`, the simulation backend that attaches the stage to
  Kit's USD context and closes it with the simulation.
* Added :func:`~isaaclab_physx.app.show_stage_in_viewport`, which replaces ``isaaclab.sim.utils.show_stage_in_viewport``.
* Added ``set_gravity`` to :class:`~isaaclab_physx.physics.PhysxManager` to set the scene-wide gravity.

Changed
^^^^^^^

* Moved physics randomization implementations into backend ``envs.mdp.events`` modules.
  The shared ``isaaclab.envs.mdp`` terms kept their API and selected the backend internally.
* Moved Replicator color and texture implementations into the Isaac Sim backend while
  preserving the shared terms and their material and RNG attributes. Selection remained
  independent of physics; kitless runtimes reported the Kit requirement at construction.
* Removed the ``carb.Float3`` conversion from PhysX gravity randomization.
* Acquired the shared Fabric resource from an explicit stage/device configuration in Kit rendering
  consumers, without relying on a backend-specific field on ``SimulationContext``.
* Changed the Isaac RTX renderer to enable ``omni.replicator.core`` itself, so scripts no longer load it.
* Changed the ``randomize_visual_color`` and ``randomize_visual_texture_material`` Replicator event terms
  to seed Replicator with ``env.cfg.seed`` when set, since the environments' ``seed()`` no longer does.

Fixed
^^^^^

* Published canonical articulation-link paths for SDP and moved foreign-physics Fabric prim
  preparation into the shared rendering resource.
* Avoided reloading GPU PhysX scenes after explicit attachment while preserving CPU initialization
  through the Kit bridge.
* Waited for GPU-to-host copies before PhysX consumed rigid-body mass, center-of-mass, and inertia
  updates, preventing stale pinned-memory reads.


7.2.5 (2026-09-27)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Used timestamped buffers for native pose/geometry reads and Fabric geometry destinations,
  retaining native geometry batches across reads and preserving rendering cadence.
* Removed redundant zero initialization from fully overwritten asset read caches.
* Allocated articulation Jacobian, mass-matrix, and gravity-compensation outputs only when
  requested, retaining native views when no reordering was required. With CUDA memory pools
  disabled, access these quantities before graph capture.

Fixed
^^^^^

* Accepted partial environment slices at indexed asset write boundaries using views of cached device
  indices, without creating or uploading host index lists.
* Shared pending kinematic refresh between articulation and scene-data reads so one state write
  did not trigger redundant FK for separate consumers.
* Fixed PVA and contact-sensor diagnostic timings to measure device-synchronized update durations.
  Contact-sensor samples were recorded after synchronization rather than while GPU work could still be pending.


7.2.4 (2026-09-26)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Initialized PhysX deformable publications from clone-plan paths and unpadded node counts,
  including partially replicated assets and shared geometry, without completed-stage discovery.
* Published native padded nodal views and Fabric points through SDP. Moved foreign geometry updates
  into the shared Fabric resource, including same-step position changes and MPM render cadence.
* Removed redundant native Fabric geometry requests, preserving standalone rendering without a clone plan.
* Converted foreign mesh geometry directly into GPU Fabric destinations. Routed Points and
  BasisCurves through CPU Fabric for Hydra without USD point writes, transferring only due geometry.
* Fixed :meth:`~isaaclab_physx.assets.Articulation.set_fixed_tendon_position_limit_index` and
  :meth:`~isaaclab_physx.assets.Articulation.set_fixed_tendon_position_limit_mask` rejecting position limits in
  the layout the asset stores and reports them in. They now take ``wp.vec2f`` arrays of shape
  (num_envs, num_fixed_tendons), or torch tensors with a trailing dimension of 2, like the joint position limits.
* Corrected tendon configuration documentation that incorrectly described tendons as a PhysX-only feature.


7.2.3 (2026-09-25)
~~~~~~~~~~~~~~~~~~

Deprecated
^^^^^^^^^^

* Deprecated the ``body_ids`` argument of the :class:`~isaaclab_physx.assets.RigidObjectCollection` mask writers
  listed above. Pass a boolean ``body_mask`` of shape (num_bodies,) instead, or use the ``*_index`` writers with
  ``body_ids``.

Fixed
^^^^^

* Avoided repeated Isaac RTX render-update checks by checking once per camera batch before
  extracting each camera's annotator outputs.
* Fixed :meth:`~isaaclab_physx.assets.RigidObjectCollection.write_body_link_pose_to_sim_mask`,
  :meth:`~isaaclab_physx.assets.RigidObjectCollection.write_body_com_pose_to_sim_mask`,
  :meth:`~isaaclab_physx.assets.RigidObjectCollection.write_body_com_velocity_to_sim_mask`, and
  :meth:`~isaaclab_physx.assets.RigidObjectCollection.write_body_link_velocity_to_sim_mask` not accepting the
  ``body_mask`` argument that the base class and the other backends declare.


7.2.2 (2026-09-24)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the external-wrench writers to submit through
  :meth:`~isaaclab.utils.wrench_composer.WrenchComposer.get_forces_and_torques`, so a wrench that is
  already local-frame, or already global-frame at the center of mass, is sent to PhysX without
  reading the body transforms.
* Published PhysX rigid transforms and their producer-owned version through SDP, and routed Isaac RTX
  transform updates through one simulation-owned ``FabricBackend`` shared with Kit while preserving
  native PhysX Fabric updates. Stage/device identified the resource; transforms remained binding state,
  with SDP passed explicitly to updates. Fabric selection and hierarchy state moved out of core ``RenderContext``.
  Kit app updates requested current SDP transforms without an additional physics ``forward()`` call.

Fixed
^^^^^

* Fixed joint-wrench sensors applying an extra frame transformation to PhysX readings, which already used
  the child-side joint frame and anchor. Removed the redundant USD frame buffers. Force and torque values
  changed for joints with non-identity child frames; the sensor's documented frame convention was preserved.
* Replaced circular frame-conversion checks with a shared Newton/PhysX integration test using a known mass,
  gravity, and lever arm to calculate the expected nonzero wrench independently.


7.2.1 (2026-09-22)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Applied runtime camera calibration directly to Fabric columns with Warp, removing per-camera USD
  writes and matrix-batch host transfers. Cached camera selections were released with render data.
  Compiled the write kernel on first use, avoiding its compilation during camera initialization.
  This did not change the native RTX tiled renderer's restrictions on independent view projections.
* Released Fabric camera tags on stop and restored authored calibration on reinitialization so
  rendered projections matched the reported intrinsic matrices after stop/reset.

Fixed
^^^^^

* Fixed PhysX ``FrameTransformer`` reusing the last offset when distinct bodies
  share the same implicit frame name.


7.2.0 (2026-09-21)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``PhysxBackendCfg`` to share a native simulation view by its stage identifier through
  ``SimulationContext.get_or_create_backend(cfg)``.
* Exposed the registry-owned resource as ``PhysxManager.backend`` and ``PhysxSceneDataBackend.backend``.

Changed
^^^^^^^

* Shared one registry-owned native simulation view between physics and scene data, removing an
  unused duplicate Warp view. Existing physics-view access remained unchanged.


7.1.4 (2026-09-20)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the announced removal release in deprecation warnings, docstrings and forwarding-shim
  messages to ``3.1``, so every deprecated symbol names the same release. Some notices said
  ``4.0`` and others ``5.0``, leftovers from earlier numbering, so a deprecated class and the
  shim or alias forwarding to it could advertise different removals. No symbol was added,
  renamed or removed.

Deprecated
^^^^^^^^^^

* Deprecated the PhysX schema cfg classes in favor of the single-namespace schema fragments. Each
  class now raises a ``DeprecationWarning`` on instantiation and will be removed in 3.2. The warning
  names *every* fragment the class's fields need, including the fields it inherits from a legacy
  base, so following it does not drop authored properties. Replace
  :class:`~isaaclab_physx.sim.schemas.PhysxRigidBodyPropertiesCfg` with
  ``[UsdPhysicsRigidBodyCfg(...), PhysxRigidBodyCfg(...)]``;
  :class:`~isaaclab_physx.sim.schemas.PhysxJointDrivePropertiesCfg` with
  ``[UsdPhysicsDriveCfg(...), PhysxJointCfg(...)]``;
  :class:`~isaaclab_physx.sim.schemas.PhysxCollisionPropertiesCfg` with
  ``[UsdPhysicsCollisionCfg(...), PhysxCollisionCfg(...)]``;
  :class:`~isaaclab_physx.sim.schemas.PhysxArticulationRootPropertiesCfg` with
  :class:`~isaaclab_physx.sim.schemas.PhysxArticulationCfg`; and the
  ``Physx*MeshPropertiesCfg`` cooking classes with their ``Physx*Cfg`` fragments
  (:class:`~isaaclab_physx.sim.schemas.PhysxConvexHullCfg`,
  :class:`~isaaclab_physx.sim.schemas.PhysxConvexDecompositionCfg`,
  :class:`~isaaclab_physx.sim.schemas.PhysxTriangleMeshCfg`,
  :class:`~isaaclab_physx.sim.schemas.PhysxTriangleMeshSimplificationCfg`,
  :class:`~isaaclab_physx.sim.schemas.PhysxSDFMeshCfg`). Pass fragments as a list in the matching
  spawner slot. The PhysX deformable and tendon cfgs are unaffected.
* Reworded the Isaac Lab 2.x schema aliases (``RigidBodyPropertiesCfg``, ``JointDrivePropertiesCfg``,
  ``CollisionPropertiesCfg``, ``ArticulationRootPropertiesCfg``, ``MeshCollisionPropertiesCfg`` and
  the mesh-cooking aliases) to point their ``DeprecationWarning`` at the fragment replacement rather
  than at the now also-deprecated ``Physx*PropertiesCfg`` classes. The material and tendon aliases
  are unaffected.


7.1.3 (2026-09-12)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`~isaaclab_physx.sensors.ContactSensor` reporting the last in-contact force forever after a
  body left contact on GPU (issue #7613), when the sensor was configured with ``history_length=0`` and its
  data was read less often than every physics step (for example once per policy step with
  ``lazy_sensor_update=True``). PhysX zeroes the net contact force of a body only on the exact physics step
  where its contact is lost, so a lazily refreshed sensor skipped that step. The PhysX getters are now
  called on every physics step regardless of the history length, while the warp kernels that consume the
  fetched buffers stay lazy. As a consequence, :meth:`~isaaclab_physx.sensors.ContactSensor.update` now
  raises a ``RuntimeError`` for such sensors when called inside an outer CUDA graph capture, as it already
  did for history-bearing sensors: update the sensor outside the capture.


7.1.2 (2026-09-10)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed a SIGSEGV crash when calling ``SimulationContext.play()`` a second time after
  ``SimulationContext.stop()`` without an intervening ``reset()``, e.g. registering a raw
  ``omni.timeline`` event subscription and cycling play/stop twice on the GPU PhysX pipeline.
  ``PhysxManager`` now detaches the PhysX stage on ``stop()`` so the next play's automatic
  re-warmup reattaches cleanly instead of calling ``attach_stage`` on a stage that PhysX still
  considered attached, which corrupted its internal view registry.


7.1.1 (2026-09-09)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed ``IsaacRtxRenderer.render()`` to pass the tiled annotator buffer to
  ``reshape_tiled_image`` as a 3D array instead of flattening it to 1D. Large environment counts
  and camera resolutions no longer overflow the maximum size of a single Warp array dimension.


7.1.0 (2026-09-08)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Handled empty Isaac RTX annotator warm-up frames without invalid Warp slicing.
* Fixed :meth:`compute_first_contact` and :meth:`compute_first_air` on the contact sensor silently
  missing touchdowns and lift-offs once the simulation had run for a few seconds (issue #7283).
  Their ``abs_tol`` argument now defaults to ``None``, which resolves to half the sensor update
  interval instead of a fixed ``1e-8``. The old value was around 100x smaller than the float32
  rounding error of the sensor clock, so most transitions were dropped. Callers that relied on the
  previous behavior can pass ``abs_tol=1e-8`` explicitly.
  Both methods now also refresh outdated sensor buffers before comparing, so a sensor with
  ``history_length=0`` no longer reports the previous step's transitions when it is queried before
  its data is read.


7.0.1 (2026-09-06)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed fixed tendons to be named after their ``PhysxTendonAxisRootAPI`` instance rather than the
  joint prim carrying it, matching OVPhysX and Newton. Code that looked a tendon up by its joint
  name, through ``find_fixed_tendons`` or ``SceneEntityCfg.fixed_tendon_names``, must use the
  instance name.


7.0.0 (2026-09-05)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Routed production PhysX cloning through the simulation-owned
  ``PhysxReplicateContext.replicate(plan)`` contract and removed ``PHYSICS_CONTEXT``, ``queue(...)``,
  and ``queue_mapping(...)``. Standalone tooling may continue to use ``physx_replicate(...)`` with
  NumPy arrays; its unused ``device`` argument was removed.
* Changed the IMU and PVA sensors to read linear and angular accelerations from the PhysX solver
  (:meth:`RigidBodyView.get_accelerations`) instead of finite-differencing the body velocity
  between updates. The reported acceleration now includes the rigid-body transport terms for the
  sensor offset from the center of mass and no longer produces spurious spikes when velocities are
  written directly (for example on environment resets or teleports). The reading is available from
  the first sensor update and is independent of the sensor update period. The PVA sensor keeps
  reporting a kinematic acceleration (no gravity bias), so a body in free fall now reads ``-g``
  instead of a finite-difference estimate.

* Changed the PVA sensor's world-frame gravity direction from a public per-instance
  ``GRAVITY_VEC_W`` proxy array to the internal ``_gravity_vec_w`` scene-wide vector, matching the
  OvPhysX sensor. Gravity is scene-wide on this backend, so the per-instance buffer held one
  broadcast value. Code reading ``pva_sensor.GRAVITY_VEC_W`` should read
  ``pva_sensor.data.projected_gravity_b`` instead; the identically-named attribute on the asset
  data classes is unaffected.

Fixed
^^^^^

* Fixed :class:`~isaaclab_physx.sensors.Imu` and :class:`~isaaclab_physx.sensors.Pva` reporting
  gravity captured at sensor initialization. Both sensors now re-read the scene gravity on every
  update, so runtime randomization through
  :func:`~isaaclab.envs.mdp.events.randomize_physics_scene_gravity` is reflected in the
  accelerometer bias and the projected gravity direction.


6.0.0 (2026-09-04)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_physx.sim.schemas.PhysxTendonAxisCfg` for configuring the
  ``PhysxTendonAxisAPI`` properties of existing fixed-tendon instances.
* Added ``lower_limit`` and ``upper_limit`` to
  :class:`~isaaclab_physx.sim.schemas.PhysxTendonAxisRootCfg` and
  :class:`~isaaclab_physx.sim.schemas.PhysxFixedTendonPropertiesCfg`.

Changed
^^^^^^^

* Renamed ``PhysxFixedTendonCfg`` to
  :class:`~isaaclab_physx.sim.schemas.PhysxTendonAxisRootCfg` and
  ``PhysxSpatialTendonCfg`` to
  :class:`~isaaclab_physx.sim.schemas.PhysxTendonAttachmentRootCfg` so every fragment name matches
  its USD schema. No compatibility aliases are provided.
* Added ``instance_names`` to :class:`~isaaclab_physx.sim.schemas.PhysxTendonAxisRootCfg` and
  :class:`~isaaclab_physx.sim.schemas.PhysxTendonAttachmentRootCfg`. Pass one name or a list to select
  existing tendon instances; the default ``None`` preserves the previous broadcast behavior.
* Changed :class:`~isaaclab_physx.sim.schemas.PhysxTendonAttachmentRootCfg` to configure only
  ``PhysxTendonAttachmentRootAPI`` instances. Leaf and intermediate attachment topology remains
  asset-authored.
* Renamed PhysX contact sensor normal and filtered-friction outputs to use the shared explicit
  force names. Aggregate friction remains unsupported; use ``friction_force_matrix_w`` with
  configured filter objects. ``net_forces_w`` is the total contact force; PhysX cannot compute
  it, so the property returns ``net_normal_forces_w`` and warns. ``friction_forces_w`` is the
  aggregate friction force; PhysX only provides filtered friction, so the property returns
  ``friction_force_matrix_w`` and warns (known limitations planned to be fixed in a later
  release).
* Added ``friction_force_matrix_w_history`` for filtered friction force history.

Removed
^^^^^^^

* Removed the per-prim ``apply_fixed_tendon`` and ``apply_spatial_tendon`` functions from
  :mod:`isaaclab_physx.sim.schemas`. Configure tendon fragments through
  :func:`isaaclab.sim.schemas.apply_fixed_tendon_properties` and
  :func:`isaaclab.sim.schemas.apply_spatial_tendon_properties`, respectively.

Fixed
^^^^^

* Fixed :class:`~isaaclab_physx.renderers.IsaacRtxRenderer` rendering ``simple_shading_*``
  camera outputs through the full path-tracing pipeline. The renderer selected only the
  Minimal shading level, through the process-wide ``/rtx/minimal/mode`` carb setting, while
  leaving the render mode at ``RealTimePathTracing``. It now authors
  ``omni:rtx:rendermode = "Minimal"`` and ``omni:rtx:minimal:mode`` on the requesting render
  product, matching the OVRTX renderer. Cameras requesting different shading levels no longer
  overwrite each other, and color cameras, the Kit viewport, and deterministic rendering keep
  path tracing.


5.3.1 (2026-09-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added translation of :attr:`~isaaclab.physics.PhysicsCfg.deterministic` in ``PhysxManager``, which
  enables :attr:`~isaaclab_physx.physics.PhysxCfg.enable_enhanced_determinism`.


5.3.0 (2026-08-30)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added config-owned construction to ``IsaacRtxRendererCfg`` through its ``class_type`` field.

Changed
^^^^^^^

* Changed the tendon fragment functions (e.g. the ``func`` behind
  :class:`~isaaclab_physx.sim.schemas.PhysxFixedTendonCfg`) to author on the given prim
  only. Target selection, including subtree matching via prim path expressions, is now
  owned by the core family writers such as
  :func:`~isaaclab.sim.schemas.apply_fixed_tendon_properties`; pass
  ``f"{prim_path}(/.*)?"`` to those writers to reach descendant tendon prims.


5.2.1 (2026-08-27)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed PhysX scene-data rigid-body views resolving same-named USD joint prims
  when synchronizing PhysX simulations with Newton visualizers.


5.2.0 (2026-08-22)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added batched GPU material-channel writes through Fabric for Isaac RTX rendering.


5.1.1 (2026-08-21)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** The Isaac RTX renderer now raises an error for albedo and simple-shading outputs on Isaac Sim
  versions before 6.0, rather than silently omitting them. Upgrade Isaac Sim or remove those data types.


5.1.0 (2026-08-20)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``IsaacRtxRendererCfg.enable_scene_partitioning`` and
  ``IsaacRtxRendererGlobalSettingsCfg.show_all_partitions_by_default`` settings.
  The latter optionally overrides AppLauncher's visualization-scoped spectator
  setting and requires spatially separated environments when enabled.
* Added CUDA graph replay for graphable Newton actuators running on the PhysX
  backend.

Changed
^^^^^^^

* Changed :meth:`~isaaclab_physx.renderers.IsaacRtxRenderer.prepare_stage` to
  author per-environment scene-partition attributes according to
  ``IsaacRtxRendererCfg.enable_scene_partitioning``, which defaults to enabled.
  Set ``IsaacRtxRendererCfg(enable_scene_partitioning=False)`` to preserve the
  previous unpartitioned behavior.
* Routed PhysX articulation actuator setup, compute, reset, and command
  submission through :class:`~isaaclab.actuators.ActuatorCollection`.
* Prevented stateful Newton actuators from running inside caller-owned CUDA
  graph captures; let the PhysX adapter manage their alternating graphs.

Fixed
^^^^^

* Fixed importing the rigid-object-collection kernels when runtime type annotations include both
  Warp arrays and PyTorch tensors.


5.0.1 (2026-08-14)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed prim path expressions to spell a single path segment ``[^/]`` rather than ``.``, so each
  pattern selects what it selected before now that ``.`` matches ``/`` in
  :func:`~isaaclab.sim.utils.find_matching_prims`.

Fixed
^^^^^

* Fixed physics views receiving a regular expression where the engine expects a glob. The
  conversion rewrote only ``.*`` and left a segment-safe wildcard untouched, so the view matched
  no bodies; it now goes through :func:`~isaaclab.sim.utils.path_expr_to_glob`.
* Fixed :class:`~isaaclab_physx.sensors.FrameTransformer` corrupting a prim path expression while
  stripping the environment segment, which split a ``[^/]`` character class in half.


5.0.0 (2026-08-11)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed the Isaac RTX override of the unused temporal-camera-data capability method and the
  empty ``isaaclab_physx.video_recording`` package.

Fixed
^^^^^

* Fixed PhysX IMU and PVA acceleration for lazy reads and nonzero update periods.


4.2.1 (2026-08-09)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Newton 1.5 actuator target bindings on the PhysX backend.
* Fixed the ``isaaclab_ppisp`` import error raised by
  :class:`~isaaclab_physx.renderers.IsaacRtxRenderer` when ``CameraCfg.isp_cfg`` is set.
  It pointed at ``pip install isaaclab[all]``, but the ``all`` extra never carried
  ``isaaclab_ppisp`` -- the extension ships with the base ``isaaclab`` wheel.


4.2.0 (2026-08-08)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`close` to the PhysX Fabric frame view, removing its per-view Fabric
  index attributes so that views recreated over the same prims no longer accumulate
  attributes. Views dropped without closing are cleaned up on garbage collection,
  with a warning.

Changed
^^^^^^^

* **Breaking:** Removed ``eye`` and ``lookat`` fields from the Kit perspective video recorder
  config.  The Kit perspective recorder no longer repositions the viewport camera; camera
  placement is the sole responsibility of :class:`~isaaclab_visualizers.kit.KitVisualizer`.

* Added :meth:`~isaaclab_physx.physics.PhysxManager.video_capture_backend` classmethod
  (returns ``"kit"``). The headless video pump is now registered via
  :meth:`~isaaclab.sim.SimulationContext.add_render_callback` in
  :meth:`~isaaclab_physx.physics.PhysxManager.initialize` instead of the
  deleted ``recording_hooks`` module.

Fixed
^^^^^

* Fixed camera world-pose resolution stalling at high environment counts under the
  PhysX backend, which caused multi-second pauses between rendered frames and
  benchmark timeouts.
* Fixed Newton actuator target forwarding on the PhysX backend.


4.1.0 (2026-08-05)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Removed ``eye`` and ``lookat`` fields from the Kit perspective video recorder
  config.  The Kit perspective recorder no longer repositions the viewport camera; camera
  placement is the sole responsibility of :class:`~isaaclab_visualizers.kit.KitVisualizer`.

* Added :meth:`~isaaclab_physx.physics.PhysxManager.video_capture_backend` classmethod
  (returns ``"kit"``). The headless video pump is now registered via
  :meth:`~isaaclab.sim.SimulationContext.add_render_callback` in
  :meth:`~isaaclab_physx.physics.PhysxManager.initialize` instead of the
  deleted ``recording_hooks`` module.


4.0.1 (2026-08-04)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed PhysX lifecycle ownership to preserve Isaac Sim's simulation manager
  when its default callbacks can be disabled at startup while retaining the
  compatibility takeover for older versions.


4.0.0 (2026-08-02)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Removed ``PhysxDeformableCollisionPropertiesCfg`` and the ``contact_offset`` /
  ``rest_offset`` fields it contributed to
  :class:`~isaaclab_physx.sim.schemas.PhysxDeformableBodyPropertiesCfg`. They were authored onto
  the deformable body prim, but PhysX reads collision offsets off the collider, which for a
  deformable is its simulation mesh, so the values never reached the solver and it fell back to
  the PhysX defaults. Pass the offsets through the mesh spawner's ``collision_props`` instead, for
  example ``collision_props=[PhysxCollisionCfg(rest_offset=0.0005, contact_offset=0.005)]``.


3.1.5 (2026-08-01)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added deformable nodal position export on the PhysX SceneData backend so soft
  bodies and cloth can drive Newton Warp / OVRTX shadow visualization.
* Added the ``as_proxy`` return-mode option to PhysX asset finder methods.
  ``as_proxy=False`` is the default and returns the legacy selector
  representation, while ``as_proxy=True`` opts into cached
  :class:`~isaaclab.utils.warp.ProxyArray` selectors. Pass their explicit
  ``.warp`` or ``.torch`` views to downstream APIs.

Changed
^^^^^^^

* Cached stable articulation and rigid asset read launches to reduce repeated
  Warp launch setup on PhysX. No user migration is required.

Fixed
^^^^^

* Fixed Isaac RTX renderer initialization in minimal Kit experiences by dynamically
  enabling ``omni.replicator.core`` before importing it, avoiding startup resolution
  of its bundled Warp dependency.
* Fixed PhysX indexed articulation writes to accept signed 32-bit and 64-bit
  environment and item selectors without Torch conversion tensors.
* Fixed stale pose-, velocity-, and center-of-mass-derived rigid asset data
  immediately after simulation state and property writes.
* Fixed fixed and spatial tendon property writers to accept the selector
  arguments advertised by the common articulation interface.
* Fixed stale mass matrix and gravity compensation reads immediately after
  mass, inertia, and armature writes.
* Fixed dynamics reads for reversed USD joint relationships.


3.1.4 (2026-07-31)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added structured summary and JSON output to PhysX sensor micro-benchmarks.
* Added matched plane and deterministic rough-terrain phases to the ray caster
  sensor micro-benchmark.

Changed
^^^^^^^

* Changed the physx asset micro-benchmarks from separate method and data scripts
  to one combined script per asset concept. Run the retained
  benchmark_<asset>.py script to produce both historical result artifacts.

Fixed
^^^^^

* Fixed articulation-data micro-benchmarks to use stable PhysX state, mass-property, and dynamics buffers.


3.1.3 (2026-07-30)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Cached stable articulation read launches to reduce repeated Warp launch setup on PhysX.
  No user migration is required.


3.1.2 (2026-07-29)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed full-articulation resets forwarding an unsupported slice to stateful
  Isaac Lab actuators.


3.1.1 (2026-07-28)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for :attr:`~isaaclab.sensors.camera.CameraCfg.background_color` in
  :class:`~isaaclab_physx.renderers.IsaacRtxRenderer`. When set, applies
  ``/rtx/background/source/type = 2`` (Color) and ``/rtx/background/source/color`` via the
  settings manager during camera setup.

Fixed
^^^^^

* Fixed :class:`~isaaclab_physx.renderers.IsaacRtxRenderer` failing with
  ``Annotator SimpleShadingSD is not attached to any render products`` when
  multiple environments sequentially request ``simple_shading_*`` camera
  outputs in the same Kit process. Each tiled render product is given a
  unique UUID name, and the owned HydraTexture is destroyed on cleanup to
  avoid leaking render products across env create/destroy cycles.


3.1.0 (2026-07-25)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Updated :class:`~isaaclab_physx.renderers.IsaacRtxRenderer` to use the renamed
  ``"instance_segmentation"`` data type (previously ``"instance_segmentation_fast"``).
  The renderer maps this key to the Replicator ``"instance_segmentation_fast"`` annotator internally.


3.0.0 (2026-07-24)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added backend joint/body ordering introspection properties to
  :class:`~isaaclab_physx.assets.Articulation`.
* Added :data:`~isaaclab_physx.cloner.PHYSICS_CONTEXT`, the backend's default physics
  replication context referenced by asset cfgs. USD clones for visuals are added
  automatically under Kit by :func:`~isaaclab.cloner.replicate`.

Changed
^^^^^^^

* Changed :attr:`~isaaclab.assets.ArticulationData.body_mass` and
  :attr:`~isaaclab.assets.ArticulationData.body_inertia` to refresh from the
  simulation lazily, at most once per simulation step, instead of on every
  read. Values written directly through the tensor view become visible at the
  first read after the next simulation update; use the asset's
  :meth:`~isaaclab.assets.Articulation.set_masses_index` and
  :meth:`~isaaclab.assets.Articulation.set_inertias_index` for immediately
  coherent writes.
* **Breaking:** Changed :attr:`~isaaclab_physx.physics.PhysxCfg.enable_external_forces_every_iteration`
  to default to ``True``. Remove explicit ``True`` overrides; explicit ``False``
  overrides emit a ``DeprecationWarning`` because the PhysX flag will be removed
  in a future release.
* Changed the RTX renderer to rely on automatic camera support from :class:`isaaclab.app.AppLauncher`.

Removed
^^^^^^^

* Removed ``config/extension.toml`` Kit extension manifest. Inter-package dependencies are now
  declared via PEP 508 ``file:`` references in ``[project.dependencies]`` of ``pyproject.toml``,
  ensuring standalone pip installs resolve local checkouts without a package index.
* Removed the ``write_joint_state_data`` and ``write_joint_vel_data`` kernels
  from ``isaaclab_physx.assets.articulation.kernels``. Prefer the public-order
  asset write APIs (:meth:`~isaaclab.assets.Articulation.write_joint_position_to_sim_index`
  and its siblings), which apply the ordering conversion internally. Code that
  works directly with raw solver views can instead launch the public elementwise
  reorder kernels (the ``reorder_2d_user_to_backend`` /
  ``reorder_2d_backend_to_user`` and ``reorder_3d_user_to_backend`` /
  ``reorder_3d_backend_to_user`` family) from
  ``isaaclab.assets.articulation.ordering_kernels`` together with the asset's
  ordering maps.
* Removed ``queue_physx_replication``: direct the contexts through
  :attr:`~isaaclab.assets.AssetBaseCfg.cloning_contexts` and
  :func:`~isaaclab.cloner.queue_replication` instead.

Fixed
^^^^^

* Fixed unnecessary wrench-buffer resets when PhysX articulations had no instantaneous wrenches.
* Reduced PhysX frame-transformer update overhead by caching the PhysX transform view and reusing a recorded Warp
  kernel launch on CUDA devices.
* Reduced PhysX joint-wrench sensor update overhead by caching the PhysX wrench view and reusing a recorded Warp
  kernel launch on CUDA devices.
* Fixed excessive PhysX IMU and PVA update overhead by reusing typed physics buffers and recorded kernel launches.
* Reduced PhysX ray-caster update overhead by caching the PhysX transform view and replaying its Warp kernels through
  a CUDA graph. Updating the sensor while an outer CUDA graph capture is active now raises an error, since replays of
  such a graph would consume stale transforms.
* Fixed :class:`~isaaclab_physx.sensors.ContactSensor` failing to initialize on assets with nested
  rigid-body hierarchies (e.g. USD generated by the URDF importer in Isaac Sim 6.0 and later). The
  PhysX rigid-body and contact views are now created from one path expression per body instead of a
  single parent-level name alternation, which could not address bodies nested under other bodies.
* Fixed PhysX tensor views being invalidated when the PhysX backend configuration
  was imported before Kit startup.
* Fixed Fabric frame view initialization when the hierarchy bindings had not already been imported.
* Fixed PhysX CPU simulation initialization failing to create tensor views because
  no USD stage was attached.
* Fixed optional Isaac Sim extensions invalidating PhysX tensor views when they
  loaded Isaac Sim's simulation manager after Isaac Lab's physics manager.
* Fixed Kit viewport camera updates loading Isaac Sim's bundled Warp extension
  through ``isaacsim.core.rendering_manager``.
* Fixed the GUI application missing the Fabric extension required by the PhysX manager.
* Fixed PhysX scene-data provider visualizer updates for heterogeneous clone
  plans whose prototype sources are not all under ``env_0``.
* Fixed CPU PhysX collision broadphase initialization by restoring backend
  registration without explicitly attaching the USD stage.
* Fixed intermittent ``double free or corruption`` (SIGABRT) in
  :class:`~isaaclab_physx.cloner.PhysxReplicateContext` when running fully-heterogeneous
  scenes with one variant per environment on multiple GPUs. Calling
  ``rep.replicate()`` once per source with a single self-target is known to trigger
  native heap corruption under mGPU due to per-call PhysX-internal allocations.
  For layouts where every source maps only to its own environment no cross-env
  replication is needed; the replicator registration is now skipped so PhysX parses
  the source prims directly from the stage.


2.9.1 (2026-07-15)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab_physx.renderers.isaac_rtx_renderer.IsaacRtxRenderer.update_geometries`
  as a no-op hook implementation; Isaac RTX reads deformable geometry from the
  USD stage directly.


2.9.0 (2026-07-12)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_physx.sim.schemas.PhysxArticulationCfg`, the ``physxArticulation:*``
  single-namespace articulation-root fragment (PhysX ``PhysxArticulationAPI``). It carries
  ``articulation_enabled``, ``enabled_self_collisions``, solver position / velocity iteration
  counts, and sleep / stabilization thresholds, and composes in an ``articulation_props`` fragment
  list applied via :func:`~isaaclab.sim.schemas.apply_articulation_root_properties`.


2.8.2 (2026-07-11)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab_physx.renderers.isaac_rtx_renderer_utils.apply_isaac_rtx_determinism_settings`
  to apply Isaac RTX RealTimePathTracing and RTPT cache settings for reproducible rendering.
* Added :class:`~isaaclab_physx.renderers.isaac_rtx_renderer.IsaacRtxRenderer` support for
  ``/isaaclab/render/deterministic`` (set via ``--deterministic``).

Changed
^^^^^^^

* Changed the buffer update of the contact sensor to capture its warp kernels into CUDA
  graphs and replay them on subsequent updates, reducing the per-step CPU overhead of the
  sensor. The PhysX tensor reads still run eagerly since they cannot be graph-captured.
  The kernels also run eagerly on CPU devices or when graph capture fails. Updating the
  sensor while an outer CUDA graph capture is active now raises an error, since replays
  of such a graph would consume stale contact data.


2.8.1 (2026-07-10)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the headless RTX video pump so it still updates Kit on demand when a frame is requested,
  after :attr:`~isaaclab.sim.SimulationContext.is_rendering` stopped reporting offscreen rendering
  as continuous rendering. Offscreen frames are now pumped only when requested, not every step.
* Fixed physics corruption when recording video with ``--video --device cpu``: the Kit
  ``app.update()`` inside :class:`~isaaclab_physx.video_recording.IsaacsimKitPerspectiveVideo`
  now guards ``/app/player/playSimulations`` so physics is not advanced mid-render.


2.8.0 (2026-07-09)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Removed
  :attr:`~isaaclab_physx.renderers.IsaacRtxRendererGlobalSettingsCfg.rendering_mode`
  and the ``performance``, ``balanced``, and ``quality`` RTX preset files.
  Override individual settings through
  :class:`~isaaclab_physx.renderers.IsaacRtxRendererGlobalSettingsCfg` fields or
  ``carb_settings`` instead.

Fixed
^^^^^

* Fixed :meth:`~isaaclab_physx.renderers.isaac_rtx_renderer.IsaacRtxRenderer.read_output`
  leaving a stale segmentation ``idToLabels`` mapping in ``camera.data.info`` when an
  annotator stopped emitting metadata on a later frame. Per-output metadata is now
  replaced (not merged) each frame, so a dropped mapping resets to ``None``.


2.7.1 (2026-07-08)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab.utils.warp.fabric.decompose_indexed_fabric_transforms`
  and :func:`~isaaclab.utils.warp.fabric.compose_indexed_fabric_transforms`
  Warp kernels.  They mirror the existing
  ``decompose_fabric_transformation_matrix_to_warp_arrays`` /
  ``compose_fabric_transformation_matrix_from_warp_arrays`` kernels but
  operate on :class:`wp.indexedfabricarray`, so the view-to-fabric mapping
  is baked into the array and the kernel just dereferences
  ``ifa[view_index]`` instead of taking a separate ``mapping`` argument.

* Added :func:`~isaaclab.utils.warp.fabric.update_indexed_local_matrix_from_world`
  and :func:`~isaaclab.utils.warp.fabric.update_indexed_world_matrix_from_local`
  Warp kernels that propagate ``local = world * inv(parent)`` and
  ``world = local * parent`` directly on Fabric storage matrices.

* Added Fabric-accelerated local-pose read/write paths to
  :class:`~isaaclab_physx.sim.views.FabricFrameView`.  Local-pose
  operations now use :class:`wp.indexedfabricarray` to read and write
  ``omni:fabric:localMatrix`` directly on the GPU, propagating between
  parent world matrices and child local/world matrices via Warp kernels
  without round-tripping through USD.

* Added topology-change recovery via automatic ``PrepareForReuse`` detection
  and per-selection index rebuild.

Changed
^^^^^^^

* :class:`~isaaclab_physx.sim.views.FabricFrameView` now writes Fabric
  ``omni:fabric:worldMatrix`` and ``omni:fabric:localMatrix`` through the
  new context-managed
  :class:`~isaaclab.sim.views.FrameViewSpaceWriterBase` scope.  Each scope:

  - eagerly writes both the primary matrix (world or local, per the
    chosen space) and derives the opposite-space matrix in a single Warp
    kernel on ``__exit__``;
  - calls ``wp.synchronize()`` once on ``__exit__``;
  - pauses :meth:`IFabricHierarchy.track_local_xform_changes` and
    :meth:`track_world_xform_changes` while the scope is active and
    restores their prior state on exit, so Fabric Hierarchy's
    ``update_world_xforms()`` on the next tick has no recorded changes
    to replay for these prims.  The Fabric Scene Delegate (FSD) reads
    ``omni:fabric:worldMatrix`` from Fabric storage directly and
    observes the writes.
  - runs the opposite-space derive + ``wp.synchronize()`` on exit even
    when the scope unwinds via exception (including ``KeyboardInterrupt``
    in interactive notebooks), as a best-effort to keep ``worldMatrix``
    and ``localMatrix`` mutually consistent prim-by-prim.  The partial
    write itself is not rolled back -- callers needing transactional
    semantics should snapshot the matrices themselves before entering
    the scope.

  Two persistent selections back the two access modes: ``_sel_ro``
  (``worldMatrix=RO, localMatrix=RO``, steady state) and ``_sel_rw``
  (``worldMatrix=RW, localMatrix=RW``, used inside a writer scope).
  Both are built once during ``_initialize_fabric`` and kept for the
  view's lifetime; the writer flips a single ``_is_rw`` flag on
  enter/exit and neither selection is rebuilt on the flip.  The RO
  steady state tells Fabric Hierarchy's next ``update_world_xforms()``
  tick that no attribute is user-authored, so it leaves the pair
  alone.
* Changed the ``newton[sim]`` dependency pin of the ``newton`` extra to Newton
  commit ``c7ae7c7648cd0717df39e5c94b95d5a02c997320`` and added the
  ``newton-usd-schemas`` dependency required by Newton's USD parsing.

Deprecated
^^^^^^^^^^

* Deprecated ``get_scales`` / ``set_scales`` on ``FabricFrameView``.  For
  reads, use the explicit ``get_local_scales`` (operates on
  ``localMatrix``) or ``get_world_scales`` (composed world-space scale).
  For writes, use the writer scope's ``set_scales``.  The deprecated
  methods still work but emit a ``DeprecationWarning``; ``FabricFrameView``
  defaults to world (preserving prior behavior).


2.7.0 (2026-07-04)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_physx.sim.spawners.materials.PhysxMaterialCfg`, a single-namespace
  ``physxMaterial`` rigid-body physics-material fragment (compliant-contact spring stiffness/damping
  and the friction/restitution combine-mode tokens) backing ``PhysxMaterialAPI``.
* Added :attr:`~isaaclab_physx.sim.spawners.materials.PhysxMaterialCfg.damping_combine_mode` (writes
  ``physxMaterial:dampingCombineMode``) and
  :attr:`~isaaclab_physx.sim.spawners.materials.PhysxMaterialCfg.compliant_contact_acceleration_spring`
  (writes ``physxMaterial:compliantContactAccelerationSpring``), completing the fragment's coverage
  of ``PhysxMaterialAPI``. Also added the same two fields to the legacy
  :class:`~isaaclab_physx.sim.spawners.materials.PhysxRigidBodyMaterialCfg`.


2.6.2 (2026-07-02)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the public export of
  :class:`~isaaclab_physx.renderers.IsaacRtxRendererGlobalSettingsCfg`.


2.6.1 (2026-07-01)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the ``newton[sim]`` dependency pin to Newton commit
  ``2064e3b79807dcc1679d1eb86ef7efd9ef0f28ee``. Projects that install Newton
  separately should use this commit with ``warp-lang==1.15.0.dev20260626``.

Fixed
^^^^^

* Fixed :class:`~isaaclab_physx.assets.RigidObject` center-of-mass writes for
  compatibility with Warp 1.15.


2.6.0 (2026-06-30)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_physx.renderers.IsaacRtxRendererGlobalSettingsCfg`
  to configure process-global Isaac RTX quality settings from
  :class:`~isaaclab_physx.renderers.IsaacRtxRendererCfg`.

Fixed
^^^^^

* Fixed a crash in :class:`~isaaclab_physx.physics.PhysxManager` when ``omni.physx`` is reloaded during a session.


2.5.0 (2026-06-28)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the PhysX mesh-collision cooking fragments:
  :class:`~isaaclab_physx.sim.schemas.PhysxConvexHullCfg`,
  :class:`~isaaclab_physx.sim.schemas.PhysxConvexDecompositionCfg`,
  :class:`~isaaclab_physx.sim.schemas.PhysxTriangleMeshCfg`,
  :class:`~isaaclab_physx.sim.schemas.PhysxTriangleMeshSimplificationCfg`, and
  :class:`~isaaclab_physx.sim.schemas.PhysxSDFMeshCfg`. Each is a single-namespace
  :class:`~isaaclab.sim.schemas.MeshCollisionFragment` owning one ``physx*Collision:*`` namespace and
  applied schema, dispatched via :func:`~isaaclab.sim.schemas.apply_mesh_collision_properties`.
* Added the :class:`~isaaclab_physx.sim.schemas.PhysxJointCfg` joint-drive fragment
  (``physxJoint:*`` / ``PhysxJointAPI``), carrying ``max_joint_velocity`` (with the legacy
  ``max_velocity`` deprecation alias). Applied alongside
  :class:`~isaaclab.sim.schemas.UsdPhysicsDriveCfg` via
  :func:`~isaaclab.sim.schemas.apply_joint_drive_properties`.
* Added :func:`~isaaclab_physx.sim.schemas.apply_physx_joint`, the dedicated applier for
  :class:`~isaaclab_physx.sim.schemas.PhysxJointCfg` that converts ``max_joint_velocity`` from
  rad/s to deg/s for angular (revolute) joints, matching the legacy joint-drive unit convention.


2.4.0 (2026-06-27)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_physx.sim.schemas.PhysxFixedTendonCfg` and
  :class:`~isaaclab_physx.sim.schemas.PhysxSpatialTendonCfg`, the PhysX tendon schema
  fragments. They override ``func`` with
  :func:`~isaaclab_physx.sim.schemas.apply_fixed_tendon` /
  :func:`~isaaclab_physx.sim.schemas.apply_spatial_tendon`, which delegate to the existing
  multi-instance tendon writers to tune every applied ``PhysxTendonAxisRootAPI`` /
  ``PhysxTendonAttachmentRootAPI`` / ``PhysxTendonAttachmentLeafAPI`` instance.

Changed
^^^^^^^

* Reworked :class:`~isaaclab_physx.sim.schemas.PhysxFixedTendonCfg` /
  :class:`~isaaclab_physx.sim.schemas.PhysxSpatialTendonCfg` appliers to tune the multi-instance
  PhysX tendon schemas directly, removing the dependency on the legacy
  ``modify_*_tendon_properties`` writers and the legacy ``Physx*TendonPropertiesCfg`` reconstruction.
  Callers relying on :class:`~isaaclab_physx.sim.schemas.PhysxFixedTendonPropertiesCfg`
  reconstruction inside the applier should pass a
  :class:`~isaaclab_physx.sim.schemas.PhysxFixedTendonCfg` fragment directly to
  :func:`~isaaclab.sim.schemas.apply_fixed_tendon_properties` instead.

Fixed
^^^^^

* Fixed repeated PhysX articulation body-frame center-of-mass pose reads by caching them as model
  properties and invalidating dependent buffers when center-of-mass offsets are updated.


2.3.0 (2026-06-26)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_physx.sim.schemas.PhysxCollisionCfg`, the ``physxCollision:*``
  single-namespace collision fragment (PhysX ``PhysxCollisionAPI``). It carries
  ``contact_offset`` / ``rest_offset`` plus the torsional patch-friction fields, and composes with
  :class:`~isaaclab.sim.schemas.UsdPhysicsCollisionCfg` in a ``collision_props`` fragment list.


2.2.0 (2026-06-25)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_physx.sim.schemas.PhysxRigidBodyCfg`, the ``physxRigidBody:*``
  single-namespace rigid-body fragment (PhysX ``PhysxRigidBodyAPI``). It carries the PhysX
  damping / velocity-limit / solver-iteration / sleep fields plus ``disable_gravity``, and
  composes with :class:`~isaaclab.sim.schemas.UsdPhysicsRigidBodyCfg` in a ``rigid_props``
  fragment list.

Changed
^^^^^^^

* Changed :meth:`~isaaclab_physx.renderers.IsaacRtxRenderer.prepare_stage` to skip authoring
  ``primvars:omni:scenePartition`` and ``omni:scenePartition`` by default. Set the environment
  variable ``ISAAC_LAB_ENABLE_ISAAC_RTX_PER_ENV_SCENE_PARTITION=1`` to re-enable
  per-environment scene partitioning for Isaac RTX rendering.


2.1.0 (2026-06-24)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Overrode :meth:`provides_temporal_camera_data` on :class:`IsaacRtxRenderer` to return ``True``
  only for the ``rgb``/``rgba`` beauty buffer (temporally accumulated by DLSS); the depth, albedo,
  simple_shading, and segmentation AOVs return ``False`` as they bypass DLSS.

Fixed
^^^^^

* Fixed the optional ``newton[sim]`` dependency pin to use Newton commit
  ``79e95bf5571d70a0a46c8eaedc80644531d27368``, including the
  RenderContext triangle-mesh construction fix from `newton-physics/newton#3199
  <https://github.com/newton-physics/newton/pull/3199>`_.


2.0.2 (2026-06-17)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a ``skip_forward`` argument to the root, body, and joint state writers (e.g.
  ``write_root_link_pose_to_sim_index``) to defer cached-buffer invalidation when several
  writes are batched before a single forward pass.

Fixed
^^^^^

* Fixed stale cached asset pose and velocity state after simulation state writes.


2.0.1 (2026-06-16)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Reused shared path-expression helpers when deriving PhysX schema-root view expressions and deletion invalidation matches.


2.0.0 (2026-06-13)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the optional ``newton[sim]`` dependency pin to use Newton commit
  ``811968bfb7cc7ff4e37b9260a2ba56930a3e605e``.


1.1.6 (2026-06-12)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed PhysX scene-data rigid-body view discovery to ignore USD joint prims
  even when an asset authors ``RigidBodyAPI`` on them.


1.1.5 (2026-06-09)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Isaac RTX package resolution so ``isaaclab_ppisp`` is only required when camera ``isp_cfg`` is set.


1.1.4 (2026-06-06)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Reduced Fabric topology rebuild logging to debug level when tiled camera
  visualizer updates refresh view mappings.

Fixed
^^^^^

* Fixed excessive PhysX tensor warnings from Ant tasks with ``JointWrenchSensor``
  by sourcing scene-data transforms for articulation links from Isaac Lab
  articulation views instead of a global PhysX rigid-body view.


1.1.3 (2026-06-05)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Bumped the ``newton[sim]`` pin used by the optional ``[newton]`` extra from ``v1.2.0`` to ``v1.2.1rc2``.


1.1.2 (2026-06-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added torch tensor input support to
  :meth:`~isaaclab_physx.assets.RigidObjectCollection.reshape_data_to_view_3d`.

Changed
^^^^^^^

* **Breaking:** :meth:`~isaaclab_physx.sim.views.FabricFrameView.get_scales`
  now returns a :class:`~isaaclab.utils.warp.ProxyArray`, matching the updated
  :class:`~isaaclab.sim.views.BaseFrameView` contract. Callers that fed the
  return value into Warp kernels or ``set_scales`` need to extract the
  underlying array via ``.warp``.


1.1.1 (2026-06-02)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`~isaaclab_physx.sensors.ContactSensor`, :class:`~isaaclab_physx.sensors.Imu`,
  :class:`~isaaclab_physx.sensors.Pva`, and :class:`~isaaclab_physx.sensors.JointWrenchSensor`
  returning stale pre-reset data when :meth:`~isaaclab.scene.InteractiveScene.reset` was
  called inside an environment step without a subsequent physics step (e.g. inside
  :meth:`~isaaclab.envs.ManagerBasedRLEnv._reset_idx`). Each sensor's ``reset()`` now marks
  the reset envs as up to date after zeroing ``_data``, so an immediate read returns those
  zeros rather than re-fetching a physics buffer that has not been stepped since the reset.
* Fixed PhysX scene-data rigid-body view creation to use exact rigid-body prim
  paths, avoiding spurious warnings for assets whose joint prims share body names.
* Restored wildcard PhysX scene-data rigid-body view patterns to keep Newton
  visualizers updating live PhysX transforms.
* Fixed PhysX tensor imports when using wheel-installed Isaac Sim packages.


1.1.0 (2026-05-21)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added an HDR output (:attr:`~isaaclab.renderers.RenderBufferKind.RGB_HDR`) to :class:`~isaaclab_physx.renderers.IsaacRtxRenderer`, sourced from the Replicator ``HdrColor`` annotator.
* Added internal :class:`~isaaclab.renderers.PpispPipeline` composition in :class:`~isaaclab_physx.renderers.IsaacRtxRenderer`: when :attr:`~isaaclab.sensors.camera.CameraCfg.isp_cfg` is set the renderer allocates its own HDR scratch buffer and dispatches the PPISP kernel into the camera's ``rgb`` / ``rgba`` output after each render.
* Added a :meth:`~isaaclab.renderers.BaseRenderer.prepare_cameras` override on :class:`~isaaclab_physx.renderers.IsaacRtxRenderer` that authors a neutral ``OmniRtxCameraExposureAPI_1`` schema on each camera prim so RTX-side tonemapping does not double-process the ISP output.

Fixed
^^^^^

* Fixed :class:`~isaaclab_physx.sim.views.FabricFrameView` falling back to
  the slow USD path on every CUDA device other than ``cuda:0``.  USDRT
  ``SelectPrims`` now accepts any CUDA device index, so Fabric acceleration
  runs on the simulation device the view was constructed with (e.g.
  ``cuda:1``).  This unblocks distributed training where each rank is
  pinned to a non-primary GPU.


1.0.0 (2026-05-20)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added PhysX-specific deformable property and material cfgs.

Changed
^^^^^^^

* Reworded the FF-routing comments in
  :class:`~isaaclab_physx.assets.Articulation` to refer to "actuated DOFs"
  rather than splitting on implicit vs explicit, since the
  ``synch_torque_and_apply_implicit_feedforwards`` kernel operates on the full
  actuated DOF set.
* **Breaking:** Moved deformable body schema and material APIs from
  :mod:`isaaclab_physx.sim` to :mod:`isaaclab.sim`, and moved deformable object
  configuration from :mod:`isaaclab_physx.assets` to :mod:`isaaclab.assets`.
  Import :class:`~isaaclab.sim.DeformableBodyPropertiesCfg`,
  :func:`~isaaclab.sim.define_deformable_body_properties`,
  :func:`~isaaclab.sim.modify_deformable_body_properties`,
  :class:`~isaaclab.sim.DeformableObjectSpawnerCfg`,
  :class:`~isaaclab.sim.DeformableBodyMaterialCfg`,
  :class:`~isaaclab.sim.SurfaceDeformableBodyMaterialCfg`, and
  :func:`~isaaclab.sim.spawn_deformable_body_material` from :mod:`isaaclab.sim`
  instead of :mod:`isaaclab_physx.sim`; import
  :class:`~isaaclab.assets.DeformableObjectCfg` from :mod:`isaaclab.assets`
  instead of :mod:`isaaclab_physx.assets`.
* Changed PhysX deformable API documentation to direct users to the
  backend-neutral :mod:`isaaclab.assets` and :mod:`isaaclab.sim` imports.
* Updated imports of :class:`~isaaclab.scene_data.SceneDataBackend` and
  :class:`~isaaclab.scene_data.SceneDataFormat` to their new location in
  :mod:`isaaclab.scene_data` (previously :mod:`isaaclab.physics`).

Deprecated
^^^^^^^^^^

* Deprecated generic PhysX deformable cfg aliases in favor of
  ``PhysxDeformableBodyPropertiesCfg``, ``PhysxDeformableBodyMaterialCfg``,
  and ``PhysxSurfaceDeformableBodyMaterialCfg``.

Fixed
^^^^^

* Fixed :class:`~isaaclab_physx.assets.DeformableObject` state writer methods
  to accept ``ProxyArray`` inputs without requiring manual conversion.


0.9.0 (2026-05-17)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added PhysX backend for :class:`~isaaclab.sensors.ray_caster.RayCaster` /
  :class:`~isaaclab.sensors.ray_caster.RayCasterCamera` /
  :class:`~isaaclab.sensors.ray_caster.MultiMeshRayCaster` /
  :class:`~isaaclab.sensors.ray_caster.MultiMeshRayCasterCamera`. Sensor
  body and tracked target meshes both run off ``RigidObjectView`` —
  per-step compose via small warp kernels, no
  :class:`~isaaclab_physx.sim.views.FabricFrameView` path. Static
  parents/targets serve cached per-env ``wp.transformf`` arrays.

Fixed
^^^^^

* Fixed all four ray-caster sensors (:class:`~isaaclab.sensors.ray_caster.RayCaster`,
  :class:`~isaaclab.sensors.ray_caster.RayCasterCamera`,
  :class:`~isaaclab.sensors.ray_caster.MultiMeshRayCaster`,
  :class:`~isaaclab.sensors.ray_caster.MultiMeshRayCasterCamera`) returning
  their spawn-time pose forever when parented under a rigid body. Previous
  path went through :class:`~isaaclab_physx.sim.views.FabricFrameView`
  which regressed in #5179; the new backend reads body pose directly from
  PhysX. The same fix applies to tracked target meshes
  (``track_mesh_transforms=True``) parented under rigid bodies.
* Fixed PhysX tracked target mesh updates to write directly into Warp mesh
  pose tables instead of staging through torch views.


0.8.0 (2026-05-16)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Bumped the optional ``[newton]`` extra to ``v1.2.0`` (stable) so the
  pin matches :mod:`isaaclab_newton`.
* Updated :class:`~isaaclab_physx.renderers.IsaacRtxRenderer` to accept
  :class:`~isaaclab.utils.warp.ProxyArray` in :meth:`set_outputs` and :meth:`update_camera`,
  matching the updated :class:`~isaaclab.renderers.BaseRenderer` interface. Output buffers are
  accessed via ``.warp`` directly, avoiding intermediate :func:`warp.from_torch` conversions.


0.7.1 (2026-05-15)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the acceleration-arrow debug visualizer in
  :class:`~isaaclab_physx.sensors.pva.Pva` drawing arrows in undefined directions for
  bodies with effectively zero acceleration. Such bodies are now skipped from the
  visualization.


0.7.0 (2026-05-14)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added PhysX implementations of
  :attr:`~isaaclab.assets.BaseArticulationData.body_link_jacobian_w`,
  :attr:`~isaaclab.assets.BaseArticulationData.body_com_jacobian_w`,
  :attr:`~isaaclab.assets.BaseArticulationData.mass_matrix`, and
  :attr:`~isaaclab.assets.BaseArticulationData.gravity_compensation_forces`
  on :class:`~isaaclab_physx.assets.ArticulationData`. The COM
  variant is a passthrough to ``physx.ArticulationView.get_jacobians``;
  the link-origin variant applies a new
  :func:`~isaaclab_physx.assets.articulation.kernels.shift_jacobian_com_to_origin`
  Warp kernel to convert the COM-referenced linear-velocity rows to
  link-origin references using each body's pose and COM offset. All
  four properties preserve the full DoF axis, including the 6 leading
  floating-base columns/rows PhysX's raw tensor view prepends on
  floating-base assets — matching the cross-library industry convention
  (Pinocchio, Drake, MuJoCo, RBDL, OCS2, iDynTree) and Newton's
  ``ArticulationView`` layout.
* Added :meth:`~isaaclab_physx.physics.PhysxManager.pre_render` so the
  PhysX backend can drive
  :meth:`~isaaclab_newton.physics.NewtonManager.update_visualization_state`
  once per render frame when the active visualizer/renderer set requires a
  Newton model.

Changed
^^^^^^^

* Switched the Newton install spec to ``newton[sim]`` in the ``newton``
  extra so the MuJoCo solver dependencies are pulled in transitively.
  Required because pip resolves a git-URL requirement once for the URL;
  a bare ``newton @ git+...`` here would shadow the ``[sim]`` extra
  requested elsewhere.

Removed
^^^^^^^

* **Breaking:** Removed the ``isaaclab_physx.scene_data_providers`` package
  (``PhysxSceneDataProvider``). The Warp-native
  :class:`~isaaclab.scene_data.SceneDataProvider` now exposes
  PhysX rigid-body transforms via
  :class:`~isaaclab_physx.physics.PhysxSceneDataBackend`, and the
  PhysX→Newton state sync used by Newton visualizers/renderers moved to
  :meth:`~isaaclab_newton.physics.NewtonManager.update_visualization_state`.

Fixed
^^^^^

* Fixed a latent correctness bug in IK / OSC controllers on the PhysX
  backend, where the previously-exposed Jacobian was COM-referenced but
  the controllers used :attr:`~isaaclab_physx.assets.ArticulationData.body_link_pose_w`
  as the EE pose setpoint. The frame mismatch caused tracking error on
  bodies whose COM offset is non-trivial. The new
  :attr:`~isaaclab.assets.BaseArticulationData.body_link_jacobian_w`
  applies the COM→origin shift so the Jacobian and pose share a
  reference point.


0.6.4 (2026-05-13)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the Newton extra to depend on the packaged Newton 1.2.0 release
  candidate instead of a Git commit.


0.6.3 (2026-05-11)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed rigid object collection spawning to honor planned ``spawn_path``
  values while falling back to ``prim_path`` for direct construction.


0.6.2 (2026-05-09)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`~isaaclab_physx.assets.Articulation` joint friction docs to distinguish legacy coefficients from
  PhysX 5 static and dynamic friction efforts.
* Fixed PhysX backend tests to use current contact sensor and asset API names,
  removing deprecation warnings from scoped test runs.


0.6.1 (2026-05-08)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Bumped the optional ``[newton]`` extra to ``v1.2.0rc2`` so the Newton
  scene representation built by
  :class:`~isaaclab_physx.scene_data_providers.PhysxSceneDataProvider`
  for the OV/Rerun/Viser visualizers stays in sync with the version
  pinned in :mod:`isaaclab_newton` and :mod:`isaaclab_visualizers`.


0.6.0 (2026-05-08)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_physx.sensors.JointWrenchSensor` for reading PhysX
  incoming joint reaction wrenches as split force [N] and torque [N·m] buffers.
  The sensor accepts asset prim paths whose articulation root is nested below
  the configured prim and converts PhysX's native body-frame wrench to the
  shared child-side joint-frame convention.
* Added :class:`PhysxRigidBodyMaterialCfg`, a subclass of
  :class:`~isaaclab.sim.spawners.materials.RigidBodyMaterialBaseCfg` carrying the
  ``PhysxMaterialAPI`` schema fields (``compliant_contact_stiffness``,
  ``compliant_contact_damping``, ``friction_combine_mode``, ``restitution_combine_mode``).
  Use this when authoring PhysX-specific material knobs; use the base class when only the
  UsdPhysics-standard friction/restitution fields are needed.
* Added :class:`PhysxCollisionPropertiesCfg`, a subclass of
  :class:`~isaaclab.sim.schemas.CollisionBaseCfg` carrying the PhysX-specific
  ``torsional_patch_radius`` / ``min_torsional_patch_radius`` friction approximations.
  These fields have no Newton equivalent.
* Added :class:`PhysxDeformableCollisionPropertiesCfg`, renaming the previous
  ``PhysXCollisionPropertiesCfg`` (capital X) for clarity. Used internally by
  :class:`DeformableBodyPropertiesCfg`.
* Added :class:`PhysxArticulationRootPropertiesCfg`, a subclass of
  :class:`~isaaclab.sim.schemas.ArticulationRootBaseCfg` carrying the PhysX-specific
  ``enabled_self_collisions``, ``solver_position_iteration_count``,
  ``solver_velocity_iteration_count``, ``sleep_threshold``, ``stabilization_threshold``.
* Added :class:`PhysxConvexHullPropertiesCfg`, :class:`PhysxConvexDecompositionPropertiesCfg`,
  :class:`PhysxTriangleMeshPropertiesCfg`,
  :class:`PhysxTriangleMeshSimplificationPropertiesCfg`, and
  :class:`PhysxSDFMeshPropertiesCfg` -- the PhysX-cooking-specific mesh collision
  subclasses. Each declares its own PhysxSchema cooking API via class-level
  ``_usd_applied_schema`` metadata and inherits ``mesh_approximation_name`` from
  :class:`~isaaclab.sim.schemas.MeshCollisionBaseCfg`.
* Added :class:`PhysxFixedTendonPropertiesCfg` and :class:`PhysxSpatialTendonPropertiesCfg`,
  the relocated PhysX-only tendon cfg classes. Same fields as the legacy core-side classes;
  no field-level split.

Changed
^^^^^^^

* Modified the isaac rtx renderer to use the new patterns from renderer/camera decoupling.
* **Breaking:** Removed the ``sync_usd_on_fabric_write`` keyword argument from
  :class:`~isaaclab_physx.sim.views.FabricFrameView`.  Fabric writes
  (``set_world_poses``, ``set_scales``) now notify the renderer via
  ``PrepareForReuse()`` on the underlying ``PrimSelection`` instead of writing
  back to USD, which is ~200x faster and avoids the stale USD shadow state the
  old path produced.  Callers passing ``sync_usd_on_fabric_write=True`` should
  remove the argument; if they relied on USD reflecting Fabric writes, they
  should now read Fabric poses directly via the view's getters or refresh USD
  explicitly.
* Removed the ``max_velocity`` field and USD metadata
  (``_usd_applied_schema``, ``_usd_namespace``, ``_usd_attr_name_map``) from
  :class:`PhysxJointDrivePropertiesCfg`. The field moved to
  :class:`~isaaclab.sim.schemas.JointDriveBaseCfg`; ``PhysxJointDrivePropertiesCfg``
  inherits it. Existing instantiations continue to work unchanged.
* Removed the ``disable_gravity`` field from :class:`PhysxRigidBodyPropertiesCfg`.
  The field moved to :class:`~isaaclab.sim.schemas.RigidBodyBaseCfg`;
  ``PhysxRigidBodyPropertiesCfg`` inherits it. Existing instantiations continue
  to work unchanged.

Deprecated
^^^^^^^^^^

* Deprecated :class:`RigidBodyMaterialCfg` in favor of
  :class:`PhysxRigidBodyMaterialCfg` (PhysX-specific) or
  :class:`~isaaclab.sim.spawners.materials.RigidBodyMaterialBaseCfg` (solver-common).
  The legacy name remains as a concrete subclass of :class:`PhysxRigidBodyMaterialCfg`
  that emits ``DeprecationWarning`` on instantiation. Scheduled for removal in 5.0.
* Deprecated :class:`CollisionPropertiesCfg` in favor of
  :class:`PhysxCollisionPropertiesCfg` (PhysX-specific) or
  :class:`~isaaclab.sim.schemas.CollisionBaseCfg` (solver-common). The legacy name remains
  as a concrete subclass of :class:`PhysxCollisionPropertiesCfg` that emits
  ``DeprecationWarning`` on instantiation. Scheduled for removal in 5.0.
* Deprecated :class:`PhysXCollisionPropertiesCfg` (capital X, deformable-body) in favor of
  :class:`PhysxDeformableCollisionPropertiesCfg`. The capital-X name is preserved as a
  deprecation alias (concrete subclass) and is scheduled for removal in 5.0.
* Deprecated :class:`ArticulationRootPropertiesCfg` in favor of
  :class:`PhysxArticulationRootPropertiesCfg` (PhysX-specific) or
  :class:`~isaaclab.sim.schemas.ArticulationRootBaseCfg` (solver-common). The legacy name
  remains as a concrete subclass of :class:`PhysxArticulationRootPropertiesCfg` that emits
  ``DeprecationWarning`` on instantiation. Scheduled for removal in 5.0.
* Deprecated :class:`MeshCollisionPropertiesCfg`, :class:`ConvexHullPropertiesCfg`,
  :class:`ConvexDecompositionPropertiesCfg`, :class:`TriangleMeshPropertiesCfg`,
  :class:`TriangleMeshSimplificationPropertiesCfg`, and :class:`SDFMeshPropertiesCfg` in
  favor of :class:`~isaaclab.sim.schemas.MeshCollisionBaseCfg` or the new ``Physx*``
  subclasses. Legacy names remain as concrete subclasses that emit ``DeprecationWarning``
  on instantiation. Scheduled for removal in 5.0.
* Deprecated :class:`FixedTendonPropertiesCfg` in favor of
  :class:`PhysxFixedTendonPropertiesCfg`. Legacy name remains as a concrete subclass that
  emits ``DeprecationWarning`` on instantiation. Scheduled for removal in 5.0.
* Deprecated :class:`SpatialTendonPropertiesCfg` in favor of
  :class:`PhysxSpatialTendonPropertiesCfg`. Legacy name remains as a concrete subclass
  that emits ``DeprecationWarning`` on instantiation. Scheduled for removal in 5.0.

Removed
^^^^^^^

* Removed ``ArticulationData.body_incoming_joint_wrench_b``. Add
  :class:`~isaaclab.sensors.JointWrenchSensorCfg` to the scene and read
  :attr:`~isaaclab.sensors.JointWrenchSensorData.force` and
  :attr:`~isaaclab.sensors.JointWrenchSensorData.torque` instead.

Fixed
^^^^^

* Fixed :class:`~isaaclab_physx.assets.SurfaceGripper` initialization on
  non-CPU simulation backends to raise before loading the surface gripper
  extension, avoiding hangs during startup.


0.5.29 (2026-04-30)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added fused :meth:`~isaaclab_physx.assets.Articulation.write_joint_state_to_sim_index`
  that writes joint position and velocity in a single kernel launch instead of two.
* Cached ``.view(wp.float32)`` results in root pose/velocity writers and wrench
  composer views in ``write_data_to_sim`` to avoid per-call wrapper allocations.
* Pre-allocated pinned CPU buffers for all joint property and body property writers,
  replacing per-call ``wp.clone(device="cpu")`` allocations with ``wp.copy`` into
  reusable pinned memory.


0.5.28 (2026-04-29)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed camera observation hang when a visualizer (e.g. KitVisualizer for XR
  teleop) is active and ``--enable_cameras`` is set.
  :func:`~isaaclab_physx.renderers.isaac_rtx_renderer_utils.ensure_isaac_rtx_render_update`
  now performs the initial ``app.update()`` on the very first call for a new
  :class:`~isaaclab.sim.SimulationContext`, even when a visualizer reports that
  it pumps the Kit app loop, because the visualizer has not had a chance to pump
  yet at that point.


0.5.27 (2026-04-27)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``Simulation view object is invalidated and cannot be used again to call
  getDofVelocities`` raised on the first ``scene.update()`` after ``sim.reset()``
  with recent Isaac Sim ``develop`` builds. Isaac Sim's
  ``isaacsim.core.simulation_manager.SimulationManager`` recently became reactive
  to timeline ``STOP`` events (after its ``_on_stop`` was decorated with
  ``@staticmethod`` upstream), and its ``invalidate_physics()`` was clobbering
  the shared ``omni.physics.tensors`` simulation view that
  :class:`~isaaclab_physx.physics.PhysxManager` and PhysX articulation views
  rely on. The ``isaaclab_physx`` package init now disables the original Isaac
  Sim ``SimulationManager``'s default timeline/stage callbacks via
  ``enable_all_default_callbacks(False)`` before swapping the module attribute,
  so :class:`PhysxManager` is the single owner of the simulation lifecycle.


0.5.26 (2026-04-27)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``import isaaclab_physx`` eagerly importing ``isaacsim``, ``omni``,
  and ``carb`` backend modules when used for pure-data config loading before
  ``SimulationApp`` has launched. The ``SimulationManager`` patch now checks
  ``sys.modules`` lazily instead of force-importing the target module, allowing
  env-cfg classes that reference :class:`~isaaclab_physx.physics.PhysxCfg` to
  be constructed without a running Kit instance (regression caught by
  ``test_env_cfg_no_forbidden_imports``).

Changed
^^^^^^^

* Migrated :func:`~isaaclab_physx.renderers.kit_viewport_utils.set_kit_renderer_camera_view`
  off the deprecated ``isaacsim.core.utils.viewports.set_camera_view`` to
  ``isaacsim.core.rendering_manager.ViewportManager.set_camera_view``, matching the
  pattern used by the Kit perspective video helper.


0.5.25 (2026-04-27)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated imports of the PhysX tensors API from ``omni.physics.tensors.impl.api`` to
  ``omni.physics.tensors.api`` to track the upstream Isaac Sim module relocation
  (the ``impl`` submodule was removed).
* Migrated the PhysX scene data provider, PhysX asset micro-benchmarks, and cross-backend asset
  interface tests off ``isaacsim.core.simulation_manager.SimulationManager`` to
  :class:`~isaaclab_physx.physics.PhysxManager` (imported as ``SimulationManager`` to mirror the
  Newton backend's ``NewtonManager as SimulationManager`` convention).
* Updated optional-extension enablement and Kit perspective capture helpers to use non-deprecated
  Isaac Sim module paths (``isaacsim.core.experimental.utils.app`` and ``isaacsim.core.rendering_manager``).


0.5.24 (2026-04-24)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated :class:`~isaaclab_physx.sim.views.FabricFrameView` to match the new
  :class:`~isaaclab.sim.views.BaseFrameView` ProxyArray return contract. See
  the ``isaaclab`` 4.6.15 changelog for migration guidance.


0.5.23 (2026-04-24)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Properties on the following data classes now return
  :class:`~isaaclab.utils.warp.ProxyArray` instead of raw ``wp.array``:
  :class:`~isaaclab_physx.assets.articulation.ArticulationData`,
  :class:`~isaaclab_physx.assets.rigid_object.RigidObjectData`,
  :class:`~isaaclab_physx.assets.rigid_object_collection.RigidObjectCollectionData`,
  :class:`~isaaclab_physx.assets.deformable_object.DeformableObjectData`,
  :class:`~isaaclab_physx.sensors.contact_sensor.ContactSensorData`,
  :class:`~isaaclab_physx.sensors.frame_transformer.FrameTransformerData`,
  :class:`~isaaclab_physx.sensors.imu.ImuData`, and
  :class:`~isaaclab_physx.sensors.pva.PvaData`.
  Use ``.torch`` for a cached zero-copy ``torch.Tensor`` view, or ``.warp`` for
  the underlying ``wp.array``. Implicit torch operations (arithmetic,
  ``torch.*`` functions) work during the deprecation period but emit a warning.


0.5.22 (2026-04-23)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``RuntimeError: NewtonWarpRenderer requires a Newton model but the scene data provider
  returned None`` when a Direct env (e.g. ``ShadowHandVisionEnv``, ``CartpoleCameraEnv``)
  uses ``physx`` physics with the ``newton_warp`` renderer. The
  :class:`~isaaclab_physx.scene_data_providers.PhysxSceneDataProvider` now falls back to a
  USD-traversal Newton build when the cloner-time prebuilt artifact is absent, and stashes
  the freshly built artifact on the simulation context so subsequent providers reuse it.


0.5.21 (2026-04-22)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_physx.sim.views.XformPrimView` providing the PhysX/Fabric
  backend implementation for xform prim views.

Changed
^^^^^^^

* Renamed :class:`~isaaclab_physx.sim.views.FabricXformPrimView` to
  :class:`~isaaclab_physx.sim.views.FabricFrameView`. Old name is kept as a deprecated alias.


0.5.20 (2026-04-21)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated ``write_data_to_sim`` in :class:`~isaaclab_physx.assets.Articulation`,
  :class:`~isaaclab_physx.assets.RigidObject`, and :class:`~isaaclab_physx.assets.RigidObjectCollection`
  to use the dual-buffer :class:`~isaaclab.utils.wrench_composer.WrenchComposer`. Composed wrenches are
  applied to PhysX with ``is_global=False`` after body-frame composition.


0.5.19 (2026-04-20)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Newton ``shape_color`` not reflecting the post-clone USD stage when the
  PhysX scene data provider builds or reloads the Newton model by calling
  :func:`~isaaclab.sim.utils.newton_model_utils.replace_newton_shape_colors` on
  the artifact, per-environment, and filtered Newton models in
  :class:`~isaaclab_physx.scene_data_providers.PhysxSceneDataProvider`.

0.5.18 (2026-04-16)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed flaky first-frame textured rendering by replacing the event-based RTX
  streaming subscription with a synchronous
  ``UsdContext.get_stage_streaming_status()`` query in
  :func:`~isaaclab_physx.renderers.isaac_rtx_renderer_utils.ensure_isaac_rtx_render_update`.


0.5.17 (2026-04-14)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_physx.sim.schemas.DeformableBodyPropertiesCfg` with
  namespace-aware property routing. Properties are organized into
  ``omniphysics:``, ``physxDeformableBody:``, and ``physxCollision:`` prefixed
  parent classes, allowing correct USD attribute mapping for the updated PhysX
  deformable body schema.
* Added :func:`~isaaclab_physx.sim.schemas.define_deformable_body_properties` and
  :func:`~isaaclab_physx.sim.schemas.modify_deformable_body_properties` to
  ``isaaclab_physx.sim.schemas``, supporting both surface and volume deformable
  types via the ``deformable_type`` parameter.
* Added :class:`~isaaclab_physx.sim.spawners.materials.DeformableBodyMaterialCfg`
  and :class:`~isaaclab_physx.sim.spawners.materials.SurfaceDeformableBodyMaterialCfg`
  with namespace-aware property routing for ``omniphysics:`` and
  ``physxDeformableBody:`` material attributes.
* Added :class:`~isaaclab_physx.sim.spawners.spawner_cfg.DeformableObjectSpawnerCfg`
  for configuring deformable body properties and materials when spawning.
* Added surface deformable body support to
  :class:`~isaaclab_physx.assets.DeformableObject`. The asset now detects whether
  the deformable is a surface or volume type based on the applied material API
  and creates the appropriate PhysX tensor view
  (``create_surface_deformable_body_view`` vs ``create_volume_deformable_body_view``).

Changed
^^^^^^^

* Changed :attr:`~isaaclab_physx.assets.DeformableObject.root_view` return type
  from ``physx.SoftBodyView`` to ``physx.DeformableBodyView`` to align with the
  updated PhysX API.
* Changed :attr:`~isaaclab_physx.assets.DeformableObject.material_physx_view`
  return type from ``physx.SoftBodyMaterialView`` to
  ``physx.DeformableMaterialView``.
* Changed deformable body root prim discovery to check for
  ``OmniPhysicsDeformableBodyAPI`` instead of ``PhysxDeformableBodyAPI``.
* Changed material prim discovery to check for ``OmniPhysicsDeformableMaterialAPI``
  instead of ``PhysxDeformableBodyMaterialAPI``.
* Changed PhysX view API calls to use updated method names:
  ``get_simulation_nodal_positions``, ``set_simulation_nodal_positions``,
  ``set_simulation_nodal_velocities``, ``get_simulation_nodal_kinematic_targets``,
  ``set_simulation_nodal_kinematic_targets``.
* Changed property accessors to use updated PhysX view attributes:
  ``max_simulation_elements_per_body``, ``max_collision_elements_per_body``,
  ``max_simulation_nodes_per_body``, ``max_collision_nodes_per_body``.
* Changed kinematic target operations to raise ``ValueError`` when called on
  surface deformable bodies, which do not support kinematic targets.


0.5.16 (2026-04-13)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Renamed the PhysX IMU sensor implementation to
  :class:`~isaaclab_physx.sensors.Pva`. The ``isaaclab_physx.sensors.imu``
  module now contains a new lightweight IMU sensor that only provides angular
  velocity and linear acceleration.
* Changed :class:`~isaaclab_physx.sensors.Pva` to no longer accept a
  ``gravity_bias`` parameter. Linear acceleration is now pure finite
  differencing of velocity without any gravity contribution.
* Changed :class:`~isaaclab_physx.sensors.Imu` to unconditionally include
  gravity in accelerometer readings. The gravity vector is queried from the
  PhysX simulation at initialization instead of being user-configured.

Added
^^^^^

* Added :class:`~isaaclab_physx.sensors.Imu` PhysX backend for the new
  lightweight IMU sensor with simplified Warp kernels that only compute
  angular velocity and linear acceleration.

Fixed
^^^^^

* Fixed unused ``body_pos`` variable in the IMU Warp kernel.
* Fixed ``phsyx`` typo in :class:`~isaaclab.sensors.pva.BasePva` docstring.


0.5.15 (2026-04-13)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab_physx.assets.RigidObject.set_material_properties_index`,
  :meth:`~isaaclab_physx.assets.RigidObject.set_material_properties_mask`,
  :meth:`~isaaclab_physx.assets.Articulation.set_material_properties_index`,
  :meth:`~isaaclab_physx.assets.Articulation.set_material_properties_mask`,
  :meth:`~isaaclab_physx.assets.RigidObjectCollection.set_material_properties_index`, and
  :meth:`~isaaclab_physx.assets.RigidObjectCollection.set_material_properties_mask`
  methods for setting collision shape material properties (friction, restitution).
  These methods follow the standard ``_index``/``_mask`` pattern, providing a unified
  API across PhysX and Newton backends.


0.5.14 (2026-04-06)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the simulation training loop not pausing when the Kit GUI timeline is
  paused. :meth:`~isaaclab_physx.physics.PhysxManager.wait_for_playing` now
  blocks and keeps the GUI responsive until the timeline is resumed or stopped.
* Fixed articulation visualization freezing after pausing and unpausing the
  simulation through the headed GUI in Isaac Sim 5.1+. Articulation meshes now
  remain visually updated after resuming.


0.5.13 (2026-03-25)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed device mismatch in :meth:`~isaaclab_physx.assets.RigidObjectCollection.reshape_view_to_data_2d`
  and :meth:`~isaaclab_physx.assets.RigidObjectCollection.reshape_view_to_data_3d` that caused
  ``wp.clone`` to fail with CUDA errors when PhysX returns data on CPU (e.g., masses, COMs, inertias)
  while the simulation runs on GPU. The strided view now correctly uses ``data.device`` instead of
  ``self.device``, matching the fix already present in :class:`~isaaclab_physx.assets.RigidObjectCollectionData`.


0.5.12 (2026-03-16)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed ``test_body_incoming_joint_wrench_b_single_joint`` computing the expected
  wrench in the parent body's frame instead of the child body's frame. The expected
  wrench is now expressed in
  :attr:`~isaaclab_physx.assets.ArticulationData.body_incoming_joint_wrench_b`'s
  actual convention (child body frame) and body indices are resolved by name to be
  robust across backends. Also corrected the docstring for
  :attr:`~isaaclab_physx.assets.ArticulationData.body_incoming_joint_wrench_b` to
  accurately describe the frame convention.


0.5.11 (2026-03-13)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed articulation root prim discovery failing when the
  ``physxArticulation:articulationEnabled`` attribute is not authored on the
  USD prim. The predicate now treats an unset attribute as enabled (the PhysX
  default) instead of rejecting the prim.


0.5.10 (2026-03-13)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Removed verbose ``logger.info`` calls from
  :class:`~isaaclab_physx.assets.RigidObject` and
  :class:`~isaaclab_physx.assets.Articulation` initialization that logged body
  names, joint names, and instance counts. Articulation joint parameter tables and
  actuator group summaries are retained.


0.5.9 (2026-03-11)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed device mismatch in
  :class:`~isaaclab_physx.assets.RigidObjectCollectionData` where
  ``_reshape_view_to_data_2d`` and ``_reshape_view_to_data_3d`` created
  strided pointer views with the target GPU device instead of the source
  array's device. PhysX returns masses, COMs, and inertias on CPU, so the
  strided view incorrectly claimed a CPU pointer lived on GPU. This caused
  ``CUDA error 1: invalid argument`` during ``wp.clone`` on GPUs without
  HMM (Heterogeneous Memory Management).


0.5.8 (2026-03-10)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Removed redundant ``ArticulationView`` from
  :class:`~isaaclab_physx.scene_data_providers.PhysxSceneDataProvider`.
  Creating a single ``ArticulationView`` for heterogeneous articulation types
  (e.g. Robot + Cabinet) triggered PhysX "Incorrect DofIdx" errors. The
  ``RigidBodyView`` already covers all body transforms including articulation
  links, so the articulation view was unnecessary. Articulation paths from
  prebuilt artifacts are now merged into rigid body paths for the
  ``RigidBodyView``.
* Fixed pre-existing test fixture in
  ``test_physx_scene_data_provider_visualizer_contract.py`` where
  ``_make_provider()`` was missing the
  ``_force_usd_fallback_for_newton_model_build`` attribute and the force
  fallback test used an incorrect attribute name.


0.5.7 (2026-03-06)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Made several PhysX articulation tests more backend-agnostic by relaxing
  PhysX-specific assumptions in ``test_articulation.py``.


0.5.6 (2026-03-03)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fix asset writer methods in :class:`~isaaclab_physx.assets.Articulation`,
  :class:`~isaaclab_physx.assets.RigidObject`, and
  :class:`~isaaclab_physx.assets.RigidObjectCollection` to use public data
  properties instead of internal timestamped buffer ``.data`` fields, removing
  redundant manual timestamp updates.


0.5.5 (2026-03-02)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Replaced all ``wp.nonzero()`` calls in
  :class:`~isaaclab_physx.assets.Articulation`,
  :class:`~isaaclab_physx.assets.RigidObject`, and
  :class:`~isaaclab_physx.assets.RigidObjectCollection` mask methods with
  ``torch.nonzero()`` via new ``_resolve_env_mask``, ``_resolve_body_mask``,
  ``_resolve_joint_mask``, ``_resolve_fixed_tendon_mask``, and
  ``_resolve_spatial_tendon_mask`` helpers, fixing mask-based writers that previously
  raised errors at runtime.

* Fixed device mismatch in ``RigidObjectCollection._env_body_ids_to_view_ids`` where GPU
  index arrays were passed to a CPU kernel launch. Inputs are now cloned to the target
  device before use.

* Added ``_get_cpu_env_ids`` helper to :class:`~isaaclab_physx.assets.Articulation`,
  :class:`~isaaclab_physx.assets.RigidObject`, and
  :class:`~isaaclab_physx.assets.RigidObjectCollection` to safely clone environment
  indices to CPU for PhysX model-property setters.

* Fixed ``MockArticulationViewWarp`` to support the mock test infrastructure.


0.5.4 (2026-03-01)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* fixed :func:`~isaaclab_physx.cloner.physx_replicate` to not exclude self replication by default.


0.5.3 (2026-02-27)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added runtime shape and dtype validation to all write methods in
  :class:`~isaaclab_physx.assets.Articulation`,
  :class:`~isaaclab_physx.assets.RigidObject`,
  :class:`~isaaclab_physx.assets.RigidObjectCollection`,
  :class:`~isaaclab_physx.assets.DeformableObject`, and
  :class:`~isaaclab_physx.assets.SurfaceGripper` using
  :meth:`~isaaclab.assets.AssetBase.assert_shape_and_dtype`. Validates input dimensions
  and types before kernel launch to catch mismatches early.


0.5.2 (2026-02-25)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added runtime shape and dtype validation to all write methods in
  :class:`~isaaclab_physx.assets.Articulation`,
  :class:`~isaaclab_physx.assets.RigidObject`,
  :class:`~isaaclab_physx.assets.RigidObjectCollection`,
  :class:`~isaaclab_physx.assets.DeformableObject`, and
  :class:`~isaaclab_physx.assets.SurfaceGripper` using
  :meth:`~isaaclab.assets.AssetBase.assert_shape_and_dtype`. Validates input dimensions
  and types before kernel launch to catch mismatches early.


0.5.1 (2026-02-25)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated ContactSensor ``body_names`` property to use ``num_sensors`` instead of
  deprecated ``num_bodies``.


0.5.0 (2026-02-24)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Aligned asset API with the multi-backend architecture. Base class abstract methods
  in :class:`~isaaclab.assets.BaseArticulation` and :class:`~isaaclab.assets.BaseRigidObject`
  have been refined so that PhysX and Newton backends share a consistent interface.

* Improved docstrings across all asset classes with precise shape and dtype annotations
  for warp array properties and write methods.

* Migrated tests to use the new ``_index`` / ``_mask`` write method APIs, removing
  usage of deprecated write methods.


0.4.1 (2026-02-18)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed a bug in :meth:~isaaclab_physx.assets.Articulation.process_actuators_cfg where explicit actuator joints could receive non-zero PhysX stiffness/damping, causing double PD control.


0.4.0 (2026-02-13)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Migrated all PhysX asset classes to warp backend:
  :class:`~isaaclab_physx.assets.Articulation`,
  :class:`~isaaclab_physx.assets.RigidObject`,
  :class:`~isaaclab_physx.assets.RigidObjectCollection`,
  :class:`~isaaclab_physx.assets.DeformableObject`, and
  :class:`~isaaclab_physx.assets.SurfaceGripper`.
  Internal state buffers now use ``wp.array`` with structured warp types
  (``wp.vec3f``, ``wp.quatf``, ``wp.transformf``, ``wp.spatial_vectorf``).

* Migrated all PhysX sensor classes to warp backend:
  :class:`~isaaclab_physx.sensors.ContactSensor`,
  :class:`~isaaclab_physx.sensors.Imu`, and
  :class:`~isaaclab_physx.sensors.FrameTransformer`.

* Split all write methods into ``_index`` and ``_mask`` variants for explicit
  sparse-index vs. boolean-mask semantics.

Added
^^^^^

* Added warp kernel modules for fused GPU computations:

  * :mod:`isaaclab_physx.assets.kernels` — shared kernels for root state extraction,
    velocity transforms, and data write-back.
  * :mod:`isaaclab_physx.assets.articulation.kernels` — articulation-specific kernels
    for joint state, body properties, and COM computations.
  * :mod:`isaaclab_physx.assets.deformable_object.kernels` — nodal state and mean
    vertex computations.
  * :mod:`isaaclab_physx.assets.rigid_object_collection.kernels` — 2D indexed kernels
    for multi-body collections.
  * :mod:`isaaclab_physx.sensors.contact_sensor.kernels` — contact force aggregation
    and history buffer management.
  * :mod:`isaaclab_physx.sensors.imu.kernels` — fused IMU update combining acceleration,
    gyroscope, and gravity projection.
  * :mod:`isaaclab_physx.sensors.frame_transformer.kernels` — frame transform computations.

* Added warp-based mock PhysX views for unit testing:
  ``MockArticulationViewWarp``, ``MockRigidBodyViewWarp``, ``MockRigidContactViewWarp``.


0.3.0 (2026-02-11)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Refactored :class:`~isaaclab_physx.physics.PhysxManager` to properly handle physics initialization
  order. ``attach_stage()`` is now called before ``start_simulation()`` to ensure GPU buffers are
  correctly allocated.
* Removed ``device`` field from :class:`~isaaclab_physx.physics.PhysxManagerCfg`. Device is now
  inherited from :attr:`SimulationCfg.device`.

Added
^^^^^

* Added :class:`~isaaclab_physx.physics.PhysxManager` as the concrete PhysX backend implementation
  of :class:`~isaaclab.physics.PhysicsManager`.
* Added :class:`~isaaclab_physx.physics.IsaacEvents` enum for PhysX-specific simulation events.
* Added monkey-patching of ``isaacsim.core.simulation_manager.SimulationManager`` in package init
  to ensure Isaac Sim uses :class:`~isaaclab_physx.physics.PhysxManager` for callback handling.


0.2.0 (2026-02-05)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated all PhysX benchmarks in :mod:`isaaclab_physx.benchmark` to use the new
  :class:`~isaaclab.test.benchmark.BaseIsaacLabBenchmark` framework from ``isaaclab.test.benchmark``.

* Added support for configurable output backends via ``--benchmark_backend`` argument.
  Supported backends: ``json``, ``osmo``, ``omniperf``.


0.1.4 (2026-02-05)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed all the deprecated properties and shorthands in the assets. They now live in the base classes.


0.1.3 (2026-02-03)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :mod:`isaaclab_physx.benchmark` module containing performance micro-benchmarks for
  PhysX asset classes. Includes:

  * ``benchmark_articulation.py``: Benchmarks for setter/writer methods on
    :class:`~isaaclab_physx.assets.Articulation` including root state, joint state,
    joint parameters, and body property operations.
  * ``benchmark_articulation_data.py``: Benchmarks for property accessors on
    :class:`~isaaclab_physx.assets.ArticulationData` covering root link/COM properties,
    joint properties, and body link/COM properties.
  * ``benchmark_rigid_object.py``: Benchmarks for setter/writer methods on
    :class:`~isaaclab_physx.assets.RigidObject` including root state and body property operations.
  * ``benchmark_rigid_object_data.py``: Benchmarks for property accessors on
    :class:`~isaaclab_physx.assets.RigidObjectData`.
  * ``benchmark_rigid_object_collection.py``: Benchmarks for setter/writer methods on
    :class:`~isaaclab_physx.assets.RigidObjectCollection` including body state, pose,
    velocity, and property operations.
  * ``benchmark_rigid_object_collection_data.py``: Benchmarks for property accessors on
    :class:`~isaaclab_physx.assets.RigidObjectCollectionData`.

  All benchmarks support configurable iterations, warmup steps, instance counts, multiple
  input modes (torch list, torch tensor), and output to JSON/CSV formats with hardware
  information capture.


0.1.2 (2026-02-03)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :mod:`isaaclab_physx.test.mock_interfaces` module providing mock PhysX view implementations
  for unit testing without requiring Isaac Sim. Includes:

  * :class:`MockRigidBodyView`: Mock for ``physx.RigidBodyView`` with transforms, velocities,
    accelerations, and mass properties.
  * :class:`MockArticulationView`: Mock for ``physx.ArticulationView`` with root/link states,
    DOF properties, and joint control.
  * :class:`MockRigidContactView`: Mock for ``physx.RigidContactView`` with contact forces,
    positions, normals, and friction data.
  * Factory functions including pre-configured quadruped and humanoid views.
  * Patching utilities and decorators for easy test injection.


0.1.0 (2026-01-28)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :mod:`isaaclab_physx.sensors` module containing PhysX-specific sensor implementations:

  * :class:`~isaaclab_physx.sensors.ContactSensor` and :class:`~isaaclab_physx.sensors.ContactSensorData`:
    PhysX-specific implementation for contact force sensing. Extends
    :class:`~isaaclab.sensors.contact_sensor.BaseContactSensor` with PhysX tensor API for contact
    force queries, contact filtering, and contact point tracking.

  * :class:`~isaaclab_physx.sensors.Imu` and :class:`~isaaclab_physx.sensors.ImuData`:
    PhysX-specific implementation for inertial measurement unit simulation. Extends
    :class:`~isaaclab.sensors.imu.BaseImu` with PhysX rigid body views for velocity and
    acceleration computation.

  * :class:`~isaaclab_physx.sensors.FrameTransformer` and :class:`~isaaclab_physx.sensors.FrameTransformerData`:
    PhysX-specific implementation for coordinate frame transformations. Extends
    :class:`~isaaclab.sensors.frame_transformer.BaseFrameTransformer` with PhysX rigid body views
    for efficient frame pose queries.

* Added PhysX-specific sensor tests moved from ``isaaclab/test/sensors/``:

  * ``test_contact_sensor.py``
  * ``test_imu.py``
  * ``test_frame_transformer.py``
  * ``check_contact_sensor.py``
  * ``check_imu_sensor.py``

Deprecated
^^^^^^^^^^

* Deprecated the ``pose_w``, ``pos_w``, and ``quat_w`` properties on
  :class:`~isaaclab_physx.sensors.ContactSensorData` and :class:`~isaaclab_physx.sensors.ImuData`.
  These properties will be removed in a future release. Please use a dedicated sensor (e.g.,
  :class:`~isaaclab.sensors.FrameTransformer`) to measure sensor poses in world frame.


0.1.0 (2026-01-28)
~~~~~~~~~~~~~~~~~~~

This is the initial release of the ``isaaclab_physx`` extension, which provides PhysX-specific
implementations of Isaac Lab asset classes. This extension enables a multi-backend architecture
where simulation backend-specific code is separated from the core Isaac Lab API.

Added
^^^^^

* Added :mod:`isaaclab_physx.assets` module containing PhysX-specific asset implementations:

  * :class:`~isaaclab_physx.assets.Articulation` and :class:`~isaaclab_physx.assets.ArticulationData`:
    PhysX-specific implementation for articulated rigid body systems (e.g., robots). Extends
    :class:`~isaaclab.assets.BaseArticulation` with PhysX tensor API integration for efficient
    GPU-accelerated simulation of multi-joint systems.

  * :class:`~isaaclab_physx.assets.RigidObject` and :class:`~isaaclab_physx.assets.RigidObjectData`:
    PhysX-specific implementation for single rigid body assets. Extends
    :class:`~isaaclab.assets.BaseRigidObject` with PhysX tensor API for efficient rigid body
    state queries and writes.

  * :class:`~isaaclab_physx.assets.RigidObjectCollection` and :class:`~isaaclab_physx.assets.RigidObjectCollectionData`:
    PhysX-specific implementation for collections of rigid objects. Extends
    :class:`~isaaclab.assets.BaseRigidObjectCollection` with batched ``(env_ids, object_ids)``
    API for efficient multi-object state management.

  * :class:`~isaaclab_physx.assets.DeformableObject`, :class:`~isaaclab_physx.assets.DeformableObjectCfg`,
    and :class:`~isaaclab_physx.assets.DeformableObjectData`: PhysX-specific implementation for
    soft body simulation using finite element methods (FEM). Moved from ``isaaclab.assets``.

  * :class:`~isaaclab_physx.assets.SurfaceGripper` and :class:`~isaaclab_physx.assets.SurfaceGripperCfg`:
    PhysX-specific implementation for surface gripper simulation using contact APIs. Moved from
    ``isaaclab.assets``.

* Added backward-compatible wrapper methods in :class:`~isaaclab_physx.assets.RigidObjectCollection`
  and :class:`~isaaclab_physx.assets.RigidObjectCollectionData` that delegate to the new
  ``body_*`` naming convention.

Deprecated
^^^^^^^^^^

* Deprecated the ``root_physx_view`` property on :class:`~isaaclab_physx.assets.Articulation`,
  :class:`~isaaclab_physx.assets.RigidObject`, :class:`~isaaclab_physx.assets.RigidObjectCollection`,
  and :class:`~isaaclab_physx.assets.DeformableObject` in favor of the ``root_view`` property.
  The ``root_physx_view`` property will be removed in a future release.

* Deprecated the ``object_*`` naming convention in :class:`~isaaclab_physx.assets.RigidObjectCollection`
  and :class:`~isaaclab_physx.assets.RigidObjectCollectionData` in favor of ``body_*``. The following
  methods and properties are deprecated and will be removed in a future release:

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
  * ``object_link_pose_w`` → use ``body_link_pose_w``
  * ``object_link_vel_w`` → use ``body_link_vel_w``
  * ``object_com_pose_w`` → use ``body_com_pose_w``
  * ``object_com_vel_w`` → use ``body_com_vel_w``
  * ``object_state_w`` → use ``body_state_w``
  * ``object_link_state_w`` → use ``body_link_state_w``
  * ``object_com_state_w`` → use ``body_com_state_w``
  * ``object_com_acc_w`` → use ``body_com_acc_w``
  * ``object_pose_w`` → use ``body_pose_w``
  * ``object_pos_w`` → use ``body_pos_w``
  * ``object_quat_w`` → use ``body_quat_w``
  * ``object_vel_w`` → use ``body_vel_w``
  * ``object_lin_vel_w`` → use ``body_lin_vel_w``
  * ``object_ang_vel_w`` → use ``body_ang_vel_w``
  * ``object_acc_w`` → use ``body_acc_w``
  * And all other ``object_*`` properties (see :ref:`migrating-to-isaaclab-3-0` for complete list).

Migration
^^^^^^^^^

* See :ref:`migrating-to-isaaclab-3-0` for detailed migration instructions.
