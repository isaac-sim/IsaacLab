Changelog
---------

.. towncrier release notes start

30.0.0 (2027-01-01)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_newton.physics.KaminoSCCCfg.use_schur_complement` to control Schur elimination in
  Kamino's SCC solver. The default ``None`` lets Newton decide based on the model's drives.

Removed
^^^^^^^

* **Breaking:** Removed ``NewtonCollisionPipelineCfg.to_pipeline_args()`` and ``to_solver_config()`` on Kamino
  solver configurations. Pass the configurations to ``NewtonCfg`` as usual. For direct Newton integration,
  use ``collision_pipeline_args(cfg)`` from ``isaaclab_newton.physics.newton_backend`` and
  ``kamino_solver_config(cfg, model)`` from ``isaaclab_newton.physics.kamino_solver``. The latter uses the model
  to determine whether loop-closing joints require the forward kinematics solver.

Fixed
^^^^^

* Fixed missing terrain heights when a Newton heightfield collider uses USD quad or polygon faces.


29.0.0 (2026-12-31)
~~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* **Breaking:** Removed ``MJWarpSolverCfg.default_actuator_gear`` and ``MJWarpSolverCfg.actuator_gears``, which Newton's
  MuJoCo solver no longer supports and which had no effect. Delete them from your configuration; to change the joint
  drive strength, set the stiffness, damping and effort limits in the actuator configuration.

Fixed
^^^^^

* Fixed body acceleration spikes after resets and velocity writes. Newton reports the average acceleration over
  the last backend step, including internal decimation. Skipping asset updates no longer averages multiple backend
  steps together. Velocity writes preserve the last completed step until the next step.
  To include a prescribed velocity jump, difference velocities across the write and divide by elapsed time.
* Fixed frame views, spawners and surface grippers to use the simulation that owns their USD stage when several are
  open.
* Fixed body-local wrenches to follow rotating bodies across solver substeps.
* Corrected the contact force sign and moving-root velocity in Newton operational-space actions.
* Fixed graph captures recording what other threads launch meanwhile, with a lock that threads can hold while they step.


28.0.2 (2026-12-29)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Newton Warp and OptiX declare supported camera outputs using the shared renderer layout contract.


28.0.1 (2026-12-25)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Resolved repeated articulation link names by their asset-relative paths during cross-backend ordering.


28.0.0 (2026-12-24)
~~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed the relaxed CUDA graph capture used under Kit: the ``relaxed`` argument of ``capture_graph`` and the
  ``relaxed_capture`` argument of ``init_solver``. Graphs are always captured in thread-local mode.


27.1.0 (2026-12-23)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.envs.mdp.randomize_mpm_material`, an event term that draws material parameters of an
  :class:`~isaaclab_newton.assets.MPMObject` once per environment, uniformly or log-uniformly between given bounds.


27.0.1 (2026-12-22)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Restored graph color balancing for standalone and coupled Newton VBD solvers.


27.0.0 (2026-12-19)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab_newton.assets.MPMObject.set_material_index` and
  :meth:`~isaaclab_newton.assets.MPMObject.set_material_mask` to change the material parameters of an MPM object's
  particles at runtime, and :meth:`~isaaclab_newton.assets.MPMObjectData.particle_material` to read them. A density
  sets the particle masses and leaves kinematic particles as they are.

Changed
^^^^^^^

* Changed the default :attr:`~isaaclab_newton.physics.KaminoSCCCfg.bilateral_solver_type` from ``"LLTB"`` to
  ``"LLTBRCM"``, matching Newton's default. On the Cartpole, Four-bar Pole, Ant, AnymalD, G1 and DR Legs Kamino
  presets, LLTBRCM shortened mean environment steps by 11 to 66 %, and iteration counts, converged fractions and
  residuals agreed with LLTB to 2 to 3 digits.
* Changed the default :attr:`~isaaclab_newton.physics.KaminoPADMMCfg.use_graph_conditionals` to ``True``, matching
  Newton's default. P-ADMM now stops once every world has converged instead of replaying all iterations, which
  shortened mean Cartpole and Four-bar Pole steps by about 20 %. On the Ant, AnymalD, G1 and DR Legs tasks, which
  have contacts, the median step grew by at most 3 %; six repeated DR Legs runs showed no change in the mean.
* Set ``bilateral_solver_type="LLTB"`` or ``use_graph_conditionals=False`` to keep the previous behavior.
* **Breaking:** Renamed ``NewtonWarpRenderer.update_camera`` to ``update_sensor_pose`` and removed its intrinsics argument.
  Pass calibration separately to ``update_sensor_intrinsics`` (formerly ``update_camera_intrinsics``)
  with ``ProxyArray`` wrappers for both the intrinsic matrices and physical projection parameters.
* **Breaking:** Newton now rejects differing pinhole intrinsics when the first capture initializes
  the shared ray field. Use matching calibration across environments or a renderer with per-view intrinsics.
  Direct renderer callers must call ``prepare_capture`` after updating poses and before ``render``.


26.0.0 (2026-12-18)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated visual shape loading to use ``SimulationContext.needs_visualization_step``.

Removed
^^^^^^^

* **Breaking:** Removed ``DriveBam.State.delay_seed`` and ``DriveBam.State.reset_count``. The per-actuator
  ``reset_seed`` array now tracks the sequence on device, initialized from the drive's ``delay_seed``.

Fixed
^^^^^

* Fixed repeated BAM command delay sequences on CUDA graph replay by advancing the reset seed on the device.
* Fixed Newton GL loading of USD assets with BAM drives when OVPhysX runs the simulation.


25.1.0 (2026-12-17)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added particle prims as :class:`~isaaclab.scene.CollisionGroupCfg` members on Newton: a shape whose groups filter
  the particle prims it can reach no longer collides with particles.
* Added :class:`~isaaclab_newton.sensors.TactileSensor`, :class:`~isaaclab_newton.sensors.TactileSensorCfg`,
  and :class:`~isaaclab_newton.sensors.TactileSensorData` wrapping Newton's experimental
  :class:`newton.sensors.SensorTactile` for hydroelastic normal surface deformation sensing
  and optional 2D max-pooled tactile maps.
* Updated :class:`~isaaclab_newton.physics.HydroelasticSDFCfg` to expose the remaining Newton 1.9
  ``HydroelasticSDF.Config`` options (``pre_prune_contacts``, ``buffer_mult_broad``,
  ``buffer_mult_iso``, ``buffer_mult_contact``, ``contact_buffer_fraction``,
  ``contact_reduction_hashtable_size_factor``, ``grid_size``, ``moment_matching``,
  ``pressure_func``, ``pressure_data``, ``mc_edge_clamp_min``, and ``generate_damping``).


25.0.0 (2026-12-16)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for :attr:`~isaaclab.assets.SurfaceGripperCfg.pad_force_limit` in
  :class:`~isaaclab_newton.assets.SurfaceGripper`.

Changed
^^^^^^^

* **Breaking:** Consolidated camera submission into ``NewtonWarpRenderer.render(*paths)``.
  Call ``render(path)`` for one camera and replace ``render_batch(paths)`` with ``render(*paths)`` for a collection.
* Reduce Newton kernel launches for BAM actuators, contact sensors, joint coordinates and particle state.
  Share particle kernels between MPM and deformable objects and parallelize large particle means on CUDA.
* Added an explicit error for unsupported sensor configurations during Newton camera registration.
* Updated Newton camera registration to use ``SensorRenderSpec`` and its ``prim_paths`` field.

Fixed
^^^^^

* Fixed Newton Warp and Newton OptiX camera images saturating to white under scene-authored dome and distant lights
  by scaling the lights by the camera's exposure when they are handed to Newton: RTX's default exposure unless the
  camera prim has the neutral exposure :attr:`~isaaclab.sensors.ExposureCfg.mode` ``"neutral"`` authors. Newton's own default light is not scaled. Scenes
  that authored dome or distant light intensities as Newton radiance (about 1) must use RTX-scale intensities
  (multiply by 1250) or ``ExposureCfg(mode="neutral")``.


24.1.0 (2026-12-15)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``action_names`` to :class:`~isaaclab_newton.envs.mdp.actions.NewtonDifferentialInverseKinematicsAction` and
  :class:`~isaaclab_newton.envs.mdp.actions.NewtonInverseKinematicsAction`, the names their :attr:`clip` already
  matches against, so the Newton IK presets report the same action names as the core task-space terms.


24.0.0 (2026-12-14)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for Isaac Sim surface-gripper prims to :class:`~isaaclab_newton.assets.SurfaceGripper`. A ``prim_path``
  that selects one places a cup at each of its attachment points and keeps those joints out of the Newton import.
  The cups share the tool's seal gains, so a tool holds and stays stable the same way with any number of cups.
* Added :meth:`~isaaclab_newton.physics.NewtonManager.register_import_exclusion` to keep an owner's prims out of the
  Newton import.
* Added :class:`~isaaclab_newton.sim.schemas.NewtonJointCfg` to set the stiffness and damping of Newton joint limits.

Changed
^^^^^^^

* Deferred binding Newton step arguments until graph capture, avoiding temporary callables on replay.

Removed
^^^^^^^

* **Breaking:** Removed Kit-specific relaxed capture from Newton. CUDA graphs use Warp's thread-local capture mode.
  Omit the ``relaxed_capture`` argument to ``NewtonBackend.init_solver()`` and the ``relaxed`` argument
  to ``newton_backend.capture_graph()``.
* **Breaking:** Removed ``NewtonManager.is_fabric_enabled()``. Newton does not use Fabric.
* Removed the CUDA error drain at simulation startup and the garbage collection pause during graph capture.
  Warp 1.20 retains parent graph allocations released inside conditional capture until the owning graph is destroyed.

Fixed
^^^^^

* Fixed effort-only actuator commands overwriting position targets on articulations with ball joints.


23.0.1 (2026-12-13)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the root state of Newton articulations whose root link is jointed to the world: it now reports the
  root link, and a root pose write moves the world joint's anchor so the root link reaches the pose at the
  current joint coordinates.


23.0.0 (2026-12-12)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_newton.physics.MJWarpSolverCfg.kinematic_root_mode` to choose how kinematic root bodies
  are exported to MuJoCo.
* Added :class:`~isaaclab_newton.sim.schemas.MPMCollisionCfg` to author Newton's per-shape MPM collider margin,
  friction, adhesion and projection threshold through collision properties. Newton imports and replicates these
  attributes without changing rigid contact margin, gap or friction.
* Added :attr:`~isaaclab_newton.physics.NewtonCfg.monitors` with
  :class:`~isaaclab_newton.physics.MJWarpOverflowMonitorCfg`, which retains every substep's overflow flags on the
  device, including inside CUDA graphs, and warns or raises at a configured interval.
* Added :meth:`~isaaclab_newton.assets.Articulation.invalidate_state_mask` and
  :meth:`~isaaclab_newton.assets.RigidObject.invalidate_state_mask`.
* Added :meth:`~isaaclab_newton.physics.NewtonManager.supports_write_capture`, which is ``True``, and
  :attr:`~isaaclab_newton.renderers.NewtonWarpRenderer.is_graphable`, which is ``True`` unless it ray traces with OptiX,
  and :attr:`~isaaclab_newton.renderers.NewtonWarpRenderer.is_reset_graphable`, which is ``True``.
* Added :func:`~isaaclab_newton.envs.mdp.events.rigid_body_material_bindings`, which binds the friction and
  restitution of an asset's collision shapes in Newton's model for
  :class:`~isaaclab_newton.envs.mdp.events.randomize_rigid_body_material`, and
  :class:`~isaaclab_newton.envs.mdp.events.RigidBodyMaterialWriter`, which writes them in the masked worlds inside
  CUDA graphs.

Changed
^^^^^^^

* Changed MJWarp to export kinematic root bodies as MuJoCo mocap bodies by default, which removes their degrees of
  freedom and weld constraints. Such a root can no longer become dynamic at runtime, and contacts see its velocity
  only in friction. Set :attr:`~isaaclab_newton.physics.MJWarpSolverCfg.kinematic_root_mode` to ``"weld"`` to keep
  the previous behavior.
* Changed the default :attr:`~isaaclab_newton.physics.KaminoSCCSolverCfg.integrator` of the Kamino solver configs
  from ``"moreau"`` to ``"euler"``, which Kamino already ran: Newton 1.9 fell back to Euler whenever Newton's
  collision pipeline supplied the contacts.
* Changed Kamino solvers with the ``"moreau"`` integrator to own their Newton collision pipeline, built from
  :attr:`~isaaclab_newton.physics.NewtonCfg.collision_cfg`, because Moreau-Jean detects contacts at the mid-point of
  every step. :attr:`~isaaclab_newton.physics.NewtonCfg.collision_decimation` does not apply to them.
* **Breaking:** Changed :class:`~isaaclab_newton.physics.NewtonSolver` construction to take a fifth argument,
  ``collision_args``, with the :class:`~newton.CollisionPipeline` arguments of
  :attr:`~isaaclab_newton.physics.NewtonCfg.collision_cfg`, so that a solver owning its pipeline can build it in
  ``build``. Custom solvers that override ``__init__`` must accept and forward it.
* **Breaking:** Changed ``NewtonSolver.check_step(debug)`` to ``check_step()`` for mandatory completion checks and
  removed ``NewtonSolver.diagnostic_kinds`` and ``init_diagnostics``; custom solvers report optional diagnostics
  through a :class:`~isaaclab_newton.physics.monitors.NewtonMonitor`.

Deprecated
^^^^^^^^^^

* Deprecated :attr:`~isaaclab_newton.physics.NewtonCfg.debug_mode`. Validation translates it into a warning MJWarp
  overflow monitor when no monitors are configured. It no longer logs MJWarp iteration statistics or iteration-cap
  warnings on any solver.

Removed
^^^^^^^

* **Breaking:** Removed ``use_collision_detector`` and ``collision_detector`` from the Kamino solver configs, and
  ``KaminoCollisionDetectorCfg``, because Newton retired Kamino's internal collision detector. Kamino now
  always takes contacts from Newton's collision pipeline; configure it with
  :attr:`~isaaclab_newton.physics.NewtonCfg.collision_cfg`.
* Removed ``NewtonManager.shares_materials`` and ``NewtonSolver.shares_materials``. Only Kamino's internal
  detector shared one material table across environments, so material randomization is now always per
  environment and shape.

Fixed
^^^^^

* Fixed CUDA graph capture running a full garbage collection after every capture, which made each capture slower the
  more objects the process held.
* Fixed the Newton backend keeping the CUDA graph of its own step after an enclosing capture recorded the step, which
  held the memory of a graph that nothing replays.
* Fixed :class:`~isaaclab_newton.physics.NewtonManager` closing its backend through the current simulation instead of
  its own.


22.1.0 (2026-12-11)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added scene collision-group compilation to native clone assembly, preserving compact source-local
  filter blocks, imported filtered pairs, and all generated convex shapes. With MuJoCo contacts, which
  apply the first world's filters to every world, selectors that differ between worlds raise an error.

Changed
^^^^^^^

* Changed the Newton step hooks to take an explicit ``owner``, and solver-output requests and
  :meth:`~isaaclab_newton.physics.NewtonManager.add_imu_sensor` to reference their owner weakly. An owner's hooks,
  IMU sensors and requests end together, at the next step that is not being captured after the owner is freed, or
  through :meth:`~isaaclab.physics.PhysicsManager.deregister_owner`. The step graph is captured again only when a
  hook or sensor ended, and outputs are selected again only when a request ended. Actuator controls register their
  hooks with the articulation as owner.
* **Breaking:** Changed :meth:`~isaaclab_newton.physics.NewtonManager.add_imu_sensor` to require ``owner``,
  ``copy_newton_clone_source`` to require ``sim``, and
  ``newton_physics_replicate`` to take the simulation instead of its stage.
* **Breaking:** Changed the Newton assets and sensors to take the simulation they belong to as a required
  constructor argument, ``Articulation(cfg, sim)``. :class:`~isaaclab_newton.assets.SurfaceGripper` takes it
  positionally instead of as an optional keyword.

Removed
^^^^^^^

* **Breaking:** Removed the ``__del__`` method of :class:`~isaaclab_newton.sim.views.NewtonSiteFrameView`, which only
  ended the model-ready registration that now ends with the view.
  :meth:`~isaaclab_newton.sim.views.NewtonSiteFrameView.close` still ends it early.
* Removed the Kit Fabric mirror from :class:`~isaaclab_newton.sim.views.NewtonSiteFrameView`. Pose writes no longer
  stamp site poses onto Kit's Fabric transforms, so the deprecated Kit visualizer viewport no longer follows them.

Fixed
^^^^^

* Fixed Newton neural actuators running their network up to about twice as slowly at large environment counts. Their
  Warp-NN kernels adapt to the actuator count again, and compile without libmathdx GEMMs so that a new environment
  count still compiles quickly.
* Fixed removed Newton articulations and IMU, PVA and joint-wrench sensors, with their GPU buffers, staying alive
  after their scene dropped them: solver-output requests, native-actuator and post-step hooks, actuator controls and
  tendon controls held them, some until the simulation was cleared.


22.0.0 (2026-12-10)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added MJWarp capacity-overflow diagnostics in ``NewtonCfg.debug_mode`` that name the exhausted
  ``nconmax``, ``njmax``, or collision-pipeline contact buffer, and each other MuJoCo Warp
  overflow buffer, once per solver instance. Retained failures from every substep and checked them after
  completed steps and outer CUDA graph replays.

Changed
^^^^^^^

* **Breaking:** Changed ``NewtonSolver.check_step(captured, debug)`` to ``check_step(debug)``; custom solvers must
  remove the ``captured`` argument and capture guard because the manager checks only completed work. Changed
  ``NewtonBackend.step()`` to return ``None`` rather than a capture flag. ``NewtonManager.step()`` now returns zero
  during graph recording; outer graph callers must call ``SimulationContext.after_replay(num_steps)`` after every
  replay, including the first. Backports require these caller updates alongside the diagnostics changes.
* Changed :class:`~isaaclab_newton.actuators.DriveBam` to derive from Newton's
  ``ActuatorControlBase`` and register as a ``ComponentKind.CONTROL`` component, following Newton
  1.9's rename of actuator drives to actuator controls. Use ``actuator.control`` instead of
  ``actuator.drive`` to reach a Newton actuator's BAM drive.

Removed
^^^^^^^

* **Breaking:** Removed ``margin_contact_area`` from :class:`~isaaclab_newton.physics.HydroelasticSDFCfg`.
  Newton no longer accepts this option, so every hydroelastic configuration, including the default one,
  raised a ``TypeError`` when the collision pipeline was built. Delete the argument from configurations
  that set it.

Fixed
^^^^^

* Fixed redundant Warp-NN compilation when Newton initializes neural actuators at different environment counts.


21.0.2 (2026-12-09)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Newton joint effort-limit updates unnecessarily rebuilding MuJoCo's reference-pose constants.
* Fixed Newton joint stiffness, damping, friction, viscous-friction, velocity-limit, and position-limit updates
  unnecessarily rebuilding MuJoCo's model constants in every world, which slowed each step after
  reset-time gain randomization such as :class:`~isaaclab.envs.mdp.randomize_actuator_gains`.
* Fixed :class:`~isaaclab_newton.physics.MPMSolver` ignoring sparse-grid capacity overflows on eager steps; the rebuild
  status is now checked after every step, so a run without CUDA graph capture raises the overflow too.
* Fixed geometry synchronization for imported periodic cables so closed curves follow their simulated capsule segments,
  including the closing seam. Cable bindings now carry each cable's ``(shape indices, closed)`` topology.
* Fixed Newton volume deformables losing their authored visual topology and texture mapping during setup.
* Fixed camera frame views to resolve regex source paths before binding Newton state.


21.0.1 (2026-12-08)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the collision pipeline to be built once with the solver's contact capacity as its rigid contact capacity,
  for solvers that copy the contacts into a buffer of their own (MuJoCo Warp with ``use_mujoco_contacts=False``),
  unless an explicit pipeline or model contact capacity is larger, instead of
  growing the contacts after construction. The solver copies at most its capacity, so the simulation is unchanged
  while the contacts fit it.
* Changed :attr:`~isaaclab_newton.physics.MJWarpSolverCfg.njmax` to default to ``None``, which lets the solver
  size the constraint capacity from the model, consistent with ``nconmax``. Set ``njmax=300`` to keep the
  previous fixed capacity.


21.0.0 (2026-12-05)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Register Newton camera captures with ``create_render_data(spec, data_path=path)``.
  The caller supplies the absolute path, uses it for subsequent operations, and receives no return value.

Fixed
^^^^^

* Fixed :class:`~isaaclab.envs.mdp.randomize_physics_scene_gravity` on Newton accumulating repeated ``"add"`` and
  ``"scale"`` calls, which could flip gravity upward. Each call now starts from ``env.sim.cfg.gravity``, as on PhysX.
  Boolean environment masks are resolved before sampling, so the sample count matches the selected rows.


20.0.0 (2026-12-04)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :class:`~isaaclab_newton.physics.MPMSolver` to keep convex-hull shapes as convex hulls instead of
  retyping every convex hull of the scene as a triangle mesh. The retyping also moved those shapes, such as robot
  links, to the much slower mesh path of Newton's rigid collision detection. Newton's implicit MPM solver accepts
  convex hulls as colliders directly.
* **Breaking:** Changed Newton Warp and OptiX camera registration to return a data path.
  Pass it to subsequent renderer calls.


19.0.0 (2026-12-03)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Extended native body variant selection to rigid object collections, updating geometry, inertia and COM-dependent
  state together while preserving unselected environments.
* Share identical collision-only mesh sources across slots so native SDF cooking reuses their textures.
  Visual meshes, prebuilt SDFs and meshes with surface velocities retain separate ownership.
* Implemented the Conveyor controller using the force model from the pinned Newton example and exposed solved-contact callbacks.
* Made solver-output requests consumer-owned and preserved late contact-sensor bindings. Releasing a request keeps cached CUDA graphs when the active outputs stay the same.
* Added :meth:`~isaaclab_newton.physics.NewtonManager.get_non_finite_worlds`, the
  :func:`~isaaclab_newton.envs.mdp.solver_fault` termination and the
  :func:`~isaaclab_newton.envs.mdp.zero_reward_on_solver_fault` reward term, plus
  :func:`~isaaclab_newton.envs.mdp.zero_final_obs_on_solver_fault` as a first reset event to zero complete
  faulted terminal observation rows, including history. Unflagged rows remain unchanged. Detection covers Newton body,
  joint and particle state and MuJoCo persistent solver buffers, including coupled solver entries.
  Fault queries are evaluated lazily once per state timestamp and shared by all three MDP terms.
  Configure the reward term last to zero faulted rewards before summation and episode accumulation.
  MJWarp recovers individual worlds through the existing reset lifecycle. CPU MuJoCo has global solver
  history, so a fault in its private buffers terminates every world.
* Added optional all-shapes SDF provisioning for Newton collision scenes, including finite analytic colliders and strict validation of generated SDF resources.
* Added ``include_static_kinematic_pairs`` to :class:`~isaaclab_newton.physics.NewtonCollisionPipelineCfg`
  (default ``True``) to forward Newton's immovable-body pair filtering to ``CollisionPipeline``.
* Added reset-time rigid-object mesh selection using Newton body variants with shared shape storage.
  Newton owns selected IDs, shape rows, geometry, materials, and mass properties. MJWarp requires external
  contacts and disabled sleeping; XPBD also supports selection. All variant sources are authored in one prototype
  namespace before cloning.
  Apply contact-material randomization after selecting a variant.
  Initial selections are applied after solver compilation, allowing alternatives with different collider types and counts.
  Selection uses the caller's active Warp stream; callers coordinate Torch/Warp streams and input lifetimes.
* Translate static global USD dome and distant lights during Newton cloning and consume the finalized model's
  lighting in Warp and OptiX cameras. Scene light assets own color, intensity, exposure and direction; no renderer
  color overrides are needed. Uniform domes and one distant light are supported. Unsupported textured domes,
  area lights, light linking and per-world lights emit warnings and retain native fallback illumination when no
  supported lights are authored. Hidden or zero-intensity supported lights intentionally disable that fallback.
* Added :attr:`~isaaclab_newton.physics.NewtonCfg.sdf_mesh_reduction` to reduce SDF collision triangles
  with Newton's quadratic mesh approximation during source import, before replication and SDF generation.
  Original visual geometry, body inertia and non-SDF colliders are preserved. Tasks can compose ordinary
  USD asset configurations without defining cooking subclasses or spawning hooks.
* Added ``contact_gap_gate`` to :class:`~isaaclab_newton.physics.SteelSolverCfg` to forward Newton's Steel
  contact gap gate (default ``None``, every contact). ``0`` solves touching contacts only.
* Implemented the surface-gripper API using Newton's four-pad compliant suction model for single-box parcels, with fixed force/seal thresholds and configurable tool geometry. Seal measurements refresh after completed physics steps.
* Added the step capture hooks of :class:`~isaaclab_newton.physics.NewtonManager`: it captures environment steps as
  it captures its own, relaxed on a stream of its own while Kit renders, and accounts for replayed steps in its
  simulation time.

Changed
^^^^^^^

* Changed BAM actuators to keep the joint's own viscous friction when
  :attr:`~isaaclab.actuators.BamMotorCfg.friction_viscous` is None.
* **Breaking:** Changed BAM actuators to raise at start-up when their USD actuators model gearbox backlash but
  the group sets no :attr:`~isaaclab.actuators.BamActuatorCfg.backlash_joint_template`. Set the template for
  such assets.
* Improved the performance of :class:`~isaaclab_newton.sensors.ContactSensor` with filter objects: its history update runs one thread per sensor and filter object, about 4x faster for a robot's self-contacts.
* Removed PPISP from the Newton Warp renderer; cameras apply it through ``CameraCfg.tensor_processors``.
* **Breaking:** Updated Newton for MuJoCo and MuJoCo Warp 4.1.0, with Warp 1.20
  and Newton USD schemas 0.8. Removed ``NewtonManager.request_extended_contact_attribute``; use solver
  observables or contact sensors for contact forces. Removed ``NewtonManager.request_extended_state_attribute``;
  request ``body_qdd`` or ``body_parent_f`` through ``NewtonManager.request_solver_observables`` instead.
  IMU, PVA, and joint-wrench readings now use those solver outputs, including with MuJoCo sensors disabled. Renamed ``NewtonCollisionPipelineCfg.soft_contact_margin``
  to ``soft_contact_gap`` to match Newton's detection-only gap setting.
* **Breaking:** Removed ``MJWarpSolverCfg.update_data_interval`` and the ignored ``ls_parallel`` option.
  Newton synchronizes state on every solver step and infers world separation from the model. Remove
  those options from task configurations; use ``ls_iterations`` to tune iterative line search.
  MuJoCo CPU simulation now requires a single-world model instead of simulating only template world 0.
* **Breaking:** Removed ``MujocoCollisionCfg.solmix`` because MuJoCo 4.1 removed per-collider mixing weights.
  Equal-priority colliders use equal weights; use ``priority`` to prefer one collider's contact parameters.
* **Breaking:** Removed ``KaminoPADMMCfg.compl_tolerance``. Newton's P-ADMM solver now converges
  using only primal and dual residuals; remove the obsolete setting from task configurations.
* Changed :class:`~isaaclab_newton.physics.NewtonBackend` to drop the model changes queued before the solver is
  built, since a new solver already reflects them. They were delivered again at the first step, and a solver that
  ignores a kind of change logged its warning for setup edits.
* **Breaking:** Renamed the Newton backend state counter to ``timestamp`` and the asset cache clock accessor to ``_timestamp``,
  aligning derived-data and solver fault caches with ``TimestampedBuffer.timestamp``.
* Changed the visualizer type that :class:`~isaaclab_newton.physics.NewtonManager` reports from ``newton_gl`` to
  ``newton``.

Deprecated
^^^^^^^^^^

* Deprecated :class:`~isaaclab_newton.physics.KaminoDVISolverCfg` in favor of
  :class:`~isaaclab_newton.physics.KaminoSCCSolverCfg`. It will be removed in a future release.
  The replacement accepts the same solver settings. Use :class:`~isaaclab_newton.physics.KaminoSCCCfg`
  for the nested settings. ``KaminoDVICfg`` remains available as an alias.

Removed
^^^^^^^

* **Breaking:** Removed ``get_world_poses()`` and ``count`` from the Newton ray casters, which now track their
  mount through a frame view. Read sensor poses from ``sensor.data.pos_w`` and ``sensor.data.quat_w``, and the
  number of mounts from ``sensor.num_instances``.
* **Breaking:** Removed per-world site registration: the ``per_world`` argument of
  :meth:`~isaaclab_newton.physics.NewtonManager.register_site`, the third (world-root sites) result of
  :meth:`~isaaclab_newton.physics.NewtonManager.inject_sites` and the ``env_root_sites`` argument of
  ``replicate_builder_mapping``. Track environment-root frames with :class:`~isaaclab.sim.views.FrameView`
  on the environment-root expression, such as ``"/World/envs/env_.*"``.

Fixed
^^^^^

* Fixed rigid object collections checking destination prims before replication when variants are authored
  under the prototype root. Construction now resolves authored sources through the existing clone-plan query.
  Collections also use Newton's body layout independently of shape layout, allowing members with different
  collider counts while preserving batched body state access.
* Fixed late post-solver substep callback registration so captured steps include newly registered callbacks.
* Fixed Lab actuator updates being skipped during physics decimation when another articulation
  used native Newton actuators, preserving delayed implicit commands' physics-step timing.
* Fixed ``CableObject`` initialization for periodic USD cables by accounting for the closing segment.
* Rebuilt ``CollisionPipeline`` instead of constructing a bare ``Contacts`` when solver contact capacity exceeds the pipeline estimate in non-deterministic mode, preserving hydroelastic per-contact properties, contact matching, and custom contact attributes.
* Fixed ray-caster mounts to use frame views and explicit existing-frame configuration. Removed mount-name
  inference, sensor-specific pose kernels, and unused per-world site injection. Environment-root frame views
  now resolve clone-plan placements.
* Fixed Newton CUDA graph capture conflicting with concurrent legacy-stream uploads, such as renderer
  or input uploads, by capturing on a nonblocking stream.
* Forwarded ordered contact-sensor names to data containers for exported element labels.


18.1.0 (2026-11-19)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added optional contact stiffness and damping ranges to material randomization for Newton solvers that consume ke/kd.
* Added :class:`~isaaclab_newton.renderers.NewtonOptixRendererCfg`, which renders cameras with Newton's OptiX
  hardware ray tracing on RTX GPUs. Install it with the ``optix`` extra and select it with ``renderer=newton_optix``.

Changed
^^^^^^^

* Changed :class:`~isaaclab_newton.renderers.NewtonWarpRenderer` to render through Newton's
  :class:`~newton.sensors.SensorCamera` instead of the deprecated ``SensorTiledCamera``.
* Changed Newton deformables to take the color of their bound visual material. Cameras rendered them white before.

Fixed
^^^^^

* Read the MJWarp ``update_data_interval`` from the solver configuration on resets, instead of the solver attribute
  that Newton 1.8 deprecates.


18.0.0 (2026-11-18)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Newton support for :meth:`~isaaclab.scene.InteractiveScene.export_to_usd`, including cable objects.

Changed
^^^^^^^

* Updated the Newton dependency to the current ``main`` revision, which adds the optional OptiX camera backend.
  Newton renamed Kamino's DVI forward-dynamics solver to SCC, so
  :class:`~isaaclab_newton.physics.KaminoDVISolverCfg` now configures Newton's SCC solver with unchanged fields.
  Its :meth:`~isaaclab_newton.physics.KaminoDVISolverCfg.to_solver_config` returns ``dynamics_solver="scc"``;
  Newton keeps ``config.dvi`` as a deprecated alias of ``config.scc``, so read ``config.scc`` instead.
* Changed :attr:`~isaaclab_newton.physics.NewtonCfg.deterministic_mode` ``"gpu_to_gpu"`` to raise during solver
  initialization with MJWarp or Steel, which Newton now limits to ``RUN_TO_RUN``. Use ``"run_to_run"``, or XPBD
  or Featherstone for the cross-GPU guarantee.

Removed
^^^^^^^

* **Breaking:** Removed ``VBDSolverCfg.rigid_compliant_alm``. Newton 1.9 always solves VBD rigid joints and
  contacts with compliant ALM, rejects ``False``, and ignores ``True``; omit the field.
* **Breaking:** Replaced the boolean ``NewtonSolver.deterministic`` class attribute with
  :attr:`~isaaclab_newton.physics.NewtonSolver.max_deterministic_mode`, the strongest Warp determinism mode the
  solver honors. Custom solvers that set ``deterministic = True`` must set ``max_deterministic_mode`` instead.


17.2.3 (2026-11-16)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Allocated mocked Newton manager buffers on the benchmark device and removed timed callback call histories that distorted latency measurements.
* Initialized the joint-limit clamping counter in mocked Newton articulation benchmarks so joint position limit writes completed.
* Kept mocked rigid-object root and body kinematics consistent when refreshing benchmark data.


17.2.2 (2026-11-14)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the env selection helpers of the Newton assets to resolve ``env_ids`` through
  :func:`~isaaclab.utils.warp.memory.resolve_ids` and ``env_mask`` through
  :func:`~isaaclab.utils.warp.memory.resolve_1d_mask`. Any integer sequence and slices with a negative step are accepted,
  ids on another device are moved to the asset's device, and a :class:`~isaaclab.utils.warp.ProxyArray` is rejected
  with a :class:`TypeError`.
* Changed the body, joint and tendon selection helpers of the Newton assets to resolve ids and masks through
  :func:`~isaaclab.utils.warp.memory.resolve_ids`, as the env selection does, so slices other than ``slice(None)`` are
  accepted.
* Changed the joint-coordinate writes of :class:`~isaaclab_newton.assets.Articulation` to write env ids into a
  scratch mask of the articulation instead of allocating a mask on every call.
* Changed the fixed-tendon mask setters of :class:`~isaaclab_newton.assets.Articulation` to write through the masks,
  as the other Newton mask writers do, instead of converting the masks to indices, which synchronized the host with
  the GPU on every call.
* Changed the mask writers of :class:`~isaaclab_newton.assets.RigidObjectCollection` to launch over the mask lengths,
  as the other Newton mask writers do, so a mask shorter than the asset dimension writes only the rows it covers.

Fixed
^^^^^

* Fixed the fixed-tendon mask setters of :class:`~isaaclab_newton.assets.Articulation` accepting data whose shape
  does not match the articulation.
* Fixed model-property writes recorded into a graph capture refreshing the solver only on the first replay:
  :meth:`~isaaclab_newton.physics.NewtonManager.add_model_change` now records the solver refresh of that change, so
  every replay applies it.


17.2.1 (2026-11-12)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Warp CPU graph capture of the Newton physics step when
  :attr:`~isaaclab_newton.physics.NewtonCfg.use_cuda_graph` is set, which is the default. It removes Python
  kernel-launch overhead on ``device="cpu"`` for every solver whose
  :meth:`~isaaclab_newton.physics.NewtonSolver.supports_capture` holds there. MPM and Kamino P-ADMM with an iterative
  linear solver keep stepping eagerly on the CPU. Step callbacks registered on the manager must then issue only Warp
  work, because Warp's CPU capture does not replay torch operations or host reads; set ``use_cuda_graph=False`` to keep
  stepping eagerly on the CPU.

Fixed
^^^^^

* Aligned explicit Newton collision-pipeline contact capacity with solver scratch allocated at construction, and
  rejected conflicting Kamino capacity settings.


17.2.0 (2026-11-11)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``SteelSolverCfg`` and ``SteelSolver`` to select Newton's experimental Steel rigid-body solver through the existing Newton physics composition root, with point friction as the default.
* Exposed Steel's ``use_parallel_streams`` option so task presets can select its specialized CUDA paths.
* Added Steel options for parallel tree traversal and fixed-root contact filtering.

Fixed
^^^^^

* Fixed articulation and rigid-object resets with only ``env_mask`` resetting the actuator state or external
  wrenches of every environment instead of the masked ones.


17.1.0 (2026-11-10)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`NewtonManager.handle_actions <isaaclab_newton.physics.NewtonManager.handle_actions>`. When every action
  term and written asset could be recorded, the environment's actions and asset writes ran as pre-actuator callbacks
  before every physics step, and one step advanced the whole decimation loop. Hard resets registered them again.
* Added ``NewtonBackend.handles_actions``. When the step handled actions, every physics step staged the body forces
  that the asset writes produced, and reordered or ball-jointed articulations republished their state before writing,
  so the writes read the current physics step.
* Added :mod:`isaaclab_newton.physics.coupling`, the named-entry coupler over Newton's proxy and ADMM coupled solvers,
  moved from ``isaaclab_contrib.coupling``.

Changed
^^^^^^^

* Changed :meth:`NewtonBackend.handles_decimation <isaaclab_newton.physics.NewtonBackend.handles_decimation>` to also
  run the decimation loop in one step when it handled the environment's actions.
* Changed Newton articulations, rigid objects and rigid object collections to record their wrench work into a
  captured step only once a wrench composer was used, which captured the step again.

Fixed
^^^^^

* Fixed ``pos_w`` and ``quat_w`` of the Newton contact sensor returning never-written zeros of the wrong shape when
  ``track_pose`` was enabled. Newton does not track the sensor pose, so reading them now raises
  ``NotImplementedError`` as documented, and the configuration warns about ``track_pose``.


17.0.0 (2026-11-07)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Migrated Newton contact sensors from the deprecated ``Contacts.force`` path to solver observables for MuJoCo, XPBD,
  VBD, Kamino, and Steel. Featherstone and implicit MPM contact sensors require ``CONTACT_F`` support in Newton.
* **Breaking:** Changed :class:`~isaaclab_newton.physics.NewtonSolver` from a stateless class of classmethods into a
  driver built from its configuration and model, so that callers no longer pass the configuration and Newton's solver
  to every call. :meth:`~isaaclab_newton.physics.NewtonBackend.init_solver` stored it as ``NewtonBackend.solver_ops``,
  while ``NewtonBackend.solver`` stayed Newton's solver. Configuration-level hooks such as ``prepare_builder`` and
  ``fixed_tendon_control`` stayed classmethods. Custom solvers override ``build(self, model, mode, env_template)`` and
  instance methods such as ``pre_step(self, state)``, reading ``self.cfg`` and ``self.native``.

Removed
^^^^^^^

* **Breaking:** Removed ``Articulation.write_actuator_stiffness_to_sim`` and
  ``write_actuator_damping_to_sim``, deprecated in Isaac Lab 3.0 for removal in 3.1. Use
  ``randomize_actuator_gains`` for managed randomization, or
  ``isaaclab.actuators.newton.write_group_parameter`` with the ``"drive"`` component and
  ``"kp"`` or ``"kd"`` for direct native gain writes. The direct writer takes an actuator
  group name and group-local joint indices.


16.0.0 (2026-11-06)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``NewtonBackend.state_version``, advanced after every solver substep, after FK, and by each asset's
  ``update(dt)``. Derived asset data recomputed on read when the state version advanced, and on every read recorded
  into a CUDA graph.
* Added :meth:`NewtonBackend.notify_model_changes <isaaclab_newton.physics.NewtonBackend.notify_model_changes>` to
  apply queued model-property edits; it ran before ``forward()``, scene-data state reads and steps.

Changed
^^^^^^^

* Changed backend steps, BVH refits and sensor queries called inside an enclosing CUDA graph capture to record into it
  instead of starting or replaying their own graph. Recorded BVH refits ran on every replay.
* Changed :meth:`~isaaclab_newton.physics.NewtonBackend.invalidate_fk` to map articulation-view rows to worlds through
  ``model.articulation_world``, so views over a subset of worlds flagged the right worlds and global articulations got
  FK without resetting the global world.
* Changed derived asset properties to recompute inside a step or capture instead of raising during capture.
* Changed fixed-root pose writes to queue their model-property edit instead of notifying the solver immediately.
* **Breaking:** Replaced ``NewtonBackend.graph`` with :attr:`~isaaclab_newton.physics.NewtonBackend.graphs`, the
  captured parts of the step keyed by part.
* Changed :meth:`~isaaclab_newton.physics.NewtonManager.handles_decimation` to fold the decimation loop into one step
  whenever Newton actuators run in the step. Actuators that cannot be captured, such as Torch networks, ran eagerly
  between captured graphs before and after them instead of disabling the folded loop.


15.0.0 (2026-11-05)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Adopted shared PVA output storage and optional output groups; request acceleration state only when enabled, and normalize initialization/STOP defaults.
* Isolate optional PVA update compilation from other feature subsets and the shared reset path to reduce cold sensor startup time.
* Reused shared sensor math, packing, and reset operations while retaining native gathering and solver-specific policies.

Deprecated
^^^^^^^^^^

* Marked direct use of Newton PvaData as deprecated in its API documentation. Imports remain available without warnings; use isaaclab.sensors.PvaData or sensor.data.


14.0.1 (2026-11-04)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed :attr:`~isaaclab_newton.physics.NewtonCollisionPipelineCfg.max_triangle_pairs` to default to ``None``
  so Newton sizes it from the model. The fixed ``1_000_000`` is shared by all worlds and dropped mesh contacts once
  the world count grew.

Fixed
^^^^^

* Fixed MJWarp losing authored state writes and environment resets when the next solver substep
  skipped its periodic Newton-state import. Flagged worlds were synchronized at forward and
  physics-step boundaries even with sparse or disabled periodic imports, including CUDA graph replay.


14.0.0 (2026-11-03)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Changed :meth:`~isaaclab_newton.physics.NewtonManager.invalidate_fk` and
  :meth:`~isaaclab_newton.physics.NewtonManager.invalidate_body_state` (and their backend counterparts) to select
  environments by mask only. Removed their ``env_ids`` argument; pass a boolean ``env_mask`` instead, and
  ``articulation_mask`` to select view-local articulations.
* Changed the ``*_index`` state writes of Newton assets to flag the written environments into a scratch mask that
  the backend clears as it reads it, so the backend's reset and FK flagging is mask-only.
* Changed asset data classes to invalidate only their derived caches.
* Changed rigid object collection ``*_mask`` state writes to use dedicated mask kernels instead of converting masks to
  indices, and limited FK invalidation to the selected objects.
* Avoided refreshing derived state while obtaining authoritative write destinations.

Deprecated
^^^^^^^^^^

* Deprecated ``Articulation.write_joint_state_to_sim_index``. Use ``write_joint_state_to_sim_mask``, or
  ``write_joint_position_to_sim_index`` and ``write_joint_velocity_to_sim_index``.


13.0.0 (2026-10-31)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.physics.NewtonBackend` methods that initialize, step and query one model
  (:meth:`~isaaclab_newton.physics.NewtonBackend.init_solver`, :meth:`~isaaclab_newton.physics.NewtonBackend.step`,
  :meth:`~isaaclab_newton.physics.NewtonBackend.forward`, :meth:`~isaaclab_newton.physics.NewtonBackend.invalidate_fk`,
  :meth:`~isaaclab_newton.physics.NewtonBackend.refit_bvh`,
  :meth:`~isaaclab_newton.physics.NewtonBackend.state_pointers`, ...), so backends with different solvers can be built and
  stepped side by side.
* Added an optional ``builder`` argument to :class:`~isaaclab_newton.physics.NewtonBackend` to finalize a builder
  other than the simulation's shared one.

Changed
^^^^^^^

* **Breaking:** Removed ``NewtonQueries``. Refit shared BVHs once per state with
  :meth:`NewtonBackend.refit_bvh <isaaclab_newton.physics.NewtonBackend.refit_bvh>` and capture queries with
  :func:`newton_backend.capture_graph <isaaclab_newton.physics.newton_backend.capture_graph>`.
* **Breaking:** Moved ``NewtonManager.transforms_may_change_on_graph_replay`` to
  :attr:`NewtonBackend.transforms_may_change_on_graph_replay
  <isaaclab_newton.physics.NewtonBackend.transforms_may_change_on_graph_replay>`.
* Changed :class:`~isaaclab_newton.physics.NewtonManager` to delegate stepping, resets and contacts to its
  :class:`~isaaclab_newton.physics.NewtonBackend`. The backend holds the step callbacks, solver-init callbacks, pending
  model changes and the captured step, so a hard reset discards them with the model.


12.0.2 (2026-10-30)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed graph-replay invalidation from before a hard ``sim.reset()`` carrying over to the rebuilt model, which
  could make asset pose reads in ``PHYSICS_READY`` callbacks raise a ``RuntimeError`` before the solver is rebuilt.


12.0.1 (2026-10-29)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Reused native Warp indexed views and copy/fill for asset and tendon writes, with shared selector normalization and boolean-masked kernels; native solver mappings remain in Newton.


12.0.0 (2026-10-28)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_newton.physics.NewtonManager.shares_materials`, which reports whether contacts read one
  material table shared by all environments. It is ``True`` only for Kamino with its own collision detector.
* Added :class:`~isaaclab_newton.physics.NewtonSolver`, whose stateless class methods build Newton's solver
  from a solver configuration and step, reset and collide it through Newton's :class:`~newton.solvers.SolverBase`
  API. Each solver configuration's ``class_type`` selects a subclass, e.g.
  :class:`~isaaclab_newton.physics.MJWarpSolver`, that overrides only where its solver differs.

Changed
^^^^^^^

* **Breaking:** Removed the per-solver managers ``NewtonMJWarpManager``, ``NewtonXPBDManager``, ``NewtonVBDManager``,
  ``NewtonFeatherstoneManager``, ``NewtonKaminoManager`` and ``NewtonMPMManager``;
  :class:`~isaaclab_newton.physics.NewtonManager` runs every solver. Custom solvers subclass the matching
  :class:`~isaaclab_newton.physics.NewtonSolver`, e.g.
  :class:`~isaaclab_newton.physics.MJWarpSolver`, instead of overriding manager hooks.
* **Breaking:** :attr:`~isaaclab_newton.physics.NewtonSolverCfg.class_type` now selects the
  :class:`~isaaclab_newton.physics.NewtonSolver` instead of a manager class; set
  :attr:`~isaaclab_newton.physics.NewtonCfg.class_type` to select a manager.
* **Breaking:** Removed ``NewtonManager.create_builder``, ``create_fixed_tendon_control`` and
  ``NewtonMPMManager.reset_solver_state``; use :func:`~isaaclab_newton.physics.create_builder`,
  :meth:`NewtonSolver.fixed_tendon_control
  <isaaclab_newton.physics.NewtonSolver.fixed_tendon_control>` and
  :func:`~isaaclab_newton.physics.reset_mpm_solver_state`.
* **Breaking:** Renamed the ``*_manager`` and ``*_manager_cfg`` solver modules to ``*_solver`` and ``*_solver_cfg``,
  e.g. ``mjwarp_manager`` to ``mjwarp_solver``; import from ``isaaclab_newton.physics``.
* Changed VBD to register its Newton custom builder attributes, like the other solvers.
* Changed the check that rejects :attr:`~isaaclab_newton.physics.NewtonCfg.collision_cfg` with MuJoCo contacts to
  apply to any solver that does not use Newton's collision pipeline, e.g. Kamino's own collision detector and MPM.
* Changed :attr:`~isaaclab_newton.physics.NewtonCfg.class_type` to reject ``None``; omit it to use
  :class:`~isaaclab_newton.physics.NewtonManager`.
* Changed MJWarp under a determinism request to build with its sensor stage disabled instead of raising when
  :attr:`~isaaclab_newton.physics.MJWarpSolverCfg.disable_sensors` is ``False``; the configuration is no longer
  modified. Tasks whose sensors read attributes only that stage fills (IMU/PVA ``body_qdd``, joint wrench
  ``body_parent_f``) still raise.
* Changed MJWarp with :attr:`~isaaclab_newton.physics.MJWarpSolverCfg.use_mujoco_cpu` to step eagerly instead of
  capturing a CUDA graph.

Fixed
^^^^^

* Fixed :class:`~isaaclab_newton.envs.mdp.randomize_rigid_body_material` sharing sampled materials across all
  environments for Kamino with Newton's collision pipeline, the default. Only Kamino's own collision detector
  shares material groups; with Newton's pipeline each environment and shape is sampled as for the other solvers.


11.0.0 (2026-10-27)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the :attr:`~isaaclab_newton.physics.NewtonManager.builder` and
  :attr:`~isaaclab_newton.physics.NewtonManager.backend` attributes: under Newton physics, read the shared builder and
  the finalized model's data from ``sim.backend_manager``.
* Added :class:`~isaaclab_newton.physics.NewtonBackend` fields for everything bound to one finalized Newton model under
  Newton physics: solver, collision pipeline, contacts, sensors, Newton actuators and reset masks. Read them from
  ``sim.backend_manager.backend``; a hard reset closes the backend and finalizes a new one.
* Added :meth:`~isaaclab_newton.physics.NewtonManager.register_site` and the replication-output accessors
  :meth:`~isaaclab_newton.physics.NewtonManager.get_site_index_map`,
  :meth:`~isaaclab_newton.physics.NewtonManager.get_world_xforms` and
  :meth:`~isaaclab_newton.physics.NewtonManager.get_clone_source_builders`
  (:class:`~isaaclab_newton.physics.NewtonCloneRecord`).

Changed
^^^^^^^

* Changed the Newton dependency pin from ``71eeba16`` to the latest upstream ``main`` revision, ``42f7def1``.
* Preserved trusted Torch actuator checkpoint loading across Newton's new explicit USD import opt-in.
* Replaced duplicated heading, quaternion rotation, interval, and Jacobian math with core Warp operations.
* **Breaking:** Manager internals moved to backend fields: ``_solver``, ``_contacts``, ``_collision_pipeline``,
  ``_adapter``, ``_world_reset_mask``, ``_fk_reset_mask`` and ``kinematics_dirty`` are now ``backend.solver``,
  ``backend.contacts``, ``backend.collision_pipeline``, ``backend.actuators``, ``backend.world_mask``,
  ``backend.fk_mask`` and ``backend.kinematics_dirty``. Solver manager subclasses assign ``self.backend.solver`` in
  ``_build_solver``.
* **Breaking:** :meth:`~isaaclab_newton.physics.NewtonManager.add_contact_sensor` and
  :meth:`~isaaclab_newton.physics.NewtonManager.add_imu_sensor` return the Newton sensor instead of a key or index.
* **Breaking:** Site requests and extended-attribute requests persist on the shared builder across hard resets, so
  sensors no longer register them again. Replication outputs are read through the manager's accessors instead of
  private manager fields.
* **Breaking:** Removed ``NewtonManager.get_model``, ``get_state_0``, ``get_state_1``, ``get_control`` and
  ``get_contacts``; read ``manager.backend.model``, ``state_0``, ``state_1``, ``control`` and ``contacts``. Removed
  ``get_num_envs``, ``get_dt`` and ``get_solver_dt``; read ``backend.model.world_count``, ``backend.dt`` and
  ``backend.solver_dt``.
* **Breaking:** Removed ``NewtonManager.cl_register_site``; use
  :meth:`~isaaclab_newton.physics.NewtonManager.register_site`. Removed ``add_frame_transform_sensor``; construct
  :class:`newton.sensors.SensorFrameTransform` on ``manager.backend.model``.
* **Breaking:** :class:`~isaaclab_newton.physics.NewtonManager` takes its :class:`~isaaclab_newton.physics.NewtonCfg`
  at construction. :class:`~isaaclab_newton.physics.NewtonBackend` no longer takes a builder; it finalizes the
  simulation's shared builder. The ``_register_builder_attributes(builder, solver_cfg)`` subclass hook receives the
  solver configuration instead of reading the active simulation.
* **Breaking:** Moved :class:`~isaaclab_newton.physics.NewtonBackendCfg` to ``newton_backend_cfg`` and
  :class:`~isaaclab_newton.physics.NewtonBuilderCfg` to ``newton_builder_cfg``; import them from
  ``isaaclab_newton.physics``.


10.1.1 (2026-10-24)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Routed frame-transformer, PVA, and frame-view state reads through the existing lazy
  scene-data state accessor so the Newton manager resolves pending kinematics.
* Initialized PVA pose and quaternion buffers to their identity reset defaults.


10.1.0 (2026-10-23)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Allowed frame views to read physics-body and collision-frame poses while keeping writes in the asset APIs. Frame reads used shared pose publication to refresh same-step state writes.

Changed
^^^^^^^

* Reused shared body poses for legacy multi-mesh ray-cast targets, removing duplicate
  target sites and per-update temporary pose arrays.

Fixed
^^^^^

* Fixed stale ray origins after manual pose writes by refreshing shared body poses before
  updating the sensor and its targets in the same update.
* Preserved sensor sites and configured frame-transformer target names across hard
  resets, and released native IMU and frame-transform sensors belonging to the old model.


10.0.0 (2026-10-19)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** :class:`~isaaclab_newton.physics.NewtonManager` and its solver managers are used as instances
  (``sim.backend_manager``); call runtime methods on the instance, for example ``sim.backend_manager.get_model()``
  instead of ``NewtonManager.get_model()``. Subclasses override runtime hooks as instance methods. Newton asset and
  sensor data classes take the manager as a keyword-only ``backend_manager`` argument. Solver construction hooks
  (``_create_solver``, ``_filter_solver_kwargs``) take the determinism mode as an argument instead of reading manager
  state.

Deprecated
^^^^^^^^^^

* Deprecated constructing Newton asset data classes without ``backend_manager``; the active simulation's manager
  is used with a :class:`DeprecationWarning`.


9.4.1 (2026-10-18)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Removed duplicated PPISP configuration discovery from renderer initialization. Cameras now resolved
  ``isp_cfg`` during construction, before scene import; renderer initialization continued to create the
  image-processing pipeline from the prepared configuration.
* Consolidated lens-distortion checks into render-data creation and read segmentation labels directly
  from the simulation-owned stage.


9.4.0 (2026-10-17)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.actuators.DriveBam`, the Newton-native BAM servo drive, and
  :class:`~isaaclab_newton.physics.MjWarpActuatorBridge`, which couples it to MJWarp friction and load.
* Added :meth:`~isaaclab_newton.physics.NewtonManager.register_pre_actuator_callback` and
  :meth:`~isaaclab_newton.physics.NewtonManager.register_solver_init_callback`.
* Added MJWarp binding for BAM gearbox-play hinges across replicated articulations,
  with invalid or missing hinge pairs rejected before stepping.
* Added a protected implicit MPM solver-construction hook so specialized solvers
  retain the manager's shared USD configuration preparation.

Changed
^^^^^^^

* Changed :meth:`~isaaclab_newton.physics.NewtonManager.step` to combine pending model-change flags into one
  solver notification, so randomizing several kinds of physics properties refreshed the solver constants once
  per step instead of once per kind.

Fixed
^^^^^

* Enabled sparse-grid CUDA graph capture with Newton's quadratic B-spline velocity interpolation.
* Preserved Newton's native VBD defaults after upgrading to Newton 1.8 development and MuJoCo/MJWarp 3.15.
  ``rigid_compliant_alm=None`` selected compliant ALM; explicit ``False`` retained Newton's deprecated legacy mode.
* Captured the authored source environment origin when importing deformables so expanded visual geometry metadata
  remained correctly placed when the authoring stage contained untransformed prototypes.
* Used authored source frames instead of planned destination poses when composing Newton worlds, keeping bodies,
  cameras, and deformables aligned when prototype environments were unplaced or remapped.


9.3.1 (2026-10-14)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Newton frame views returning cloned frames in prototype-group order instead of environment order,
  keeping poses, indexed writes, scales, and renderer destinations aligned for interleaved world prototypes.


9.3.0 (2026-10-13)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added VBD structural joint stiffness and friction-smoothing settings, and optional standalone generalized joint-state synchronization.

Fixed
^^^^^

* Fixed VBD graph coloring for active cloth bending constraints and stale joint state after rigid-body integration.
  Coupled and external rigid solvers retained ownership of their generalized joint state.
* Fixed Newton IK prototype selection for nested articulation roots.
* Applied explicit camera background colors to HDR output in linear space before ISP processing, without replacing black geometry.
* Warned when camera lens distortion was authored only in USD and ignored by Newton Warp, while accepting configured OpenCV models.


9.2.0 (2026-10-10)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``ArticulationData.body_joint_wrench`` in public body order,
  using the child-side joint frame and joint anchor for force and torque.
  Newton reporting can be requested before startup with ``ArticulationCfg.enable_joint_wrench``.

Changed
^^^^^^^

* Updated deformable range lookup for Newton's surface and volume records and removed duplicate
  mesh registration now performed by Newton itself.

Deprecated
^^^^^^^^^^

* Deprecated :class:`~isaaclab_newton.sim.schemas.NewtonDeformableBodyPropertiesCfg` in favor of
  an empty deformable slot on the spawner. It now raises a ``DeprecationWarning`` on instantiation
  and will be removed in 3.2. The class carries no fields: replace
  ``deformable_props=NewtonDeformableBodyPropertiesCfg()`` with ``surface_deformable_props=[]``
  when ``physics_material`` is a surface deformable material and with
  ``volume_deformable_props=[]`` otherwise, which is the type the legacy ``deformable_props`` field
  derived. The active physics backend now selects Newton's deformable schemas; the legacy cfg
  selected them itself.

Fixed
^^^^^

* Fixed :class:`~isaaclab_newton.sim.views.NewtonSiteFrameView` treating an ``ArticulationRootAPI`` prim that is
  not a rigid body as the frame's parent body. Frames below such a prim without a rigid-body ancestor, for example a
  :class:`~isaaclab.sensors.camera.Camera` spawned at an articulation whose root API sits on its root Xform, raised
  ``matched no Newton bodies``. They now stay static in their environment, as on PhysX.
* Fixed :class:`~isaaclab_newton.sim.views.NewtonSiteFrameView` instances created before the Newton model exists
  not covering the environments they select. A static frame created after the scene was cloned collapsed to one
  frame without an environment offset, and a view selecting some environments got a frame in every environment.
  Such views now resolve against the finalized model, as views created after reset do.
* Fixed :attr:`~isaaclab_newton.assets.Articulation.num_base_dofs` counting six floating-base DoFs for an
  articulation whose root link is jointed to the world by a non-free joint.
* Fixed external wrenches acting only on the first solver substep when ``num_substeps > 1``, and only on the first
  physics step when Newton runs the decimation loop. :class:`~isaaclab_newton.physics.NewtonManager` now re-applies
  the body forces written before a step on every solver substep of that step.
* Fixed Windows hangs from lazy MuJoCo-Warp GPU allocations during CUDA graph capture by running
  the first requested physics step eagerly before recording the graph for subsequent steps.
* Updated Newton to commit ``5ea82eef6f7911388025a8df6ccdb172e2fed286`` and MuJoCo/MuJoCo Warp to
  3.14, keeping workspace and wheel dependencies aligned.
* Updated cable segment reads and writes for Newton's explicit free root joint, preserving masked
  writes and CUDA graph capture.
* Fixed asset hard resets by removing redundant callbacks that accessed invalidated views and clearing
  Newton's old view registry and per-model step hooks before rebuilding. Data and actuator buffers were
  initialized once per model generation. As before, hard resets recreated asset data; callers must
  reacquire ``asset.data`` and its arrays after ``sim.reset(soft=False)``.
* Fixed contact-force debug visualization after Newton removed its deprecated sensor-transform alias.
* Preserve joints and bodies beneath nested asset declarations in Newton clones without importing an identical child copy twice.
* Reject independently sourced nested Newton clone declarations that would overlap a parent's imported bodies.
* Preserve deformable particles and visual bindings when a cloned parent contains a declared deformable child.
* Preserve nested cloth across parent-only and child-only world compositions, including its configured world position.
* Rejected shared Newton roots that contain cloned environments; declare individual global asset paths instead.
* Fixed :class:`~isaaclab_newton.sim.schemas.MujocoJointCfg` with ``actuatorgravcomp=True``
  overwriting an explicitly authored body ``mjc:gravcomp`` of ``0.0`` with ``1.0``. Body-level
  gravity compensation is now auto-enabled only when the body has not authored ``mjc:gravcomp``,
  matching the deprecated :class:`~isaaclab_newton.sim.schemas.MujocoJointDrivePropertiesCfg` path.
* Fixed the air and contact times of :class:`~isaaclab_newton.sensors.ContactSensor` drifting with the age of the
  sensor clock. Each refresh added the difference of two growing float32 timestamps, which was off by up to 8e-5 s
  after 40 s of simulated time. It now adds the float64 time since the last refresh kept by the sensor base class.
* Fixed the deprecation warnings of :class:`~isaaclab_newton.sim.schemas.NewtonMeshCollisionPropertiesCfg`
  and :class:`~isaaclab_newton.sim.schemas.NewtonSDFCollisionPropertiesCfg` to say which fragments go in
  the spawner's ``collision_props`` slot and which in its ``mesh_collision_props`` slot, and corrected the
  claim that :class:`~isaaclab_newton.sim.schemas.NewtonSDFCollisionCfg` implies the ``sdf``
  approximation token: it authors none, since Newton enables SDF generation from ``NewtonSDFCollisionAPI``.


9.1.5 (2026-10-06)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the body-offset Jacobian of
  :class:`~isaaclab_newton.envs.mdp.actions.NewtonDifferentialInverseKinematicsAction` and
  :class:`~isaaclab_newton.envs.mdp.actions.NewtonOperationalSpaceControllerAction`. The translational rows are now
  shifted by the offset rotated with the body orientation, and the angular rows are no longer rotated by the offset
  rotation, matching the target frame's pose and velocity.


9.1.4 (2026-10-04)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Newton frame-transform sensors returning stale poses immediately after initialization
  and reset forward kinematics. Sampled current transforms when sensor buffers were updated instead of
  eagerly refreshing every frame sensor on each physics step.
  Combined copying and world-pose composition in one kernel and reused cached CUDA graphs.


9.1.3 (2026-10-03)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Update runtime installation guidance and launcher examples to use uv.


9.1.2 (2026-10-01)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Removed the redundant per-step solver-internal reset from :meth:`~isaaclab_newton.physics.NewtonManager.step`.
  The reset still runs through :meth:`~isaaclab_newton.physics.NewtonManager.forward` for worlds flagged by
  state writes.
* Skipped the device-to-host readback in joint position-limit writes of
  :class:`~isaaclab_newton.assets.Articulation` when the clamped-default message would not be logged.
* Removed the unused per-frame output copy loop from
  :class:`~isaaclab_newton.renderers.NewtonWarpRenderer`, whose outputs alias the camera buffers.
* Changed Newton contact and PVA debug visualization to refresh outdated sensor buffers before drawing.

Fixed
^^^^^

* Fixed :class:`~isaaclab_newton.envs.mdp.events.randomize_rigid_body_material` writing the friction and
  restitution of other bodies' shapes when ``asset_cfg`` selects a subset of an articulation's bodies. The
  Newton view's shape axis follows the model's shape order, which is not grouped by body, so the term now
  selects each body's shapes from ``root_view.body_shapes`` instead of offsets accumulated from the per-body
  shape counts.
* Used resolved callable defaults when constructing manager terms instead of duplicating defaults in constructors.
* Fixed ``body_com_acc_w`` of :class:`~isaaclab_newton.assets.Articulation`,
  :class:`~isaaclab_newton.assets.RigidObject`, and :class:`~isaaclab_newton.assets.RigidObjectCollection`
  dividing by the physics time step when an update spans several physics steps, such as when Newton owns
  the decimation loop. The finite difference now uses the elapsed time since the previous update.


9.1.1 (2026-09-30)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`~isaaclab_newton.assets.RigidObjectCollection` selecting rigid bodies outside the
  collection whose names share the members' prefix or suffix, and rejecting members at different
  path depths. The collection view now matches each configured prim path exactly.


9.1.0 (2026-09-29)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the Newton deformable material fragments
  :class:`~isaaclab_newton.sim.spawners.materials.NewtonVolumeDeformableMaterialCfg` and
  :class:`~isaaclab_newton.sim.spawners.materials.NewtonSurfaceDeformableMaterialCfg`, authoring the
  ``newton:*`` attributes read by the Newton deformable-body builder hooks.
* Added :meth:`~isaaclab_newton.physics.NewtonManager.setup_deformable_body`, applying Newton's
  token deformable anchor schemas and syncing the visual mesh geometry from the simulation mesh.


9.0.0 (2026-09-28)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Exposed ``rigid_compliant_alm`` and ``rigid_body_contact_buffer_size`` on
  ``VBDSolverCfg`` for compliant ALM selection and per-body contact capacity,
  while preserving Newton's existing defaults.

Changed
^^^^^^^

* Moved physics randomization implementations into backend ``envs.mdp.events`` modules.
  The shared ``isaaclab.envs.mdp`` terms kept their API and selected the backend internally.
* Moved the Newton deformable asset, data buffers, and kernels into
  :mod:`isaaclab_newton.assets`, removing the optional dependency on ``isaaclab_contrib``.
  Imported declared deformable prototypes once during cloning and selected their native particle
  ranges during asset initialization, removing the geometry registry and per-world construction hook.
  The shared :class:`isaaclab.assets.DeformableObjectCfg` and backend-independent asset API remained unchanged.

* **Breaking:** Made ``NewtonManager.instantiate_builder_from_stage()`` consume the active clone plan
  instead of discovering environment roots. Construct an ``InteractiveScene``, explicitly replicate a
  ``ClonePlan``, or supply a native builder with ``NewtonManager.set_builder()``.
* Reduced Newton camera kernel launches by combining pose conversion with transform packing and
  rendering planar depth directly into camera output buffers, removing the intermediate ray-depth
  allocation and conversion pass. Camera output conventions and clipping behavior were preserved;
  no configuration changes are required.
* Avoided scalar uploads and CUDA synchronization when resetting selected IK and task-space actions.
* Moved Newton camera and ray-cast consumers to the simulation-owned native backend. Consumers
  requested transforms and geometry directly through SDP and shared native BVH refits while owning
  their individual query graphs. ``NewtonWarpRendererCfg.use_cuda_graph`` controlled camera query
  capture independently of physics capture. Deformable triangle-mesh rendering stayed eager because
  native mesh updates required host reads and allocations.
  Stateless query and capture functions lived in ``NewtonQueries`` alongside ``NewtonManager``;
  the container retained no model or scheduling state.
* Applied ray-cast BVH requirements to the shared builder before finalization, including when
  another consumer acquired the builder first.
* **Breaking:** Replaced the native builder input in ``NewtonBackendCfg`` with the selected physics
  configuration. Acquire builders through ``NewtonBuilderCfg(physics_cfg=sim.cfg.physics)``
  and finalized models through ``NewtonBackendCfg(physics_cfg=sim.cfg.physics, device=sim.device)``
  using ``sim.get_or_create_backend(cfg)``. Non-Newton physics selected a render-only representation;
  model allocation followed cloning rather than occurring inside it. Kept construction and runtime
  cfgs independent: closing a backend released its native buffers but retained the builder for hard reset.

Removed
^^^^^^^

* **Breaking:** Removed ``NewtonManager.set_builder()``. Acquire and populate the shared builder with
  ``sim.get_or_create_backend(NewtonBuilderCfg(physics_cfg=sim.cfg.physics))`` before ``sim.reset()``.
* **Breaking:** Removed ``NewtonManager.get_state()`` and ``update_visualization_state()``.
  Acquire the native backend through ``sim.get_or_create_backend(backend_cfg)`` and request
  ``SceneDataProvider.get_transforms()`` and ``get_geometry_points()`` directly instead.
* **Breaking:** Removed ``NewtonManager.sync_transforms_to_fabric()`` and ``sync_transforms_to_usd()``.
  Kit/Isaac RTX rendering already requested published poses through SDP. Custom Fabric consumers
  should call ``FabricBackend.update_transforms(provider)`` instead of asking the physics manager to render.

Fixed
^^^^^

* Applied clone-plan world compositions to Newton deformables and imported shared deformables once.
  Preserved rotated particle positions, velocities, and tetrahedral rest frames during builder composition.
  Built render-only deformable meshes in source builders before native replication, instead of
  rebuilding their geometry for every destination world.

* Moved MPM particle-range and visual-geometry binding into clone/import, removing asset-side registration.

* Moved Fabric body-prim preparation out of Newton physics startup and into the shared Fabric rendering resource.
  Preserved rendering-compatible CUDA graph capture independently of Fabric bindings.

* Scoped deformable kinematic defaults to each asset's selected particles instead of copying the entire model.
  Preserved imported cloth rest angles during asset initialization.

* Preserved imported robot bodies selected by sensors that opted out of cloning.

* Kept source labels and material references unchanged during world composition, naming only
  appended instances. Used imported static geometry for collider visibility instead of traversing
  USD subtrees, and preserved Newton's visual meshes and material bindings for approximated colliders.


8.1.1 (2026-09-27)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Reduced Newton articulation startup memory by allocating optional Jacobian, mass-matrix, and
  gravity-compensation buffers on first use instead of eagerly for every articulation view.
  With CUDA memory pools disabled, these quantities must be accessed before graph capture.
* Centralized pending kinematic refresh in the physics manager for articulation, rigid-object,
  rigid-object-collection, and scene-data reads, removing duplicate asset-local FK timestamps.
* Unified joint-limit and foreign-physics rendering caches with timestamped asset buffers and
  consolidated the shared BVH's eager refresh path.
* Removed redundant zero initialization from fully overwritten asset read caches.
* Removed unused articulation/rigid-object caches and refreshed rigid body-velocity aliases through
  their root-velocity cache, preventing stale reads after same-step writes.
* Replaced articulation and rigid-object component copies with strided views of their parent poses
  and velocities, removing extraction buffers and kernels while retaining lazy refresh and reset rebinding.
* Composed reusable asset builders into world prototypes before native replication,
  preserving repeated instances without widening the declared USD import scope.
  Removed the redundant post-clone label pass. Direct ``newton_physics_replicate`` calls
  retained their path-based inputs.
* Deferred allocation of derived articulation and rigid-object pose, velocity, heading, and
  projected-gravity buffers until first access. Existing timestamp invalidation and
  finite-difference history updates were preserved; no caller changes are required.

Fixed
^^^^^

* Accepted partial environment slices at indexed asset write boundaries using views of cached device
  indices, without creating or uploading host index lists.
* Restricted visual-shape randomization to the requested slice instead of updating every environment.
* Captured Newton physics and sensor CUDA graphs without executing an eager warmup. Initial steps
  and recapture preserved staged forces and callback, sensor, and solver history. Initialized
  Kamino's output state before capture instead of replaying a hidden physics step.
* Deferred physics capture until reset and decimation setup completed, and replaced the custom
  RTX capture implementation with Warp's capture API on a nonblocking stream. Unexpected physics
  capture errors were surfaced without falling back to an unaccounted eager step.
* Kept fixed MPM grids with an unbounded active-cell partition on the eager path because they
  read partition sizes on the CPU each step. Set ``max_active_cell_count`` to a positive capacity
  to enable capture for fixed grids.
* Fixed model finalization, solver initialization, and contact-sensor construction timings to synchronize
  only the physics device at both measurement boundaries, excluding previously queued work from each phase.


8.1.0 (2026-09-26)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added fixed tendon position limits to :class:`~isaaclab_newton.assets.Articulation`:
  :meth:`~isaaclab_newton.assets.Articulation.set_fixed_tendon_position_limit_index` and
  :meth:`~isaaclab_newton.assets.Articulation.set_fixed_tendon_position_limit_mask` now write the MuJoCo tendon
  range instead of raising :class:`NotImplementedError`.

Changed
^^^^^^^

* Changed the fixed tendon limit stiffness, rest length, and offset setters and data properties of
  :class:`~isaaclab_newton.assets.Articulation` to explain why the Newton backend does not support them in
  their :class:`NotImplementedError`.
* Changed the ``set_coms_index`` and ``set_coms_mask`` methods of the Newton
  :class:`~isaaclab_newton.assets.Articulation`, :class:`~isaaclab_newton.assets.RigidObject`, and
  :class:`~isaaclab_newton.assets.RigidObjectCollection` to also accept center of mass poses (trailing dimension
  of 7 or ``wp.transformf``), like the other backends. The orientation is ignored.

Fixed
^^^^^

* Bound Newton rendering geometry from clone-plan prototypes and native ranges, preserving
  heterogeneous deformables and authoring MPM point clouds before cloning.
* Published native particle and cable data through SDP, replacing Newton-owned Fabric writers and
  intermediate deformable buffers. Removed internal USD geometry sync calls; renderers request SDP data.
* Fixed :meth:`~isaaclab_newton.assets.Articulation.write_fixed_tendon_properties_to_sim_index` not notifying
  the solver of the change, so written fixed tendon stiffness and damping never reached the MuJoCo model.
* Fixed :meth:`~isaaclab_newton.assets.Articulation.write_fixed_tendon_properties_to_sim_index` failing when
  ``env_ids`` is None.
* Fixed selected tendon property writes reading staged values from the first environment or tendon instead
  of the selected indices.
* Fixed :meth:`~isaaclab_newton.assets.Articulation.set_fixed_tendon_stiffness_mask` and
  :meth:`~isaaclab_newton.assets.Articulation.set_fixed_tendon_damping_mask` raising ``AttributeError``.
* Fixed :meth:`~isaaclab_newton.assets.Articulation.write_fixed_tendon_properties_to_sim_mask` raising
  ``TypeError``, and added the ``fixed_tendon_ids`` and ``fixed_tendon_mask`` arguments that the base class
  declares to the fixed tendon writers.
* Corrected fixed tendon errors and documentation to distinguish unimplemented Isaac Lab properties from
  Newton's MuJoCo tendon support. Identified the missing tendon force-gain conversion and the existing
  Newton joint-limit conversion that provides a reference implementation.
* Fixed mass, center of mass, and inertia changes on the Featherstone solver being dropped silently. The
  solver does not apply them after it is constructed; the Newton manager now logs a warning the first time
  such a change is made.


8.0.0 (2026-09-25)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :mod:`isaaclab_newton.controllers` with :class:`~isaaclab_newton.controllers.NewtonDifferentialIKController`,
  :class:`~isaaclab_newton.controllers.NewtonJointImpedanceController`, and
  :class:`~isaaclab_newton.controllers.NewtonOperationalSpaceController`. They wrap the model-free controllers in
  :mod:`newton.controllers` for any physics backend, and their configurations expose every Newton option,
  including differential IK posture control, joint-impedance Coriolis and acceleration feedforward, and
  operational-space selection frames and live gains.
* Added :class:`~isaaclab_newton.envs.mdp.NewtonDifferentialInverseKinematicsActionCfg` and
  :class:`~isaaclab_newton.envs.mdp.NewtonOperationalSpaceControllerActionCfg` to drive the Newton controllers
  from manager-based environments.

Changed
^^^^^^^

* **Breaking:** Removed implicit USD-stage import when Newton started without a builder.
  Use ``InteractiveScene`` to construct and replicate configured USD assets before initialization.
  Native tools can continue supplying a builder
  through ``NewtonManager.set_builder(builder)`` without declaring a clone plan.

Removed
^^^^^^^

* **Breaking:** Moved :mod:`isaaclab_newton.ik` to :mod:`isaaclab_newton.controllers.ik` without an alias. Replace
  imports such as ``from isaaclab_newton.ik import NewtonIKSolver`` with
  ``from isaaclab_newton.controllers.ik import NewtonIKSolver``, and ``isaaclab_newton.ik.<module>`` with
  ``isaaclab_newton.controllers.ik.<module>``.

Fixed
^^^^^

* Replaced the fixed 180-degree OpenCV fisheye ray limit with the camera's configured
  ``max_fov``. Calibrated rays beyond the forward hemisphere can now be rendered without
  changing the existing default or introducing per-frame ray generation.
* Fixed the deprecated :meth:`~isaaclab_newton.assets.Articulation.write_joint_friction_coefficient_to_sim` and
  :meth:`~isaaclab_newton.assets.Articulation.write_joint_friction_to_sim` always raising ``TypeError``. The Newton
  override passed arguments that :meth:`~isaaclab_newton.assets.Articulation.write_joint_friction_coefficient_to_sim_index`
  does not accept; it is removed in favor of the base class implementation.
* Prevented globally declared native deformables from being imported twice through clone plans.


7.0.1 (2026-09-24)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the external-wrench writers to submit through
  :meth:`~isaaclab.utils.wrench_composer.WrenchComposer.get_forces_and_torques`, so an all-local-frame
  wrench no longer reads the body transforms before being written to the solver.
* Shared Newton rigid-body transforms through SceneDataProvider publications, including solver state-buffer
  swaps, and moved Fabric bindings into the Kit rendering integration. Explicit Fabric synchronization
  continued to work without a Kit viewer or RTX camera. Newton render-only states under foreign
  physics now reference shared SDP transforms instead of copying them; consumers must treat their
  ``body_q`` arrays as read-only. Particle and cable synchronization remained unchanged.
* Reconciled authored state writes only while pending, instead of re-running forward kinematics for
  every new transform publication. Rendering requested rigid Fabric updates through SDP rather
  than the physics pre-render hook. Captured external writes retained conservative reconciliation.

Fixed
^^^^^

* Fixed Newton joint wrench sensors to report fixed connections within an articulation, including
  welded wrist sensors and tool flanges. Free joints, world-fixed roots, and loop-closing constraints
  remained excluded. Select entries by ``body_names`` or ``find_bodies`` because the reported body count
  and ordering may change.


7.0.0 (2026-09-22)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``hardening_rate`` and ``softening_rate`` to
  :class:`~isaaclab_newton.sim.MPMParticleMaterialCfg`.

Changed
^^^^^^^

* Changed :class:`~isaaclab_newton.sim.MPMGridCfg` and
  :class:`~isaaclab_newton.sim.MPMPointsCfg` to author schema-valid USD points,
  explicit particle masses, and bound Newton MPM materials for Newton's standard
  USD import path.
* Standardized :class:`~isaaclab_newton.physics.MPMSolverCfg` rheology solver
  values on the canonical tokens defined by ``NewtonMPMSceneAPI``.
* **Breaking:** Standardized grid jitter as one deterministic asset-local particle
  distribution shared by USD clones. Use reset events or domain randomization for
  independent per-environment distributions.
* Updated the teapot-fill water material's tensile yield ratio to the schema-valid
  maximum of ``1.0``.
* Renamed :meth:`~isaaclab_newton.physics.NewtonManager.sync_transforms_to_usd` to
  :meth:`~isaaclab_newton.physics.NewtonManager.sync_transforms_to_fabric`. The method writes
  ``omni:fabric:worldMatrix`` through Fabric and never authors a USD attribute, so the old name
  named the wrong destination and obscured that the poses reach the RTX renderer but not a stage
  export or save.
* **Breaking:** Built foreign-physics Newton render representations from declared clone-plan sources and shared roots instead of
  discovering the completed stage in model getters. Standalone render workflows must declare their assets and camera
  configurations before cloning; native model allocation occurred after physics initialization.
* Unified physics and render-only Newton construction in the clone pipeline, retaining solver-specific imports only
  for Newton physics. Render-only deformables respected context row routing and plans without position offsets.

Deprecated
^^^^^^^^^^

* Deprecated :meth:`~isaaclab_newton.physics.NewtonManager.sync_transforms_to_usd`. It now logs a
  warning and forwards to :meth:`~isaaclab_newton.physics.NewtonManager.sync_transforms_to_fabric`,
  and will be removed in a future release. Replace calls to ``sync_transforms_to_usd`` with
  ``sync_transforms_to_fabric``; behaviour is unchanged.

Removed
^^^^^^^

* **Breaking:** Removed ``emit_mpm_particles``. Use ``MPMGridCfg`` or
  ``MPMPointsCfg`` through the standard Isaac Lab spawner workflow.

Fixed
^^^^^

* Fixed :class:`~isaaclab_newton.sim.views.NewtonSiteFrameView` pose writes not reaching the renderer.
  Newton kept frame poses in Warp state only, so a write through
  :meth:`~isaaclab.sensors.camera.Camera.set_world_poses` moved ``camera.data.pos_w`` while the rendered
  image stayed at the old pose. Site world poses are now mirrored onto the prim's Fabric transforms when
  a transform writer scope exits.
* Regenerated Newton camera rays in place after runtime calibration changes, preserving buffers used
  by captured rendering graphs. Pinhole ray generation used Warp directly without scalar GPU-to-host
  transfers through the native convenience helper.
* Rejected runtime calibration batches that differed across environments before changing active
  calibration. Newton's native ray field was shared across worlds and previously used only the
  first camera's calibration. Use identical intrinsics across environments with this renderer.


6.5.0 (2026-09-21)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``NewtonBackendCfg`` for registry-owned model, state, and control allocation from a populated
  clone builder. Physics and render-only models retained their existing public manager accessors;
  model creation and release moved into one native resource without copying the builder.
  ``NewtonManager.backend`` exposed the shared registry-owned resource directly.


6.4.0 (2026-09-20)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``MJWarpSolverCfg.enable_multiccd`` to configure multiple contact generation for
  colliding geometry pairs.
* Added OpenCV pinhole and fisheye lens-distortion rendering to the Newton backend, including
  calibrated intrinsics and coefficient muting through ``apply_lens_distortion``.

Changed
^^^^^^^

* Changed the announced removal release in deprecation warnings, docstrings and forwarding-shim
  messages to ``3.1``, so every deprecated symbol names the same release. Some notices said
  ``4.0`` and others ``5.0``, leftovers from earlier numbering, so a deprecated class and the
  shim or alias forwarding to it could advertise different removals. No symbol was added,
  renamed or removed.

Deprecated
^^^^^^^^^^

* Deprecated the Newton and MuJoCo schema cfg classes in favor of the single-namespace schema
  fragments. Each class now raises a ``DeprecationWarning`` on instantiation and will be removed in
  3.2. The warning names *every* fragment the class's fields need, including the fields it inherits
  from a legacy base, so following it does not drop authored properties. Replace
  :class:`~isaaclab_newton.sim.schemas.NewtonRigidBodyPropertiesCfg` with
  ``[UsdPhysicsRigidBodyCfg(...), PhysxRigidBodyCfg(...)]`` and
  :class:`~isaaclab_newton.sim.schemas.MujocoRigidBodyPropertiesCfg` with that pair plus
  :class:`~isaaclab_newton.sim.schemas.MujocoRigidBodyCfg`;
  :class:`~isaaclab_newton.sim.schemas.NewtonJointDrivePropertiesCfg` with
  ``[UsdPhysicsDriveCfg(...), PhysxJointCfg(...)]`` and
  :class:`~isaaclab_newton.sim.schemas.MujocoJointDrivePropertiesCfg` with that pair plus
  :class:`~isaaclab_newton.sim.schemas.MujocoJointCfg`;
  :class:`~isaaclab_newton.sim.schemas.NewtonCollisionPropertiesCfg` with
  ``[UsdPhysicsCollisionCfg(...), PhysxCollisionCfg(...), NewtonCollisionCfg(...)]``;
  :class:`~isaaclab_newton.sim.schemas.NewtonMeshCollisionPropertiesCfg` with those three plus
  :class:`~isaaclab.sim.schemas.UsdPhysicsMeshCollisionCfg` and
  :class:`~isaaclab_newton.sim.schemas.NewtonMeshCollisionCfg`;
  :class:`~isaaclab_newton.sim.schemas.NewtonSDFCollisionPropertiesCfg` with those three plus
  :class:`~isaaclab_newton.sim.schemas.NewtonSDFCollisionCfg`; and
  :class:`~isaaclab_newton.sim.schemas.NewtonArticulationRootPropertiesCfg` with
  ``[PhysxArticulationCfg(...), NewtonArticulationCfg(...)]``. The PhysX fragments appear here
  because ``disable_gravity``, ``max_joint_velocity``, ``contact_offset`` / ``rest_offset`` and
  ``articulation_enabled`` have no other USD home today and Newton's importer reads those
  attributes. Pass fragments as a list in the matching spawner slot. The Newton deformable cfgs are
  unaffected.

Fixed
^^^^^

* Fixed Newton-backed articulation and rigid-object root-pose writes leaving solver-owned
  model transforms stale. Nonfloating root writes now notify the solver immediately,
  including masked writes and writes that defer forward kinematics with ``skip_forward``.
* Fixed Newton relaxed CUDA graph capture with CUDA 13 PyTorch wheels by loading the matching CUDA runtime major.
* Fixed the Newton and MuJoCo schema cfg classes dropping the PhysX routing of the fields they
  inherit from the solver-common base cfgs. Setting ``disable_gravity``, ``contact_offset``, or
  ``rest_offset`` on a Newton or MuJoCo cfg authored a bare ``physics:*`` USD attribute that no
  backend reads instead of the ``physxRigidBody:*`` / ``physxCollision:*`` attribute, and setting
  ``max_joint_velocity`` on :class:`~isaaclab_newton.sim.schemas.NewtonJointDrivePropertiesCfg` or
  :class:`~isaaclab_newton.sim.schemas.MujocoJointDrivePropertiesCfg` raised ``ValueError``. These
  fields now author their PhysX-namespaced attributes on every subclass, matching the base cfgs and
  :class:`~isaaclab_newton.sim.schemas.NewtonArticulationRootPropertiesCfg`.


6.3.1 (2026-09-17)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :attr:`~isaaclab_newton.assets.articulation.articulation_data.ArticulationData.joint_pos`
  exposing Newton's ``joint_q`` -- joint *coordinate* space -- rather than DOF positions. A ball
  joint occupies 4 quaternion components against 3 DOFs, so on an articulation containing one the
  array was wider than ``num_joints`` while ``joint_names``, ``joint_vel``, ``default_joint_pos``
  and the joint gains stayed in DOF space, and every consumer indexing them with the same joint ids
  read a different joint past the first ball joint. Added
  :class:`~isaaclab_newton.assets.articulation.joint_coordinates.JointCoordinateMap`, which converts
  between the two spaces on read and on write. Articulations whose joints all have one coordinate
  per DOF keep the existing zero-copy view and are unaffected.

* Fixed joint position targets being written in DOF space into Newton's coordinate-layout
  ``joint_target_q``. That array follows ``newton.use_coord_layout_targets``, which defaults to
  ``True`` from Newton 1.6, so on a ball-jointed articulation the actuators were writing 50 DOF
  targets into a 56-wide coordinate array. Targets now go through a DOF-shaped staging buffer and
  the same coordinate map.
* Prevented Newton VBD initialization from hanging in Warp's graph-color balancing pass.


6.3.0 (2026-09-11)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed the Newton 1.5 compatibility shim for the MuJoCo tendon adapter. Newton 1.6.0rc1
  provides the ``mujoco:actuator`` custom-frequency view API (newton-physics/newton#4017)
  directly, so the adapter now reads it from the articulation view and model rather than
  through a wrapper. No migration is needed: the shim was internal and became a no-op once
  the Newton pin moved to 1.6.0rc1.

Fixed
^^^^^

* Fixed batched scene cloning duplicating custom-frequency label prefixes, which prevented MuJoCo tendon actuators from resolving their targets.
* Fixed Newton visualizers showing nested static collision geometry, including generated proxy-collider visual meshes,
  when the rigid-body root had a separate visual subtree.
* Fixed native Newton actuator initialization in non-cloned and heterogeneous scenes after a previous simulation.
* Fixed Newton-backed visualizers unnecessarily running collision mesh approximation for
  render-only shadow models.


6.2.1 (2026-09-10)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed a rebuilt Newton visualization model reusing the previous model's shadow-body index mapping.


6.2.0 (2026-09-08)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Avoided conditional CUDA graph capture for Newton Warp rendering of deformable triangle meshes.
* Fixed :meth:`compute_first_contact` and :meth:`compute_first_air` on the contact sensor silently
  missing touchdowns and lift-offs once the simulation had run for a few seconds (issue #7283).
  Their ``abs_tol`` argument now defaults to ``None``, which resolves to half the sensor update
  interval instead of a fixed ``1e-8``. The old value was around 100x smaller than the float32
  rounding error of the sensor clock, so most transitions were dropped. Callers that relied on the
  previous behavior can pass ``abs_tol=1e-8`` explicitly.
  Both methods now also refresh outdated sensor buffers before comparing, so a sensor with
  ``history_length=0`` no longer reports the previous step's transitions when it is queried before
  its data is read.
* Fixed MuJoCo-based solver managers dropping ``mjc:frictionloss`` during USD
  stage imports.


6.1.1 (2026-09-07)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Built Newton shadow visualization layouts from clone-plan positions when destination USD environment prims are absent.


6.1.0 (2026-09-06)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a view over MuJoCo's native fixed-tendon position actuators, so a tendon imported from a
  MuJoCo-authored asset can be commanded directly instead of through the joints it spans. Actuators
  are paired with tendons by their target; a tendon without an actuator is named in a start-up
  warning and commands to it have no effect.
* Added a compatibility shim so the MuJoCo tendon adapter runs on Newton 1.5, which
  lacks the ``mujoco:actuator`` custom-frequency view API added in newton-physics/newton#4017.

Fixed
^^^^^

* Fixed :attr:`~isaaclab.assets.articulation.BaseArticulationData.fixed_tendon_pos_limits` raising
  ``AttributeError`` on Newton. It is now bound to ``mujoco.tendon_range``.


6.0.0 (2026-09-05)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed homogeneous Newton cloning to assign labels during replication, avoiding a second full-model pass.
* Changed importer-generated floating-base root joints to use ``{body}_free_joint`` instead of
  generated ``joint_<n>`` labels, giving replicated environments stable body-derived joint paths.
* **Breaking:** Routed production Newton cloning through the simulation-owned
  ``NewtonReplicateContext.replicate(plan)`` contract and removed ``PHYSICS_CONTEXT`` and
  ``queue_mapping(...)``. Standalone tooling may continue to use ``newton_physics_replicate(...)``
  with NumPy arrays; its unused ``device`` argument was removed. Changed world-builder hooks to
  receive independent NumPy arrays for the environment position and orientation instead of Python lists.

Fixed
^^^^^

* Fixed PhysX-backend Newton visualization models replicating unused collision
  filters and contact pairs, which could exhaust memory during ``ModelBuilder.finalize()``.
* Fixed legacy Newton multi-mesh ray casters failing to associate tracked target sites when target discovery
  produced a different path expression than site registration.


5.6.0 (2026-09-04)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added aggregate and filtered friction force outputs to the Newton contact sensor, including
  ``net_friction_forces_w_history`` and ``friction_force_matrix_w_history``.

Changed
^^^^^^^

* Changed Newton contact sensor normal-force outputs to exclude friction. ``net_forces_w`` and
  ``force_matrix_w`` expose Newton's total contact force (normal + friction) without a warning.
  ``friction_forces_w`` exposes the aggregate friction force (``net_friction_forces_w``) without
  a warning. Reconstruct components from ``net_normal_forces_w`` / ``net_friction_forces_w`` and
  the corresponding matrix properties when needed.

Fixed
^^^^^

* Fixed Newton ray-caster updates reading stale carrier poses after joint or root state writes.


5.5.1 (2026-09-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added translation of :attr:`~isaaclab.physics.PhysicsCfg.deterministic` in ``NewtonManager``.
  The request selects ``deterministic_mode="run_to_run"`` and sets ``MJWarpSolverCfg.disable_sensors``
  on the MJWarp GPU path. An explicitly set ``deterministic_mode`` takes precedence. MuJoCo on the
  CPU is left unchanged: Warp's deterministic mode does not reach that path, and the request is
  logged instead of applied.

Fixed
^^^^^

* Fixed :class:`~isaaclab_newton.sim.views.NewtonSiteFrameView` rejecting
  non-colliding Newton shape records, including MJCF sites and visual-only
  shapes, after model finalization while keeping collision shape expressions
  rejected before and after finalization.
* Fixed Newton body pose synchronization dropping authored USD scale from Kit viewport and Isaac RTX
  rendering, which caused scaled rigid assets to render at unit scale.
* Fixed a determinism request silently starving the IMU, PVA, and joint-wrench sensors. Disabling
  MuJoCo Warp's sensors also skips the ``rne_postconstraint`` stage that fills ``body_qdd`` and
  ``body_parent_f``, so those sensors reported stale values. ``NewtonManager`` now raises at solver
  initialization when a scene requests both.


5.5.0 (2026-08-30)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added config-owned construction to ``NewtonWarpRendererCfg`` through its ``class_type`` field.

Changed
^^^^^^^

* Changed :func:`~isaaclab_newton.sim.schemas.apply_mujoco_fixed_tendon` to author on
  the given prim only. Target selection, including subtree matching via prim path
  expressions, is now owned by the core family writer
  :func:`~isaaclab.sim.schemas.apply_fixed_tendon_properties`; pass
  ``f"{prim_path}(/.*)?"`` to it to reach descendant ``MjcTendon`` prims.


5.4.1 (2026-08-23)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed Newton replication to import the physics scene and explicitly declared
  :attr:`isaaclab.cloner.ClonePlan.global_paths` without stage discovery. Hand-built clone plans must declare
  every shared USD asset root.
* Built the shared shape BVH with collision geometry during model finalization when a raycast sensor is present,
  instead of rebuilding the BVH when the sensor task initializes.
* Registered builder attributes only for the active Newton solver instead of importing and allocating inactive
  solver data.
* Reused target-mode resolution across identical articulation clones and one canonical articulation view between
  each articulation and its joint-wrench sensor.

Fixed
^^^^^

* **Breaking:** Fixed Newton contact sensors matching their body and shape expressions as globs
  instead of regular expressions, which silently dropped alternation and let the segment-safe
  ``[^/]*`` cross path separators. Expressions are now compiled and full-matched, as
  :func:`~isaaclab.utils.string.resolve_matching_names` already does elsewhere. An expression that
  relied on the widened wildcard to reach the shapes below a body now selects nothing and fails at
  sensor initialization; spell the descendant segments explicitly to migrate, so
  ``sensor_shape_prim_expr=["{ENV_REGEX_NS}/Object[^/]*"]`` becomes
  ``["{ENV_REGEX_NS}/Object[^/]*/.*"]``. The same applies to ``filter_shape_prim_expr``.
* **Breaking:** Removed the contact sensor's bare-label fallback, which rewrote a path expression
  down to its final segment when no model label contained a separator. It dated from Newton's
  pre-hierarchical label API. Spell body and shape expressions as full paths to migrate, so
  ``["fingertip_.*"]`` becomes ``["{ENV_REGEX_NS}/Robot/fingertip_[^/]*/.*"]``.
* Migrated the Newton contact sensor off the deprecated ``sensing_obj_*`` names onto the
  replacements Newton 1.4 introduced.


5.4.0 (2026-08-22)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added one-launch GPU writes from scene material colors and per-link randomization events to
  Newton shape-color storage.

Fixed
^^^^^

* Fixed stale Newton visualization models being reused across sequential PhysX scenes.


5.3.0 (2026-08-20)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added explicit state-buffer advancement so Newton actuator adapters can be
  replayed from backend-owned CUDA graphs.
* Added Newton cable discovery and Fabric curve sync so rendered cable curves follow
  simulated segment endpoints.

Changed
^^^^^^^

* Routed Newton articulation actuator setup, compute, reset, and command
  submission through :class:`~isaaclab.actuators.ActuatorCollection`.
* Changed host-adapter execution of Newton actuators on PhysX and OVPhysX to
  aggregate structurally compatible joints while retaining their per-joint
  parameters.

Fixed
^^^^^

* Fixed Newton-native execution with non-graphable actuators to keep solver
  stepping in a CUDA graph.
* Fixed :attr:`~isaaclab.sensors.ContactSensorData.force_matrix_w_history` on
  Newton to retain filtered contact forces across sensor updates like PhysX.
* Made MPM particle visualization available to non-Kit renderers and visualizers.
* Fixed the Newton Warp renderer reporting UNLABELLED semantic and instance segmentation for every
  environment but the prototype when the scene spawns only the prototype
  (:attr:`~isaaclab.sim.spawners.SpawnerCfg.spawn_path`) and relies on backend replication. Shapes
  cloned by the physics backend now resolve their labels through the prototype environment recorded
  in the clone plan, with the matched ancestor rebased into the cloned environment so instance ids
  stay distinct per environment.


5.2.0 (2026-08-15)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.physics.NewtonVBDManager`,
  :class:`~isaaclab_newton.physics.VBDSolverCfg`, and
  :class:`~isaaclab_newton.physics.NewtonSoftContactCfg` to the core Newton
  physics package.


5.1.0 (2026-08-14)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added isolated multi-world and bounded sparse-grid configuration to
  :class:`~isaaclab_newton.physics.MPMSolverCfg`.
* Added standard visual-material binding for MPM particle spawners.
* Added opt-in cell-centered particle placement to
  :class:`~isaaclab_newton.sim.spawners.mpm.MPMGridCfg` while preserving its
  existing boundary-placement default.
* Added graph-captured bounded-sparse MPM snowball-smash and teapot-fill demos,
  including a rigid-MPM proxy-coupling example.
* Added an implicit MPM authoring and tuning guide.
* Enabled CUDA graph capture for capacity-bounded rebuildable sparse MPM,
  including nested coupled-solver entries.
* Added a safe copy helper for Newton clone-source builders used by offline IK
  and collision screening.

Changed
^^^^^^^

* Renamed ``scripts/demos/mpm/particle_pour.py`` to
  ``scripts/demos/mpm/teapot_fill.py``. Invoke the teapot-fill path for the
  maintained container-filling example. Use the canonical ``--max_steps``,
  ``--voxel_size``, and ``--container_usd`` options.
* Changed prim path expressions to spell a single path segment ``[^/]`` rather than ``.``, so each
  pattern selects what it selected before now that ``.`` matches ``/`` in
  :func:`~isaaclab.sim.utils.find_matching_prims`.

Deprecated
^^^^^^^^^^

* Deprecated the ``"instantaneous"`` and ``"finite_difference"`` values of
  :attr:`~isaaclab_newton.physics.MPMSolverCfg.collider_velocity_mode` in favor
  of ``"forward"`` and ``"backward"``, respectively.

Fixed
^^^^^

* Kept kitless MPM particle visuals on their fallback display color when
  Kit-only render materials are unavailable.
* Fixed stale solver-owned history during task-driven resets on both active
  state buffers through Newton's shared local/global reset-mask contract.
* Prevented the first deferred CUDA graph capture from advancing physics twice.
* Preserved eager fallback for dense and unbounded sparse MPM grids when CUDA
  graphs are enabled.
* Surfaced asynchronous sparse-grid rebuild failures after CUDA graph replay.
* Deferred automatic coupled MPM history resets until tasks finish rewriting
  state, while allowing isolated-world tasks to reset selected worlds exactly.
* Fixed :class:`~isaaclab.sensors.MultiMeshRayCaster` raising ``KeyError`` on a tracked ray-cast
  target under Newton, because the environment slot was spelled one way when the target was
  registered and another when it was looked up.


5.0.0 (2026-08-13)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Replaced :class:`~isaaclab_newton.physics.KaminoSolverCfg` with
  :class:`~isaaclab_newton.physics.KaminoPADMMSolverCfg` and
  :class:`~isaaclab_newton.physics.KaminoDVISolverCfg`. Select P-ADMM or DVI by
  constructing the matching config, and migrate solver settings to
  ``solver_cfg.dynamics_solver_cfg.<setting>``.
* Changed the default Kamino P-ADMM configuration to use Moreau integration,
  automatic sparse-Jacobian selection, ``constraints.alpha=0.1``,
  ``max_iterations=100``, tolerances of ``1e-4``, ``rho_0=0.05``,
  ``contact_warmstart_method="geom_pair_net_force"``, and
  ``use_graph_conditionals=False``. Set the corresponding nested configuration
  fields explicitly to retain the previous behavior.


4.0.0 (2026-08-11)
~~~~~~~~~~~~~~~~~~

Removed
^^^^^^^

* Removed Newton overrides of the unused physics and renderer capability methods, along with the
  empty ``isaaclab_newton.video_recording`` package.


3.2.1 (2026-08-10)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the default of
  :attr:`~isaaclab_newton.renderers.NewtonWarpRendererCfg.enable_backface_culling`
  from ``True`` to ``False`` so double-sided surfaces remain visible by default.
  Set ``enable_backface_culling=True`` to restore the previous culling behavior.

Fixed
^^^^^

* Fixed intermittent segmentation faults after a CUDA graph capture by restoring the full
  collection that runs when the capture window ends. Scoping it to generation 0 left cycles
  that were promoted before the window but became unreachable during it -- a previous
  ``wp.Graph``/``State`` released on a hard reset, for instance -- to the periodic collector,
  which freed their Warp arrays long after the capture stream was destroyed.


3.2.0 (2026-08-09)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_newton.physics.NewtonCollisionPipelineCfg.enable_rigid_soft_full_surface_contact`
  to generate edge and triangle-interior soft contacts against full-surface-capable rigid colliders.
  Analytic shapes work directly; mesh and convex colliders require a volume SDF.
* Added :attr:`~isaaclab_newton.physics.NewtonCfg.deterministic_mode` to apply
  one determinism setting to supported Newton solvers and collision handling.
* Added :attr:`~isaaclab_newton.physics.MJWarpSolverCfg.disable_sensors` so
  deterministic MJWarp simulations can skip unsupported internal sensor kernels.

Fixed
^^^^^

* Fixed articulation target bindings for the Newton 1.5 control API.
* Fixed the ``isaaclab_ppisp`` import error raised by
  :class:`~isaaclab_newton.renderers.NewtonWarpRenderer` when ``CameraCfg.isp_cfg`` is
  set. It pointed at ``pip install isaaclab[all]``, but the ``all`` extra never carried
  ``isaaclab_ppisp`` -- the extension ships with the base ``isaaclab`` wheel.
* Fixed shadow deformable visualization for clone-planned PhysX environments.


3.1.0 (2026-08-08)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added support for applying Newton visualizer dragging forces during
  rigid-body solver substeps.

Changed
^^^^^^^

* **Breaking:** Removed ``isaaclab_newton.video_recording.recording_hooks`` (dead stub, never
  wired into the dispatch path). No migration needed.

* Added :meth:`~isaaclab_newton.physics.NewtonManager.video_capture_backend` classmethod
  (returns ``"newton_gl"``), used by
  :class:`~isaaclab.envs.utils.VideoRecorder` to select the Newton GL capture backend.
* Changed the model finalization, solver initialization, and CUDA graph capture timers to name the
  step they run, so :class:`~isaaclab.app.LoadingScreen` can show it while it happens rather than
  after it finishes.

Fixed
^^^^^

* Fixed articulation target bindings to use Newton's canonical joint target attributes.
* Fixed Newton external wrenches so body-frame forces and torques are rotated
  into the world frame before simulation.


3.0.0 (2026-08-07)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* **Breaking:** Removed ``NewtonCfg.simplify_meshes``. Newton replication no longer
  approximates mesh colliders, so a USD-authored collision approximation survives
  cloning. Author the approximation on the asset instead, via
  :attr:`~isaaclab.sim.schemas.CollisionBaseCfg.mesh_collision_property` on the
  spawner config.


2.6.0 (2026-08-05)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :func:`~isaaclab_newton.cloner.newton_builder_world_hook` for scoped
  extensions to replicated Newton worlds.

Changed
^^^^^^^

* **Breaking:** Removed ``isaaclab_newton.video_recording.recording_hooks`` (dead stub, never
  wired into the dispatch path). No migration needed.

* Added :meth:`~isaaclab_newton.physics.NewtonManager.video_capture_backend` classmethod
  (returns ``"newton_gl"``), used by
  :class:`~isaaclab.envs.utils.VideoRecorder` to select the Newton GL capture backend.

Fixed
^^^^^

* Fixed Newton gravity views and reset masks to handle the global-world entry separately from local environments.


2.5.0 (2026-08-04)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the Newton implementation of :class:`~isaaclab.assets.CableObject` with indexed and masked
  state writes and Kit/RTX curve synchronization for standalone VBD and named VBD proxy entries.

Changed
^^^^^^^

* Changed Newton Kit viewport transform sync to call
  ``IFabricHierarchy.update_world_xforms_gpu_with_options`` with
  ``FabricHierarchyGpuUpdateOptions.RIGID_BODY | FORCE_UPDATE`` instead of the
  private ctypes ``omni::cubric::IAdapter`` shim. Older Kit builds without the
  new API continue to fall back to ``IFabricHierarchy.update_world_xforms``.

Removed
^^^^^^^

* Removed :mod:`isaaclab_newton.physics._cubric` ctypes bindings for
  ``omni::cubric::IAdapter``. Use
  ``IFabricHierarchy.update_world_xforms_gpu_with_options`` instead.

Fixed
^^^^^

* Fixed :class:`~isaaclab_newton.physics.NewtonManager` sizing its contact buffer from the
  collision pipeline alone when ``use_mujoco_contacts=False``, which raised
  ``MuJoCo naconmax (25600) exceeds contacts.rigid_contact_max (3840)`` at reset whenever the
  MuJoCo Warp solver's ``nconmax`` demanded more contacts than the pipeline estimate. The
  buffer now grows to the solver's maximum contact count, matching the
  ``use_mujoco_contacts=True`` path.


2.4.3 (2026-08-03)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_newton.physics.NewtonCfg.load_visual_shapes` to control whether Newton
  replication imports visual-only USD geometry. It defaults to ``None``, which imports the geometry
  only when a viewer, an offscreen ``rgb_array`` capture, or a camera sensor is active, so headless
  training no longer pays the USD parse time and memory for shapes nothing draws. Set it to ``True``
  to always import them, which is required when a ray-cast sensor must hit geometry that carries no
  collider.

Changed
^^^^^^^

* Changed Newton cloning to compose per-world transforms in bulk with NumPy and to pre-normalize
  destination prim paths, reducing per-world Python work during scene replication.
* Changed the garbage-collector pause used around CUDA graph capture in
  :class:`~isaaclab_newton.physics.NewtonManager` to collect only generation 0 afterwards,
  avoiding a full-heap walk once the replicated model exists.


2.4.2 (2026-08-02)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added automatic Newton actuator target-mode inference from existing actuator
  gains and passive viscous joint damping support.

Fixed
^^^^^

* Fixed Newton runtime mass and inertia updates leaving inverse inertial
  properties stale.


2.4.1 (2026-08-01)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a shadow Newton visualization path for PhysX/OVPhysX deformables that syncs
  SceneData nodal positions into ``particle_q``, using dual sim/vis particle layouts
  and barycentric remapping when volume visual meshes differ from tet simulation
  topology.
* Added the ``as_proxy`` return-mode option to Newton asset finder methods.
  ``as_proxy=False`` is the default and returns the legacy selector
  representation, while ``as_proxy=True`` opts into cached
  :class:`~isaaclab.utils.warp.ProxyArray` selectors. Pass their explicit
  ``.warp`` or ``.torch`` views to downstream APIs.

Changed
^^^^^^^

* Changed :meth:`~isaaclab_newton.physics.NewtonManager.update_visualization_state`
  to always copy SceneData transforms and points into the bound shadow
  ``body_q`` / ``particle_q`` buffers instead of aliasing backend arrays, so
  ``get_state()`` consumers keep stable buffer identities across syncs.
* Cached stable articulation and rigid asset read launches outside CUDA graph
  capture on Newton. No user migration is required.

Fixed
^^^^^

* Fixed Newton indexed articulation writes to accept signed 32-bit and signed
  64-bit selectors without allocating a Torch conversion tensor.
* Fixed stale pose-, velocity-, and center-of-mass-derived rigid asset data
  immediately after simulation state and property writes.


2.4.0 (2026-07-31)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added update micro-benchmarks for contact, frame transformer, IMU, PVA,
  joint wrench, and ray caster sensors.
* Added matched plane and deterministic rough-terrain phases to the ray caster
  sensor micro-benchmark.
* Added support for :attr:`~isaaclab.sensors.ContactSensorCfg.track_contact_points` to the Newton
  contact sensor. When filter objects are configured, :attr:`~isaaclab_newton.sensors.contact_sensor.ContactSensorData.contact_pos_w`
  reports the average contact position per filter object, weighted by contact-force magnitude.
* Added a warning when a camera cfg carries an OpenCV lens-distortion model
  (``spawn.distortion``) under the Newton renderer, which does not yet apply the model; the camera
  renders undistorted. The distortion cfg is renderer-agnostic and remains a documented extension
  point for a future Newton implementation.

Changed
^^^^^^^

* Changed the newton asset micro-benchmarks from separate method and data scripts
  to one combined script per asset concept. Run the retained
  benchmark_<asset>.py script to produce both historical result artifacts.

Fixed
^^^^^

* Fixed collision shapes being rendered on top of their visual geometry after the Newton bump, by
  requesting Newton's ``hide_collision_shapes`` import behavior in the cloner so colliders are only
  shown for bodies and static parents that have no separate visual shape.
* Fixed articulation-data micro-benchmarks to initialize Newton dynamics buffers and exclude unsupported properties.


2.3.2 (2026-07-30)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Cached stable articulation read launches outside CUDA graph capture on Newton.
  No user migration is required.

Fixed
^^^^^

* Fixed stale ``_scene_data_mapping`` in :meth:`~isaaclab_newton.physics.NewtonManager.update_visualization_state`
  being reused after the visualization model was rebuilt for a stage with a different body count
  (e.g. switching from a 4-env tiled capture to a 1-env viewport capture within the same process).
  The mapping is now invalidated when its length does not match the current model's body count,
  preventing wrong body transforms from being written into the shadow ``state_0``.

* Fixed :meth:`~isaaclab_newton.physics.NewtonManager.sync_transforms_to_usd` caching a partial
  ``SelectPrims`` result when only some body prims had the ``newton:index`` Fabric attribute
  propagated to the GPU at first call (async propagation), causing subsequent writes to miss
  prims whose attribute arrived later and leaving those bodies invisible.  The per-call
  ``SelectPrims`` now runs unconditionally every frame; a new ``_newton_fabric_ready`` flag is
  set once the first successful write completes, and the dirty flag is kept True until then so
  retries succeed without requiring external intervention.


2.3.1 (2026-07-29)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed external visualizers for standalone scenes outside ``/World/envs``.

* Fixed Newton implicit MPM initialization with convex-mesh rigid colliders.

* Fixed Newton rigid object collections selecting unrelated sibling assets when
  their configured prim paths differed in one segment.

* Fixed Newton visualizers hiding procedural primitive geometry in scenes that
  also contained assets with separate visual meshes.

* Fixed visualizer initialization invoking the generic solver reset instead of
  the active Newton solver's reset behavior.

* Fixed full-articulation resets forwarding an unsupported slice to stateful
  Isaac Lab actuators.


2.3.0 (2026-07-28)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :attr:`~isaaclab_newton.physics.KaminoSolverCfg.material_friction_mix_mode` and
  :attr:`~isaaclab_newton.physics.KaminoSolverCfg.material_restitution_mix_mode` to control
  how the friction and restitution coefficients of two contacting shapes are mixed into
  contact-pair values by the Kamino solver.
* Added support for :attr:`~isaaclab.sensors.camera.CameraCfg.background_color` in
  :class:`~isaaclab_newton.renderers.NewtonWarpRenderer`. When set, converts the normalized RGB
  color to an ARGB clear color passed to ``SensorTiledCamera.ClearData`` on each render call.


2.2.0 (2026-07-26)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added automatic conversion of height-field-tagged terrain collision meshes into Newton heightfield
  colliders when building the Newton model. A terrain mesh tagged by
  :class:`~isaaclab.terrains.TerrainImporter` is rasterized into a :class:`newton.Heightfield` through
  :meth:`newton.Heightfield.create_from_mesh` at the same horizontal resolution and skipped during USD
  import, so the MuJoCo solver compiles a heightfield instead of a multi-hundred-thousand-vertex mesh.
  This cuts solver-initialization time for terrain-based tasks (for ``Isaac-Velocity-Rough-AnymalD``
  the terrain's MuJoCo compile drops from ``~950 ms`` to ``~5 ms`` and solver initialization from
  ``~1.9 s`` to ``~0.85 s``).

Changed
^^^^^^^

* Improved Newton scene cloning to use the batched ``replicate`` fast path for
  homogeneous environments, including those that register sensor sites (frame
  transformers, ray casters, IMUs) and per-world env-root sites, instead of
  building each world in a per-environment loop. This lowers environment-creation
  time for single-source, all-identical scenes. Scenes with multiple clone
  sources or MPM/deformable objects are unchanged and continue to use the
  per-world path.

Fixed
^^^^^

* Fixed :class:`~isaaclab_newton.sensors.NewtonRaycastSensor` missing collision-only geometry. A scene
  containing a ray-cast sensor now rebuilds the Newton shape BVH from both visible and colliding
  shapes, so rays hit shapes that carry collision properties but no visual representation. Scenes
  without a ray-cast sensor keep Newton's visible-only BVH, leaving camera renders unchanged.
* Fixed environment resets raising ``ValueError: world_mask has shape ...`` under the implicit MPM
  solver. Newton's :class:`newton.solvers.SolverImplicitMPM` gained a ``reset`` that only accepts a
  per-world mask when it runs one FEM environment per world, so the MPM manager no longer forwards
  the reset and leaves particle history untouched, as it did before the solver gained ``reset``.


2.1.0 (2026-07-25)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.sim.schemas.MujocoCollisionCfg` for authoring
  per-collider MuJoCo contact parameters used by MJWarp.

Changed
^^^^^^^

* **Breaking:** Updated :class:`~isaaclab_newton.renderers.NewtonWarpRenderer` to use the renamed
  ``"instance_segmentation"`` data type key (previously ``"instance_segmentation_fast"``).


2.0.0 (2026-07-24)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added backend joint/body ordering introspection properties to
  :class:`~isaaclab_newton.assets.Articulation`.
* Added :meth:`~isaaclab_newton.physics.NewtonManager.register_post_step_callback`
  and :meth:`~isaaclab_newton.physics.NewtonManager.unregister_post_step_callback`
  for hooks that must run inside the stepped (and CUDA-graph-captured) region
  after the last solver substep. Articulations with a non-identity ordering use
  them to publish backend-order state to their public-order buffers every step
  and to release the hook when the articulation is destroyed.
* Added ``ke``, ``kd``, and ``mu`` fields to
  :class:`~isaaclab_newton.physics.NewtonShapeCfg`, forwarded onto Newton's
  ``ModelBuilder.default_shape_cfg`` at builder construction. These set the
  per-shape contact defaults for shapes that lack an explicit per-asset
  material; per-asset materials override them. Defaults mirror Newton's
  ``ShapeConfig`` values.
* Added :class:`~isaaclab_newton.sensors.NewtonRaycastSensor` that ray-casts against every collision
  shape in the Newton scene through the model's shape BVH using :func:`newton.intersect_ray`, with
  per-environment worlds, hit distances and surface normals, and debug visualization.
* Added ``semantic_segmentation`` camera data-type support to
  :class:`~isaaclab_newton.renderers.NewtonWarpRenderer`, and brought the existing
  ``instance_segmentation_fast`` output up to the full Isaac RTX contract (colorized palettes plus
  ``idToLabels`` / ``idToSemantics`` metadata on ``camera.data.info``). Both are reconstructed on
  the host from Newton's per-shape index buffer and the USD stage's :class:`UsdSemantics.LabelsAPI`
  labels, reaching parity with :class:`~isaaclab_physx.renderers.IsaacRtxRenderer`.
* Added :attr:`~isaaclab_newton.renderers.NewtonWarpRendererCfg.semantic_filter`,
  :attr:`~isaaclab_newton.renderers.NewtonWarpRendererCfg.colorize_semantic_segmentation`, and
  :attr:`~isaaclab_newton.renderers.NewtonWarpRendererCfg.semantic_segmentation_mapping` to
  :class:`~isaaclab_newton.renderers.NewtonWarpRendererCfg`, mirroring the Isaac RTX renderer.
* Added the Newton implementation of
  :attr:`~isaaclab.assets.BaseArticulationData.gravity_compensation_forces`, backed by
  Newton's inverse-dynamics API (``eval_inverse_dynamics_passive``). The accessor previously
  raised ``NotImplementedError`` on the Newton backend; gravity compensation in
  task-space controllers (operational-space control, Pink IK) now works on Newton.
* Added :data:`~isaaclab_newton.cloner.PHYSICS_CONTEXT`, the backend's default physics
  replication context referenced by asset cfgs. USD clones accompany Newton replication only
  under Kit — added automatically by :func:`~isaaclab.cloner.replicate` — so headless runs
  skip the USD authoring cost without assets branching on Kit availability.

Changed
^^^^^^^

* Updated the pinned Newton commit to
  ``81cdcfc2dd89f8b7285e32b5e3853092a97fa6f9`` with compatible MuJoCo and
  schema versions, and migrated the Newton Warp renderer to the current
  tiled-camera APIs. Reinstall Isaac Lab to use the updated stack.
* Changed :class:`~isaaclab_newton.renderers.NewtonWarpRenderer` to refit the shape BVH through the new
  Newton BVH API (:meth:`newton.Model.bvh_refit_shapes`) via the Newton manager, replacing the
  deprecated ``newton.geometry.build_bvh_shape`` / ``newton.geometry.refit_bvh_shape`` helpers.
* Changed the Newton implementation selected by :class:`~isaaclab.sensors.RayCaster` to use the live
  scene BVH. The previous configured Warp-mesh implementations remain available as
  :class:`~isaaclab_newton.sensors.LegacyRayCaster`,
  :class:`~isaaclab_newton.sensors.LegacyRayCasterCamera`,
  :class:`~isaaclab_newton.sensors.LegacyMultiMeshRayCaster`, and
  :class:`~isaaclab_newton.sensors.LegacyMultiMeshRayCasterCamera`.

Deprecated
^^^^^^^^^^

* Deprecated the Newton backend class names ``RayCasterCamera``, ``MultiMeshRayCaster``, and
  ``MultiMeshRayCasterCamera`` in favor of their ``Legacy``-prefixed names. Backend-dispatching classes
  under :mod:`isaaclab.sensors` continue to work without changes.

Removed
^^^^^^^

* Removed the ``write_joint_state_data_index``, ``write_joint_state_data_mask``,
  ``write_joint_vel_data_index``, and ``write_joint_vel_data_mask`` kernels from
  ``isaaclab_newton.assets.articulation.kernels``. Prefer the public-order asset
  write APIs (:meth:`~isaaclab.assets.Articulation.write_joint_position_to_sim_index`
  and its siblings), which apply the ordering conversion internally. Code that
  works directly with raw solver views can instead launch the public elementwise
  reorder kernels (the ``reorder_2d_user_to_backend`` /
  ``reorder_2d_backend_to_user`` and ``reorder_3d_user_to_backend`` /
  ``reorder_3d_backend_to_user`` family) from
  ``isaaclab.assets.articulation.ordering_kernels`` together with the asset's
  ordering maps.
* Removed ``config/extension.toml`` Kit extension manifest. Inter-package dependencies are now
  declared via PEP 508 ``file:`` references in ``[project.dependencies]`` of ``pyproject.toml``,
  ensuring standalone pip installs resolve local checkouts without a package index.
* Removed ``queue_newton_physics_replication``: direct the contexts through
  :attr:`~isaaclab.assets.AssetBaseCfg.cloning_contexts` and
  :func:`~isaaclab.cloner.queue_replication` instead.

Fixed
^^^^^

* Fixed unnecessary wrench-buffer resets when Newton articulations had no instantaneous wrenches.
* Fixed simulation (re)initialization aborting with a spurious ``Warp CUDA
  error 1: invalid argument`` on the first buffer copy when a garbage
  collection pass inside a CUDA graph capture freed a graph-scoped
  allocation while the capture was paused for a conditional body (Warp
  latches the failed free's error without clearing it). Garbage collection
  is now paused for the duration of graph capture, and
  :meth:`~isaaclab_newton.physics.NewtonManager.start_simulation` drains
  any stale device error before dispatching initialization callbacks.
* Fixed a CUDA ``700`` (illegal memory access) that could occur on the first
  simulation step after a hard reset (:meth:`NewtonManager.reset` with
  ``soft=False``). On a hard reset the Newton :class:`Model` is re-created,
  which reallocates its device arrays, but the collision pipeline still held
  references to the old model. Once the old model's device buffers were freed
  and reused (which happens under GPU memory pressure between resets), those
  dangling references caused an illegal memory access on the first ``step()``
  after the reset (typically surfacing in ``compute_shape_aabbs`` or
  ``narrow_phase_kernel_gjk_mpr``). The reset now clears the cached collision
  pipeline and contacts so a fresh pipeline is rebuilt against the re-finalized
  model, and invalidates any previously-captured CUDA graph. The graph is then
  re-captured by :meth:`initialize_solver` exactly as on first initialization.
  This restores correct behavior with CUDA graph capture enabled.
* Fixed the Newton cloner discarding USD-authored ``physics:approximation`` on
  collision meshes: cloned environments flattened every collision mesh to a single
  convex hull regardless of the authored mode (``convexDecomposition``,
  ``boundingSphere``, ``boundingCube``, ``meshSimplification``, or ``none``),
  without a warning. The cloner now honors authored approximations the same way
  non-cloned scene loading does, and applies the default convex-hull simplification
  only to meshes with no authored approximation. Also switched the core install to
  ``newton[sim,importers]`` so the mesh-processing dependencies (``coacd``,
  ``fast-simplification``, ...) ship by default and ``convexDecomposition``
  decomposes instead of silently falling back to a single convex hull.
* Fixed detached articulation links with Newton and Isaac RTX by falling back
  from unvalidated cubric adapter versions.
* Fixed Newton particles disappearing from Newton Warp camera output by keeping the particle
  bounding volume hierarchy synchronized with the current simulation state.
* Fixed headless execution of the Newton MPM standalone demos.

* Added consistent ``newton_mjwarp`` physics selection to standalone demos
  whose configurations already support Newton physics.


1.9.1 (2026-07-15)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab_newton.renderers.newton_warp_renderer.NewtonWarpRenderer.update_geometries`
  as a no-op hook implementation; Newton Warp reads deformable geometry directly
  from Newton simulation state during rendering.


1.9.0 (2026-07-14)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.sim.spawners.materials.NewtonMaterialCfg`, a single-namespace
  ``newton`` rigid-body physics-material fragment (torsional and rolling friction) backing
  ``NewtonMaterialAPI``. Composes with other rigid-body material fragments (e.g.
  :class:`~isaaclab.sim.spawners.materials.UsdPhysicsRigidBodyMaterialCfg`) in a fragment list.
* Added :attr:`~isaaclab_newton.sim.spawners.materials.NewtonMaterialCfg.contact_stiffness`,
  :attr:`~isaaclab_newton.sim.spawners.materials.NewtonMaterialCfg.contact_damping`,
  :attr:`~isaaclab_newton.sim.spawners.materials.NewtonMaterialCfg.contact_friction_gain`, and
  :attr:`~isaaclab_newton.sim.spawners.materials.NewtonMaterialCfg.contact_adhesion` (writing
  ``newton:contactStiffness``, ``newton:contactDamping``, ``newton:contactFrictionGain``, and
  ``newton:contactAdhesion``), matching the per-material contact attributes Newton's USD schema
  resolver reads in place of the deprecated per-shape ``ke``/``kd``/``kf``/``ka`` parameters.
* Added the contact attributes
  (:attr:`~isaaclab_newton.sim.schemas.NewtonMaterialPropertiesCfg.contact_stiffness`,
  :attr:`~isaaclab_newton.sim.schemas.NewtonMaterialPropertiesCfg.contact_damping`,
  :attr:`~isaaclab_newton.sim.schemas.NewtonMaterialPropertiesCfg.contact_friction_gain`, and
  :attr:`~isaaclab_newton.sim.schemas.NewtonMaterialPropertiesCfg.contact_adhesion`) to
  :class:`~isaaclab_newton.sim.schemas.NewtonMaterialPropertiesCfg`, matching
  :class:`~isaaclab_newton.sim.spawners.materials.NewtonMaterialCfg`.
* Added :attr:`~isaaclab_newton.renderers.NewtonWarpRendererCfg.depth_clipping_behavior` to
  :class:`~isaaclab_newton.renderers.NewtonWarpRenderer`, mirroring the RTX renderer. ``"max"``
  replaces the ``0.0`` background (missed rays / beyond the far plane) with the far clip distance;
  ``"none"`` and ``"zero"`` leave it at ``0.0``.
* Added ``distance_to_camera`` and ``distance_to_image_plane`` camera data-type support to
  :class:`~isaaclab_newton.renderers.NewtonWarpRenderer`. ``distance_to_camera`` is Newton's native
  ray-hit (euclidean) distance, while ``distance_to_image_plane`` is the planar (forward-axis) depth
  derived from it.

Changed
^^^^^^^

* **Breaking:** Changed :class:`~isaaclab_newton.physics.NewtonKaminoManager` to require exactly
  one articulation per environment. :meth:`~isaaclab_newton.physics.NewtonKaminoManager._build_solver`
  raises a ``RuntimeError`` at solver initialization when an environment contains multiple
  articulations. Multiple articulations per environment are not yet supported in IsaacLab's Kamino integration.

* Changed :class:`~isaaclab_newton.physics.NewtonManager` to route forward kinematics through a
  solver-specialized hook bound during solver initialization. Kamino overrides this hook to call
  :meth:`SolverKamino.reset` with :class:`SolverKamino.ResetConfig.from_joints` when
  :attr:`~isaaclab_newton.physics.KaminoSolverCfg.use_fk_solver` is enabled. Environment resets
  now share a single per-articulation mask for both :meth:`~isaaclab_newton.physics.NewtonManager.forward`
  and pre-step reconcile, replacing the separate per-world Kamino reset mask.

Fixed
^^^^^

* Fixed :attr:`~isaaclab_newton.assets.ArticulationData.body_com_vel_w` (and every derived
  body-velocity property, e.g. :attr:`body_lin_vel_w`) reading zeros for fixed-base
  articulations. The fixed-base fallback in the data buffers zeroed the body velocity
  binding together with the genuinely unavailable root velocity, silently disabling all
  body-velocity observations for fixed-base robots.
* Fixed environment resets writing updated state into the wrong double-buffered simulation
  state when ``use_cuda_graph`` was disabled. With an odd number of substeps the canonical input
  state buffer flipped each step while asset write paths kept targeting the original binding, so
  reset environments stayed inconsistent for solvers with separate input/output states (e.g.
  :class:`~isaaclab_newton.physics.NewtonKaminoManager`).

* Fixed Kamino forward kinematics on environment resets leaving incorrect body poses for
  closed-loop systems. Reset environments are now always updated through Kamino's loop-closure FK
  solver instead of Newton's articulated ``eval_fk``.
* Fixed Newton raw-state, rendering, and physics-step boundaries observing
  stale derived body state after authored joint or root updates.
* Fixed :class:`~isaaclab_newton.renderers.NewtonWarpRenderer` ignoring the camera's far clipping
  plane. The renderer now uses ``spawn.clipping_range[1]`` as the Newton sensor ``max_distance`` per
  camera instead of the fixed :attr:`~isaaclab_newton.renderers.NewtonWarpRendererCfg.max_distance`
  default, so rays are clipped at the configured far plane.
* Fixed the ``depth`` output of :class:`~isaaclab_newton.renderers.NewtonWarpRenderer` to be planar
  depth (``distance_to_image_plane``), matching the Isaac Lab camera contract and the RTX renderers.
  It previously returned the ray-hit (euclidean) distance, which is now available separately as
  ``distance_to_camera``.


1.8.0 (2026-07-12)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.sim.schemas.NewtonArticulationCfg`, the ``newton:*``
  single-namespace articulation-root fragment (``newton:selfCollisionEnabled`` via
  ``NewtonArticulationRootAPI``). It composes with
  :class:`~isaaclab_physx.sim.schemas.PhysxArticulationCfg` in an ``articulation_props`` fragment
  list applied via :func:`~isaaclab.sim.schemas.apply_articulation_root_properties`.


1.7.0 (2026-07-10)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Newton BVH construction settings to :class:`~isaaclab_newton.physics.NewtonCfg`
  and render traversal/tile settings to
  :class:`~isaaclab_newton.renderers.NewtonWarpRendererCfg`.

Fixed
^^^^^

* Fixed the initial actuator gain snapshot used by
  :func:`~isaaclab.envs.mdp.events.randomize_actuator_gains` corrupting (or
  crashing) for multi-environment floating-base articulations with Newton
  actuators. The per-environment stride of the actuator DOF indices was
  decoded with the articulation-local joint count instead of the whole
  model's per-environment DOF count, so on a floating base the free-root DOFs
  shifted every environment past the first to the wrong (or out-of-bounds)
  snapshot rows, corrupting the ``stiffness`` / ``damping`` randomization
  baseline.
* Fixed quadratic (``O(num_envs^2)``) startup scaling in
  :class:`~isaaclab_newton.sim.views.NewtonSiteFrameView` when a frame resolves to a
  per-environment body path (e.g. a body-mounted camera). Replicated body patterns are now
  resolved against Newton body labels through an exact lookup instead of a full regex scan per
  environment, reducing simulation-start time for camera-heavy scenes at high environment counts
  (8192 environments dropped from ~29 min to seconds).


1.6.2 (2026-07-09)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Added :meth:`~isaaclab_newton.physics.NewtonManager._reset_solver_internals`
  hook that clears per-world solver-internal scratch buffers before the
  accumulated reset masks are consumed by
  :meth:`~isaaclab_newton.physics.NewtonManager.step` or
  :meth:`~isaaclab_newton.physics.NewtonManager.forward`. The default
  implementation forwards to :meth:`SolverBase.reset` with ``flags=0``,
  preserving the authored joint state — a no-op for solvers that do not
  implement ``reset()``, and automatic coverage for any solver that does.
  :class:`~isaaclab_newton.physics.NewtonMJWarpManager` specializes it to
  gate the non-mask-aware CPU-MuJoCo path;
  :class:`~isaaclab_newton.physics.NewtonKaminoManager` opts out because its
  forward-kinematics delegate already routes through
  :meth:`SolverKamino.reset`.

Fixed
^^^^^

* Fixed NaN values in MJWarp solver-internal buffers (``qacc_warmstart``,
  ``qfrc_applied``, ``xfrc_applied``, ``ctrl``, ``act``) persisting across
  env reset and re-diverging on the next solve.
  :class:`~isaaclab_newton.physics.NewtonMJWarpManager` now calls
  :meth:`SolverMuJoCo.reset` with the accumulated per-world reset mask
  whenever the reset masks are consumed (at the top of
  :meth:`~isaaclab_newton.physics.NewtonManager.step` and in
  :meth:`~isaaclab_newton.physics.NewtonManager.forward`), so a world that
  produces a NaN can recover after :meth:`~isaaclab.envs.ManagerBasedEnv.reset`.
  See https://github.com/newton-physics/newton/issues/1266 for the upstream
  discussion.


1.6.1 (2026-07-08)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :meth:`~isaaclab_newton.sim.views.NewtonSiteFrameView.get_local_scales`
  and :meth:`~isaaclab_newton.sim.views.NewtonSiteFrameView.get_world_scales`
  for reading transform (xform) scales.  Scale writes go through the writer
  scope (see the ``xform-space-writer`` fragment).  These transform-scale
  APIs are intentionally separate from Newton collision shape geometry
  sizes.
* Added the ``newton-usd-schemas`` dependency, required by Newton's USD parsing
  since the new pin.

Changed
^^^^^^^

* :class:`~isaaclab_newton.sim.views.NewtonSiteFrameView` now ships
  pass-through ``FrameViewWorldSpaceWriter`` / ``FrameViewLocalSpaceWriter``
  implementations so writes follow the new
  :meth:`~isaaclab.sim.views.BaseFrameView.xform_world_space_writer` /
  :meth:`~isaaclab.sim.views.BaseFrameView.xform_local_space_writer` context API.
  ``set_world_poses`` / ``set_local_poses`` shims still work (one-time
  ``DeprecationWarning`` per class).  The legacy ``set_scales`` /
  ``get_scales`` paths continue to operate on Newton collision-shape
  geometry sizes -- they are not routed through the writer because the
  writer's ``set_scales`` writes the transform-scale state.
* Changed the ``newton[sim]`` dependency pin to Newton commit
  ``c7ae7c7648cd0717df39e5c94b95d5a02c997320``, which includes the experimental
  coupled solver framework.

Deprecated
^^^^^^^^^^

* Deprecated :meth:`~isaaclab_newton.sim.views.NewtonSiteFrameView.get_scales`
  and :meth:`~isaaclab_newton.sim.views.NewtonSiteFrameView.set_scales` in favor
  of the explicit transform-scale getters ``get_world_scales`` /
  ``get_local_scales`` (and the writer scope's ``set_scales``).  The
  deprecated methods still work but emit a ``DeprecationWarning`` and
  preserve Newton's legacy collision shape geometry-scale behavior.

Fixed
^^^^^

* Fixed the cloner label renaming after Newton's removal of
  ``ModelBuilder.equality_constraint_label`` by dropping the equality
  constraint fallback; equality constraint labels are renamed through the
  generic custom attribute handling.
* Fixed Newton physics failing to initialize on non-default CUDA devices
  (``cuda:1`` and higher).


1.6.0 (2026-07-04)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.sim.spawners.materials.NewtonMaterialCfg`, a single-namespace
  ``newton`` rigid-body physics-material fragment (torsional and rolling friction) backing
  ``NewtonMaterialAPI``. Composes with other rigid-body material fragments (e.g.
  :class:`~isaaclab.sim.spawners.materials.UsdPhysicsRigidBodyMaterialCfg`) in a fragment list.
* Added :attr:`~isaaclab_newton.sim.spawners.materials.NewtonMaterialCfg.contact_stiffness`,
  :attr:`~isaaclab_newton.sim.spawners.materials.NewtonMaterialCfg.contact_damping`,
  :attr:`~isaaclab_newton.sim.spawners.materials.NewtonMaterialCfg.contact_friction_gain`, and
  :attr:`~isaaclab_newton.sim.spawners.materials.NewtonMaterialCfg.contact_adhesion` (writing
  ``newton:contactStiffness``, ``newton:contactDamping``, ``newton:contactFrictionGain``, and
  ``newton:contactAdhesion``), matching the per-material contact attributes Newton's USD schema
  resolver reads in place of the deprecated per-shape ``ke``/``kd``/``kf``/``ka`` parameters.
* Added the contact attributes
  (:attr:`~isaaclab_newton.sim.schemas.NewtonMaterialPropertiesCfg.contact_stiffness`,
  :attr:`~isaaclab_newton.sim.schemas.NewtonMaterialPropertiesCfg.contact_damping`,
  :attr:`~isaaclab_newton.sim.schemas.NewtonMaterialPropertiesCfg.contact_friction_gain`, and
  :attr:`~isaaclab_newton.sim.schemas.NewtonMaterialPropertiesCfg.contact_adhesion`) to
  :class:`~isaaclab_newton.sim.schemas.NewtonMaterialPropertiesCfg`, matching
  :class:`~isaaclab_newton.sim.spawners.materials.NewtonMaterialCfg`.

Changed
^^^^^^^

* **Breaking:** Changed :class:`~isaaclab_newton.physics.NewtonKaminoManager` to require exactly
  one articulation per environment. :meth:`~isaaclab_newton.physics.NewtonKaminoManager._build_solver`
  raises a ``RuntimeError`` at solver initialization when an environment contains multiple
  articulations. Multiple articulations per environment are not yet supported in IsaacLab's Kamino integration.

* Changed :class:`~isaaclab_newton.physics.NewtonManager` to route forward kinematics through a
  solver-specialized hook bound during solver initialization. Kamino overrides this hook to call
  :meth:`SolverKamino.reset` with :class:`SolverKamino.ResetConfig.from_joints` when
  :attr:`~isaaclab_newton.physics.KaminoSolverCfg.use_fk_solver` is enabled. Environment resets
  now share a single per-articulation mask for both :meth:`~isaaclab_newton.physics.NewtonManager.forward`
  and pre-step reconcile, replacing the separate per-world Kamino reset mask.

Fixed
^^^^^

* Fixed environment resets writing updated state into the wrong double-buffered simulation
  state when ``use_cuda_graph`` was disabled. With an odd number of substeps the canonical input
  state buffer flipped each step while asset write paths kept targeting the original binding, so
  reset environments stayed inconsistent for solvers with separate input/output states (e.g.
  :class:`~isaaclab_newton.physics.NewtonKaminoManager`).

* Fixed Kamino forward kinematics on environment resets leaving incorrect body poses for
  closed-loop systems. Reset environments are now always updated through Kamino's loop-closure FK
  solver instead of Newton's articulated ``eval_fk``.


1.5.1 (2026-07-01)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed the ``newton[sim]`` dependency pin to Newton commit
  ``2064e3b79807dcc1679d1eb86ef7efd9ef0f28ee``. Projects that install Newton
  separately should use this commit with ``warp-lang==1.15.0.dev20260626``.

Fixed
^^^^^

* Fixed :class:`~isaaclab_newton.physics.NewtonKaminoManager` reset
  compatibility with Newton's ``SolverKamino.ResetConfig`` API.


1.5.0 (2026-06-28)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added the Newton mesh-collision cooking fragments:
  :class:`~isaaclab_newton.sim.schemas.NewtonMeshCollisionCfg` (``newton:maxHullVertices`` via
  ``NewtonMeshCollisionAPI``) and :class:`~isaaclab_newton.sim.schemas.NewtonSDFCollisionCfg`
  (Newton SDF generation and hydroelastic-contact attributes via ``NewtonSDFCollisionAPI``). Each is
  a single-namespace :class:`~isaaclab.sim.schemas.MeshCollisionFragment` dispatched via
  :func:`~isaaclab.sim.schemas.apply_mesh_collision_properties`.
* Added the :class:`~isaaclab_newton.sim.schemas.MujocoJointCfg` joint-drive fragment
  (``mjc:*`` / ``MjcJointAPI``), carrying joint-level ``actuatorgravcomp``. Applied alongside
  :class:`~isaaclab.sim.schemas.UsdPhysicsDriveCfg` via
  :func:`~isaaclab.sim.schemas.apply_joint_drive_properties`. The from-files spawn site continues
  to auto-enable body-level gravcomp for the fragment path.


1.4.0 (2026-06-27)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.sim.schemas.MujocoFixedTendonCfg` and its applier
  :func:`~isaaclab_newton.sim.schemas.apply_mujoco_fixed_tendon` for tuning ``mjc:*``
  fixed-tendon attributes on ``MjcTendon`` prims,
  splitting the Mujoco tune path out of the PhysX fixed-tendon applier.


1.3.0 (2026-06-26)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.sim.schemas.NewtonCollisionCfg`, the ``newton:*``
  single-namespace collision fragment (``newton:contactMargin``, ``newton:contactGap`` via
  ``NewtonCollisionAPI``). It composes with
  :class:`~isaaclab.sim.schemas.UsdPhysicsCollisionCfg` and
  :class:`~isaaclab_physx.sim.schemas.PhysxCollisionCfg` in a ``collision_props`` fragment list.


1.2.0 (2026-06-25)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.sim.schemas.MujocoRigidBodyCfg`, the ``mjc:*`` single-namespace
  rigid-body fragment (``mjc:gravcomp``) for Newton's MuJoCo solver. It composes with
  :class:`~isaaclab.sim.schemas.UsdPhysicsRigidBodyCfg` and
  :class:`~isaaclab_physx.sim.schemas.PhysxRigidBodyCfg` in a ``rigid_props`` fragment list.


1.1.0 (2026-06-24)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Overrode :meth:`provides_implicit_damping` on :class:`NewtonManager` to return ``False`` (its
  symplectic integrator has no implicit damping) and :meth:`provides_temporal_camera_data` on
  :class:`NewtonWarpRenderer` to return ``False`` (the rasterizer accumulates no temporal data),
  so camera tasks can auto-enable frame stacking for the Newton combos that need it.

Fixed
^^^^^

* Fixed the ``newton[sim]`` dependency pin to use Newton commit
  ``79e95bf5571d70a0a46c8eaedc80644531d27368``, including the
  RenderContext triangle-mesh construction fix from `newton-physics/newton#3199
  <https://github.com/newton-physics/newton/pull/3199>`_.


1.0.4 (2026-06-23)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed missing USD prim population in :class:`~isaaclab_newton.assets.Articulation`,
  :class:`~isaaclab_newton.assets.RigidObject`, and
  :class:`~isaaclab_newton.assets.RigidObjectCollection` when using the Isaac Sim RTX
  renderer by calling :func:`~isaaclab.cloner.queue_usd_replication` (guarded by
  :func:`~isaaclab.utils.version.has_kit` so it is skipped in kitless mode) before
  ``queue_newton_physics_replication``.


1.0.3 (2026-06-17)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a ``skip_forward`` argument to the root, body, and joint state writers (e.g.
  ``write_root_link_pose_to_sim_index``) to defer cached-buffer invalidation when several
  writes are batched before a single forward pass.

Changed
^^^^^^^

* Moved Newton shape color propagation from post-finalize (on the model) to pre-clone (on the
  builder) in :class:`~isaaclab_newton.physics.NewtonManager` and the cloner utilities. Colors are
  now set via :func:`~isaaclab.sim.utils.newton_model_utils.replace_newton_builder_shape_colors`
  before ``ModelBuilder`` replication, so all cloned environments automatically inherit the correct
  USD material colors without an extra GPU scatter pass after finalization.

Fixed
^^^^^

* Fixed stale cached asset pose and velocity state after simulation state writes.


1.0.2 (2026-06-16)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Newton camera renderer support for PPISP controller parameters.

Changed
^^^^^^^

* Reused shared path-expression helpers when deriving Newton schema-root view expressions and deletion invalidation matches.

Fixed
^^^^^

* Fixed Newton renderer shadow-model initialization to read clone plans from the active :class:`~isaaclab.sim.SimulationContext`.


1.0.1 (2026-06-14)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Added an explicit ``pyglet>=2.1.6,<3`` dependency for Newton GL video
  recording support.


1.0.0 (2026-06-13)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.ik.NewtonIKSolver` and
  :class:`~isaaclab_newton.envs.mdp.actions.NewtonInverseKinematicsAction`
  for Newton-backed inverse kinematics, including named pose objectives and
  custom Newton objective passthrough.
* Added persistent IK seeds and helpers to initialize pose-objective targets
  from live Newton body transforms.

Fixed
^^^^^

* Fixed the ``newton[sim]`` dependency pin to use Newton commit
  ``811968bfb7cc7ff4e37b9260a2ba56930a3e605e``.


0.16.0 (2026-06-12)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.physics.MPMSolverCfg` and
  :class:`~isaaclab_newton.physics.NewtonMPMManager` for Newton implicit MPM
  simulations.
* Added :class:`~isaaclab_newton.assets.MPMObject` (with
  :class:`~isaaclab_newton.assets.MPMObjectCfg` and
  :class:`~isaaclab_newton.assets.MPMObjectData`) exposing Newton MPM particles
  through the deformable-object interface, together with the declarative
  particle spawner configs :class:`~isaaclab_newton.sim.MPMGridCfg`,
  :class:`~isaaclab_newton.sim.MPMPointsCfg`, and
  :class:`~isaaclab_newton.sim.MPMParticleMaterialCfg`.
* Added the :class:`~isaaclab_newton.physics.NewtonManager` subclass hooks
  ``_register_builder_attributes`` (register a solver's Newton custom builder
  attributes), ``_prepare_builder_for_finalize`` (normalize imported builder
  data before finalization), and ``_supports_cuda_graph_capture`` (opt a solver
  out of CUDA graph capture).
* Added :attr:`~isaaclab_newton.physics.MPMSolverCfg.project_outside_colliders`
  (default ``False``): when set,
  :class:`~isaaclab_newton.physics.NewtonMPMManager` runs
  ``SolverImplicitMPM.project_outside`` after each substep to push particles out
  of collider interiors.
* Added :attr:`~isaaclab_newton.physics.NewtonCfg.simplify_meshes` to control
  whether Newton replication approximates mesh colliders with convex hulls.
  Disable it for thin or hollow MPM colliders that need exact triangle meshes.
* Added ``visual_update_frequency`` to MPM particle spawner configs so Kit USD
  point-cloud visualization can be throttled independently from physics.

Changed
^^^^^^^

* :meth:`~isaaclab_newton.physics.NewtonManager.sync_particles_to_usd` now also
  writes registered ``UsdGeom.Points`` prims (used for MPM particle clouds) in
  addition to the existing Fabric mesh-points sync for deformable visuals.
* :meth:`~isaaclab_newton.physics.NewtonManager.create_builder` and the model
  build path now invoke the active manager's solver-specific builder hooks so
  MPM custom attributes (``mpm:young_modulus``, ...) are registered on the
  builder before particles are added or the model is finalized.
* CUDA graph capture is skipped when the active solver reports it is
  unsupported, so sparse/dense-grid MPM falls back to eager execution.

Fixed
^^^^^

* Fixed Newton visualizers on PhysX simulations when a Newton body label points
  at a USD joint prim by resolving the label through the joint's rigid-body target.
* Fixed Newton visualization model construction for heterogeneous ClonePlans so PhysX-backed Newton renderers use each destination asset's selected source and transform.


0.15.6 (2026-06-11)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Newton replication to apply per-source world transforms when adding
  prototypes to cloned worlds, instead of always offsetting from ``env_0``.
* Fixed ``IndexError`` in Newton heterogeneous replication when resolving
  source-world indices for inactive clone-plan rows with no assigned
  environment.


0.15.5 (2026-06-10)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Newton rigid-object deprecated root state writers to call keyword-only
  pose and velocity helpers correctly.
* Fixed Newton RTX/Fabric body binding to derive per-body Fabric bindings from
  clone-plan source rows while labels are rewritten, avoiding invalid Fabric
  attribute writes without cloning USD specs for each environment.


0.15.4 (2026-06-09)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Newton package resolution so ``isaaclab_ppisp`` is only required when camera ``isp_cfg`` is set.
* Fixed incorrect camera pose in :class:`~isaaclab_newton.sim.views.NewtonSiteFrameView`.


0.15.3 (2026-06-08)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed stale Newton sensor site registrations leaking across simulation context teardown.


0.15.2 (2026-06-06)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added a ``NewtonManager.get_contacts()`` accessor so visualizers can render
  Newton contact buffers without reaching into manager internals.


0.15.1 (2026-06-05)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Bumped the ``newton[sim]`` pin from ``v1.2.0`` to ``v1.2.1rc2``.

Deprecated
^^^^^^^^^^

* Deprecated the MuJoCo Warp parallel line search config option. Setting it
  emits a warning and is ignored; use
  :attr:`~isaaclab_newton.physics.MJWarpSolverCfg.ls_iterations` to tune the
  iterative line search path.


0.15.0 (2026-06-04)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``NewtonSDFCollisionPropertiesCfg`` for authoring Newton SDF and hydroelastic collision USD attributes.


0.14.1 (2026-06-03)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added torch tensor input support to
  :meth:`~isaaclab_newton.assets.RigidObjectCollection.reshape_data_to_view_3d`.

Changed
^^^^^^^

* **Breaking:** :meth:`~isaaclab_newton.sim.views.NewtonSiteFrameView.get_scales`
  now returns a :class:`~isaaclab.utils.warp.ProxyArray`, matching the updated
  :class:`~isaaclab.sim.views.BaseFrameView` contract. Callers that fed the
  return value into Warp kernels or ``set_scales`` need to extract the
  underlying array via ``.warp``.


0.14.0 (2026-06-02)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

*  Updates articulation to support passive tendons properties
* Added :attr:`~isaaclab_newton.physics.NewtonCfg.collision_decimation` to
  re-invoke the Newton collision pipeline every ``N`` solver substeps within
  a physics tick. Defaults to ``0`` (legacy: one collide per tick). When set
  to ``0 < N < num_substeps``, the substep loop in
  :meth:`~isaaclab_newton.physics.NewtonManager._run_solver_substeps` calls
  the collision pipeline again at the matching substep boundaries so contact
  normals reflect the bodies' just-integrated poses. The last substep is
  intentionally skipped — its contact set would only feed the next tick.
  :meth:`~isaaclab_newton.physics.NewtonCfg.__post_init__` warns when
  ``collision_decimation >= num_substeps`` (the gate is silently bypassed).

Fixed
^^^^^

* Fixed :class:`~isaaclab_newton.sensors.ContactSensor`, :class:`~isaaclab_newton.sensors.Imu`,
  :class:`~isaaclab_newton.sensors.Pva`, and :class:`~isaaclab_newton.sensors.JointWrenchSensor`
  returning stale pre-reset data when :meth:`~isaaclab.scene.InteractiveScene.reset` was
  called inside an environment step without a subsequent physics step (e.g. inside
  :meth:`~isaaclab.envs.ManagerBasedRLEnv._reset_idx`). Each sensor's ``reset()`` now marks
  the reset envs as up to date after zeroing ``_data``, so an immediate read returns those
  zeros rather than re-fetching a physics buffer that has not been stepped since the reset.
* Fixed particle self-contact configuration in the Newton deformables demo to prevent inter-penetration.
* Fixed :attr:`~isaaclab_newton.assets.ArticulationData.GRAVITY_VEC_W` (and the
  matching attribute on :class:`~isaaclab_newton.assets.RigidObjectData` and
  :class:`~isaaclab_newton.assets.RigidObjectCollectionData`) to bind directly
  to Newton's per-world ``model.gravity`` array. Previously the constructor
  snapshotted env 0's gravity as a unit vector and broadcast it to every
  environment, so per-env gravity randomization (e.g.
  :class:`~isaaclab.envs.mdp.randomize_physics_scene_gravity`) was invisible to
  every consumer of ``GRAVITY_VEC_W`` and to the lazily-recomputed
  :attr:`~isaaclab_newton.assets.ArticulationData.projected_gravity_b`.
  ``GRAVITY_VEC_W`` now carries the actual world-frame gravity vector
  (m/s\\ :sup:`2`); ``projected_gravity_b`` continues to expose a unit vector
  in the body frame via a new dedicated kernel that normalizes internally.
* Fixed Newton frame-view and ray-caster sensor resolution to use clone-plan
  source paths and Newton model labels instead of cloned destination USD prims.
* Fixed Newton Warp camera preparation to avoid requiring PPISP when camera ISP
  is disabled.


0.13.0 (2026-05-21)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added an HDR output (:attr:`~isaaclab.renderers.RenderBufferKind.RGB_HDR`) to :class:`~isaaclab_newton.renderers.NewtonWarpRenderer`, sourced from its native scene-linear color buffer.
* Added internal :class:`~isaaclab.renderers.PpispPipeline` composition in :class:`~isaaclab_newton.renderers.NewtonWarpRenderer`: when :attr:`~isaaclab.sensors.camera.CameraCfg.isp_cfg` is set the renderer allocates its own HDR scratch tensor and dispatches the PPISP kernel into the camera's ``rgb`` / ``rgba`` output after each render.

Fixed
^^^^^

* Fixed Newton visualizer camera image views and state updates for PhysX-backed simulations.
* Fixed :meth:`~isaaclab_newton.physics.NewtonManager._backend_is_newton`
  returning ``False`` when ``PhysicsManager._sim`` was unset but a
  :class:`~isaaclab.sim.SimulationContext` instance existed. The scene-data
  provider lookup now consistently falls back to
  :meth:`~isaaclab.sim.SimulationContext.instance`, via a new
  :meth:`~isaaclab_newton.physics.NewtonManager.get_scene_data_provider`
  helper shared with :meth:`~isaaclab_newton.physics.NewtonManager.update_visualization_state`.


0.12.0 (2026-05-20)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Newton-specific deformable property and material cfgs.
* Added Newton deformable asset exports under
  :mod:`isaaclab_newton.assets.deformable_object`.
* Added deformable registration hooks to Newton cloning so deformable assets can
  be added per replicated world while their USD proxy meshes are skipped by the
  Newton USD importer.
* Added Newton manager abstraction documentation for adding solver managers and
  custom coupled solvers.

Changed
^^^^^^^

* Moved Newton-native actuator USD authoring out of
  ``isaaclab_newton.actuators.authoring`` (now deleted) into
  :func:`~isaaclab.sim.schemas.define_actuator_properties`. The authoring step
  is now invoked via the schema-side ``_post_spawn`` hook on
  :class:`~isaaclab.assets.AssetBaseCfg`.
* Grouped :attr:`~isaaclab_newton.physics.NewtonManager._decimation` next to
  :attr:`~isaaclab_newton.physics.NewtonManager._num_substeps` for consistency
  with related solver-stepping configuration.
* Changed Newton solver configuration exports so
  :class:`~isaaclab_newton.physics.MJWarpSolverCfg`,
  :class:`~isaaclab_newton.physics.XPBDSolverCfg`,
  :class:`~isaaclab_newton.physics.FeatherstoneSolverCfg`, and
  :class:`~isaaclab_newton.physics.KaminoSolverCfg` are provided from
  :mod:`isaaclab_newton.physics.newton_manager_cfg`.
* Changed :class:`~isaaclab_newton.physics.NewtonCfg` to use
  :class:`~isaaclab_newton.physics.MJWarpSolverCfg` as its explicit default
  solver configuration.
* Changed :class:`~isaaclab_newton.physics.NewtonCfg` validation to reject
  :class:`~isaaclab_newton.physics.MJWarpSolverCfg` configurations that combine
  ``use_mujoco_contacts=True`` with ``collision_cfg``. Remove ``collision_cfg``
  or set ``use_mujoco_contacts=False``.
* Updated imports of :class:`~isaaclab.scene_data.SceneDataBackend` and
  :class:`~isaaclab.scene_data.SceneDataFormat` to their new location in
  :mod:`isaaclab.scene_data` (previously :mod:`isaaclab.physics`).

Fixed
^^^^^

* Fixed Newton visualization state updates for PhysX-backed simulations.
* Fixed Newton Fabric synchronization for deformable particle meshes and
  particle-only scenes.
* Fixed :meth:`~isaaclab_newton.physics.NewtonManager.update_visualization_state`
  retrieving the wrong simulation context. It now uses
  :meth:`~isaaclab.sim.SimulationContext.instance` instead of the stale
  ``PhysicsManager._sim`` reference.


0.11.0 (2026-05-17)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Newton backend for :class:`~isaaclab.sensors.ray_caster.RayCaster` /
  :class:`~isaaclab.sensors.ray_caster.RayCasterCamera` /
  :class:`~isaaclab.sensors.ray_caster.MultiMeshRayCaster` /
  :class:`~isaaclab.sensors.ray_caster.MultiMeshRayCasterCamera`. Site-based,
  matching :class:`~isaaclab_newton.sensors.pva.Pva` and
  :class:`~isaaclab_newton.sensors.frame_transformer.FrameTransformer`:
  registers body-attached sites via
  :meth:`~isaaclab_newton.physics.NewtonManager.cl_register_site` for both
  the sensor frame and any tracked target meshes, and reads per-step
  transforms off :class:`~newton.sensors.SensorFrameTransform` against a
  world-origin reference. Static parents/targets bypass the site
  machinery and serve cached per-env ``wp.transformf`` arrays.

Changed
^^^^^^^

* Changed Newton tracked target mesh updates to copy site poses directly into
  Warp mesh pose tables instead of staging through torch views.


0.10.0 (2026-05-16)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added runtime verification of the ``omni::cubric::IAdapter`` interface
  version in :mod:`~isaaclab_newton.physics._cubric` as defense-in-depth
  against future ABI shifts. The shim falls back to the CPU path on
  major-version mismatch or older-minor.

Changed
^^^^^^^

* Bumped the ``newton[sim]`` pin from ``v1.2.0rc2`` to ``v1.2.0``
  (stable). Upstream release notes: `newton-physics/newton v1.2.0
  <https://github.com/newton-physics/newton/releases/tag/v1.2.0>`_.
* Updated :class:`~isaaclab_newton.renderers.NewtonWarpRenderer` to accept
  :class:`~isaaclab.utils.warp.ProxyArray` in :meth:`set_outputs` and :meth:`update_camera`,
  matching the updated :class:`~isaaclab.renderers.BaseRenderer` interface. Output buffers are
  reinterpreted directly from the ProxyArray's underlying warp array, removing the previous
  :func:`warp.from_torch` conversion path.

Fixed
^^^^^

* Fixed per-environment string identifiers (e.g. ``mujoco:tendon_label``)
  keeping the source proto path after replication.
  :func:`~isaaclab_newton.cloner.newton_replicate._rename_builder_labels`
  now also walks string-typed custom-attribute columns whose frequency
  declares a ``references="world"`` companion, rewriting their per-row
  source-path prefix to the destination world root in the same pass that
  handles built-in label arrays. Adds ``constraint_mimic`` and
  ``equality_constraint`` to that built-in pass for completeness. The
  prefix match uses a path-separator boundary so a source path that is a
  string prefix of another (e.g. ``/Sources/protoA`` vs
  ``/Sources/protoAB``) does not cross-contaminate during the rename.


0.9.1 (2026-05-15)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed the acceleration-arrow debug visualizer in
  :class:`~isaaclab_newton.sensors.pva.Pva` drawing arrows in undefined directions for
  bodies with effectively zero acceleration. Such bodies are now skipped from the
  visualization.


0.9.0 (2026-05-14)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added Newton implementations of
  :attr:`~isaaclab.assets.BaseArticulationData.body_link_jacobian_w`,
  :attr:`~isaaclab.assets.BaseArticulationData.body_com_jacobian_w`, and
  :attr:`~isaaclab.assets.BaseArticulationData.mass_matrix` on
  :class:`~isaaclab_newton.assets.ArticulationData`. The properties wrap
  ``ArticulationView.eval_jacobian`` and ``ArticulationView.eval_mass_matrix``
  with view-sized output buffers cached via the standard timestamped-buffer
  pattern. Per-step behavior is allocation-free and safe under CUDA-graph
  capture: source / scratch / output buffers are pre-allocated in
  ``_create_buffers``, and
  :func:`~isaaclab_newton.assets.articulation.kernels.gather_jacobian_rows`
  and :func:`~isaaclab_newton.assets.articulation.kernels.gather_mass_matrix_rows`
  Warp kernels gather just this view's rows from the model-sized buffers
  Newton populates. The DoF axis preserves the leading 6 floating-base
  columns Newton fills for floating-base articulations (matching the
  cross-library industry convention and PhysX's layout).
* Added the
  :func:`~isaaclab_newton.assets.articulation.kernels.shift_jacobian_com_to_origin`
  Warp kernel applying the
  ``v_origin = v_com - omega x (R · body_com_pos_b)`` shift to the
  linear-velocity rows of the gathered, view-sized Jacobian, so the link-
  origin form matches the cross-backend
  :attr:`~isaaclab.assets.BaseArticulationData.body_link_jacobian_w`
  contract.
* Added :meth:`~isaaclab_newton.physics.NewtonManager.get_state` and
  :meth:`~isaaclab_newton.physics.NewtonManager.update_visualization_state` so
  Newton-based renderers, visualizers, and video recorders can fetch a Newton
  ``Model``/``State`` regardless of the active sim backend. When the sim
  backend is PhysX the manager builds a shadow Newton model directly from the
  USD stage (via
  :meth:`~isaaclab_newton.physics.NewtonManager.instantiate_builder_from_stage`)
  and refreshes ``state_0.body_q`` from rigid-body transforms supplied by the
  :class:`~isaaclab.scene_data.SceneDataProvider` each render
  frame.

Changed
^^^^^^^

* :attr:`~isaaclab_newton.assets.ArticulationData.gravity_compensation_forces`
  raises :class:`NotImplementedError` with a message pointing at the
  upstream gap. Newton's ``ArticulationView`` does not expose an
  inverse-dynamics primitive yet (upstream Newton issues
  `#2497 <https://github.com/newton-physics/newton/issues/2497>`_,
  `#2529 <https://github.com/newton-physics/newton/issues/2529>`_,
  `#2625 <https://github.com/newton-physics/newton/issues/2625>`_).
  OSC users on Newton must set ``gravity_compensation=False`` until
  upstream lands the primitive.
* **Breaking:** :class:`~isaaclab_newton.renderers.NewtonWarpRenderer`,
  :class:`~isaaclab_newton.video_recording.NewtonGlPerspectiveVideo`, and the
  Newton/Rerun/Viser visualizers now read Newton ``Model``/``State`` from
  :class:`~isaaclab_newton.physics.NewtonManager` instead of the removed
  ``BaseSceneDataProvider.get_newton_model()`` / ``get_newton_state()``.
* Switched the Newton install to ``newton[sim]`` so that ``mujoco`` and
  ``mujoco-warp`` are pulled in transitively via Newton's ``[sim]`` extra.
  The explicit ``mujoco==3.8.0`` and ``mujoco-warp==3.8.0.1`` pins were
  removed from :mod:`isaaclab_newton` — Newton is now the single source of
  truth for those versions.

Removed
^^^^^^^

* **Breaking:** Removed the ``isaaclab_newton.scene_data_providers`` package
  (``NewtonSceneDataProvider``). Replace direct uses with
  :meth:`~isaaclab_newton.physics.NewtonManager.get_model` /
  :meth:`~isaaclab_newton.physics.NewtonManager.get_state` and the
  Warp-native :class:`~isaaclab.scene_data.SceneDataProvider`.

Fixed
^^^^^

* Fixed :class:`~isaaclab_newton.sensors.ContactSensor` metadata extraction
  after the migration to Newton 1.1, where ``sensing_obj_type`` and
  ``counterpart_type`` became scalar strings and ``counterpart_indices``
  became per-row.
* Fixed per-environment string identifiers (e.g. ``mujoco:tendon_label``)
  keeping the source proto path after replication.
  :func:`~isaaclab_newton.cloner.newton_replicate._rename_builder_labels`
  now also walks string-typed custom-attribute columns whose frequency
  declares a ``references="world"`` companion, rewriting their per-row
  source-path prefix to the destination world root in the same pass that
  handles built-in label arrays. Adds ``constraint_mimic`` and
  ``equality_constraint`` to that built-in pass for completeness. The
  prefix match uses a path-separator boundary so a source path that is a
  string prefix of another (e.g. ``/Sources/protoA`` vs
  ``/Sources/protoAB``) does not cross-contaminate during the rename.


0.8.1 (2026-05-13)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed Newton integration to use the packaged Newton 1.2.0 release candidate
  and updated transform conversion calls for Warp 1.13 compatibility.

Fixed
^^^^^

* Fixed a spurious ``[Error][carb] Client passed into the framework is nullptr.``
  log emitted from :meth:`~isaaclab_newton.physics._cubric.CubricBindings.initialize`
  when the first ``tryAcquireInterfaceWithClient`` attempt returned null. The
  helper used to retry with ``clientName=None``, which Carbonite has rejected as
  invalid since 2018 — the retry only emitted a misleading error log. Removed
  the null-client retry; the existing ``acquireInterfaceWithClient`` fallback
  with the ``isaaclab.cubric`` client name still handles configurations where
  the plugin needs to be loaded on demand.


0.8.0 (2026-05-12)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.sim.schemas.NewtonRigidBodyPropertiesCfg` and
  :class:`~isaaclab_newton.sim.schemas.NewtonJointDrivePropertiesCfg` as Newton-targeted
  bases for solver-specific subclasses. Currently empty (no Newton-native ``newton:*``
  rigid-body or joint-drive attributes today); reserved as the family root for any
  future Newton-native fields.
* Added :class:`~isaaclab_newton.sim.schemas.MujocoRigidBodyPropertiesCfg` (subclasses
  :class:`NewtonRigidBodyPropertiesCfg`) with :attr:`gravcomp` for body-level gravity
  compensation (``mjc:gravcomp``).
* Added :class:`~isaaclab_newton.sim.schemas.MujocoJointDrivePropertiesCfg` (subclasses
  :class:`NewtonJointDrivePropertiesCfg`) with :attr:`actuatorgravcomp` for joint-level
  gravity compensation routing (``mjc:actuatorgravcomp`` via ``MjcJointAPI``).
* Added :class:`~isaaclab_newton.sim.schemas.NewtonCollisionPropertiesCfg` with
  :attr:`contact_margin` and :attr:`contact_gap` (``newton:*`` via ``NewtonCollisionAPI``).
* Added :class:`~isaaclab_newton.sim.schemas.NewtonMeshCollisionPropertiesCfg` with
  :attr:`max_hull_vertices` (``newton:maxHullVertices`` via ``NewtonMeshCollisionAPI``).
* Added :class:`~isaaclab_newton.sim.schemas.NewtonMaterialPropertiesCfg` with
  :attr:`torsional_friction` and :attr:`rolling_friction` (``newton:*`` via ``NewtonMaterialAPI``).
* Added :class:`~isaaclab_newton.sim.schemas.NewtonArticulationRootPropertiesCfg` with
  :attr:`self_collision_enabled` (``newton:selfCollisionEnabled`` via ``NewtonArticulationRootAPI``).

Changed
^^^^^^^

* Split :class:`~isaaclab_newton.renderers.NewtonWarpRenderer` construction
  into a pre-physics ``__init__`` (stores cfg and registers the Newton-Warp
  scene-data requirement on
  :class:`~isaaclab.sim.SimulationContext`) and a post-physics
  :meth:`~isaaclab_newton.renderers.NewtonWarpRenderer.initialize` (reads
  the built Newton model.


0.7.2 (2026-05-11)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Changed rigid object collection spawning to honor planned ``spawn_path``
  values while falling back to ``prim_path`` for direct construction.


0.7.1 (2026-05-09)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`~isaaclab_newton.assets.Articulation` joint friction docs to identify Newton friction as a force or
  torque value instead of a unitless coefficient.
* Fixed :class:`~isaaclab_newton.sensors.contact_sensor.ContactSensor` to use
  current Newton contact sensor API names, removing deprecation warnings from
  Newton contact sensor test runs.
* Fixed stale Newton forward-kinematics state after explicit pose writes so
  downstream collision queries and :attr:`~isaaclab_newton.assets.RigidObjectData.body_link_pose_w`
  reads use updated transforms.


0.7.0 (2026-05-08)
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
* Adapted :class:`~isaaclab_newton.renderers.NewtonWarpRenderer` to
  Newton ``v1.2.0rc2``'s explicit shape-BVH lifecycle.
  :meth:`~newton.sensors.SensorTiledCamera.update` no longer auto-builds
  the BVH when a non-``None`` state is passed and the underlying
  ``RenderContext.render`` now raises ``RuntimeError("build_bvh_shape()
  must be called before rendering shapes.")`` if it was never built. The
  renderer now calls ``newton.geometry.build_bvh_shape`` once after
  sensor construction and ``newton.geometry.refit_bvh_shape`` each frame
  before :meth:`~newton.sensors.SensorTiledCamera.update`, since env
  body poses move every step.


0.6.0 (2026-05-08)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Modified the newton renderer to use the new patterns from renderer/camera decoupling.
* Changed :class:`~isaaclab_newton.physics.NewtonManager` to dispatch through
  solver-specific manager subclasses while preserving the existing
  ``NewtonCfg(solver_cfg=...)`` configuration pattern.

Deprecated
^^^^^^^^^^

* Deprecated :attr:`~isaaclab_newton.physics.NewtonSolverCfg.solver_type` for
  manager dispatch in favor of
  :attr:`~isaaclab_newton.physics.NewtonSolverCfg.class_type`. Existing configs
  remain valid, but new code should rely on ``class_type``.

Removed
^^^^^^^

* **Breaking:** Removed
  ``isaaclab_newton.cloner.newton_replicate.create_newton_visualizer_prebuild_clone_fn``.
  Callers that need a Newton model for visualization should call
  :func:`~isaaclab_newton.cloner.newton_replicate.newton_visualizer_prebuild`
  directly with the ``(sources, destinations, env_ids, mask, positions)`` bundle
  derived from :meth:`~isaaclab.sim.SimulationContext.get_clone_plans`.
* Removed the unimplemented ``ArticulationData.body_incoming_joint_wrench_b``
  accessor. Add :class:`~isaaclab.sensors.JointWrenchSensorCfg` to the scene
  and read :attr:`~isaaclab.sensors.JointWrenchSensorData.force` and
  :attr:`~isaaclab.sensors.JointWrenchSensorData.torque` instead.

Fixed
^^^^^

* Fixed :class:`~isaaclab_newton.sensors.JointWrenchSensor` initialization for
  USD assets whose articulation root is nested below the configured asset prim.


0.5.26 (2026-04-30)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.sensors.JointWrenchSensor`.


0.5.25 (2026-04-28)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.physics.KaminoSolverCfg` to support Newton's Kamino
  solver backend, a Proximal-ADMM based solver for constrained rigid multi-body dynamics.
* Added fused :meth:`~isaaclab_newton.assets.Articulation.write_joint_state_to_sim_index`
  and :meth:`~isaaclab_newton.assets.Articulation.write_joint_state_to_sim_mask` that
  write joint position and velocity in a single kernel launch instead of two.

Changed
^^^^^^^

* Removed dead state-buffer output parameters from 8 root pose/velocity warp kernels
  in :mod:`~isaaclab_newton.assets.kernels`, reducing kernel argument marshalling
  overhead.

Fixed
^^^^^

* Replaced boolean ``_fk_dirty`` and ``_kamino_needs_fk`` flags with per-world
  reset masks (``_world_reset_mask`` and ``_fk_reset_mask``). Asset write methods
  now call :meth:`~isaaclab_newton.physics.NewtonManager.invalidate_fk` with
  ``env_mask``/``env_ids`` and ``articulation_ids``, so ``eval_fk`` and
  ``SolverKamino.reset()`` only operate on dirtied environments. Rigid object
  and rigid object collection write methods now also trigger FK invalidation.
* Fixed CUDA error 700 (illegal memory access) when calling ``SolverKamino.reset()``
  after CUDA graph capture. ``StateKamino.from_newton()`` lazily allocates
  ``body_f_total``, ``joint_q_prev``, and ``joint_lambdas`` via ``wp.clone``/``wp.zeros``
  during the first ``step()`` inside graph capture. These memory-pool addresses become
  stale without a warm-up ``wp.capture_launch`` replay to pin them before any eager
  ``solver.reset()`` call.


0.5.24 (2026-04-27)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.physics.NewtonShapeCfg` exposing
  per-shape collision defaults (``margin``, ``gap``) via
  :attr:`~isaaclab_newton.physics.NewtonCfg.default_shape_cfg`.
  :meth:`~isaaclab_newton.physics.NewtonManager.create_builder` now
  forwards the wrapper onto Newton's upstream
  ``ModelBuilder.default_shape_cfg`` via
  :func:`~isaaclab.utils.checked_apply`. The previous code only set
  ``gap`` and left ``margin`` at Newton's upstream default of ``0.0``,
  causing all non-Anymal-D robots to fail to learn rough-terrain
  locomotion on triangle-mesh terrain. ``RoughPhysicsCfg`` opts in to
  ``margin=0.01``.


0.5.23 (2026-04-24)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated :class:`~isaaclab_newton.sim.views.NewtonSiteFrameView` to match the
  new :class:`~isaaclab.sim.views.BaseFrameView` ProxyArray return contract.
  See the ``isaaclab`` 4.6.15 changelog for migration guidance.


0.5.22 (2026-04-23)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Properties on the following data classes now return
  :class:`~isaaclab.utils.warp.ProxyArray` instead of raw ``wp.array``:
  :class:`~isaaclab_newton.assets.articulation.ArticulationData`,
  :class:`~isaaclab_newton.assets.rigid_object.RigidObjectData`,
  :class:`~isaaclab_newton.assets.rigid_object_collection.RigidObjectCollectionData`,
  :class:`~isaaclab_newton.sensors.contact_sensor.ContactSensorData`,
  :class:`~isaaclab_newton.sensors.frame_transformer.FrameTransformerData`,
  :class:`~isaaclab_newton.sensors.imu.ImuData`, and
  :class:`~isaaclab_newton.sensors.pva.PvaData`.
  Use ``.torch`` for a cached zero-copy ``torch.Tensor`` view, or ``.warp`` for
  the underlying ``wp.array``. Implicit torch operations (arithmetic,
  ``torch.*`` functions) work during the deprecation period but emit a warning.


0.5.21 (2026-04-23)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed flakiness in ``test_body_root_state_properties`` by bounding the random spin velocity so
  numerical drift stays within the position tolerance over the simulated trajectory.


0.5.20 (2026-04-22)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.sim.views.XformPrimView` providing the Newton
  backend implementation for xform prim views.

Changed
^^^^^^^

* Renamed :class:`~isaaclab_newton.sim.views.NewtonSiteXformPrimView` to
  :class:`~isaaclab_newton.sim.views.NewtonSiteFrameView`. Old name is kept as a deprecated alias.


0.5.19 (2026-04-22)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Updated ``write_data_to_sim`` in :class:`~isaaclab_newton.assets.Articulation`,
  :class:`~isaaclab_newton.assets.RigidObject`, and :class:`~isaaclab_newton.assets.RigidObjectCollection`
  to use the dual-buffer :class:`~isaaclab.utils.wrench_composer.WrenchComposer`. Composed wrenches are
  applied after body-frame composition.
* Updated the PhysX Tensor API docstring link in :class:`~isaaclab_newton.assets.ArticulationData`
  from ``omni.physics.tensors.impl.api`` to ``omni.physics.tensors.api`` to track the upstream
  Isaac Sim module relocation (the ``impl`` submodule was removed).


0.5.18 (2026-04-21)
~~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Upgraded Newton from ``2684d75`` to ``a27277e``. Includes collision improvements, contact quality fixes,
  hydroelastic contact optimization, and memory usage fixes in CollisionPipeline. For details see
  ``Newton changelog <https://github.com/newton-physics/newton/blob/main/CHANGELOG.md>``.
* Pinned ``mujoco`` and ``mujoco-warp`` to ``3.6.0`` to align with the Newton library.


0.5.17 (2026-04-20)
~~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed Newton visualization colors drifting from the USD stage by calling
  :func:`~isaaclab.sim.utils.newton_model_utils.replace_newton_shape_colors`
  after the model is finalized in :class:`~isaaclab_newton.physics.NewtonManager`.

Changed
^^^^^^^

* Changed Newton Warp tiled camera outputs to clear with a light linear gray
  (0xFFEEEEEE, 93% gray, fully opaque) background via ``SensorTiledCamera.ClearData``
  in :class:`~isaaclab_newton.renderers.NewtonWarpRenderer`.

0.5.16 (2026-04-17)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed incorrect attribute name ``contact_margin`` on Newton
  ``ShapeConfig`` in
  :meth:`~isaaclab_newton.physics.NewtonManager.create_builder`. The
  field was renamed to ``gap`` in Newton PR #1732. The typo created a
  dead attribute so the intended 1 cm default shape gap was never applied.


0.5.15 (2026-04-16)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.sensors.pva.Pva` sensor wrapping Newton's
  body state (``body_q``, ``body_qd``, ``body_qdd``) to provide world-frame
  pose and body-frame velocities/accelerations.


0.5.14 (2026-04-14)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.sensors.Imu` sensor wrapping Newton's
  ``SensorIMU``, providing angular velocity and linear acceleration in the
  sensor's body frame.


0.5.13 (2026-04-13)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.physics.NewtonCollisionPipelineCfg` to expose Newton
  collision pipeline parameters via :attr:`~isaaclab_newton.physics.NewtonCfg.collision_cfg`.
* Added :attr:`~isaaclab_newton.physics.MJWarpSolverCfg.tolerance` for solver convergence control.

Fixed
^^^^^

* Fixed truthiness check on hydroelastic config dict in collision pipeline
  initialization. An explicit ``is not None`` check is now used so that
  :class:`~isaaclab_newton.physics.newton_collision_cfg.HydroelasticSDFCfg`
  with all-default values is no longer silently skipped.


0.5.12 (2026-04-13)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added ``set_friction_index/mask`` and ``set_restitution_index/mask`` methods to
  Newton assets for native material property randomization.


0.5.11 (2026-04-13)
~~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.sensors.frame_transformer.FrameTransformer` sensor
  wrapping Newton's ``SensorFrameTransform``. Supports per-env source/target site
  registration, wildcard body matching, and zero-copy transform views.


0.5.10 (2026-04-05)
~~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed NaN after env reset caused by stale ``body_q`` in the collision
  pipeline. Added :meth:`~isaaclab_newton.physics.NewtonManager.invalidate_fk`
  so articulation write methods trigger ``eval_fk`` before the next
  ``collide()``.

Fixed
^^^^^

* Fixed ``test_body_incoming_joint_wrench_b_single_joint`` computing the expected
  wrench in the parent body's frame instead of the child body's frame. The expected
  wrench is now expressed in the child body's own frame and body indices are resolved
  by name to be robust across backends.


0.5.9 (2026-03-13)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed overly tight numerical tolerances in
  ``test_object_state_properties`` for
  :class:`~isaaclab_newton.assets.RigidObjectCollection` that caused
  spurious failures on CPU. Aligned tolerances with the equivalent
  rigid object test (``test_rigid_object.py``, ``atol=2e-3, rtol=2e-3``).


0.5.8 (2026-03-13)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fix ``test_filter_enables_force_matrix`` failing with ``TypeError`` due to
  ``pytest.mark.flaky(reruns=3)`` being incompatible with the installed
  ``flaky`` plugin. Replace with ``@flaky(max_runs=4, min_passes=1)`` decorator.


0.5.7 (2026-03-13)
~~~~~~~~~~~~~~~~~~

Changed
^^^^^^^

* Removed verbose ``logger.info`` calls from
  :class:`~isaaclab_newton.assets.RigidObject`,
  :class:`~isaaclab_newton.assets.RigidObjectCollection`, and
  :class:`~isaaclab_newton.assets.Articulation` initialization that logged body
  names, joint names, and instance counts. Articulation joint parameter tables and
  actuator group summaries are retained.


0.5.6 (2026-03-10)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed dtype mismatch in :class:`~isaaclab_newton.assets.RigidObjectCollection`
  where ``write_body_com_pose_to_sim_index`` and ``write_body_link_velocity_to_sim_index``
  passed ``body_com_pose_b`` (``wp.transformf``) instead of ``body_com_pos_b``
  (``wp.vec3f``) to the underlying warp kernels.

* Fixed :attr:`~isaaclab_newton.assets.ArticulationData.body_inertia`,
  :attr:`~isaaclab_newton.assets.RigidObjectData.body_inertia`, and
  :attr:`~isaaclab_newton.assets.RigidObjectCollectionData.body_inertia`
  returning raw ``mat33f`` arrays instead of ``(N, B, 9)`` float32. The
  previous ptr-based reshape assumed ``float32`` with ``ndim == 4``, but
  Newton returns ``mat33f`` dtype with ``ndim == 2``. Fixed the pointer
  aliasing to correctly reinterpret each 36-byte ``mat33f`` element as 9
  contiguous ``float32`` values.


0.5.5 (2026-03-10)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :class:`~isaaclab_newton.renderers.NewtonWarpRenderer` to raise a clear
  ``RuntimeError`` when the Newton model is unavailable instead of deferring to
  a confusing ``AttributeError`` on ``render_context.world_count``.


0.5.4 (2026-02-28)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added contact sensor support via :class:`newton.sensors.SensorContact` with
  Isaac Lab pattern conversion (``.*`` to fnmatch, USD path normalization)
  inlined in :meth:`~isaaclab_newton.physics.NewtonManager.add_contact_sensor`.

Changed
^^^^^^^

* Changed :class:`~isaaclab_newton.sensors.contact_sensor.ContactSensor` to
  flatten Newton's per-world nested ``sensing_objs`` and ``counterparts``
  attributes.

Fixed
^^^^^

* Fixed ``RigidObjectData.body_inertia`` shape from ``(N, B, 3, 3)`` to ``(N, B, 9)``.


0.5.3 (2026-03-09)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :attr:`~isaaclab_newton.assets.RigidObjectData.body_inertia` to return a
  ``(num_instances, num_bodies, 9)`` float32 strided view, matching the articulation fix in 0.5.2.

* Fixed non-contiguous array handling in ``RigidObjectData`` position, quaternion, and
  spatial-vector extraction helpers. The ``source`` buffer shape and kernel dispatch ``dim``
  now use the input array's shape instead of the (possibly uninitialized) output shape.


0.5.2 (2026-03-06)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fixed :attr:`~isaaclab_newton.assets.ArticulationData.body_inertia` in
  :class:`~isaaclab_newton.assets.ArticulationData` to return a ``(num_instances, num_bodies, 9)``
  float32 array as documented, instead of a ``(num_instances, num_bodies, 3, 3)`` array. The
  ``(N, B, 3, 3)`` shape caused a broadcasting error in
  :class:`~isaaclab.envs.mdp.events.randomize_rigid_body_mass` and a dimension mismatch when the
  ``write_body_inertia_to_buffer_*`` kernels were called via
  :meth:`~isaaclab_newton.assets.Articulation.set_inertias_index` and
  :meth:`~isaaclab_newton.assets.Articulation.set_inertias_mask`. The fix creates a ``(N, B, 9)``
  view over the same memory using explicit strides, collapsing the two contiguous trailing
  dimensions without copying data.

* Fixed ``AttributeError: 'NoneType' object has no attribute 'device'`` in
  :meth:`~isaaclab_newton.physics.NewtonManager.step` when ``use_cuda_graph=True`` but the CUDA
  graph was not captured (e.g., when RTX/Fabric USD sync is active). The step condition now
  checks ``cls._graph is not None`` directly instead of repeating the capture-time heuristic.


0.5.1 (2026-03-06)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.assets.RigidObjectCollection` and
  :class:`~isaaclab_newton.assets.RigidObjectCollectionData` for managing
  collections of independent rigid bodies. Uses a single
  ``ArticulationView`` with a combined fnmatch pattern to get direct
  ``(num_envs, num_bodies)`` bindings into Newton's state, avoiding the
  scatter/gather overhead needed by PhysX.

* Added :class:`~isaaclab_newton.test.mock_interfaces.views.MockNewtonCollectionView`
  for unit testing the collection data class without simulation.

* Added Newton backend to the rigid object collection interface conformance
  tests (``test_rigid_object_collection_iface.py``).


0.5.0 (2026-03-06)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added full Newton articulation test suite (``test_articulation.py``) — 194 passed,
  8 skipped, 4 xfailed — adapted from PhysX tests with Newton-specific imports, sim
  config, and solver tolerance adjustments.

* Added full Newton rigid body test suite (``test_rigid_object.py``) — 74 passed,
  25 skipped — adapted from PhysX tests with Newton-specific mass/COM APIs and
  ``_newton_sim_context()`` helper for device/gravity/dt configuration.

Fixed
^^^^^

* Fixed ``ArticulationData`` and ``RigidObjectData`` to rebind simulation pointers
  on full sim reset via ``PHYSICS_READY`` callback, preventing stale warp array
  references after ``sim.reset()`` recreates the Newton model.

* Fixed ``ArticulationData`` to force ``eval_fk`` after joint state writes so that
  link poses are consistent with joint positions before the next ``sim.step()``.

* Fixed lazy initialization of ``TimestampedBuffer`` properties in
  ``RigidObjectData`` (velocity-in-body-frame and deprecated state properties)
  that were left as ``None`` and caused ``AttributeError`` on first access.

* Fixed ``None`` guards for timestamp invalidation in ``RigidObject`` write methods
  (``write_root_pose_to_sim``, ``write_root_velocity_to_sim``) to avoid
  ``AttributeError`` when optional buffers have not been initialized.

* Fixed ``is_contiguous`` usage in ``RigidObjectData`` — warp 1.12.0rc2 exposes it
  as a property, not a method.

* Fixed ``body_com_pose_b`` → ``body_com_pos_b`` kernel input naming in
  ``RigidObjectData`` for ``root_com_pose_w`` and ``root_link_vel_w`` properties.

* Fixed ``wp.from_torch()`` called on warp arrays in ``RigidObjectData`` body
  inertia binding — replaced with direct ``.view()``/``.reshape()`` on warp arrays.

* Improved CPU support in ``NewtonManager``: added device guards for CUDA graph
  operations that are not available on CPU.

* Fixed explicit mask resolution in asset write methods to correctly handle both
  index-based and mask-based sparse writes.


0.4.1 (2026-03-03)
~~~~~~~~~~~~~~~~~~

Fixed
^^^^^

* Fix asset writer methods in :class:`~isaaclab_newton.assets.Articulation` and
  :class:`~isaaclab_newton.assets.RigidObject` to use public data properties
  instead of internal timestamped buffer ``.data`` fields, removing redundant
  manual timestamp updates.


0.4.0 (2026-03-01)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :class:`~isaaclab_newton.physics.NewtonManager` physics backend with
  MuJoCo-Warp, XPBD, and Featherstone solvers, CUDA-graph support, and
  backend-agnostic callback dispatch via :class:`~isaaclab.physics.PhysicsEvent`.

Changed
^^^^^^^

* Implemented ``newton_replicate`` to build per-environment worlds from USD
  prototypes using Newton's ``ModelBuilder``.

* Renamed ``NewtonContactSensorCfg`` to ``ContactSensorCfg`` and made it
  backend-agnostic with lazy ``class_type`` resolution.

* Pinned ``mujoco-warp==3.5.0`` and ``warp-lang==1.12.0rc2`` in ``setup.py``.


0.3.0 (2026-02-25)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :mod:`isaaclab_newton.test.mock_interfaces` test infrastructure module with
  structured mock views, factory functions, and unit tests — mirroring the
  ``isaaclab_physx`` mock interface pattern:

  * :class:`~isaaclab_newton.test.mock_interfaces.views.MockNewtonArticulationView`:
    extracted from monolithic ``mock_newton.py`` into its own module with lazy
    initialization, individual ``set_mock_*`` methods, ``_noop_setters`` flag,
    and numpy-based ``set_random_mock_data()``.

  * Factory functions: ``create_mock_articulation_view()``,
    ``create_mock_quadruped_view()``, ``create_mock_humanoid_view()`` for
    convenient test setup.

* Added unit tests for mock interfaces:
  ``test_mock_articulation_view.py`` and ``test_factories.py``.

Changed
^^^^^^^

* Restructured ``mock_newton.py``: moved ``MockNewtonArticulationView`` to
  ``views/mock_articulation_view.py`` and removed ``torch`` dependency from
  the mock module (replaced with ``numpy`` for random data generation).


0.2.3 (2026-02-27)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added runtime shape and dtype validation to all write methods in
  :class:`~isaaclab_newton.assets.Articulation` and
  :class:`~isaaclab_newton.assets.RigidObject` using
  :meth:`~isaaclab.assets.AssetBase.assert_shape_and_dtype` and
  :meth:`~isaaclab.assets.AssetBase.assert_shape_and_dtype_mask`.


0.2.2 (2026-02-26)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added runtime shape and dtype validation to all write methods in
  :class:`~isaaclab_newton.assets.Articulation` and
  :class:`~isaaclab_newton.assets.RigidObject` using
  :meth:`~isaaclab.assets.AssetBase.assert_shape_and_dtype` and
  :meth:`~isaaclab.assets.AssetBase.assert_shape_and_dtype_mask`.


0.2.1 (2026-02-25)

Removed
^^^^^^^

imgui-bundle dependency.

0.2.0 (2026-02-24)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added :mod:`isaaclab_newton.assets` module containing Newton-specific asset implementations:

  * :class:`~isaaclab_newton.assets.Articulation` and :class:`~isaaclab_newton.assets.ArticulationData`:
    Newton-specific implementation for articulated rigid body systems (e.g., robots). Extends
    :class:`~isaaclab.assets.BaseArticulation` with Newton's ``ArticulationView`` API for
    GPU-accelerated simulation of multi-joint systems.

  * :class:`~isaaclab_newton.assets.RigidObject` and :class:`~isaaclab_newton.assets.RigidObjectData`:
    Newton-specific implementation for single rigid body assets. Extends
    :class:`~isaaclab.assets.BaseRigidObject` with Newton's simulation API for efficient
    rigid body state queries and writes.

* Added warp kernel modules for fused GPU computations:

  * :mod:`isaaclab_newton.assets.kernels` — shared kernels for root state extraction,
    velocity transforms, COM/link frame conversions, and data write-back.
  * :mod:`isaaclab_newton.assets.articulation.kernels` — articulation-specific kernels
    for joint state, soft limits, actuator state updates, and friction properties.

* All ``.data.*`` properties use ``wp.array`` with structured warp types
  (``wp.vec3f``, ``wp.quatf``, ``wp.transformf``, ``wp.spatial_vectorf``),
  matching the same convention used by ``isaaclab_physx``.

* All write methods follow the ``_index`` / ``_mask`` split for explicit
  sparse-index vs. boolean-mask semantics.


0.1.0 (2026-02-16)
~~~~~~~~~~~~~~~~~~

Added
^^^^^

* Added empty package
